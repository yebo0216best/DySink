"""Assemble bounded DySink attention from real sink/history/current KV."""

import torch


def attend_with_budget(attn, query, temp_k, temp_v, local_end, current_start,
                       current_end, frame_seqlen, sink_tokens, retrieval, attend):
    budget = int(attn.context_budget_frames) * frame_seqlen
    current_tokens = query.shape[1]
    if current_tokens > budget or current_tokens % frame_seqlen:
        raise ValueError("Current block must fit the context budget and contain whole latent frames")
    current_local_start = local_end - current_tokens
    if not 0 <= current_local_start < local_end <= temp_k.shape[1]:
        raise ValueError("Invalid current-block KV indices")
    # Current frames can still occupy the prefix during sink warmup. They are
    # mandatory current context, not historical sink subject to gating.
    valid_sink = min(sink_tokens, current_local_start)
    history_start = min(sink_tokens, current_local_start)
    history_k = temp_k[:, history_start:current_local_start]
    history_v = temp_v[:, history_start:current_local_start]
    current_k = temp_k[:, current_local_start:local_end]
    current_v = temp_v[:, current_local_start:local_end]
    block_tokens = attn.context_block_frames * frame_seqlen
    # Compare sink affinity only with the immediately preceding historical
    # block. The current noisy/clean block never contributes reference keys.
    # Before any rolling or skipped-history recache, the predecessor may still
    # lie in the fixed prefix. Otherwise do not cross from recent KV into a
    # potentially nonadjacent fixed prefix (e.g. the first recached block).
    neighbor_start = max(history_start, current_local_start - block_tokens)
    if current_local_start == current_start:
        neighbor_start = max(0, current_local_start - block_tokens)
    neighbor_k = temp_k[:, neighbor_start:current_local_start]
    neighbor_v = temp_v[:, neighbor_start:current_local_start]
    outputs, usage = [], []
    for sample in range(query.shape[0]):
        q = query[sample:sample + 1]
        sk, sv = temp_k[sample:sample + 1, :valid_sink], temp_v[sample:sample + 1, :valid_sink]
        hk, hv = history_k[sample:sample + 1], history_v[sample:sample + 1]
        ck, cv = current_k[sample:sample + 1], current_v[sample:sample + 1]
        rk = rv = None
        lengths, starts = [], []
        if retrieval is not None:
            if 'per_sample_k' in retrieval:
                rk, rv = retrieval['per_sample_k'][sample], retrieval['per_sample_v'][sample]
                lengths = retrieval.get('per_sample_entry_seq_lens', [[]] * query.shape[0])[sample]
                starts = retrieval.get('per_sample_entry_frame_indices', [[]] * query.shape[0])[sample]
            else:
                rk, rv = retrieval.get('k'), retrieval.get('v')
                if rk is not None:
                    rk, rv = rk[sample:sample + 1], rv[sample:sample + 1]
                lengths = retrieval.get('entry_seq_lens', [])
                starts = retrieval.get('entry_frame_indices', [])
        retrieved_tokens = 0 if rk is None else rk.shape[1]
        if rk is not None:
            if rv is None or rk.shape != rv.shape or rk.shape[0] != 1:
                raise ValueError("Invalid retrieved K/V shapes")
            if not lengths or len(lengths) != len(starts) or sum(lengths) != retrieved_tokens:
                raise ValueError("Budgeted retrieval requires exact entry lengths and frame identities")
            recent_start = current_start // frame_seqlen - (budget - current_tokens) // frame_seqlen
            seen = set()
            for start, count in zip(starts, lengths):
                if count <= 0 or count % frame_seqlen or start < 0:
                    raise ValueError("Retrieved entries must have valid whole-frame identities")
                ids = set(range(start, start + count // frame_seqlen))
                if ids & seen or min(ids) < sink_tokens // frame_seqlen or max(ids) >= recent_start:
                    raise ValueError("Retrieved sink must be disjoint from fixed sink and recent KV reserve")
                seen.update(ids)
            rk, rv = rk.to(device=ck.device, dtype=ck.dtype), rv.to(device=cv.device, dtype=cv.dtype)
        if valid_sink + retrieved_tokens + current_tokens > budget:
            raise ValueError("Sink + retrieved memory + current block exceeds the attention budget")
        bk, bv = neighbor_k[sample:sample + 1], neighbor_v[sample:sample + 1]
        empty_k, empty_v = ck[:, :0], cv[:, :0]
        # No predecessor: retain candidates and skip this gate rather than
        # computing a mean over empty keys or using current/far-away frames.
        if attn.sink_anomaly_gate and bk.shape[1]:
            if sk.shape[1]:
                # Fixed and retrieved sinks use the same block-wise gate.
                # Build boundaries from the configured block size, not from
                # the current query length (which may be shorter at startup).
                offsets = range(0, valid_sink, block_tokens)
                sink_lengths = [min(block_tokens, valid_sink - offset) for offset in offsets]
                sink_starts = [offset // frame_seqlen for offset in offsets]
                sk, sv = attn._gate_retrieval_kv(q, bk, bv, sk, sv,
                                               entry_seq_lens=sink_lengths,
                                               entry_frame_indices=sink_starts,
                                               output_k_base=empty_k, output_v_base=empty_v)
            if retrieved_tokens:
                rk, rv = attn._gate_retrieval_kv(q, bk, bv, rk, rv,
                                               entry_seq_lens=lengths, entry_frame_indices=starts,
                                               output_k_base=empty_k, output_v_base=empty_v)
        if rk is None:
            rk, rv = empty_k, empty_v
        local_history = budget - sk.shape[1] - rk.shape[1] - current_tokens
        # Limit actual attention only, after each sample/layer's gate. A missing
        # retrieval (including clean KV refresh) must obey the same local cap.
        if attn.context_local_frames is not None:
            nominal_history = max(0, attn.context_local_frames * frame_seqlen - current_tokens)
            local_history = min(local_history, nominal_history)
        selected_hk = hk[:, -local_history:] if local_history else hk[:, :0]
        selected_hv = hv[:, -local_history:] if local_history else hv[:, :0]
        k = torch.cat([sk, rk, selected_hk, ck], dim=1)
        v = torch.cat([sv, rv, selected_hv, cv], dim=1)
        if k.shape[1] > budget:
            raise RuntimeError("Internal context-budget violation")
        usage.append(dict(sink_frames=sk.shape[1] // frame_seqlen,
                          retrieved_frames=rk.shape[1] // frame_seqlen,
                          local_history_frames=selected_hk.shape[1] // frame_seqlen,
                          current_frames=current_tokens // frame_seqlen,
                          total_frames=k.shape[1] // frame_seqlen))
        outputs.append(attend(q, k, v))
    attn._last_context_usage = usage
    return torch.cat(outputs, dim=0)


def snapshot_kv_cache(cache):
    """Freeze mutable tensors and cursors for checkpointed backward replay."""
    return {key: value.detach().clone() if torch.is_tensor(value) else value
            for key, value in cache.items()}
