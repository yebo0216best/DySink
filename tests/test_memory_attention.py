"""CPU checks for DySink history selection and bounded attention."""

from types import SimpleNamespace
import unittest

import torch
from torch.utils.checkpoint import checkpoint

from utils.context_attention import attend_with_budget, snapshot_kv_cache
from utils.context_budget import ContextBudget
from utils.memory_bank import MemoryBank


def frames(start, stop):
    """Use one token per frame, labelled by its absolute frame index."""
    return torch.arange(start, stop, dtype=torch.float32).view(1, -1, 1, 1)


def store(bank, start, feature):
    key = frames(start, start + 3).requires_grad_()
    bank.add_entry(start, torch.tensor(feature), [{"k": key, "v": key + 50}], latent=key)
    return key


class MemoryTests(unittest.TestCase):
    def test_eviction_preserves_detached_snapshots_and_feature_order(self):
        bank = MemoryBank(feature_dim=2, top_k=2, max_entries=2)
        store(bank, 0, [1, 0])
        source = store(bank, 3, [0, 1])
        with torch.no_grad():
            source.fill_(-10)
        store(bank, 6, [-1, 0])
        self.assertEqual([e.frame_idx for e in bank.entries], [3, 6])
        entries, scores = bank.retrieve(torch.tensor([1., 0.]))
        self.assertEqual([e.frame_idx for e in entries], [3, 6])
        torch.testing.assert_close(scores, torch.tensor([0., -1.]))
        for tensor in (entries[0].kv_cache[0]["k"], entries[0].latent):
            self.assertFalse(tensor.requires_grad)
            torch.testing.assert_close(tensor, frames(3, 6))

    def test_similarity_ranking_and_temporal_kv_order(self):
        budget = ContextBudget(total_frames=12, sink_frames=6, block_frames=3,
                               use_retrieval=True, memory_bank_max_blocks=20)
        bank = MemoryBank(feature_dim=2, top_k=budget.retrieval_blocks,
                          max_entries=budget.memory_bank_max_blocks)
        store(bank, 0, [3, 4])
        store(bank, 3, [-1, 0])
        store(bank, 18, [4, 3])
        store(bank, 21, [1, 0])  # Highest score, reserved for local backfill.
        cache, indices, scores = bank.get_retrieval_kv_cache(
            torch.tensor([1., 0.]), torch.device("cpu"), torch.float32,
            exclude_frame_indices=budget.retrieval_exclusions(30),
            return_info=True, include_entry_metadata=True,
        )
        self.assertEqual(indices, [18, 0])
        torch.testing.assert_close(torch.tensor(scores), torch.tensor([0.8, 0.6]))
        self.assertEqual(cache[0]["entry_frame_indices"], [0, 18])
        self.assertEqual(cache[0]["entry_seq_lens"], [3, 3])
        torch.testing.assert_close(cache[0]["k"], torch.cat([frames(0, 3), frames(18, 21)], dim=1))


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.layer = SimpleNamespace(context_budget_frames=12, context_block_frames=3,
                                     context_local_frames=None, sink_anomaly_gate=False)

    def attend(self, recent, retrieval=None):
        self.keys = []

        def capture(q, k, v):
            self.keys.append(k.flatten().tolist())
            torch.testing.assert_close(v, k + 50)
            return q + v.mean(dim=1, keepdim=True)

        end = int(recent[0, -1].item()) + 1
        return attend_with_budget(
            self.layer, torch.zeros_like(recent[:, -3:]), recent, recent + 50,
            local_end=recent.size(1), current_start=end - 3, current_end=end,
            frame_seqlen=1, sink_tokens=0, retrieval=retrieval, attend=capture,
        )

    def test_cold_start_has_no_padding(self):
        self.attend(frames(0, 3))
        self.assertEqual(self.keys, [[0, 1, 2]])

    def test_checkpoint_replay_sees_original_history_after_cache_rolls(self):
        cache = dict(k=frames(0, 12), v=frames(0, 12) + 1,
                     global_end_index=torch.tensor([12]), local_end_index=torch.tensor([12]))

        def read(q, saved):
            end = saved["global_end_index"].item()
            return attend_with_budget(
                self.layer, q, saved["k"], saved["v"], saved["local_end_index"].item(),
                end - 3, end, 1, 0, None, lambda query, k, v: query * (k + v).mean(),
            )

        q = torch.ones(1, 3, 1, 1, requires_grad=True)
        result = checkpoint(read, q, snapshot_kv_cache(cache), use_reentrant=False)
        cache["global_end_index"].fill_(21)
        cache["local_end_index"].fill_(3)
        cache["k"].zero_()
        cache["v"].zero_()
        result.sum().backward()
        torch.testing.assert_close(q.grad, torch.full_like(q, 12.0))

    def test_gate_backfills_each_sample_without_losing_current_gradients(self):
        # Simulate a gate retaining one of two blocks for the first sample.
        # The second sample has no eligible retrieval at all.
        def gate(q, neighbor_k, neighbor_v, k, v, **metadata):
            torch.testing.assert_close(neighbor_k, frames(27, 30))
            self.assertEqual(metadata["entry_frame_indices"], [0, 3])
            return k[:, 3:], v[:, 3:]

        self.layer.sink_anomaly_gate = True
        self.layer._gate_retrieval_kv = gate
        retrieval = dict(per_sample_k=[frames(0, 6), None], per_sample_v=[frames(0, 6) + 50, None],
                         per_sample_entry_seq_lens=[[3, 3], []],
                         per_sample_entry_frame_indices=[[0, 3], []])
        recent = frames(21, 33).repeat(2, 1, 1, 1).requires_grad_()
        self.attend(recent, retrieval).sum().backward()
        self.assertEqual(self.keys, [[3, 4, 5, *range(24, 33)], list(range(21, 33))])
        self.assertTrue(torch.all(recent.grad[:, -3:] > 0))
        self.assertTrue(torch.all(recent.grad[0, :3] == 0))

    def test_rejects_retrieval_overlapping_backfill_reserve(self):
        retrieval = dict(k=frames(21, 24), v=frames(21, 24) + 50,
                         entry_frame_indices=[21], entry_seq_lens=[3])
        with self.assertRaises(ValueError):
            self.attend(frames(21, 33), retrieval)
