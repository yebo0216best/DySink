"""Prompt switching on the same causal stream and visual memory as single-prompt inference."""

from pipeline.dysink_inference import DySinkInferencePipeline


class DySinkInteractivePipeline(DySinkInferencePipeline):
    def inference(self, noise, text_prompts_list, switch_frame_indices,
                  return_latents=False, low_memory=False, video_callback=None):
        """Accept segment-major prompts, one string per sample in each segment."""
        if not text_prompts_list or len(text_prompts_list) != len(switch_frame_indices) + 1:
            raise ValueError("Provide one more prompt segment than switch positions.")
        if any(len(segment) != noise.shape[0] for segment in text_prompts_list):
            raise ValueError("Each segment must provide one prompt per sample.")
        block = self.num_frame_per_block
        previous = 0
        for pos in switch_frame_indices:
            if not previous < pos < noise.shape[1] or pos % block:
                raise ValueError(f"Switches must increase and lie on internal {block}-frame boundaries.")
            previous = pos
        return self.inference_with_memory(
            noise=noise, text_prompts=text_prompts_list[0],
            return_latents=return_latents, low_memory=low_memory,
            video_callback=video_callback, use_memory_retrieval=self.args.use_memory_retrieval,
            text_prompts_list=text_prompts_list, switch_frame_indices=switch_frame_indices,
        )
