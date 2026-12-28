import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from swift.template.templates.qwen import Qwen3_5Template
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model, Qwen3_5VisionModel


class ChunkedVisionTest(unittest.TestCase):
    def test_swift_scatter_preserves_media_order_and_text_gradients(self):
        config = Qwen3_5VisionConfig(depth=2, hidden_size=32, intermediate_size=48, num_heads=4,
                                    out_hidden_size=16, patch_size=2, num_position_embeddings=16)
        visual = Qwen3_5VisionModel(config).requires_grad_(False)
        visual.patch_embed.register_forward_hook(lambda module, args, output: output.requires_grad_(True))
        model_config = SimpleNamespace(image_token_id=1, video_token_id=2)
        processor = SimpleNamespace(image_processor=SimpleNamespace(merge_size=config.spatial_merge_size))
        text = torch.randn(1, 15, config.out_hidden_size, requires_grad=True)
        pixels = torch.randn(52, config.in_channels * config.temporal_patch_size * config.patch_size**2)
        inputs = {
            'input_ids': torch.tensor([[0, 1, 1, 1, 1, 1, 0, 2, 2, 2, 2, 2, 2, 2, 2]]),
            'pixel_values': pixels[:20],
            'pixel_values_videos': pixels[20:],
            'image_grid_thw': torch.tensor([[1, 2, 2], [1, 4, 4]]),
            'video_grid_thw': torch.tensor([[2, 4, 4]]),
        }
        with torch.no_grad():
            original = Qwen3_5Template._get_inputs_embeds_hf
            expected = original(text, inputs, visual, processor, model_config)

        calls = []
        visual.register_forward_pre_hook(lambda module, args: calls.append((len(args[0]), torch.is_grad_enabled())))
        script_dir = Path(__file__).resolve().parents[1] / 'scripts'
        plugin = script_dir / 'qwen35_chunked_vision.py'
        with patch.dict(os.environ, {'QWEN35_VISION_CHUNK_PATCHES': '16'}), \
                patch.object(Qwen3_5Model, 'get_video_features', Qwen3_5Model.get_video_features), \
                patch.object(Qwen3_5Template, '_get_inputs_embeds_hf', staticmethod(original)):
            runpy.run_path(str(plugin))
            embed = Qwen3_5Template._get_inputs_embeds_hf
            actual = embed(text, inputs, visual, processor, model_config)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(calls, [(4, False), (16, False), (32, False)])
            actual.sum().backward()
            text_positions = (inputs['input_ids'] == 0).unsqueeze(-1).expand_as(text)
            torch.testing.assert_close(text.grad, text_positions.to(text.dtype))

            calls.clear()
            runpy.run_path(str(script_dir / 'qwen35_native_chunks.py'))
            video_embed = Qwen3_5Template._get_inputs_embeds_hf
            torch.testing.assert_close(video_embed(text, inputs, visual, processor, model_config), expected)
            self.assertEqual(calls, [(4, False), (16, False), (16, False), (16, False)])

            # The HF generation path must retain one pooled tensor per original video.
            core = SimpleNamespace(config=config, visual=visual)
            core.get_image_features = Qwen3_5Model.get_image_features.__get__(core)
            grid = torch.tensor([[3, 4, 4], [1, 2, 2]])
            with torch.inference_mode():
                whole = core.get_image_features(pixels, grid, return_dict=True)
                calls.clear()
                chunks = Qwen3_5Model.get_video_features(core, pixels, grid, return_dict=True)
                torch.testing.assert_close(chunks.last_hidden_state, whole.last_hidden_state)
                torch.testing.assert_close(chunks.pooler_output, whole.pooler_output)
                self.assertEqual(calls, [(16, False), (16, False), (16, False), (4, False)])

            calls.clear()
            visual.requires_grad_(True)
            embed(text, inputs, visual, processor, model_config).sum().backward()
            self.assertEqual(calls, [(52, True)])
            self.assertIsNotNone(visual.patch_embed.proj.weight.grad)
