"""CPU checks for the cross-frame attention path. No data or checkpoint needed."""
import unittest

import torch

from vggt.models.aggregator import Aggregator


class AttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = Aggregator(
            img_size=28, patch_size=14, embed_dim=32, depth=2,
            num_heads=4, num_register_tokens=2, patch_embed="conv",
            global_attn_special_only=True,
        )

    def test_special_tokens_match_dense_attention_on_the_selected_sequence(self):
        self.model.eval()
        block = self.model.global_blocks[0]
        tokens = torch.randn(2, 14, 32)
        indices = torch.tensor([0, 1, 2, 7, 8, 9])
        pos = torch.zeros(2, 14, 2, dtype=torch.long)
        expected = block(tokens[:, indices], pos=pos[:, indices])
        actual, _, _ = self.model._process_global_attention(
            tokens.clone(), 2, 2, 7, 32, 0, pos=pos
        )
        torch.testing.assert_close(actual[:, indices], expected)
        patches = [3, 4, 5, 6, 10, 11, 12, 13]
        self.assertTrue(torch.equal(actual[:, patches], tokens[:, patches]))

    def test_two_views_forward_and_backward(self):
        self.model.train()
        images = torch.rand(1, 2, 3, 28, 28, requires_grad=True)
        outputs, start = self.model(images)
        self.assertEqual(start, 3)
        self.assertEqual(outputs[-1].shape, (1, 2, 7, 64))
        for features in outputs:
            local, cross_view = features.chunk(2, dim=-1)
            self.assertTrue(torch.equal(local[:, :, start:], cross_view[:, :, start:]))
        outputs[-1].square().mean().backward()
        self.assertTrue(torch.isfinite(images.grad).all())
        self.assertGreater(images.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
