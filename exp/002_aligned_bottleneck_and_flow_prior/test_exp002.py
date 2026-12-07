"""Unit tests for exp/002 CanonicalSpeakerBottleneck and F0-balanced Priors."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from model_sref import BottleneckConfig, CanonicalSpeakerBottleneck
from prior_sref import (
    F0BalancedFlowPrior,
    F0BalancedGMMPrior,
    F0BalancedSpherePrior,
    FlowVelocityMLP,
)


class TestExp002Sref(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(1234)
        torch.manual_seed(1234)
        self.anchor = rng.normal(loc=0.0, scale=0.707, size=(32, 768)).astype(np.float32)
        self.cfg = BottleneckConfig(num_chars=64, latent_dim=64, num_tokens=32, speaker_dim=768)
        self.bottleneck = CanonicalSpeakerBottleneck(cfg=self.cfg, mean_anchor=self.anchor)
        self.bottleneck.eval()

        self.codes = rng.normal(loc=0.0, scale=0.35, size=(64, 64)).astype(np.float32)
        self.band_indices = np.array([i % 4 for i in range(64)], dtype=np.int64)
        self.weights = np.ones(64, dtype=np.float64)

        self.p1 = F0BalancedSpherePrior.fit(self.codes, self.weights)
        self.p2 = F0BalancedGMMPrior.fit(
            self.codes, self.band_indices, num_bands=4, components_per_band=2, reg_covar=1e-2, seed=42
        )
        net = FlowVelocityMLP(dim=64, width=64, num_blocks=2, t_dim=32)
        self.p3 = F0BalancedFlowPrior(
            velocity_net=net,
            u_mean=self.codes.mean(axis=0),
            u_std=self.codes.std(axis=0) + 1e-3,
            num_ode_steps=8,
            solver="heun",
        )

    def test_bottleneck_shapes_and_rms(self) -> None:
        idx = torch.tensor([0, 5, 17], dtype=torch.long)
        tokens, u = self.bottleneck(idx, add_noise=False)
        self.assertEqual(tuple(tokens.shape), (3, 32, 768))
        self.assertEqual(tuple(u.shape), (3, 64))
        self.assertTrue(torch.isfinite(tokens).all().item())

        single = self.bottleneck.decode(torch.zeros(64))
        self.assertEqual(tuple(single.shape), (32, 768))

        rms_per_tok = tokens.pow(2).mean(dim=-1).sqrt()
        target_rms = self.bottleneck.target_token_rms().squeeze(-1)
        torch.testing.assert_close(rms_per_tok, target_rms.expand_as(rms_per_tok), rtol=1e-4, atol=1e-4)

    def test_prior_determinism_shapes_and_finiteness(self) -> None:
        for prior in (self.p1, self.p2, self.p3):
            t1 = prior.generate(42, self.bottleneck)
            t2 = prior.generate(42, self.bottleneck)
            t3 = prior.generate(1337, self.bottleneck)
            self.assertEqual(tuple(t1.shape), (1, 32, 768))
            self.assertTrue(torch.isfinite(t1).all().item())
            torch.testing.assert_close(t1, t2, rtol=0.0, atol=0.0)
            self.assertGreater(float(torch.norm(t1 - t3).item()), 1e-2)

    def test_blend_api(self) -> None:
        for prior in (self.p1, self.p2, self.p3):
            t_single = prior.generate(777, self.bottleneck)
            t_idem = prior.blend([(777, 0.25), (777, 0.75)], self.bottleneck)
            torch.testing.assert_close(t_idem, t_single, rtol=1e-5, atol=1e-5)

            u_mix = 0.3 * self.p1.sample_u(42) + 0.7 * self.p1.sample_u(99)
            expected = self.bottleneck.decode(torch.from_numpy(u_mix).unsqueeze(0))
            actual = self.p1.blend([(42, 0.3), (99, 0.7)], self.bottleneck)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

            with self.assertRaises(ValueError):
                prior.blend([], self.bottleneck)
            with self.assertRaises(ValueError):
                prior.blend([(42, 1.0), (99, -1.0)], self.bottleneck)

    def test_checkpoint_and_prior_round_trip(self) -> None:
        tmp_root = Path(__file__).resolve().parents[2] / "outputs" / "tmp_test"
        tmp_root.mkdir(parents=True, exist_ok=True)
        chars = [f"char_{i}" for i in range(64)]
        with tempfile.TemporaryDirectory(dir=tmp_root) as td:
            td_p = Path(td)
            ckpt_p = td_p / "bn.pt"
            self.bottleneck.save_checkpoint(ckpt_p, char_groups=chars, extra={"step": 10})
            bn2, chars2, extra2 = CanonicalSpeakerBottleneck.load_checkpoint(ckpt_p)
            self.assertEqual(chars2, chars)
            self.assertEqual(extra2["step"], 10)
            torch.testing.assert_close(bn2.decode(self.bottleneck.char_codes.weight[:4]), self.bottleneck.decode(self.bottleneck.char_codes.weight[:4]))

            p1_p = self.p1.save(td_p / "p1.npz")
            p2_p = self.p2.save(td_p / "p2.npz")
            p3_p = self.p3.save(td_p / "p3.pt")
            torch.testing.assert_close(F0BalancedSpherePrior.load(p1_p).generate(2025, bn2), self.p1.generate(2025, self.bottleneck))
            torch.testing.assert_close(F0BalancedGMMPrior.load(p2_p).generate(2025, bn2), self.p2.generate(2025, self.bottleneck))
            torch.testing.assert_close(F0BalancedFlowPrior.load(p3_p).generate(2025, bn2), self.p3.generate(2025, self.bottleneck))


if __name__ == "__main__":
    unittest.main()
