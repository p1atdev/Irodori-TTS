"""Unit tests for exp/003 Stage 1 warm-start, tempered sampler, kNN-Mixup, priors, and infer CLI."""

from __future__ import annotations

import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from infer_sref import build_arg_parser, load_prior_by_name, parse_blend_spec
from model_sref import BottleneckConfig, CanonicalSpeakerBottleneck, compute_pca64_warmstart
from prior_sref import (
    F0BalancedFlowPrior,
    F0BalancedGMMPrior,
    FlowVelocityMLP,
    build_intra_band_knn_table,
    sample_knn_mixup_batch,
)
from train_stage1 import TemperedF0UtteranceSampler, compute_tempered_band_probs


class TestExp003Sref(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(1234)
        torch.manual_seed(1234)
        self.features_768 = rng.normal(loc=0.0, scale=0.5, size=(120, 768)).astype(np.float32)
        self.anchor = rng.normal(loc=0.0, scale=0.707, size=(32, 768)).astype(np.float32)
        self.u_init, _ = compute_pca64_warmstart(self.features_768, latent_dim=64, target_rms=0.25)

        self.cfg = BottleneckConfig(num_chars=120, latent_dim=64, num_tokens=32, speaker_dim=768)
        self.bottleneck = CanonicalSpeakerBottleneck(
            cfg=self.cfg, mean_anchor=self.anchor, code_init=self.u_init
        )
        self.bottleneck.eval()

        self.band_indices = np.array([i % 4 for i in range(120)], dtype=np.int64)
        self.p2 = F0BalancedGMMPrior.fit(
            self.u_init,
            self.band_indices,
            num_bands=4,
            components_per_band=2,
            reg_covar=1e-2,
            seed=42,
        )
        net = FlowVelocityMLP(dim=64, width=64, num_blocks=2, t_dim=32, dropout=0.1)
        self.p3 = F0BalancedFlowPrior(
            velocity_net=net,
            u_mean=self.u_init.mean(axis=0),
            u_std=self.u_init.std(axis=0) + 1e-3,
            num_ode_steps=8,
            solver="heun",
            prior_name="P3c_knn_mixup_flow",
        )

    def test_pca64_warmstart(self) -> None:
        u1, meta = compute_pca64_warmstart(self.features_768, latent_dim=64, target_rms=0.25)
        u2, _ = compute_pca64_warmstart(self.features_768, latent_dim=64, target_rms=0.25)
        self.assertEqual(u1.shape, (120, 64))
        self.assertTrue(np.isfinite(u1).all())
        np.testing.assert_allclose(u1, u2, rtol=1e-6, atol=1e-6)
        rms = float(np.sqrt(np.mean(u1**2)))
        self.assertAlmostEqual(rms, 0.25, places=5)
        self.assertAlmostEqual(float(u1.std(axis=0).mean()), 0.25, places=4)
        self.assertGreater(meta["explained_variance_ratio"], 0.5)

    def test_bottleneck_and_decoder_only_roundtrip(self) -> None:
        idx = torch.tensor([0, 15, 77], dtype=torch.long)
        tokens, u = self.bottleneck(idx, add_noise=False)
        self.assertEqual(tuple(tokens.shape), (3, 32, 768))
        self.assertEqual(tuple(u.shape), (3, 64))
        np.testing.assert_allclose(u.detach().numpy(), self.u_init[[0, 15, 77]], rtol=1e-5, atol=1e-5)

        tmp_root = Path(__file__).resolve().parents[2] / "outputs" / "tmp_test"
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root) as td:
            dec_path = Path(td) / "decoder_only.pt"
            self.bottleneck.save_decoder_only(dec_path, extra={"step": 4500})
            payload = torch.load(dec_path, map_location="cpu", weights_only=False)
            self.assertNotIn("char_codes.weight", payload["state_dict"])

            loaded, chars, extra = CanonicalSpeakerBottleneck.load_checkpoint(dec_path)
            loaded.eval()
            self.assertEqual(chars, [])
            self.assertEqual(extra["step"], 4500)
            torch.testing.assert_close(
                loaded.decode(u.detach()),
                self.bottleneck.decode(u.detach()),
                rtol=1e-6,
                atol=1e-6,
            )

    def test_tempered_f0_sampler_weights(self) -> None:
        band_to_chars = {
            0: list(range(0, 82)),
            1: list(range(82, 172)),
            2: list(range(172, 346)),
            3: list(range(346, 928)),
        }
        _, probs_uniform = compute_tempered_band_probs(band_to_chars, alpha=1.0)
        for p in probs_uniform:
            self.assertAlmostEqual(p, 0.25, places=6)

        _, probs_07 = compute_tempered_band_probs(band_to_chars, alpha=0.7)
        expected_raw = [len(band_to_chars[b]) ** 0.3 for b in range(4)]
        expected = [x / sum(expected_raw) for x in expected_raw]
        for a, e in zip(probs_07, expected, strict=True):
            self.assertAlmostEqual(a, e, places=6)

        char_to_recs = {c: [c] for c in range(928)}
        sampler = TemperedF0UtteranceSampler(band_to_chars, char_to_recs, alpha=0.7, seed=42)
        it = iter(sampler)
        counts = Counter()
        n_draws = 8000
        for _ in range(n_draws):
            c = next(it)
            for b, clist in band_to_chars.items():
                if clist[0] <= c <= clist[-1]:
                    counts[b] += 1
                    break
        for b in range(4):
            self.assertAlmostEqual(counts[b] / n_draws, expected[b], delta=0.02)

    def test_knn_mixup_intra_band_and_interpolation(self) -> None:
        rng = np.random.default_rng(99)
        # 4 bands x 12 chars each, placed in distinct band offsets so cross-band would be closer if unconstrained
        bands = np.repeat(np.arange(4), 12)
        z = rng.normal(0.0, 0.1, size=(48, 8)).astype(np.float32)
        # Put band 0 and band 1 near each other, yet intra-band kNN must ONLY pick same band
        z[bands == 0, 0] += 0.0
        z[bands == 1, 0] += 0.05
        z[bands == 2, 0] += 5.0
        z[bands == 3, 0] += 10.0

        knn_table = build_intra_band_knn_table(z, bands, k=6)
        self.assertEqual(knn_table.shape, (48, 6))
        for i in range(48):
            nbrs = knn_table[i]
            self.assertTrue(np.all(nbrs != i))
            self.assertTrue(np.all(bands[nbrs] == bands[i]))
            # Verify sorted distances among same-band candidates match top-6
            same_band = np.where((bands == bands[i]) & (np.arange(48) != i))[0]
            dists_all = np.linalg.norm(z[same_band] - z[i], axis=1)
            top6_expected = set(same_band[np.argsort(dists_all)[:6]].tolist())
            self.assertEqual(set(nbrs.tolist()), top6_expected)

        # Verify Beta(2, 2) interpolation lies strictly between z_i and z_j
        # Place each band at unique orthogonal direction so we can verify band membership of mixup points
        z_ortho = np.zeros((48, 8), dtype=np.float32)
        for i in range(48):
            z_ortho[i, bands[i]] = 10.0
            z_ortho[i, 4 + (i % 4)] = float(i % 12) * 0.1
        knn_ortho = build_intra_band_knn_table(z_ortho, bands, k=6)
        probs = torch.full((48,), 1.0 / 48.0)
        x1 = sample_knn_mixup_batch(
            torch.from_numpy(z_ortho),
            probs,
            torch.from_numpy(knn_ortho),
            batch_size=128,
            beta_alpha=2.0,
            sigma_mix=0.0,
        )
        # Each mixup sample must keep 10.0 in exactly one band coordinate and 0.0 in the other 3
        band_coords = x1[:, :4].numpy()
        max_vals = band_coords.max(axis=1)
        sum_vals = band_coords.sum(axis=1)
        np.testing.assert_allclose(max_vals, 10.0, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(sum_vals, 10.0, rtol=1e-5, atol=1e-5)

    def test_prior_determinism_blend_and_save_load(self) -> None:
        tmp_root = Path(__file__).resolve().parents[2] / "outputs" / "tmp_test"
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root) as td:
            td_p = Path(td)
            p2_path = self.p2.save(td_p / "P2_gmm.npz")
            p3_path = self.p3.save(td_p / "P3c_knn_mixup_flow.pt")

            p2_loaded = load_prior_by_name("gmm", priors_dir=td_p)
            p3_loaded = load_prior_by_name("knn_mixup_flow", priors_dir=td_p)

            for orig, loaded in ((self.p2, p2_loaded), (self.p3, p3_loaded)):
                t1 = orig.generate(12345, self.bottleneck)
                t2 = loaded.generate(12345, self.bottleneck)
                torch.testing.assert_close(t1, t2, rtol=0.0, atol=0.0)
                self.assertEqual(tuple(t1.shape), (1, 32, 768))
                self.assertTrue(torch.isfinite(t1).all().item())

                tb = loaded.blend([(256, 0.5), (4096, 0.5)], self.bottleneck)
                self.assertEqual(tuple(tb.shape), (1, 32, 768))
                self.assertTrue(torch.isfinite(tb).all().item())

            self.assertTrue(p2_path.is_file() and p3_path.is_file())

    def test_cli_arg_parsing_and_blend_spec(self) -> None:
        self.assertEqual(parse_blend_spec("256:0.5,4096:0.5"), [(256, 0.5), (4096, 0.5)])
        self.assertEqual(parse_blend_spec("100, 200"), [(100, 1.0), (200, 1.0)])
        with self.assertRaises(ValueError):
            parse_blend_spec("")
        with self.assertRaises(ValueError):
            parse_blend_spec("10:1.0,20:-1.0")

        parser = build_arg_parser()
        args1 = parser.parse_args(
            ["--sref-seed", "12345", "--text", "テスト", "--output-wav", "out.wav"]
        )
        self.assertEqual(args1.sref_seed, 12345)
        self.assertIsNone(args1.blend)
        self.assertEqual(args1.prior, "gmm")

        args2 = parser.parse_args(
            [
                "--blend",
                "256:0.5,4096:0.5",
                "--text",
                "テスト",
                "--caption",
                "楽しそうに",
                "--prior",
                "gmm",
                "--output-wav",
                "out.wav",
            ]
        )
        self.assertIsNone(args2.sref_seed)
        self.assertEqual(args2.blend, "256:0.5,4096:0.5")
        self.assertEqual(args2.caption, "楽しそうに")
        self.assertEqual(args2.prior, "gmm")


if __name__ == "__main__":
    unittest.main()
