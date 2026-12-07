"""Unit tests for LinearSrefSpace determinism, shape, normalization, and blending."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sref_space import LinearSrefSpace


class TestLinearSrefSpace(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(12345)
        self.samples = rng.normal(loc=0.25, scale=0.8, size=(120, 16, 768)).astype(np.float32)
        self.space = LinearSrefSpace.fit_pca(self.samples, num_components=64)

    def test_shapes_and_pca_fit(self) -> None:
        self.assertEqual(self.space.mean.shape, (16, 768))
        self.assertEqual(self.space.basis.shape, (64, 16, 768))
        self.assertEqual(self.space.sd.shape, (64,))
        self.assertTrue(np.all(self.space.sd[:-1] >= self.space.sd[1:] - 1e-6))
        self.assertIsNotNone(self.space.explained_variance_ratio)
        self.assertGreater(self.space.explained_variance_ratio, 0.0)
        self.assertLessEqual(self.space.explained_variance_ratio, 1.0 + 1e-6)

    def test_determinism_and_seed_variation(self) -> None:
        for sampling in ("gaussian", "hypersphere"):
            a1 = self.space.generate(42, strength=1.0, sampling=sampling)
            a2 = self.space.generate(42, strength=1.0, sampling=sampling)
            b = self.space.generate(43, strength=1.0, sampling=sampling)
            np.testing.assert_array_equal(a1, a2)
            self.assertGreater(np.linalg.norm(a1 - b), 1e-2)

    def test_hypersphere_radius_normalization(self) -> None:
        d = self.space.num_components
        expected_radius = np.sqrt(float(d))
        for seed in (0, 1, 42, 777, 9999):
            z = self.space.sample_z(seed, sampling="hypersphere")
            normalized_radius = float(np.linalg.norm(z / self.space.sd))
            self.assertAlmostEqual(normalized_radius, expected_radius, places=4)

    def test_strength_scaling_and_zero_anchor(self) -> None:
        anchor = self.space.generate(777, strength=0.0, sampling="gaussian")
        np.testing.assert_allclose(anchor, self.space.mean, atol=1e-7)

        t1 = self.space.generate(777, strength=1.0, sampling="gaussian")
        t13 = self.space.generate(777, strength=1.3, sampling="gaussian")
        np.testing.assert_allclose(t13 - self.space.mean, 1.3 * (t1 - self.space.mean), rtol=1e-5, atol=1e-5)

    def test_blend_linearity_and_idempotence(self) -> None:
        t_single = self.space.generate(101, strength=1.0, sampling="hypersphere")
        t_self_blend = self.space.blend([(101, 0.3), (101, 0.7)], strength=1.0, sampling="hypersphere")
        np.testing.assert_allclose(t_self_blend, t_single, rtol=1e-5, atol=1e-5)

        t_a = self.space.generate(101, strength=1.0, sampling="gaussian")
        t_b = self.space.generate(202, strength=1.0, sampling="gaussian")
        t_mix = self.space.blend([(101, 0.25), (202, 0.75)], strength=1.0, sampling="gaussian")
        expected = 0.25 * t_a + 0.75 * t_b
        np.testing.assert_allclose(t_mix, expected, rtol=1e-5, atol=1e-5)

    def test_project_and_reconstruct(self) -> None:
        gen = self.space.generate(555, strength=1.2, sampling="gaussian")
        recon = self.space.project_and_reconstruct(gen)
        np.testing.assert_allclose(recon, gen, rtol=1e-4, atol=1e-4)

    def test_npz_round_trip(self) -> None:
        tmp_root = Path(__file__).resolve().parents[2] / "outputs" / "tmp_test"
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root) as td:
            p = Path(td) / "space.npz"
            self.space.save_npz(p)
            loaded = LinearSrefSpace.load_npz(p)
            np.testing.assert_array_equal(loaded.mean, self.space.mean)
            np.testing.assert_array_equal(loaded.basis, self.space.basis)
            np.testing.assert_array_equal(loaded.sd, self.space.sd)
            np.testing.assert_array_equal(
                loaded.generate(2025, sampling="hypersphere"),
                self.space.generate(2025, sampling="hypersphere"),
            )


if __name__ == "__main__":
    unittest.main()
