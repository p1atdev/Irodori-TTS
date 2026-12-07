"""Unit tests for gradio_app_sref.py (Gradio 6.6.0 WebUI, favorites, gacha, blend, F0 bands, cache)."""

from __future__ import annotations

import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio_app_sref as app  # noqa: E402


class TestGradioSrefWebUI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = PROJECT_ROOT / "outputs" / "tmp_test"
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        self.tmp_dir = tempfile.TemporaryDirectory(dir=self.tmp_root)
        self.addCleanup(self.tmp_dir.cleanup)
        self.tmp_path = Path(self.tmp_dir.name)

    def test_build_ui_succeeds_without_errors(self) -> None:
        fav_path = self.tmp_path / "favorites.json"
        with mock.patch.object(app, "FAVORITES_PATH", fav_path):
            demo = app.build_ui()
        self.assertIsInstance(demo, gr.Blocks)
        self.assertEqual(demo.title, "Irodori-TTS Sref Studio")
        self.assertTrue(fav_path.is_file())

    def test_arg_parser_defaults(self) -> None:
        args = app.build_arg_parser().parse_args([])
        self.assertEqual(args.server_name, "127.0.0.1")
        self.assertEqual(args.server_port, 7862)
        self.assertFalse(args.share)
        self.assertFalse(args.debug)
        self.assertFalse(args.preload)

    def test_favorites_lifecycle_presets_add_dedup_update_delete_roundtrip(self) -> None:
        fav_path = self.tmp_path / "favorites.json"
        self.assertFalse(fav_path.exists())

        # Initial presets seeded automatically
        initial = app.load_favorites(fav_path)
        self.assertEqual(len(initial), len(app.DEFAULT_FAVORITE_PRESETS))
        self.assertTrue(fav_path.is_file())
        initial_seeds = {item["sref_seed"] for item in initial}
        self.assertEqual(initial_seeds, {9001, 123, 1337, 777, 12345})

        # Add new entry
        updated, added_id = app.upsert_favorite(
            2025,
            "knn_mixup_flow",
            0.9,
            note="テスト話者",
            path=fav_path,
        )
        self.assertEqual(len(updated), len(initial) + 1)
        self.assertEqual(added_id, "2025|knn_mixup_flow|0.9000")

        # Duplicate (same seed, prior, temperature) updates note rather than adding duplicate
        updated2, dup_id = app.upsert_favorite(
            2025,
            "knn_mixup_flow",
            0.9,
            note="更新メモ",
            path=fav_path,
        )
        self.assertEqual(dup_id, added_id)
        self.assertEqual(len(updated2), len(updated))
        found = app.find_favorite(updated2, dup_id)
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found["note"], "更新メモ")

        # Reload round-trip from disk
        reloaded = app.load_favorites(fav_path)
        self.assertEqual(len(reloaded), len(updated2))
        self.assertEqual(app.find_favorite(reloaded, dup_id)["note"], "更新メモ")

        # Dropdown choices format
        choices = app.favorite_dropdown_choices(reloaded)
        self.assertEqual(len(choices), len(reloaded))
        self.assertIn(dup_id, [val for _, val in choices])

        # Delete entry
        after_delete = app.delete_favorite(dup_id, path=fav_path)
        self.assertEqual(len(after_delete), len(initial))
        self.assertIsNone(app.find_favorite(after_delete, dup_id))

        # Deleting all favorites persists empty list without re-seeding defaults
        for item in list(after_delete):
            after_delete = app.delete_favorite(item["id"], path=fav_path)
        self.assertEqual(after_delete, [])
        self.assertEqual(app.load_favorites(fav_path), [])

    def test_build_gacha_seeds_random_and_sequential(self) -> None:
        seq = app.build_gacha_seeds(5, mode="sequential", start_seed=100000)
        self.assertEqual(seq, [100000, 100001, 100002, 100003, 100004])

        # Clamping to [2, MAX_GACHA_SLOTS]
        self.assertEqual(len(app.build_gacha_seeds(1, mode="sequential", start_seed=10)), 2)
        self.assertEqual(
            len(app.build_gacha_seeds(99, mode="sequential", start_seed=10)),
            app.MAX_GACHA_SLOTS,
        )

        # Deterministic random mode returns distinct seeds in range
        rng = random.Random(42)
        rnd_seeds = app.build_gacha_seeds(8, mode="random", rng=rng)
        self.assertEqual(len(rnd_seeds), 8)
        self.assertEqual(len(set(rnd_seeds)), 8)
        for s in rnd_seeds:
            self.assertGreaterEqual(s, 0)
            self.assertLessEqual(s, app.MAX_SREF_SEED)

    def test_build_blend_items(self) -> None:
        self.assertEqual(app.build_blend_items(10, 20, 0.0), [(10, 1.0)])
        self.assertEqual(app.build_blend_items(10, 20, 1.0), [(20, 1.0)])
        self.assertEqual(app.build_blend_items(10, 20, 0.25), [(10, 0.75), (20, 0.25)])
        self.assertEqual(
            app.build_blend_items(10, 20, 0.5, seed_c=30, weight_c=0.4),
            [(10, 0.5), (20, 0.5), (30, 0.4)],
        )
        desc = app.format_blend_description([(10, 0.5), (20, 0.5)])
        self.assertIn("Seed 10: 50.0%", desc)
        self.assertIn("Seed 20: 50.0%", desc)

    def test_f0_band_classification_and_summary(self) -> None:
        self.assertEqual(app.classify_f0_band(108.6), "<160Hz (低音)")
        self.assertEqual(app.classify_f0_band(185.0), "160-220Hz (中低音)")
        self.assertEqual(app.classify_f0_band(240.0), "220-280Hz (中高音)")
        self.assertEqual(app.classify_f0_band(329.1), ">280Hz (高音)")
        self.assertEqual(app.classify_f0_band(float("nan")), "測定不能")
        self.assertEqual(app.classify_f0_band(None), "測定不能")

        self.assertEqual(app.format_f0_summary(225.3), "225.3 Hz [220-280Hz (中高音)]")
        self.assertEqual(app.format_f0_summary(math.nan), "N/A (測定不能)")

    def test_runtime_manager_cache_reuse_and_clear(self) -> None:
        manager = app.SrefRuntimeManager(outputs_dir=self.tmp_path / "webui")
        dummy_tts = mock.MagicMock()
        dummy_bn = mock.MagicMock()
        dummy_prior = mock.MagicMock()

        dec_file = self.tmp_path / "decoder_only.pt"
        dec_file.write_bytes(b"dummy")
        priors_dir = self.tmp_path / "priors"
        priors_dir.mkdir()

        with (
            mock.patch.object(app, "load_tts_runtime", return_value=dummy_tts) as m_tts,
            mock.patch.object(
                app.CanonicalSpeakerBottleneck,
                "load_checkpoint",
                return_value=(dummy_bn, [], {}),
            ) as m_bn,
            mock.patch.object(app, "load_prior_by_name", return_value=dummy_prior) as m_prior,
        ):
            r1, reloaded1 = manager.get_tts_runtime("cpu")
            r2, reloaded2 = manager.get_tts_runtime("cpu")
            self.assertIs(r1, dummy_tts)
            self.assertIs(r2, dummy_tts)
            self.assertTrue(reloaded1)
            self.assertFalse(reloaded2)
            self.assertEqual(m_tts.call_count, 1)

            b1, _, b_rel1 = manager.get_bottleneck(dec_file, "cpu")
            b2, _, b_rel2 = manager.get_bottleneck(dec_file, "cpu")
            self.assertIs(b1, dummy_bn)
            self.assertIs(b2, dummy_bn)
            self.assertTrue(b_rel1)
            self.assertFalse(b_rel2)
            self.assertEqual(m_bn.call_count, 1)

            p1, _, p_rel1 = manager.get_prior("gmm", priors_dir, "cpu")
            p2, _, p_rel2 = manager.get_prior("gmm", priors_dir, "cpu")
            self.assertIs(p1, dummy_prior)
            self.assertIs(p2, dummy_prior)
            self.assertTrue(p_rel1)
            self.assertFalse(p_rel2)
            self.assertEqual(m_prior.call_count, 1)

            cleared_msg = manager.clear_cache()
            self.assertIn("キャッシュを解放", cleared_msg)

            _, reloaded3 = manager.get_tts_runtime("cpu")
            self.assertTrue(reloaded3)
            self.assertEqual(m_tts.call_count, 2)

    def test_adopt_seed_and_resolve_gen_seed(self) -> None:
        seed, prior, temp, msg = app.handle_adopt_seed(9001, "knn_mixup_flow", 0.9)
        self.assertEqual(seed, 9001)
        self.assertEqual(prior, "knn_mixup_flow")
        self.assertAlmostEqual(temp, 0.9)
        self.assertIn("9001", msg)

        self.assertEqual(app.resolve_gen_seed(42), 42)
        rand_seed = app.resolve_gen_seed(-1)
        self.assertGreaterEqual(rand_seed, 0)
        self.assertLessEqual(rand_seed, app.MAX_SREF_SEED)

    def test_text_presets_are_valid_and_distinct(self) -> None:
        self.assertGreaterEqual(len(app.TEXT_PRESETS), 6)
        labels = [label for label, _ in app.TEXT_PRESETS]
        texts = [text for _, text in app.TEXT_PRESETS]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(len(texts), len(set(texts)))
        for label, text in app.TEXT_PRESETS:
            self.assertTrue(label.strip())
            self.assertTrue(text.strip())


if __name__ == "__main__":
    unittest.main()
