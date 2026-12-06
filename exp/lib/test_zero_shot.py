"""Unit tests for exp/lib/zero_shot.py."""

from __future__ import annotations

import torch

from exp.lib.zero_shot import (
    FrozenPaletteDecoder,
    PaletteZeroShotEncoder,
    balanced_sparse_logit_loss,
)


def test_frozen_decoder_and_zero_shot_encoder_shapes_gating_and_grads():
    torch.manual_seed(42)
    decoder = FrozenPaletteDecoder(
        dictionary=torch.randn(80, 32),
        proj=torch.randn(8, 32, 64) * 0.1,
        effective_bias=torch.randn(8, 64) * 0.65,
        macro_features=16,
        k_macro=4,
        k_fine=8,
        num_bipolar_pairs=4,
    )
    # Frozen decoder has zero trainable parameters
    assert sum(p.numel() for p in decoder.parameters() if p.requires_grad) == 0

    enc = PaletteZeroShotEncoder(
        speaker_dim=64,
        dim=48,
        heads=4,
        depth=2,
        num_macro_queries=4,
        num_fine_queries=6,
        code_dim=32,
        macro_features=16,
        fine_features=64,
        fine_query_proj_dim=16,
    )
    ref = torch.randn(3, 20, 64)
    mask = torch.ones(3, 20, dtype=torch.bool)
    mask[0, 12:] = False
    mask[2, 15:] = False
    a_ref = torch.tensor(
        [
            [1.2, -0.5, 0.3, -0.8, 1.0],
            [-1.5, 0.9, -0.4, 0.2, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )

    u_m, u_f, h_m, h_f = enc(ref, mask, a_ref, decoder)
    assert u_m.shape == (3, 16) and u_f.shape == (3, 64)
    assert h_m.shape == (3, 32) and h_f.shape == (3, 32)

    tc, tf, zf, rc_rms, rf_rms = decoder.decode_logits(
        u_m, u_f, ste=True, ste_slope=0.5, stopgrad_coarse=True, return_raw_rms=True
    )
    assert tc.shape == (3, 8, 64) and tf.shape == (3, 8, 64) and zf.shape == (3, 80)
    assert ((zf[:, :16] > 0).sum(dim=-1) <= 4).all()
    assert ((zf[:, 16:] > 0).sum(dim=-1) <= 8).all()
    # Structural Pole Winner Gating: zero opposite-pole co-activations
    for p in range(4):
        assert not ((zf[:, 2 * p] > 0) & (zf[:, 2 * p + 1] > 0)).any()

    # Exact consistency between decode_logits(ste=False) and decode_sparse(z_full)
    _, tf_eval, zf_eval = decoder.decode_logits(u_m, u_f, ste=False)
    torch.testing.assert_close(tf_eval, decoder.decode_sparse(zf_eval))

    # Balanced sparse logit loss & gradient flow through encoder
    z_star = torch.zeros(3, 80)
    z_star[:, :4] = 0.5
    z_star[:, 16:24] = 0.4
    loss = tf.square().mean() + tc.square().mean() + balanced_sparse_logit_loss(u_m, u_f, z_star, macro_features=16).mean()
    loss.backward()
    assert enc.in_proj.weight.grad is not None and enc.in_proj.weight.grad.abs().sum() > 0
    assert enc.ac_shortcut.weight.grad is not None

    # Fixed-support exact polish respects binary mask strictly
    m_mask = zf_eval[:, :16] > 0
    f_mask = zf_eval[:, 16:] > 0
    _, _, z_pol = decoder.decode_logits(u_m + 5.0, u_f + 5.0, fixed_macro_mask=m_mask, fixed_fine_mask=f_mask)
    assert ((z_pol[:, :16] > 0) <= m_mask).all()
    assert ((z_pol[:, 16:] > 0) <= f_mask).all()


def test_antisymmetric_bipolar_head_deadzone_and_listwise_support_ce():
    from exp.lib.zero_shot import antisymmetric_bipolar_logits, listwise_support_ce

    torch.manual_seed(7)
    # 1. Exact mutual exclusion + deadzone neutrality + STE gradient inside deadzone
    s = torch.tensor([[0.0, 0.5, -0.5, 0.02]], requires_grad=True)
    tau = torch.full((1, 4), 0.08)
    u = antisymmetric_bipolar_logits(s, tau, ste=True)
    assert u[0, 0].item() == 0.0 and u[0, 1].item() == 0.0  # neutral stays (0, 0)
    assert u[0, 2].item() > 0.4 and u[0, 3].item() == 0.0  # positive pole only
    assert u[0, 4].item() == 0.0 and u[0, 5].item() > 0.4  # negative pole only
    assert u[0, 6].item() == 0.0 and u[0, 7].item() == 0.0  # within deadzone
    (u * torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0]])).sum().backward()
    assert s.grad is not None and abs(s.grad[0, 0].item()) > 0.0 and abs(s.grad[0, 3].item()) > 0.0

    # 2. Antisymmetric PaletteZeroShotEncoder + Mixup logits_from_latents + Listwise CE
    decoder = FrozenPaletteDecoder(
        dictionary=torch.randn(80, 32),
        proj=torch.randn(8, 32, 64) * 0.1,
        effective_bias=torch.randn(8, 64) * 0.65,
        macro_features=16,
        k_macro=4,
        k_fine=8,
        num_bipolar_pairs=4,
    )
    enc = PaletteZeroShotEncoder(
        speaker_dim=64,
        dim=48,
        heads=4,
        depth=2,
        num_macro_queries=4,
        num_fine_queries=6,
        code_dim=32,
        macro_features=16,
        fine_features=64,
        fine_query_proj_dim=16,
        dropout=0.15,
        antisymmetric_bipolar=True,
    )
    ref = torch.randn(4, 16, 64)
    mask = torch.ones(4, 16, dtype=torch.bool)
    a_ref = torch.tensor(
        [
            [1.5, 0.0, -1.0, 0.0, 1.0],
            [-1.2, 0.8, 0.0, 0.5, 1.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.5, -0.5, 0.5, -0.5, 0.0],
        ]
    )
    u_m, u_f, h_m, h_f, s_bip = enc(ref, mask, a_ref, decoder, return_bipolar_s=True)
    assert s_bip.shape == (4, 4)
    # Mathematically impossible for opposite poles in u_m[:, :8] to both be positive
    for a in range(4):
        assert not ((u_m[:, 2 * a] > 0) & (u_m[:, 2 * a + 1] > 0)).any()
    # Mixup forward via logits_from_latents
    um_mix, uf_mix = enc.logits_from_latents(0.5 * (h_m + h_m.flip(0)), 0.5 * (h_f + h_f.flip(0)), 0.5 * (s_bip + s_bip.flip(0)), decoder)
    assert um_mix.shape == u_m.shape and uf_mix.shape == u_f.shape

    z_tgt = torch.zeros(4, 64)
    z_tgt[:, :8] = 0.4
    ce = listwise_support_ce(u_f, z_tgt, temperature=0.15)
    assert torch.isfinite(ce) and ce.item() > 0.0
    (ce + s_bip.square().mean() + um_mix.square().mean()).backward()
    assert enc.ac_theta.grad is not None and enc.bipolar_eta.grad is not None


def test_voice_code_serialization_and_bipolar_steering(tmp_path):
    from exp.lib.palette_api import VoiceCode, compute_bipolar_unit_steps, steer_voice_code

    decoder = FrozenPaletteDecoder(
        dictionary=torch.randn(80, 32),
        proj=torch.randn(8, 32, 64) * 0.1,
        effective_bias=torch.randn(8, 64) * 0.65,
        macro_features=16,
        k_macro=4,
        k_fine=8,
        num_bipolar_pairs=4,
    )
    z_joint = torch.randn(32, 80)
    steps = compute_bipolar_unit_steps(z_joint)
    assert set(steps.keys()) == {"pitch", "brightness", "breathiness", "expressiveness"}
    assert all(0.28 <= v <= 0.55 for v in steps.values())

    z_base = torch.zeros(80)
    z_base[0] = 0.3
    z_base[3] = 0.2
    z_base[20] = 0.4
    tok_f = decoder.decode_sparse(z_base[None])[0]
    tok_c = decoder.decode_sparse(torch.cat([z_base[:16], torch.zeros(64)])[None])[0]
    vc = VoiceCode(z_full=z_base, tokens_coarse=tok_c, tokens_full=tok_f, mode="fast", elapsed_ms=3.2, num_clips=1)

    steered = steer_voice_code(vc, decoder, steps, pitch=-1.5, brightness=+1.0, breathiness=+0.5)
    assert abs(float(vc.z_full[0].item()) - 0.3) < 1e-6
    assert float(vc.z_full[1].item()) == 0.0
    for p in range(4):
        assert not (steered.z_full[2 * p] > 0 and steered.z_full[2 * p + 1] > 0)
    assert steered.steering["pitch"] == -1.5
    assert steered.steering["brightness"] == 1.0

    out = tmp_path / "voice.safetensors"
    steered.save(out)
    loaded = VoiceCode.load(out)
    assert torch.allclose(loaded.z_full, steered.z_full)
    assert torch.allclose(loaded.tokens_full, steered.tokens_full)
    assert loaded.steering == steered.steering
    assert loaded.mode == "fast"
    assert steered.u_macro is None and steered.u_fine is None and steered.s_bipolar is None


def test_palette_engine_validation_and_ecapa_small_gallery(tmp_path, monkeypatch):
    import json
    import numpy as np
    import pytest
    import soundfile as sf
    from exp.lib import ecapa
    from exp.lib.palette_api import PaletteEngine

    decoder = FrozenPaletteDecoder(
        dictionary=torch.randn(80, 32),
        proj=torch.randn(8, 32, 64) * 0.1,
        effective_bias=torch.randn(8, 64) * 0.65,
        macro_features=16,
        k_macro=4,
        k_fine=8,
        num_bipolar_pairs=4,
    )
    enc = PaletteZeroShotEncoder(
        speaker_dim=64,
        dim=32,
        heads=4,
        depth=1,
        num_macro_queries=4,
        num_fine_queries=4,
        code_dim=32,
        macro_features=16,
        fine_features=64,
        fine_query_proj_dim=8,
        antisymmetric_bipolar=True,
    )
    engine = PaletteEngine(
        teacher=None,
        tokenizer=None,
        codec=object(),  # non-None dummy to test input validation before codec call
        decoder=decoder,
        encoder=enc,
        concept_stats={},
        axis_unit_steps={"pitch": 0.4, "brightness": 0.4, "breathiness": 0.4, "expressiveness": 0.4},
        ttr_config={"rollout_steps": 4, "timesteps": [0.18, 0.42, 0.7]},
    )

    # Mismatched ref_states / a_refs raises ValueError
    with pytest.raises(ValueError, match="equal length"):
        engine.encode_reference_states([torch.randn(10, 64)], [torch.zeros(5), torch.zeros(5)], mode="fast")

    # Multi-clip with unvoiced primary clip succeeds cleanly
    vc_multi = engine.encode_reference_states(
        [torch.randn(10, 64), torch.randn(12, 64)],
        [torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0]), torch.tensor([1.0, -0.5, 0.2, 0.3, 1.0])],
        mode="fast",
    )
    assert vc_multi.num_clips == 2 and vc_multi.mode == "fast_2clip"

    # Short clip (< 0.20s) and invalid max_seconds raise clear ValueError
    short_wav = tmp_path / "short.wav"
    sf.write(short_wav, np.zeros(1600, dtype=np.float32), 24000)  # 0.067s
    with pytest.raises(ValueError, match="too short"):
        engine._extract_audio_ref(short_wav)
    with pytest.raises(ValueError, match="positive"):
        engine._extract_audio_ref(short_wav, max_seconds=0.0)

    # ECAPA score_synthesis_eval on G=1 and G=2 emits valid JSON (no NaN z_margin)
    class _FakeScorer:
        def __init__(self, *args, **kwargs):
            pass

        def embed_file(self, path):
            v = torch.tensor([1.0, 0.0, 0.0, 0.0]) if "c0" in str(path) else torch.tensor([0.0, 1.0, 0.0, 0.0])
            return v

        def embed_files_mean(self, paths):
            return self.embed_file(paths[0])

    monkeypatch.setattr(ecapa, "EcapaScorer", _FakeScorer)
    for g_size in (1, 2):
        ev = {
            "mean_scores": {"m": {}},
            "cases": [
                {
                    "character": f"c{i}",
                    "slug": f"c{i}",
                    "gt_wav": f"c{i}_gt.wav",
                    "gt_wavs": [f"c{i}_gt.wav"],
                    "conditions": {"m": {"wav": f"c{i}_syn.wav"}},
                }
                for i in range(g_size)
            ],
        }
        ev_path = tmp_path / f"ev_{g_size}.json"
        out_path = tmp_path / f"out_{g_size}.json"
        ev_path.write_text(json.dumps(ev))
        rep = ecapa.score_synthesis_eval(ev_path, tmp_dir=tmp_path / "t", out_json=out_path)
        assert rep["mean_ecapa"]["m"]["mean_z_margin"] is None
        assert rep["cases"][0]["scores"]["m"]["z_margin"] is None
        # Strict JSON parse (reject NaN)
        json.loads(out_path.read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def test_sparse_edits_and_webui_blocks_build(tmp_path):
    import importlib
    from exp.lib.palette_api import PaletteEngine, VoiceCode, apply_sparse_edits

    webui = importlib.import_module("exp.011_final_test_eval_and_palette_api.webui")
    PaletteWebSession = webui.PaletteWebSession
    PresetEntry = webui.PresetEntry
    active_feature_table = webui.active_feature_table
    apply_combined_edits = webui.apply_combined_edits
    build_demo = webui.build_demo
    format_acoustic_comparison = webui.format_acoustic_comparison
    render_feature_dashboard = webui.render_feature_dashboard

    decoder = FrozenPaletteDecoder(
        dictionary=torch.randn(80, 32),
        proj=torch.randn(8, 32, 64) * 0.1,
        effective_bias=torch.randn(8, 64) * 0.65,
        macro_features=16,
        k_macro=4,
        k_fine=8,
        num_bipolar_pairs=4,
    )
    enc = PaletteZeroShotEncoder(
        speaker_dim=64,
        dim=32,
        heads=4,
        depth=1,
        num_macro_queries=4,
        num_fine_queries=4,
        code_dim=32,
        macro_features=16,
        fine_features=64,
        fine_query_proj_dim=8,
        antisymmetric_bipolar=True,
    )
    z0 = torch.zeros(80)
    z0[0] = 0.4  # pitch+
    z0[20] = 0.7  # fine
    tok_f = decoder.decode_sparse(z0[None])[0]
    tok_c = decoder.decode_sparse(torch.cat([z0[:16], torch.zeros(64)])[None])[0]
    vc = VoiceCode(z_full=z0, tokens_coarse=tok_c, tokens_full=tok_f, mode="preset")

    # Overriding opposite bipolar pole (#1) zeroes #0 automatically
    edited = apply_sparse_edits(vc, decoder, {1: 0.6, 25: 1.2})
    assert float(edited.z_full[0].item()) == 0.0
    assert abs(float(edited.z_full[1].item()) - 0.6) < 1e-6
    assert abs(float(edited.z_full[25].item()) - 1.2) < 1e-6
    assert abs(float(vc.z_full[0].item()) - 0.4) < 1e-6  # original immutable

    steps = {"pitch": 0.4, "brightness": 0.4, "breathiness": 0.4, "expressiveness": 0.4}
    comb = apply_combined_edits(vc, decoder, steps, pitch=-1.0, brightness=+1.5, manual_overrides={22: 0.9})
    html_out = render_feature_dashboard(vc, comb, macro_features=16, manual_overrides={22: 0.9})
    assert "4 軸直交バイポーラ" in html_out and "#22" in html_out
    tbl = active_feature_table(vc, comb, macro_features=16)
    assert any(row[0] == 22 for row in tbl)

    md = format_acoustic_comparison(
        {"f0_median_hz": 240.0, "spectral_centroid_hz": 2800.0, "f0_iqr_hz": 45.0, "duration_s": 4.2},
        gen_ms=1800.0,
        base_ac={"f0_median_hz": 200.0, "spectral_centroid_hz": 2500.0},
        locked_frames=105,
    )
    assert "ΔF0" in md and "Δ重心" in md

    # Full Gradio Blocks construction + preset loading works cleanly without GPU
    engine = PaletteEngine(
        teacher=None,
        tokenizer=None,
        codec=None,
        decoder=decoder,
        encoder=enc,
        concept_stats={},
        axis_unit_steps=steps,
        ttr_config={"rollout_steps": 4, "timesteps": [0.18, 0.42, 0.7]},
    )
    preset = PresetEntry(
        label="★ DemoSpeaker [test · mid · 220Hz]",
        character="demo:demo:speaker",
        split="test",
        f0_band="mid",
        f0_hz=220.0,
        z_full=z0,
        ref_wav=None,
    )
    session = PaletteWebSession(engine, [preset], out_dir=tmp_path)
    demo = build_demo(session)
    assert demo is not None
    exported = session.export_code(comb, suffix="test")
    loaded_vc, status = session.load_code_file(exported)
    assert torch.allclose(loaded_vc.z_full, comb.z_full) and "読み込" in status
