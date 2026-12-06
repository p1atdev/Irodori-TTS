"""Compute stratified ALL-116 / Non-eroge_v2 / eroge_v2 test benchmark report with 95% bootstrap CIs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from exp.lib.io import atomic_json, read_json

ROOT = Path(__file__).resolve().parent


def bootstrap_ci(
    values: list[float],
    *,
    stat_fn=np.mean,
    n_resamples: int = 2000,
    seed: int = 20261207,
) -> tuple[float, float, float]:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    point = float(stat_fn(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    boots = np.apply_along_axis(stat_fn, 1, arr[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def main() -> None:
    ec = read_json(ROOT / "ecapa_eval.json")
    syn = read_json(ROOT / "synthesis_eval.json")
    ev = read_json(ROOT / "eval_summary.json")
    st = read_json(ROOT / "steering_eval.json")
    st_id = read_json(ROOT / "steering_identity_ecapa.json")

    syn_by_char = {c["character"]: c for c in syn["cases"]}
    conds = list(syn["mean_scores"].keys())

    subsets = {
        "all116": lambda ch: True,
        "non_eroge58": lambda ch: not ch.startswith("eroge_v2:"),
        "eroge58": lambda ch: ch.startswith("eroge_v2:"),
    }

    stratified: dict[str, dict] = {}
    for sname, sfn in subsets.items():
        sub_ec = [c for c in ec["cases"] if sfn(c["character"])]
        stratified[sname] = {}
        for cond in conds:
            sims = [c["scores"][cond]["ecapa_to_real"] for c in sub_ec]
            ranks = [c["scores"][cond]["retrieval_rank"] for c in sub_ec]
            zmargs = [c["scores"][cond]["z_margin"] for c in sub_ec]
            f0_cat = [syn_by_char[c["character"]]["conditions"][cond]["f0_err_catalog_st"] for c in sub_ec]
            f0_ref = [syn_by_char[c["character"]]["conditions"][cond]["f0_err_refclip_st"] for c in sub_ec]

            ec_m, ec_lo, ec_hi = bootstrap_ci(sims, stat_fn=np.mean)
            zm_m, zm_lo, zm_hi = bootstrap_ci(zmargs, stat_fn=np.mean)
            t1_m, t1_lo, t1_hi = bootstrap_ci([100.0 if r == 1 else 0.0 for r in ranks], stat_fn=np.mean)
            t5_m, t5_lo, t5_hi = bootstrap_ci([100.0 if r <= 5 else 0.0 for r in ranks], stat_fn=np.mean)
            t10_m, t10_lo, t10_hi = bootstrap_ci([100.0 if r <= 10 else 0.0 for r in ranks], stat_fn=np.mean)
            fc_m, fc_lo, fc_hi = bootstrap_ci(f0_cat, stat_fn=np.mean)
            fr_m, fr_lo, fr_hi = bootstrap_ci(f0_ref, stat_fn=np.mean)

            fm_row = ev["heldout_test_fm"][sname].get(cond)
            stratified[sname][cond] = {
                "n": len(sub_ec),
                "ecapa_mean": round(ec_m, 4),
                "ecapa_ci95": [round(ec_lo, 4), round(ec_hi, 4)],
                "ecapa_median": round(float(np.median(sims)), 4),
                "top1_pct": round(t1_m, 2),
                "top1_ci95": [round(t1_lo, 2), round(t1_hi, 2)],
                "top5_pct": round(t5_m, 2),
                "top5_ci95": [round(t5_lo, 2), round(t5_hi, 2)],
                "top10_pct": round(t10_m, 2),
                "top10_ci95": [round(t10_lo, 2), round(t10_hi, 2)],
                "median_rank": round(float(np.median(ranks)), 1),
                "z_margin_mean": round(zm_m, 4),
                "z_margin_ci95": [round(zm_lo, 4), round(zm_hi, 4)],
                "f0_cat_mean_st": round(fc_m, 3),
                "f0_cat_ci95": [round(fc_lo, 3), round(fc_hi, 3)],
                "f0_cat_median_st": round(float(np.median([x for x in f0_cat if x is not None])), 3),
                "f0_ref_mean_st": round(fr_m, 3),
                "f0_ref_ci95": [round(fr_lo, 3), round(fr_hi, 3)],
                "heldout_test_fm_mse": round(fm_row["fm_mse"], 4) if fm_row else None,
                "heldout_test_dur_mae": round(fm_row["duration_frames_mae"], 2) if fm_row else None,
            }

    # Pairwise win rates on all116
    win_ttr_vs_zs1 = sum(
        1
        for c in ec["cases"]
        if c["scores"]["zs_ttr_1clip_k32"]["ecapa_to_real"] > c["scores"]["zs_1clip_k32"]["ecapa_to_real"]
    )
    win_zs3_vs_zs1 = sum(
        1
        for c in ec["cases"]
        if c["scores"]["zs_3clip_k32"]["ecapa_to_real"] > c["scores"]["zs_1clip_k32"]["ecapa_to_real"]
    )
    win_ttr_vs_ora = sum(
        1
        for c in ec["cases"]
        if c["scores"]["zs_ttr_1clip_k32"]["ecapa_to_real"] > c["scores"]["oracle_multiclip_k32"]["ecapa_to_real"]
    )

    steering_summary = {}
    for sys_name, sdata in st["systems"].items():
        steering_summary[sys_name] = {}
        for ax, adata in sdata["axes"].items():
            steering_summary[sys_name][ax] = {
                "rho_orth": adata["mean_spearman_full"],
                "rho_raw": adata["mean_spearman_raw"],
                "span_neg2_to_pos2": adata["mean_span_neg2_to_pos2"],
                "unit": adata["unit"],
                "abs_shift_1x": adata["mean_abs_shift_1x"],
                "ecapa_identity": st_id[sys_name][ax],
            }

    report = {
        "split": "test",
        "evaluated_characters": len(ec["cases"]),
        "gallery_size": ec["gallery_size"],
        "latency_ms_per_char": ev["latency_ms_per_char"],
        "ttr_diagnostics": ev["ttr_diagnostics"],
        "probing": ev["probing"],
        "stratified_metrics": stratified,
        "win_rates_all116": {
            "ttr_vs_zs1clip": f"{win_ttr_vs_zs1}/{len(ec['cases'])} ({100*win_ttr_vs_zs1/len(ec['cases']):.1f}%)",
            "zs3clip_vs_zs1clip": f"{win_zs3_vs_zs1}/{len(ec['cases'])} ({100*win_zs3_vs_zs1/len(ec['cases']):.1f}%)",
            "ttr_vs_oracle": f"{win_ttr_vs_ora}/{len(ec['cases'])} ({100*win_ttr_vs_ora/len(ec['cases']):.1f}%)",
        },
        "steering_summary": steering_summary,
        "steering_anchors": st["anchors"],
    }
    atomic_json(ROOT / "final_benchmark_report.json", report)

    print("=== FINAL SEALED TEST-116 BENCHMARK SUMMARY ===", flush=True)
    for sname in ("all116", "non_eroge58", "eroge58"):
        print(f"\n--- {sname} ---")
        for cond in conds:
            r = stratified[sname][cond]
            print(
                f"  {cond:22s} | ECAPA={r['ecapa_mean']:.4f} {r['ecapa_ci95']} (med {r['ecapa_median']:.4f}) | "
                f"Top1={r['top1_pct']:5.2f}% Top5={r['top5_pct']:5.2f}% Top10={r['top10_pct']:5.2f}% MedR={r['median_rank']:4.1f} | "
                f"Z={r['z_margin_mean']:.3f} | F0cat={r['f0_cat_mean_st']:.2f} F0ref={r['f0_ref_mean_st']:.2f} | FM={r['heldout_test_fm_mse']}"
            )
    print("\nWin rates:", report["win_rates_all116"], flush=True)


if __name__ == "__main__":
    main()
