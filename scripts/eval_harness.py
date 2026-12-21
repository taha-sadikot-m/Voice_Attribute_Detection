"""Unified evaluation harness for the Caller Attribute Inference service.

Runs the production pipeline (`app.audio.load_audio` -> `app.audio.assess_quality`
-> `app.inference.Predictor.predict`) against public datasets:
  - Speech Accent Archive (`eval_data/manifest.csv`) for `gender` & `age_bracket`
  - CommonLanguage / Common Voice (`eval_lang_data/manifest.csv`) for `language`

Prints accuracy, abstention ("unknown") rate, confidence calibration (ECE,
reliability bins, mean confidence when correct vs. wrong), `audio_quality`
breakdown, and end-to-end CPU latency (p50 / p95), and writes formatted reports
to `eval_results/eval_harness_summary.md` and `.json`.

Use `--all-candidates` to also run the per-attribute candidate model comparisons
(`benchmark_models.py`, `benchmark_age.py`, `benchmark_language.py`).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audio import assess_quality, load_audio  # noqa: E402
from app.inference import Predictor  # noqa: E402

RESULTS_DIR = Path("eval_results")


def compute_calibration(
    confs: list[float],
    corrects: list[int],
    n_bins: int = 5,
) -> tuple[float, list[dict]]:
    if not confs:
        return 0.0, []
    c_arr = np.asarray(confs, dtype=np.float32)
    y_arr = np.asarray(corrects, dtype=np.float32)
    ece = 0.0
    bins_out: list[dict] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (c_arr >= lo) & (c_arr <= hi if b == n_bins - 1 else c_arr < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(c_arr[mask]))
            emp_acc = float(np.mean(y_arr[mask]))
            ece += (cnt / len(confs)) * abs(emp_acc - avg_conf)
            bins_out.append(
                {
                    "range": f"{lo:.1f}-{hi:.1f}",
                    "count": cnt,
                    "avg_conf": round(avg_conf, 3),
                    "accuracy": round(emp_acc, 3),
                }
            )
    return float(ece), bins_out


def evaluate_attribute_on_manifest(
    predictor: Predictor,
    manifest_path: Path,
    split_col: str,
    targets: list[tuple[str, str]],  # [(attr_key, manifest_gt_col), ...]
    limit: int | None = None,
) -> dict:
    with open(manifest_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if limit:
        # Take balanced stride across sorted manifest
        step = max(1, len(rows) // limit)
        rows = rows[::step][:limit]

    latencies_ms: list[float] = []
    qualities: Counter[str] = Counter()
    stats: dict[str, dict] = {
        attr_key: {
            "correct": 0,
            "known": 0,
            "confs_all": [],
            "hits_all": [],
            "confs_known": [],
            "hits_known": [],
            "confs_ok": [],
            "confs_err": [],
        }
        for attr_key, _ in targets
    }

    for row in rows:
        raw = Path(row[split_col]).read_bytes()
        t0 = time.perf_counter()
        wave, sr = load_audio(raw)
        quality = assess_quality(wave, sr)
        out = predictor.predict(wave, sr, quality=quality)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        latencies_ms.append(dt_ms)
        qualities[quality] += 1

        for attr_key, gt_col in targets:
            pred = out[attr_key].prediction
            conf = float(out[attr_key].confidence)
            gt = row[gt_col]
            is_correct = int(pred == gt)

            st = stats[attr_key]
            st["correct"] += is_correct
            st["confs_all"].append(conf)
            st["hits_all"].append(is_correct)
            if pred != "unknown":
                st["known"] += 1
                st["confs_known"].append(conf)
                st["hits_known"].append(is_correct)
            if is_correct:
                st["confs_ok"].append(conf)
            elif pred != "unknown":
                st["confs_err"].append(conf)

    n = len(rows)
    split_name = split_col.replace("_path", "")
    attr_summaries: dict[str, dict] = {}

    for attr_key, _ in targets:
        st = stats[attr_key]
        ece_all, bins_all = compute_calibration(st["confs_all"], st["hits_all"])
        ece_known, bins_known = compute_calibration(st["confs_known"], st["hits_known"])
        attr_summaries[attr_key] = {
            "overall_acc_pct": round(100.0 * st["correct"] / n, 2),
            "known_acc_pct": round(100.0 * st["correct"] / max(1, st["known"]), 2),
            "unknown_rate_pct": round(100.0 * (n - st["known"]) / n, 2),
            "mean_conf_ok": round(float(np.mean(st["confs_ok"])) if st["confs_ok"] else 0.0, 4),
            "mean_conf_err": round(float(np.mean(st["confs_err"])) if st["confs_err"] else 0.0, 4),
            "ece_all": round(ece_all, 4),
            "ece_known": round(ece_known, 4),
            "reliability_bins_known": bins_known if bins_known else bins_all,
        }

    return {
        "dataset": manifest_path.parent.name,
        "split": split_name,
        "n": n,
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 1),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 1),
        "audio_quality_counts": dict(qualities),
        "attributes": attr_summaries,
    }


def print_result_block(res: dict) -> None:
    print()
    print(
        f"=== Dataset: {res['dataset']} [{res['split']}] (n={res['n']}) | "
        f"E2E p50={res['p50_ms']:.1f}ms, p95={res['p95_ms']:.1f}ms | "
        f"Quality={res['audio_quality_counts']} ==="
    )
    for attr_key, m in res["attributes"].items():
        print(
            f"  {attr_key:11s} -> Acc={m['overall_acc_pct']:5.1f}% "
            f"(Known={m['known_acc_pct']:5.1f}%, Unknown={m['unknown_rate_pct']:4.1f}%) | "
            f"Conf(ok/err)={m['mean_conf_ok']:.2f}/{m['mean_conf_err']:.2f} | "
            f"ECE(all/known)={m['ece_all']:.3f}/{m['ece_known']:.3f}"
        )
        bins_str = "  ".join(
            f"[{b['range']}: conf={b['avg_conf']:.2f}, acc={b['accuracy']:.2f}, n={b['count']}]"
            for b in m["reliability_bins_known"]
        )
        print(f"    Calibration bins: {bins_str}")


def write_summary_markdown(results: list[dict], out_path: Path) -> None:
    lines = [
        "# Production End-to-End Evaluation Harness Report",
        "",
        "| Dataset | Split | Clips | Attribute | Overall Acc | Known Acc | Unknown (%) | Conf (OK / Err) | ECE (Known) | E2E p50 / p95 (ms) |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    for r in results:
        for attr_key, m in r["attributes"].items():
            lines.append(
                f"| `{r['dataset']}` | {r['split']} | {r['n']} | `{attr_key}` | "
                f"{m['overall_acc_pct']:.1f}% | {m['known_acc_pct']:.1f}% | {m['unknown_rate_pct']:.1f}% | "
                f"{m['mean_conf_ok']:.2f} / {m['mean_conf_err']:.2f} | {m['ece_known']:.3f} | "
                f"{r['p50_ms']:.1f} / {r['p95_ms']:.1f} |"
            )

    lines.extend(["", "## Audio Quality Flag Counts", ""])
    for r in results:
        lines.append(f"- `{r['dataset']}` ({r['split']}, n={r['n']}): `{r['audio_quality_counts']}`")

    out_path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run production eval harness (and optional candidate benchmarks).")
    parser.add_argument("--limit", type=int, default=None, help="Optional max clips per split for quick runs.")
    parser.add_argument("--prepare-missing", action="store_true", help="Auto-download public datasets if missing.")
    parser.add_argument("--all-candidates", action="store_true", help="Also run all candidate comparison scripts.")
    args = parser.parse_args()

    saa_manifest = Path("eval_data/manifest.csv")
    lang_manifest = Path("eval_lang_data/manifest.csv")

    if args.prepare_missing:
        if not saa_manifest.exists():
            subprocess.run([sys.executable, "scripts/prepare_eval_dataset.py"], check=True)
        if not lang_manifest.exists():
            subprocess.run([sys.executable, "scripts/prepare_lang_dataset.py"], check=True)

    if args.all_candidates:
        if saa_manifest.exists():
            subprocess.run([sys.executable, "scripts/benchmark_models.py"], check=True)
            subprocess.run([sys.executable, "scripts/benchmark_age.py"], check=True)
        if lang_manifest.exists():
            subprocess.run([sys.executable, "scripts/benchmark_language.py"], check=True)

    if not saa_manifest.exists() and not lang_manifest.exists():
        raise SystemExit(
            "No eval manifests found. Run with --prepare-missing to download public datasets."
        )

    print("Initializing production Predictor (CAM++ gender + AlphaAvatar age + Whisper-tiny language)...")
    predictor = Predictor()

    results: list[dict] = []
    if saa_manifest.exists():
        for col in ("clean_path", "degraded_path"):
            r = evaluate_attribute_on_manifest(
                predictor,
                saa_manifest,
                col,
                [("gender", "gender"), ("age_bracket", "age_bracket")],
                limit=args.limit,
            )
            print_result_block(r)
            results.append(r)

    if lang_manifest.exists():
        for col in ("clean_path", "degraded_path"):
            r = evaluate_attribute_on_manifest(
                predictor,
                lang_manifest,
                col,
                [("language", "language_iso")],
                limit=args.limit,
            )
            print_result_block(r)
            results.append(r)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "eval_harness_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    write_summary_markdown(results, RESULTS_DIR / "eval_harness_summary.md")
    print()
    print(f"Saved unified summary to {RESULTS_DIR}/eval_harness_summary.md and .json")


if __name__ == "__main__":
    main()
