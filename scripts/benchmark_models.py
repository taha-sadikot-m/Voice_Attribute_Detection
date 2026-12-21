"""Benchmark DSP baseline and lightweight ONNX models on eval_data/manifest.csv.

Evaluates:
  1. dsp-acoustic-baseline (0 MB, pure NumPy)
  2. campplus-onnx (29.7 MB)
  3. ecapa-q8-onnx (16.1 MB)
  4. wav2vec2-6layer-q8-onnx (91.4 MB, gender + age)

Writes formatted reports to:
  - eval_results/benchmark_summary.md
  - eval_results/benchmark_summary.json
  - eval_results/predictions.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.dsp_baseline import predict_gender_dsp  # noqa: E402

MODEL_CACHE = Path("C:/Users/taha/.gemini/tmp/voice-attribute-assessment/model_cache")
RESULTS_DIR = Path("eval_results")


def load_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return arr, sr


def age_years_to_bracket(years: float) -> str:
    if years <= 30.0:
        return "18-30"
    if years <= 45.0:
        return "31-45"
    if years <= 60.0:
        return "46-60"
    return "60+"


class EcapaQ8Runner:
    name = "ecapa-q8-onnx (16.1 MB)"

    def __init__(self, threads: int = 2) -> None:
        MODEL_CACHE.mkdir(parents=True, exist_ok=True)
        model_path = hf_hub_download(
            repo_id="Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2",
            filename="onnx/model_quantized.onnx",
            cache_dir=str(MODEL_CACHE),
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, wave_arr: np.ndarray, sr: int) -> dict:
        logits = self.session.run(None, {self.input_name: wave_arr[None, :]})[0][0]
        exps = np.exp(logits - np.max(logits))
        probs = exps / np.sum(exps)
        p_male, p_female = float(probs[0]), float(probs[1])
        if p_female >= p_male:
            return {"gender": "female", "confidence": p_female}
        return {"gender": "male", "confidence": p_male}


class CamPlusRunner:
    name = "campplus-onnx (29.7 MB)"

    def __init__(self, threads: int = 2) -> None:
        MODEL_CACHE.mkdir(parents=True, exist_ok=True)
        cfg_path = hf_hub_download(
            repo_id="AswanthCManoj/campplus-gender-classifier",
            filename="config.json",
            cache_dir=str(MODEL_CACHE),
        )
        model_path = hf_hub_download(
            repo_id="AswanthCManoj/campplus-gender-classifier",
            filename="gender_classifier.onnx",
            cache_dir=str(MODEL_CACHE),
        )
        self.cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        fe = self.cfg["frontend"]
        self._sr = self.cfg["sample_rate"]
        self._win = fe["frame_length"]
        self._hop = fe["frame_shift"]
        self._nfft = fe["n_fft"]
        self._hamming = np.hamming(self._win).astype(np.float32)
        self._banks = self._mel_banks(fe["num_mel_bins"], fe["low_freq"])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])

    def _mel_banks(self, n_mels: int, low_freq: float) -> np.ndarray:
        mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
        lo, hi = mel(low_freq), mel(self._sr / 2)
        delta = (hi - lo) / (n_mels + 1)
        left = lo + np.arange(n_mels)[:, None] * delta
        center, right = left + delta, left + 2 * delta
        m = mel(np.arange(self._nfft // 2) * self._sr / self._nfft)[None]
        banks = np.maximum(0.0, np.minimum((m - left) / (center - left), (right - m) / (right - center)))
        return np.pad(banks, ((0, 0), (0, 1))).astype(np.float32)

    def _trim(self, pcm16: np.ndarray) -> np.ndarray:
        n = len(pcm16) // self._hop
        if n == 0:
            return pcm16[:0]
        rms = np.sqrt((pcm16[: n * self._hop].astype(np.float32).reshape(n, self._hop) ** 2).mean(1))
        on = np.flatnonzero(rms > max(rms.max() * 10 ** (-self.cfg["trim_floor_db"] / 20), 100.0))
        return pcm16[on[0] * self._hop : (on[-1] + 1) * self._hop] if len(on) else pcm16[:0]

    def _fbank(self, pcm16: np.ndarray) -> np.ndarray:
        x = pcm16.astype(np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(x, self._win)[:: self._hop].astype(np.float32)
        frames = frames - frames.mean(1, keepdims=True)
        frames = frames - 0.97 * np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
        power = np.abs(np.fft.rfft(frames * self._hamming, n=self._nfft)) ** 2
        feats = np.log(np.maximum(power.astype(np.float32) @ self._banks.T, np.finfo(np.float32).eps))
        return (feats - feats.mean(0)).astype(np.float32)

    def predict(self, wave_arr: np.ndarray, sr: int) -> dict:
        pcm16 = np.clip(wave_arr * 32767.0, -32768, 32767).astype(np.int16)
        trimmed = self._trim(pcm16)
        if len(trimmed) < int(self.cfg["min_speech_s"] * self._sr):
            trimmed = pcm16
        if len(trimmed) < self._win:
            return {"gender": "unknown", "confidence": 0.0}
        feats = self._fbank(trimmed)
        logit = float(self.session.run(None, {"feats": feats[None]})[0][0])
        p_female = 1.0 / (1.0 + np.exp(-logit / self.cfg["temperature"]))
        if p_female >= 0.5:
            return {"gender": "female", "confidence": float(p_female)}
        return {"gender": "male", "confidence": float(1.0 - p_female)}


class Wav2Vec2AgeGenderRunner:
    name = "wav2vec2-6layer-q8-onnx (91.4 MB)"

    def __init__(self, threads: int = 2) -> None:
        MODEL_CACHE.mkdir(parents=True, exist_ok=True)
        model_path = hf_hub_download(
            repo_id="pirisman-weber/wav2vec2-large-robust-6-ft-age-gender-onnx",
            filename="onnx/model_quantized.onnx",
            cache_dir=str(MODEL_CACHE),
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def predict(self, wave_arr: np.ndarray, sr: int) -> dict:
        std = float(np.std(wave_arr)) + 1e-7
        norm = ((wave_arr - float(np.mean(wave_arr))) / std).astype(np.float32)
        outs = self.session.run(None, {self.input_name: norm[None, :]})
        out_map = dict(zip(self.output_names, outs))

        age_val = float(out_map["age"][0][0]) * 100.0 if "age" in out_map else float(outs[0][0][0]) * 100.0
        gender_logits = out_map["gender"][0] if "gender" in out_map else outs[1][0]
        if gender_logits.sum() > 1.01 or gender_logits.min() < 0.0:
            exps = np.exp(gender_logits - np.max(gender_logits))
            gender_probs = exps / np.sum(exps)
        else:
            gender_probs = gender_logits

        p_female, p_male, p_child = float(gender_probs[0]), float(gender_probs[1]), float(gender_probs[2])
        if p_child > max(p_female, p_male):
            gender_pred, gender_conf = "unknown", p_child
        elif p_female >= p_male:
            gender_pred, gender_conf = "female", p_female
        else:
            gender_pred, gender_conf = "male", p_male

        return {
            "gender": gender_pred,
            "confidence": gender_conf,
            "age_years": age_val,
            "age_bracket": age_years_to_bracket(age_val),
        }


class DspRunner:
    name = "dsp-acoustic-baseline (0 MB)"

    def predict(self, wave_arr: np.ndarray, sr: int) -> dict:
        attr, _ = predict_gender_dsp(wave_arr, sr)
        return {"gender": attr.prediction, "confidence": attr.confidence}


def compute_ece(confs: list[float], corrects: list[int], n_bins: int = 10) -> float:
    if not confs:
        return 0.0
    c_arr = np.asarray(confs)
    y_arr = np.asarray(corrects, dtype=np.float32)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (c_arr >= lo) & (c_arr <= hi if b == n_bins - 1 else c_arr < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y_arr[mask])) - float(np.mean(c_arr[mask])))
    return ece


def evaluate_runner(runner, rows: list[dict], split_col: str, limit: int | None = None) -> tuple[dict, list[dict]]:
    subset = rows[:limit] if limit else rows
    latencies_ms: list[float] = []
    correct_total = 0
    known_total = 0
    confs_right: list[float] = []
    confs_wrong: list[float] = []
    all_confs: list[float] = []
    all_correct: list[int] = []
    by_bracket: dict[str, list[int]] = defaultdict(list)
    age_abs_errors: list[float] = []
    age_bracket_hits: list[int] = []
    pred_rows: list[dict] = []

    w0, sr0 = load_wav_float32(Path(subset[0][split_col]))
    runner.predict(w0, sr0)  # warm-up

    for row in subset:
        wave_arr, sr = load_wav_float32(Path(row[split_col]))
        t0 = time.perf_counter()
        out = runner.predict(wave_arr, sr)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        pred = out["gender"]
        conf = float(out["confidence"])
        gt = row["gender"]
        is_correct = int(pred == gt)
        if pred != "unknown":
            known_total += 1
        correct_total += is_correct
        all_confs.append(conf)
        all_correct.append(is_correct)
        if is_correct:
            confs_right.append(conf)
        else:
            confs_wrong.append(conf)
        by_bracket[row["age_bracket"]].append(is_correct)

        if "age_years" in out and row.get("age"):
            age_abs_errors.append(abs(out["age_years"] - float(row["age"])))
            age_bracket_hits.append(int(out["age_bracket"] == row["age_bracket"]))

        pred_rows.append(
            {
                "model": runner.name,
                "split": split_col.replace("_path", ""),
                "speaker_id": row["speaker_id"],
                "native_language": row["native_language"],
                "gt_gender": gt,
                "gt_age": row["age"],
                "gt_age_bracket": row["age_bracket"],
                "pred_gender": pred,
                "pred_confidence": round(conf, 4),
                "correct_gender": is_correct,
                "pred_age_years": round(out["age_years"], 1) if "age_years" in out else "",
                "pred_age_bracket": out.get("age_bracket", ""),
                "latency_ms": round(dt_ms, 2),
            }
        )

    n = len(subset)
    summary = {
        "model": runner.name,
        "split": split_col.replace("_path", ""),
        "n": n,
        "accuracy_pct": round(100.0 * correct_total / n, 2),
        "known_accuracy_pct": round(100.0 * correct_total / max(1, known_total), 2),
        "unknown_rate_pct": round(100.0 * (n - known_total) / n, 2),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "mean_conf_correct": round(float(np.mean(confs_right)) if confs_right else 0.0, 4),
        "mean_conf_wrong": round(float(np.mean(confs_wrong)) if confs_wrong else 0.0, 4),
        "ece": round(compute_ece(all_confs, all_correct), 4),
        "by_age_bracket_pct": {
            b: round(100.0 * sum(vals) / len(vals), 2)
            for b, vals in sorted(by_bracket.items())
        },
    }
    if age_abs_errors:
        summary["age_mae_years"] = round(float(np.mean(age_abs_errors)), 2)
        summary["age_bracket_accuracy_pct"] = round(100.0 * sum(age_bracket_hits) / len(age_bracket_hits), 2)

    print(
        f"[{summary['split']:8s}] {summary['model']:34s} | "
        f"Acc={summary['accuracy_pct']:5.1f}% (Unk={summary['unknown_rate_pct']:4.1f}%) | "
        f"p50={summary['p50_ms']:5.1f}ms p95={summary['p95_ms']:5.1f}ms | "
        f"Conf(ok/err)={summary['mean_conf_correct']:.2f}/{summary['mean_conf_wrong']:.2f} ECE={summary['ece']:.3f}",
        flush=True,
    )
    if "age_mae_years" in summary:
        print(
            f"    Age -> MAE={summary['age_mae_years']:.2f} yrs | "
            f"Bracket Acc={summary['age_bracket_accuracy_pct']:.1f}%",
            flush=True,
        )
    return summary, pred_rows


def write_markdown_report(summaries: list[dict], out_path: Path, n_clips: int) -> None:
    lines = [
        "# Model Benchmark Report (Speech Accent Archive Stratified Subset)",
        "",
        f"- **Dataset size:** {n_clips} unique speakers (5s mono 16 kHz clips, clean + noisy 8 kHz telephony degraded splits)",
        "",
        "## Overall Gender Accuracy, Calibration & CPU Latency",
        "",
        "| Split | Model | Acc (%) | Known Acc (%) | Unknown (%) | p50 (ms) | p95 (ms) | Conf (OK / Err) | ECE |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| {s['split']} | `{s['model']}` | {s['accuracy_pct']:.1f}% | {s['known_accuracy_pct']:.1f}% | "
            f"{s['unknown_rate_pct']:.1f}% | {s['p50_ms']:.1f} | {s['p95_ms']:.1f} | "
            f"{s['mean_conf_correct']:.2f} / {s['mean_conf_wrong']:.2f} | {s['ece']:.3f} |"
        )

    lines.extend([
        "",
        "## Gender Accuracy by Age Bracket",
        "",
        "| Split | Model | 18-30 | 31-45 | 46-60 | 60+ |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ])
    for s in summaries:
        b = s["by_age_bracket_pct"]
        lines.append(
            f"| {s['split']} | `{s['model']}` | "
            f"{b.get('18-30', 0.0):.1f}% | {b.get('31-45', 0.0):.1f}% | "
            f"{b.get('46-60', 0.0):.1f}% | {b.get('60+', 0.0):.1f}% |"
        )

    age_rows = [s for s in summaries if "age_mae_years" in s]
    if age_rows:
        lines.extend([
            "",
            "## Age Prediction (Wav2Vec2 6-Layer Q8 ONNX)",
            "",
            "| Split | Model | Age MAE (years) | 4-Class Bracket Acc (%) |",
            "| :--- | :--- | ---: | ---: |",
        ])
        for s in age_rows:
            lines.append(
                f"| {s['split']} | `{s['model']}` | {s['age_mae_years']:.2f} | {s['age_bracket_accuracy_pct']:.1f}% |"
            )

    out_path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="eval_data/manifest.csv")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-w2v2", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    n_clips = args.limit if args.limit else len(rows)
    print(f"Loaded {len(rows)} clips from {args.manifest} (evaluating {n_clips}, threads={args.threads}).")
    print()

    runners = [
        DspRunner(),
        CamPlusRunner(threads=args.threads),
        EcapaQ8Runner(threads=args.threads),
    ]
    if not args.skip_w2v2:
        runners.append(Wav2Vec2AgeGenderRunner(threads=args.threads))

    all_summaries: list[dict] = []
    all_preds: list[dict] = []

    for runner in runners:
        s_clean, p_clean = evaluate_runner(runner, rows, "clean_path", limit=args.limit)
        s_deg, p_deg = evaluate_runner(runner, rows, "degraded_path", limit=args.limit)
        all_summaries.extend([s_clean, s_deg])
        all_preds.extend(p_clean)
        all_preds.extend(p_deg)
        print()

    (RESULTS_DIR / "benchmark_summary.json").write_text(
        json.dumps(all_summaries, indent=2), encoding="utf-8"
    )
    write_markdown_report(all_summaries, RESULTS_DIR / "benchmark_summary.md", n_clips)

    if all_preds:
        with open(RESULTS_DIR / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_preds[0].keys()))
            writer.writeheader()
            writer.writerows(all_preds)

    print(f"Saved formatted results to {RESULTS_DIR}/benchmark_summary.md, .json, and predictions.csv")


if __name__ == "__main__":
    main()
