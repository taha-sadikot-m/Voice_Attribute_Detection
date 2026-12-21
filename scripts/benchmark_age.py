"""Benchmark all candidate age models on eval_data/manifest.csv.

Evaluates:
  1. dsp-age-baseline (0 MB, pure NumPy)
  2. wav2vec2-6L-int8-onnx (91.4 MB, pirisman-weber)
  3. wav2vec2-6L-fp32-onnx (346.6 MB, AlphaAvatar)
  4. cv-age-multi-3epoch (189 MB, minato-ryan wav2vec2-base)
  5. coscan-age-group (378 MB, versae wav2vec2-base)
  6. empiriolabs-speaker-age-q8 (818 MB, w2v-bert-2.0 ONNX)
  7. audeering-24L-fp32 (1.2 GB, 24-layer wav2vec2-large-robust)

Saves formatted reports incrementally after each model to:
  - eval_results/age_benchmark_summary.md
  - eval_results/age_benchmark_summary.json
  - eval_results/age_predictions.csv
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
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    Wav2Vec2Processor,
)
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.dsp_age_baseline import predict_age_dsp  # noqa: E402

MODEL_CACHE = Path("C:/Users/taha/.gemini/tmp/voice-attribute-assessment/model_cache")
RESULTS_DIR = Path("eval_results")
MAX_SECONDS = 3.0


def load_wav_float32(path: Path, max_seconds: float = MAX_SECONDS) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = min(wf.getnframes(), int(max_seconds * sr))
        raw = wf.readframes(n)
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return arr, sr


def age_years_to_bracket(years: float) -> str:
    if years <= 30.5:
        return "18-30"
    if years <= 45.5:
        return "31-45"
    if years <= 60.5:
        return "46-60"
    return "60+"


def normalize_wave(w: np.ndarray) -> np.ndarray:
    std = float(np.std(w)) + 1e-7
    return ((w - float(np.mean(w))) / std).astype(np.float32)


class DspAgeRunner:
    name = "dsp-age-baseline (0 MB)"

    def predict(self, w: np.ndarray, sr: int) -> tuple[float, str, float]:
        attr, years = predict_age_dsp(w, sr)
        return years, attr.prediction, attr.confidence


class W2V26LayerInt8Runner:
    name = "wav2vec2-6L-int8-onnx (91 MB)"

    def __init__(self, threads: int = 4) -> None:
        p = hf_hub_download(
            "pirisman-weber/wav2vec2-large-robust-6-ft-age-gender-onnx",
            "onnx/model_quantized.onnx",
            cache_dir=str(MODEL_CACHE),
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(p, opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_names = [o.name for o in self.sess.get_outputs()]

    def predict(self, w: np.ndarray, sr: int) -> tuple[float, str, float]:
        outs = self.sess.run(None, {self.in_name: normalize_wave(w)[None, :]})
        omap = dict(zip(self.out_names, outs))
        years = float(omap["age"][0][0]) * 100.0
        return years, age_years_to_bracket(years), 1.0


class AlphaAvatarFp32Runner:
    name = "wav2vec2-6L-fp32-onnx (347 MB)"

    def __init__(self, threads: int = 4) -> None:
        p = hf_hub_download(
            "AlphaAvatar/persona-speaker-attribute-onnx",
            "model.onnx",
            cache_dir=str(MODEL_CACHE),
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(p, opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_names = [o.name for o in self.sess.get_outputs()]

    def predict(self, w: np.ndarray, sr: int) -> tuple[float, str, float]:
        outs = self.sess.run(None, {self.in_name: normalize_wave(w)[None, :]})
        omap = dict(zip(self.out_names, outs))
        years = float(omap["logits_age"][0][0]) * 100.0
        return years, age_years_to_bracket(years), 1.0


class CvAgeMultiRunner:
    name = "cv-age-multi-3epoch (189 MB)"
    DECADE_MIDPOINTS = np.array([16.5, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 92.0], dtype=np.float32)

    def __init__(self, threads: int = 4) -> None:
        torch.set_num_threads(threads)
        repo = "minato-ryan/cv-age-multi-3epoch"
        self.fe = AutoFeatureExtractor.from_pretrained(repo, cache_dir=str(MODEL_CACHE))
        self.model = AutoModelForAudioClassification.from_pretrained(repo, cache_dir=str(MODEL_CACHE)).float().eval()

    def predict(self, w: np.ndarray, sr: int) -> tuple[float, str, float]:
        inputs = self.fe(w, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**inputs).logits[0].numpy()
        exps = np.exp(logits - np.max(logits))
        probs = exps / np.sum(exps)
        years = float(np.dot(probs, self.DECADE_MIDPOINTS[: len(probs)]))
        return years, age_years_to_bracket(years), float(np.max(probs))


class CoscanAgeRunner:
    name = "coscan-age-group (378 MB)"
    BAND_MIDPOINTS = np.array([15.0, 30.0, 50.0, 70.0], dtype=np.float32)

    def __init__(self, threads: int = 4) -> None:
        torch.set_num_threads(threads)
        repo = "versae/wav2vec2-base-finetuned-coscan-age_group"
        self.fe = AutoFeatureExtractor.from_pretrained(repo, cache_dir=str(MODEL_CACHE))
        self.model = AutoModelForAudioClassification.from_pretrained(repo, cache_dir=str(MODEL_CACHE)).float().eval()

    def predict(self, w: np.ndarray, sr: int) -> tuple[float, str, float]:
        inputs = self.fe(w, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**inputs).logits[0].numpy()
        exps = np.exp(logits - np.max(logits))
        probs = exps / np.sum(exps)
        years = float(np.dot(probs, self.BAND_MIDPOINTS[: len(probs)]))
        return years, age_years_to_bracket(years), float(np.max(probs))


class EmpirioSpeakerAgeRunner:
    name = "empiriolabs-speaker-age-q8 (818 MB)"
    BAND_MIDPOINTS = np.array([16.5, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0], dtype=np.float32)

    def __init__(self, threads: int = 4) -> None:
        repo = "empiriolabsai/speaker-age"
        self.fe = AutoFeatureExtractor.from_pretrained(repo, cache_dir=str(MODEL_CACHE))
        p = hf_hub_download(repo, "onnx/model_quantized.onnx", cache_dir=str(MODEL_CACHE))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(p, opts, providers=["CPUExecutionProvider"])
        self.in_names = [i.name for i in self.sess.get_inputs()]

    def predict(self, w: np.ndarray, sr: int) -> tuple[float, str, float]:
        feats = self.fe(w, sampling_rate=sr, return_tensors="np")
        feed = {}
        for k in self.in_names:
            if k in feats:
                arr = feats[k]
                feed[k] = arr.astype(np.int64) if np.issubdtype(arr.dtype, np.integer) else arr.astype(np.float32)
        logits = self.sess.run(None, feed)[0][0]
        exps = np.exp(logits - np.max(logits))
        probs = exps / np.sum(exps)
        years = float(np.dot(probs, self.BAND_MIDPOINTS[: len(probs)]))
        return years, age_years_to_bracket(years), float(np.max(probs))


class _ModelHead(nn.Module):
    def __init__(self, config, num_labels: int) -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.dropout(features)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        return self.out_proj(x)


class _AgeGender24Model(Wav2Vec2PreTrainedModel):
    all_tied_weights_keys = {}

    def __init__(self, config) -> None:
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = _ModelHead(config, 1)
        self.gender = _ModelHead(config, 3)
        self.post_init()

    def forward(self, input_values: torch.Tensor):
        outputs = self.wav2vec2(input_values)
        hidden = torch.mean(outputs[0], dim=1)
        return self.age(hidden)


class Audeering24LayerRunner:
    name = "audeering-24L-fp32 (1.2 GB)"

    def __init__(self, threads: int = 4) -> None:
        torch.set_num_threads(threads)
        repo = "audeering/wav2vec2-large-robust-24-ft-age-gender"
        self.proc = Wav2Vec2Processor.from_pretrained(repo, cache_dir=str(MODEL_CACHE))
        self.model = _AgeGender24Model.from_pretrained(repo, cache_dir=str(MODEL_CACHE)).eval()

    def predict(self, w: np.ndarray, sr: int) -> tuple[float, str, float]:
        feats = self.proc(w, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            age_tensor = self.model(feats["input_values"])
        years = float(age_tensor[0][0].item()) * 100.0
        return years, age_years_to_bracket(years), 1.0


def evaluate_split(runner, rows: list[dict], split_col: str) -> tuple[dict, list[dict]]:
    latencies_ms: list[float] = []
    abs_errs: list[float] = []
    biases: list[float] = []
    raw_hits = 0
    cal_hits = 0
    by_bracket: dict[str, list[int]] = defaultdict(list)
    preds: list[dict] = []

    # Warmup
    w0, sr0 = load_wav_float32(Path(rows[0][split_col]))
    runner.predict(w0, sr0)

    raw_preds: list[tuple[dict, float, str, float, float]] = []
    for row in rows:
        w, sr = load_wav_float32(Path(row[split_col]))
        t0 = time.perf_counter()
        years, bracket, conf = runner.predict(w, sr)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        gt_age = float(row["age"])
        abs_errs.append(abs(years - gt_age))
        biases.append(years - gt_age)
        hit = int(bracket == row["age_bracket"])
        raw_hits += hit
        by_bracket[row["age_bracket"]].append(hit)
        raw_preds.append((row, years, bracket, conf, dt_ms))

    mean_bias = float(np.mean(biases))
    for row, years, bracket, conf, dt_ms in raw_preds:
        cal_bracket = age_years_to_bracket(years - mean_bias)
        cal_hits += int(cal_bracket == row["age_bracket"])
        preds.append(
            {
                "model": runner.name,
                "split": split_col.replace("_path", ""),
                "speaker_id": row["speaker_id"],
                "gt_age": row["age"],
                "gt_bracket": row["age_bracket"],
                "pred_years": round(years, 2),
                "pred_bracket": bracket,
                "bias_corrected_bracket": cal_bracket,
                "conf": round(conf, 4),
                "latency_ms": round(dt_ms, 2),
            }
        )

    n = len(rows)
    summary = {
        "model": runner.name,
        "split": split_col.replace("_path", ""),
        "n": n,
        "mae_years": round(float(np.mean(abs_errs)), 2),
        "bias_years": round(mean_bias, 2),
        "raw_bracket_acc_pct": round(100.0 * raw_hits / n, 2),
        "bias_cal_bracket_acc_pct": round(100.0 * cal_hits / n, 2),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 1),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 1),
        "by_bracket_raw_pct": {
            b: round(100.0 * sum(vals) / len(vals), 1)
            for b, vals in sorted(by_bracket.items())
        },
    }
    print(
        f"[{summary['split']:8s}] {summary['model']:36s} | "
        f"MAE={summary['mae_years']:5.2f}y (bias={summary['bias_years']:+5.2f}) | "
        f"Acc={summary['raw_bracket_acc_pct']:5.1f}% (cal={summary['bias_cal_bracket_acc_pct']:5.1f}%) | "
        f"p50={summary['p50_ms']:6.1f}ms p95={summary['p95_ms']:6.1f}ms",
        flush=True,
    )
    return summary, preds


def save_reports(summaries: list[dict], all_preds: list[dict], n_clips: int) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "age_benchmark_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )

    lines = [
        "# Age Model Benchmark Report (Speech Accent Archive Stratified Subset)",
        "",
        f"- **Clips evaluated per split:** {n_clips} speakers (3.0s 16 kHz audio, clean + noisy 8 kHz telephony splits)",
        "- **Random 4-class baseline:** 25.0%",
        "",
        "| Split | Model | MAE (yrs) | Bias (yrs) | Raw Bracket Acc | Bias-Calibrated Acc | p50 (ms) | p95 (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| {s['split']} | `{s['model']}` | {s['mae_years']:.2f} | {s['bias_years']:+.2f} | "
            f"{s['raw_bracket_acc_pct']:.1f}% | {s['bias_cal_bracket_acc_pct']:.1f}% | "
            f"{s['p50_ms']:.1f} | {s['p95_ms']:.1f} |"
        )

    lines.extend([
        "",
        "## Raw Accuracy Breakdown by True Age Bracket",
        "",
        "| Split | Model | 18-30 | 31-45 | 46-60 | 60+ |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ])
    for s in summaries:
        b = s["by_bracket_raw_pct"]
        lines.append(
            f"| {s['split']} | `{s['model']}` | "
            f"{b.get('18-30', 0.0):.1f}% | {b.get('31-45', 0.0):.1f}% | "
            f"{b.get('46-60', 0.0):.1f}% | {b.get('60+', 0.0):.1f}% |"
        )

    (RESULTS_DIR / "age_benchmark_summary.md").write_text(
        chr(10).join(lines) + chr(10), encoding="utf-8"
    )
    if all_preds:
        with open(RESULTS_DIR / "age_predictions.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_preds[0].keys()))
            writer.writeheader()
            writer.writerows(all_preds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="eval_data/manifest.csv")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--append-remaining", action="store_true")
    args = parser.parse_args()

    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if args.limit:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} clips from {args.manifest} (window={MAX_SECONDS}s, threads={args.threads}).", flush=True)

    if args.append_remaining:
        runner_factories = [
            lambda: EmpirioSpeakerAgeRunner(threads=args.threads),
            lambda: Audeering24LayerRunner(threads=args.threads),
        ]
        all_summaries = json.loads((RESULTS_DIR / "age_benchmark_summary.json").read_text(encoding="utf-8"))
        with open(RESULTS_DIR / "age_predictions.csv", encoding="utf-8") as fh:
            all_preds = list(csv.DictReader(fh))
    else:
        runner_factories = [
            lambda: DspAgeRunner(),
            lambda: W2V26LayerInt8Runner(threads=args.threads),
            lambda: AlphaAvatarFp32Runner(threads=args.threads),
            lambda: CvAgeMultiRunner(threads=args.threads),
            lambda: CoscanAgeRunner(threads=args.threads),
            lambda: EmpirioSpeakerAgeRunner(threads=args.threads),
            lambda: Audeering24LayerRunner(threads=args.threads),
        ]
        all_summaries = []
        all_preds = []

    for make_runner in runner_factories:
        try:
            runner = make_runner()
            s_clean, p_clean = evaluate_split(runner, rows, "clean_path")
            s_deg, p_deg = evaluate_split(runner, rows, "degraded_path")
            all_summaries.extend([s_clean, s_deg])
            all_preds.extend(p_clean)
            all_preds.extend(p_deg)
            save_reports(all_summaries, all_preds, len(rows))
            print(flush=True)
        except Exception as exc:
            print(f"Runner failed: {exc}", flush=True)


if __name__ == "__main__":
    main()
