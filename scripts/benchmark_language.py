"""Benchmark lightweight ONNX Spoken Language ID models on eval_lang_data/manifest.csv.

Evaluates:
  1. silero-lang-95-onnx (16.2 MB FP32, kawshikbuet17)
  2. cabin-ecapa-int8-onnx (20.9 MB INT8, doanhlt)
  3. whisper-tiny-lid-onnx (69.1 MB FP32, kawshikbuet17)
  4. voxlingua107-ecapa-fp32-onnx (82.6 MB FP32, christopherthompson81)
  5. ambernet-langid-onnx (111.5 MB FP32, surogate)

Saves formatted reports incrementally to:
  - eval_results/lang_benchmark_summary.md
  - eval_results/lang_benchmark_summary.json
  - eval_results/lang_predictions.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

MODEL_CACHE = Path("C:/Users/taha/.gemini/tmp/voice-attribute-assessment/model_cache")
RESULTS_DIR = Path("eval_results")
SAMPLE_RATE = 16000


def load_wav_float32(path: Path, max_seconds: float = 5.0) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = min(wf.getnframes(), int(max_seconds * sr))
        raw = wf.readframes(n)
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return arr, sr


def softmax(logits: np.ndarray) -> np.ndarray:
    exps = np.exp(logits - np.max(logits))
    return exps / np.sum(exps)


def normalize_iso(code: str) -> str:
    c = code.strip().lower().replace("_", "-").split("-")[0]
    aliases = {"cmn": "zh", "yue": "zh", "zho": "zh", "pes": "fa", "prs": "fa", "arb": "ar"}
    return aliases.get(c, c)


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


class Silero95Runner:
    name = "silero-lang-95-onnx (16.2 MB)"

    def __init__(self, threads: int = 4) -> None:
        repo = "kawshikbuet17/realtime-language-detection-onnx"
        m_path = hf_hub_download(repo, "silero-lang-classifier-95/model_orig.onnx", cache_dir=str(MODEL_CACHE))
        l_path = hf_hub_download(repo, "silero-lang-classifier-95/labels.json", cache_dir=str(MODEL_CACHE))
        raw_labels = json.loads(Path(l_path).read_text(encoding="utf-8"))
        self.codes = [normalize_iso(item["code"]) for item in raw_labels]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(m_path, opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def predict(self, w: np.ndarray, sr: int) -> tuple[str, float]:
        outs = self.sess.run(None, {self.in_name: w[None, :]})
        # Find 95-class output
        logits = next(o[0] for o in outs if o.shape[-1] == len(self.codes))
        probs = softmax(logits)
        idx = int(np.argmax(probs))
        return self.codes[idx], float(probs[idx])


class WhisperTinyLidRunner:
    name = "whisper-tiny-lid-onnx (69.1 MB)"

    def __init__(self, threads: int = 4) -> None:
        repo = "kawshikbuet17/realtime-language-detection-onnx"
        m_path = hf_hub_download(repo, "whisper-tiny-language-id/model.onnx", cache_dir=str(MODEL_CACHE))
        l_path = hf_hub_download(repo, "whisper-tiny-language-id/labels.json", cache_dir=str(MODEL_CACHE))
        raw_labels = json.loads(Path(l_path).read_text(encoding="utf-8"))
        self.codes = [normalize_iso(item["code"]) for item in raw_labels]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(m_path, opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def predict(self, w: np.ndarray, sr: int) -> tuple[str, float]:
        logits = self.sess.run(None, {self.in_name: w[None, :]})[0][0]
        probs = softmax(logits)
        idx = int(np.argmax(probs))
        return self.codes[idx], float(probs[idx])


class VoxLingua107Fp32Runner:
    name = "voxlingua107-ecapa-onnx (82.6 MB)"

    def __init__(self, threads: int = 4) -> None:
        repo = "christopherthompson81/voxlingua107-lid-onnx"
        m_path = hf_hub_download(repo, "voxlingua107.onnx", cache_dir=str(MODEL_CACHE))
        l_path = hf_hub_download(repo, "lang_map.json", cache_dir=str(MODEL_CACHE))
        lang_map = json.loads(Path(l_path).read_text(encoding="utf-8"))
        self.codes = [normalize_iso(lang_map[str(i)]["iso"]) for i in range(len(lang_map))]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(m_path, opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def predict(self, w: np.ndarray, sr: int) -> tuple[str, float]:
        outs = self.sess.run(None, {self.in_name: w[None, :]})
        logits = next(o[0] for o in outs if o.shape[-1] == len(self.codes))
        probs = softmax(logits)
        idx = int(np.argmax(probs))
        return self.codes[idx], float(probs[idx])


class AmberNetRunner:
    name = "ambernet-langid-onnx (111.5 MB)"

    def __init__(self, threads: int = 4) -> None:
        repo = "surogate/ambernet-langid"
        m_path = hf_hub_download(repo, "ambernet.onnx", cache_dir=str(MODEL_CACHE))
        c_path = hf_hub_download(repo, "config.json", cache_dir=str(MODEL_CACHE))
        cfg = json.loads(Path(c_path).read_text(encoding="utf-8"))
        self.codes = [normalize_iso(c) for c in cfg["labels"]]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(m_path, opts, providers=["CPUExecutionProvider"])

    def predict(self, w: np.ndarray, sr: int) -> tuple[str, float]:
        outs = self.sess.run(
            None,
            {
                "audio": w[None, :],
                "audio_len": np.array([len(w)], dtype=np.int64),
            },
        )
        logits = next(o[0] for o in outs if o.shape[-1] == len(self.codes))
        probs = softmax(logits)
        idx = int(np.argmax(probs))
        return self.codes[idx], float(probs[idx])


class CabinEcapaInt8Runner:
    name = "cabin-ecapa-int8-onnx (20.9 MB)"

    def __init__(self, threads: int = 4) -> None:
        repo = "doanhlt/cabin-lid-ecapa-voxlingua107-onnx"
        m_path = hf_hub_download(repo, "ecapa.int8pc.onnx", cache_dir=str(MODEL_CACHE))
        l_path = hf_hub_download(repo, "labels.txt", cache_dir=str(MODEL_CACHE))
        lines = [ln.strip() for ln in Path(l_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.codes = [normalize_iso(ln.split(":")[0]) for ln in lines]

        self._sr = 16000
        self._nfft = 400
        self._hop = 160
        self._hamming = np.hamming(self._nfft).astype(np.float32)
        self._fbanks = self._speechbrain_mel_banks(60)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(m_path, opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def _speechbrain_mel_banks(self, n_mels: int) -> np.ndarray:
        mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
        inv_mel = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
        pts = np.linspace(mel(0.0), mel(self._sr / 2.0), n_mels + 2)
        hz_pts = inv_mel(pts)
        freqs = np.linspace(0.0, self._sr / 2.0, self._nfft // 2 + 1)
        banks = np.zeros((n_mels, len(freqs)), dtype=np.float32)
        for m in range(1, n_mels + 1):
            lo, mid, hi = hz_pts[m - 1], hz_pts[m], hz_pts[m + 1]
            left_slope = (freqs - lo) / max(1e-9, mid - lo)
            right_slope = (hi - freqs) / max(1e-9, hi - mid)
            banks[m - 1] = np.maximum(0.0, np.minimum(left_slope, right_slope))
        return banks

    def _compute_fbank(self, w: np.ndarray) -> np.ndarray:
        if len(w) < self._nfft:
            w = np.pad(w, (0, self._nfft - len(w)))
        frames = np.lib.stride_tricks.sliding_window_view(w, self._nfft)[:: self._hop].astype(np.float32)
        power = np.abs(np.fft.rfft(frames * self._hamming, n=self._nfft)) ** 2
        mel_e = np.maximum(power @ self._fbanks.T, 1e-10)
        log_mel = 10.0 * np.log10(mel_e)
        top_db = 80.0
        log_mel = np.maximum(log_mel, float(np.max(log_mel)) - top_db)
        return log_mel.astype(np.float32)

    def predict(self, w: np.ndarray, sr: int) -> tuple[str, float]:
        fb = self._compute_fbank(w)
        logp = self.sess.run(None, {self.in_name: fb[None, :]})[0][0]
        probs = softmax(logp)
        idx = int(np.argmax(probs))
        return self.codes[idx], float(probs[idx])


def evaluate_split(runner, rows: list[dict], split_col: str) -> tuple[dict, list[dict]]:
    latencies: list[float] = []
    hits = 0
    confs_ok: list[float] = []
    confs_err: list[float] = []
    all_confs: list[float] = []
    all_hits: list[int] = []
    by_lang: dict[str, list[int]] = defaultdict(list)
    preds_out: list[dict] = []

    w0, sr0 = load_wav_float32(Path(rows[0][split_col]))
    runner.predict(w0, sr0)  # warm-up

    for row in rows:
        w, sr = load_wav_float32(Path(row[split_col]))
        t0 = time.perf_counter()
        pred_iso, conf = runner.predict(w, sr)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)

        gt = row["language_iso"]
        ok = int(pred_iso == gt)
        hits += ok
        all_confs.append(conf)
        all_hits.append(ok)
        (confs_ok if ok else confs_err).append(conf)
        by_lang[gt].append(ok)

        preds_out.append(
            {
                "model": runner.name,
                "split": split_col.replace("_path", ""),
                "clip_id": row["clip_id"],
                "gt_iso": gt,
                "pred_iso": pred_iso,
                "conf": round(conf, 4),
                "correct": ok,
                "latency_ms": round(dt_ms, 2),
            }
        )

    n = len(rows)
    summary = {
        "model": runner.name,
        "split": split_col.replace("_path", ""),
        "n": n,
        "accuracy_pct": round(100.0 * hits / n, 2),
        "p50_ms": round(float(np.percentile(latencies, 50)), 1),
        "p95_ms": round(float(np.percentile(latencies, 95)), 1),
        "mean_conf_ok": round(float(np.mean(confs_ok)) if confs_ok else 0.0, 4),
        "mean_conf_err": round(float(np.mean(confs_err)) if confs_err else 0.0, 4),
        "ece": round(compute_ece(all_confs, all_hits), 4),
        "by_lang_pct": {k: round(100.0 * sum(v) / len(v), 1) for k, v in sorted(by_lang.items())},
    }
    print(
        f"[{summary['split']:8s}] {summary['model']:36s} | "
        f"Acc={summary['accuracy_pct']:5.1f}% | "
        f"p50={summary['p50_ms']:5.1f}ms p95={summary['p95_ms']:5.1f}ms | "
        f"Conf(ok/err)={summary['mean_conf_ok']:.2f}/{summary['mean_conf_err']:.2f} ECE={summary['ece']:.3f}",
        flush=True,
    )
    return summary, preds_out


def save_reports(summaries: list[dict], preds: list[dict], n_clips: int) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "lang_benchmark_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    lines = [
        "# Spoken Language ID Benchmark Report (CommonLanguage Stratified Subset)",
        "",
        f"- **Dataset size:** {n_clips} unique speakers across 16 languages (up to 5s 16 kHz audio, clean + 8 kHz 12 dB SNR degraded)",
        "",
        "| Split | Model | Acc (%) | p50 (ms) | p95 (ms) | Conf (OK / Err) | ECE |",
        "| :--- | :--- | ---: | ---: | ---: | :---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| {s['split']} | `{s['model']}` | {s['accuracy_pct']:.1f}% | "
            f"{s['p50_ms']:.1f} | {s['p95_ms']:.1f} | "
            f"{s['mean_conf_ok']:.2f} / {s['mean_conf_err']:.2f} | {s['ece']:.3f} |"
        )

    langs = sorted({k for s in summaries for k in s["by_lang_pct"]})
    if langs:
        lines.extend([
            "",
            "## Per-Language Accuracy (%)",
            "",
            "| Split | Model | " + " | ".join(langs) + " |",
            "| :--- | :--- | " + " | ".join(["---:"] * len(langs)) + " |",
        ])
        for s in summaries:
            vals = " | ".join(f"{s['by_lang_pct'].get(k, 0.0):.0f}%" for k in langs)
            lines.append(f"| {s['split']} | `{s['model']}` | {vals} |")

    (RESULTS_DIR / "lang_benchmark_summary.md").write_text(
        chr(10).join(lines) + chr(10), encoding="utf-8"
    )
    if preds:
        with open(RESULTS_DIR / "lang_predictions.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(preds[0].keys()))
            writer.writeheader()
            writer.writerows(preds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="eval_lang_data/manifest.csv")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if args.limit:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} clips from {args.manifest} (threads={args.threads}).", flush=True)

    factories = [
        lambda: Silero95Runner(threads=args.threads),
        lambda: CabinEcapaInt8Runner(threads=args.threads),
        lambda: WhisperTinyLidRunner(threads=args.threads),
        lambda: VoxLingua107Fp32Runner(threads=args.threads),
        lambda: AmberNetRunner(threads=args.threads),
    ]

    all_summaries: list[dict] = []
    all_preds: list[dict] = []
    for make in factories:
        try:
            runner = make()
            sc, pc = evaluate_split(runner, rows, "clean_path")
            sd, pd = evaluate_split(runner, rows, "degraded_path")
            all_summaries.extend([sc, sd])
            all_preds.extend(pc)
            all_preds.extend(pd)
            save_reports(all_summaries, all_preds, len(rows))
            print(flush=True)
        except Exception as exc:
            print(f"Runner failed: {exc}", flush=True)


if __name__ == "__main__":
    main()
