"""POST /analyze and WS /ws/analyze — caller audio attribute inference.

Privacy: uploaded/streamed audio bytes live strictly in RAM for the duration
of the request or WebSocket session and are explicitly cleared on completion.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from app.audio import TARGET_SR, AudioDecodeError, assess_quality, load_audio
from app.inference import Predictor
from app.models import AnalyzeResponse, Attribute, StreamAnalyzeResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_STREAM_SECONDS = 10.0
STREAM_STEP_SECONDS = 1.0
MIN_STREAM_SECONDS = 0.8

app = FastAPI(title="Caller Attribute Inference")
predictor = Predictor()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}


def _empty_attrs() -> dict[str, Attribute]:
    return {
        "gender": Attribute(),
        "age_bracket": Attribute(),
        "language": Attribute(),
    }


def _run_pipeline(wave: np.ndarray, sr: int) -> tuple[str, dict[str, Attribute]]:
    quality = assess_quality(wave, sr)
    if quality == "insufficient":
        return quality, _empty_attrs()
    return quality, predictor.predict(wave, sr, quality=quality)


def _decode_stream_buffer(
    buf: bytearray,
    fmt: str,
    sample_rate: int,
) -> tuple[np.ndarray, int]:
    """Decode raw PCM or container bytes in memory without disk I/O."""
    if fmt == "pcm_s16le":
        usable = (len(buf) // 2) * 2
        if usable == 0:
            raise AudioDecodeError("empty pcm_s16le stream")
        arr = np.frombuffer(memoryview(buf)[:usable], dtype="<i2").astype(np.float32) / 32768.0
    elif fmt == "pcm_f32le":
        usable = (len(buf) // 4) * 4
        if usable == 0:
            raise AudioDecodeError("empty pcm_f32le stream")
        arr = np.frombuffer(memoryview(buf)[:usable], dtype="<f4").copy()
        arr = np.clip(np.nan_to_num(arr, nan=0.0), -1.0, 1.0)
    else:
        return load_audio(bytes(buf), target_sr=TARGET_SR)

    if sample_rate != TARGET_SR and sample_rate > 0 and arr.size > 0:
        new_len = max(1, int(round(len(arr) * TARGET_SR / sample_rate)))
        arr = np.interp(
            np.linspace(0.0, 1.0, new_len, endpoint=False),
            np.linspace(0.0, 1.0, len(arr), endpoint=False),
            arr,
        ).astype(np.float32)
    return arr, TARGET_SR


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(audio: UploadFile = File(...)) -> AnalyzeResponse:
    t0 = time.perf_counter()
    contact_id = str(uuid.uuid4())
    raw = await audio.read()

    try:
        wave, sr = await asyncio.to_thread(load_audio, raw)
        quality, attrs = await asyncio.to_thread(_run_pipeline, wave, sr)
    except AudioDecodeError as exc:
        logger.warning("contact_id=%s decode_failed=%s bytes=%d", contact_id, exc, len(raw))
        quality = "insufficient"
        attrs = _empty_attrs()
    finally:
        del raw

    processing_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "contact_id=%s audio_quality=%s gender=%s(%.3f) age=%s(%.3f) lang=%s(%.3f) processing_ms=%d",
        contact_id,
        quality,
        attrs["gender"].prediction,
        attrs["gender"].confidence,
        attrs["age_bracket"].prediction,
        attrs["age_bracket"].confidence,
        attrs["language"].prediction,
        attrs["language"].confidence,
        processing_ms,
    )

    return AnalyzeResponse(
        contact_id=contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=processing_ms,
        audio_quality=quality,
    )


@app.websocket("/ws/analyze")
async def ws_analyze(
    websocket: WebSocket,
    format: str = "pcm_s16le",
    sample_rate: int = TARGET_SR,
) -> None:
    """Stream audio chunks over WebSocket and emit coalesced progressive updates."""
    await websocket.accept()
    contact_id = str(uuid.uuid4())
    fmt = format.strip().lower()
    sr = max(8000, min(48000, int(sample_rate)))

    buf = bytearray()
    total_received_s = 0.0
    last_eval_s = 0.0
    chunk_index = 0
    end_requested = False
    disconnected = False
    wake_eval = asyncio.Event()

    def _max_pcm_bytes() -> int:
        bps = 2 if fmt == "pcm_s16le" else 4
        return int(MAX_STREAM_SECONDS * sr * bps)

    async def _evaluate_and_send(snapshot: bytearray, snap_fmt: str, snap_sr: int, is_final: bool) -> None:
        nonlocal chunk_index
        t0 = time.perf_counter()
        duration_s = 0.0
        try:
            wave, out_sr = await asyncio.to_thread(_decode_stream_buffer, snapshot, snap_fmt, snap_sr)
            duration_s = round(float(len(wave) / out_sr), 2)
            quality, attrs = await asyncio.to_thread(_run_pipeline, wave, out_sr)
        except AudioDecodeError:
            quality = "insufficient"
            attrs = _empty_attrs()

        # Drop stale non-final result if client already requested end or disconnected
        if not is_final and (end_requested or disconnected):
            return

        chunk_index += 1
        processing_ms = int((time.perf_counter() - t0) * 1000)
        payload = StreamAnalyzeResponse(
            contact_id=contact_id,
            chunk_index=chunk_index,
            duration_s=duration_s,
            is_final=is_final,
            gender=attrs["gender"],
            age_bracket=attrs["age_bracket"],
            language=attrs["language"],
            processing_ms=processing_ms,
            audio_quality=quality,
        )
        logger.info(
            "ws contact_id=%s chunk=%d final=%s dur=%.2fs quality=%s gender=%s age=%s lang=%s ms=%d",
            contact_id,
            chunk_index,
            is_final,
            duration_s,
            quality,
            attrs["gender"].prediction,
            attrs["age_bracket"].prediction,
            attrs["language"].prediction,
            processing_ms,
        )
        if not disconnected:
            await websocket.send_json(payload.model_dump())

    async def _receiver() -> None:
        nonlocal fmt, sr, total_received_s, last_eval_s, end_requested, disconnected
        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    disconnected = True
                    wake_eval.set()
                    break

                raw_bytes = msg.get("bytes")
                if raw_bytes:
                    buf.extend(raw_bytes)
                    if fmt in {"pcm_s16le", "pcm_f32le"}:
                        bps = 2 if fmt == "pcm_s16le" else 4
                        total_received_s += len(raw_bytes) / (sr * bps)
                        max_b = _max_pcm_bytes()
                        if len(buf) > max_b:
                            del buf[: len(buf) - max_b]
                    else:
                        total_received_s += 0.5
                        if len(buf) > 5 * 1024 * 1024:
                            del buf[: len(buf) - 5 * 1024 * 1024]

                    if (
                        not end_requested
                        and total_received_s >= MIN_STREAM_SECONDS
                        and (total_received_s - last_eval_s) >= STREAM_STEP_SECONDS
                    ):
                        last_eval_s = total_received_s
                        wake_eval.set()
                    continue

                raw_text = msg.get("text")
                if raw_text:
                    try:
                        ctrl = json.loads(raw_text)
                    except json.JSONDecodeError:
                        ctrl = {}
                    ctype = str(ctrl.get("type", "")).lower()
                    if ctype == "config":
                        fmt = str(ctrl.get("format", fmt)).strip().lower()
                        sr = max(8000, min(48000, int(ctrl.get("sample_rate", sr))))
                    elif ctype == "end":
                        end_requested = True
                        wake_eval.set()
                        break
        except WebSocketDisconnect:
            disconnected = True
            wake_eval.set()

    recv_task = asyncio.create_task(_receiver())
    try:
        while True:
            await wake_eval.wait()
            wake_eval.clear()
            if disconnected:
                break
            is_final = end_requested
            snapshot = bytearray(buf)
            await _evaluate_and_send(snapshot, fmt, sr, is_final=is_final)
            if is_final:
                await websocket.close()
                break
    except WebSocketDisconnect:
        pass
    finally:
        if not recv_task.done():
            recv_task.cancel()
        await asyncio.gather(recv_task, return_exceptions=True)
        buf.clear()
        del buf
