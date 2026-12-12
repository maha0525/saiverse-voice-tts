"""Gemini TTS engine (cloud, no GPU required, Voice Design / Voice ID supported).

Google Gemini の Interactions API (``POST /v1beta/interactions``) を呼び出して
音声合成するクラウドエンジン。GPU を持たない環境でも利用できる。

特徴:
- Google AI Studio の Voice Design 等で作成したカスタムボイス ID
  (``voice_...`` / ``voicekey_...``) や、プリセット音声名 (``Kore`` 等) を
  ペルソナごとの ``gemini_voice_id`` (または ``registry.json`` の ``voice_id``)
  に指定して読み上げる。``ref_audio`` / ``ref_text`` は無視される。
- ``stream=True`` + ``response_format={"type": "audio", "mime_type": "audio/l16",
  "sample_rate": 24000}`` を使い、ヘッダなしの 16-bit signed LE PCM @ 24kHz を
  SSE チャンク単位で受け取ってそのままストリーミング再生する。
- API キーの解決優先順位:
  1. アドオン UI 設定 ``gemini_api_key``
  2. ``config/default.json`` の ``engines.gemini_tts.api_key`` (legacy)
  3. 環境変数 ``GEMINI_API_KEY`` (有償キー・優先)
  4. 環境変数 ``GEMINI_FREE_API_KEY`` (無料枠キー・上記がいずれも未設定のときのみ)
- 依存: ``httpx`` のみ (SAIVerse 本体 requirements に既存。``google-genai`` SDK
  のバージョンに依存せず REST API を直接呼ぶ)。

API リファレンス:
- POST https://generativelanguage.googleapis.com/v1beta/interactions
- https://aistudio.google.com/docs/speech-generation
- https://aistudio.google.com/docs/voice-design
"""
from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import httpx
import numpy as np

from .base import (
    SynthesisChunk,
    SynthesisResult,
    TTSEngine,
    iter_cancellable_stream,
    shutdown_httpx_response_socket,
)

LOGGER = logging.getLogger(__name__)

_API_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
_PCM_SAMPLE_RATE = 24_000
_DEFAULT_MODEL = "gemini-3.8-flash-tts"
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_MAX_RETRIES = 1
_RETRY_BASE_SLEEP = 1.5
_FLUSH_THRESHOLD_BYTES = 4800  # 50 ms @ 24kHz, 16-bit mono PCM


class GeminiTTSEngine(TTSEngine):
    name = "gemini_tts"
    supports_streaming = True

    def __init__(self, engine_config: Dict[str, Any]):
        super().__init__(engine_config)
        legacy = (engine_config or {}).get("api_key")
        self._api_key_legacy: Optional[str] = (
            str(legacy).strip() if legacy else None
        ) or None
        self._timeout = float((engine_config or {}).get("timeout", 120.0))

    # -------------------------------------------------------------- helpers

    def _resolve_api_key_with_source(self) -> Tuple[Optional[str], Optional[str]]:
        """API キーと解決元を返す。

        優先順位:
          1. addon UI param ``gemini_api_key``
          2. ``config/default.json`` の ``engines.gemini_tts.api_key``
          3. 環境変数 ``GEMINI_API_KEY`` (有償キー優先)
          4. 環境変数 ``GEMINI_FREE_API_KEY`` (無料キーは他が未設定時のみ)
        """
        try:
            from saiverse.addon_config import get_params  # type: ignore
            params = get_params("saiverse-voice-tts")
            ui_key = str(params.get("gemini_api_key") or "").strip()
            if ui_key:
                return ui_key, "addon_config"
        except Exception as exc:
            LOGGER.debug("gemini_tts: addon_config unavailable: %s", exc)
        if self._api_key_legacy:
            return self._api_key_legacy, "engine_config"
        paid_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if paid_key:
            return paid_key, "GEMINI_API_KEY"
        free_key = (os.getenv("GEMINI_FREE_API_KEY") or "").strip()
        if free_key:
            return free_key, "GEMINI_FREE_API_KEY"
        return None, None

    def _resolve_api_key(self) -> Optional[str]:
        api_key, _ = self._resolve_api_key_with_source()
        return api_key

    @staticmethod
    def _resolve_voice_id(params: Optional[Dict[str, Any]]) -> Optional[str]:
        params = params or {}
        # 優先順位: registry.json の voice_id → addon UI の gemini_voice_id → voice
        for key in ("voice_id", "gemini_voice_id", "voice"):
            v = params.get(key)
            if v is not None:
                s = str(v).strip()
                if s:
                    return s
        return None

    @staticmethod
    def _resolve_model(params: Optional[Dict[str, Any]]) -> str:
        params = params or {}
        # 優先順位: registry.json の model → addon UI の gemini_tts_model → 既定
        for key in ("model", "gemini_tts_model"):
            v = params.get(key)
            if v is not None:
                s = str(v).strip()
                if s:
                    return s
        return _DEFAULT_MODEL

    @staticmethod
    def _resolve_style(params: Optional[Dict[str, Any]]) -> Optional[str]:
        params = params or {}
        for key in ("style", "gemini_tts_style"):
            v = params.get(key)
            if v is not None:
                s = str(v).strip()
                if s:
                    return s
        return None

    @staticmethod
    def _resolve_language(params: Optional[Dict[str, Any]]) -> Optional[str]:
        params = params or {}
        v = params.get("language")
        if v is not None:
            s = str(v).strip()
            if s:
                return s
        return None

    def _build_request_body(
        self,
        text: str,
        voice_id: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        text_block: Dict[str, Any] = {
            "type": "text",
            "text": text,
        }
        style = self._resolve_style(params)
        if style:
            text_block["annotations"] = [{
                "type": "speech_metadata",
                "style": style,
            }]
        speech_entry: Dict[str, Any] = {"voice": voice_id}
        language = self._resolve_language(params)
        if language:
            speech_entry["language"] = language
        return {
            "model": self._resolve_model(params),
            "input": [{
                "type": "user_input",
                "content": [text_block],
            }],
            "response_format": {
                "type": "audio",
                "mime_type": "audio/l16",
                "sample_rate": _PCM_SAMPLE_RATE,
            },
            "generation_config": {
                "speech_config": [speech_entry],
            },
            "store": False,
            "stream": True,
        }

    @staticmethod
    def _iter_sse_payloads(lines: Iterable[str]) -> Iterator[Dict[str, Any]]:
        """SSE 行ストリームから JSON payload dict を順に yield する。"""
        data_lines: List[str] = []

        def _flush() -> Optional[Dict[str, Any]]:
            if not data_lines:
                return None
            raw = "\n".join(data_lines).strip()
            data_lines.clear()
            if not raw or raw == "[DONE]":
                return None
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                LOGGER.warning(
                    "gemini_tts: ignoring non-JSON SSE data: %s (%s)",
                    raw[:200], exc,
                )
                return None
            if isinstance(parsed, dict):
                return parsed
            return None

        for raw_line in lines:
            line = raw_line.rstrip("\r\n")
            if not line:
                payload = _flush()
                if payload is not None:
                    yield payload
                continue
            if line.startswith(":"):
                continue
            if line.startswith("data:"):
                val = line[5:]
                if val.startswith(" "):
                    val = val[1:]
                data_lines.append(val)

        payload = _flush()
        if payload is not None:
            yield payload

    def _post_streaming_pcm(
        self,
        body: Dict[str, Any],
        api_key: str,
        abort_event: Optional[threading.Event] = None,
        active_response: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Tuple[bytes, int]]:
        """Gemini Interactions API に POST し、audio delta を ``(pcm_bytes, sample_rate)`` で yield。

        429 / 5xx と音声未受信時の通信エラーは ``_MAX_RETRIES`` 回までリトライ。
        それ以外の 4xx は応答本文を読み取ってログへ残してから即座に例外を上げる。
        """
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        model = body.get("model", "")
        speech_cfg = (body.get("generation_config") or {}).get("speech_config") or []
        voice_id = speech_cfg[0].get("voice", "") if speech_cfg else ""

        attempt = 0
        yielded_any = False
        while True:
            if abort_event is not None and abort_event.is_set():
                return
            try:
                with httpx.stream(
                    "POST",
                    _API_URL,
                    json=body,
                    headers=headers,
                    timeout=self._timeout,
                ) as resp:
                    if active_response is not None:
                        active_response["resp"] = resp
                    try:
                        if abort_event is not None and abort_event.is_set():
                            return
                        if resp.status_code in _RETRYABLE_STATUS and attempt < _MAX_RETRIES:
                            LOGGER.warning(
                                "gemini_tts: HTTP %d (attempt %d), retrying",
                                resp.status_code, attempt + 1,
                            )
                            attempt += 1
                            if abort_event is not None:
                                if abort_event.wait(timeout=_RETRY_BASE_SLEEP * attempt):
                                    return
                            else:
                                time.sleep(_RETRY_BASE_SLEEP * attempt)
                            continue
                        if resp.status_code >= 400:
                            # httpx.stream の応答本文を読んでから raise しないと、
                            # 下の except で resp.text が読めず Gemini が返した
                            # エラー理由がログに残らない。
                            resp.read()
                        resp.raise_for_status()
                        for event in self._iter_sse_payloads(resp.iter_lines()):
                            if abort_event is not None and abort_event.is_set():
                                return
                            event_type = event.get("event_type")
                            if event_type == "step.delta":
                                delta = event.get("delta") or {}
                                if delta.get("type") == "audio":
                                    b64 = delta.get("data")
                                    if b64:
                                        pcm = base64.b64decode(b64)
                                        if pcm:
                                            sr_raw = delta.get("sample_rate")
                                            sr = int(sr_raw) if sr_raw else _PCM_SAMPLE_RATE
                                            yielded_any = True
                                            yield pcm, sr
                            elif event_type == "error":
                                err = event.get("error") or {}
                                code = err.get("code") or "unknown"
                                msg = err.get("message") or str(err)
                                LOGGER.error(
                                    "gemini_tts: stream error model=%s voice=%s code=%s: %s",
                                    model, voice_id, code, msg,
                                )
                                raise RuntimeError(
                                    f"gemini_tts: API stream error ({code}): {msg}"
                                )
                            elif event_type == "interaction.completed":
                                interaction = event.get("interaction") or {}
                                if interaction.get("status") == "failed":
                                    err = interaction.get("error") or "interaction failed"
                                    LOGGER.error(
                                        "gemini_tts: interaction failed model=%s voice=%s: %s",
                                        model, voice_id, err,
                                    )
                                    raise RuntimeError(
                                        f"gemini_tts: interaction failed: {err}"
                                    )
                    finally:
                        if active_response is not None and active_response.get("resp") is resp:
                            active_response["resp"] = None
                return
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                detail = ""
                try:
                    detail = exc.response.text[:500]
                except Exception as read_exc:  # pragma: no cover
                    detail = f"(response body unavailable: {read_exc})"
                LOGGER.error(
                    "gemini_tts: API error HTTP %d model=%s voice=%s: %s",
                    status, model, voice_id, detail,
                )
                raise
            except httpx.HTTPError as exc:
                if abort_event is not None and abort_event.is_set():
                    return
                if not yielded_any and attempt < _MAX_RETRIES:
                    LOGGER.warning(
                        "gemini_tts: network error %s (attempt %d), retrying",
                        exc, attempt + 1,
                    )
                    attempt += 1
                    if abort_event is not None:
                        if abort_event.wait(timeout=_RETRY_BASE_SLEEP * attempt):
                            return
                    else:
                        time.sleep(_RETRY_BASE_SLEEP * attempt)
                    continue
                LOGGER.error("gemini_tts: network error: %s", exc)
                raise

    @staticmethod
    def _pcm_bytes_to_audio_np(pcm: bytes) -> np.ndarray:
        if not pcm:
            return np.zeros(0, dtype=np.float32)
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

    # -------------------------------------------------------------- public

    def synthesize(
        self,
        text: str,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        abort_event: Optional[threading.Event] = None,
    ) -> SynthesisResult:
        chunks: List[np.ndarray] = []
        sample_rate = _PCM_SAMPLE_RATE
        for chunk in self.synthesize_stream(
            text, ref_audio, ref_text, params, abort_event=abort_event,
        ):
            sample_rate = chunk.sample_rate
            chunks.append(chunk.audio)
        if abort_event is not None and abort_event.is_set():
            return None  # type: ignore[return-value]
        if not chunks:
            audio = np.zeros(0, dtype=np.float32)
        else:
            audio = np.concatenate(chunks)
        duration_ms = int(len(audio) / sample_rate * 1000) if audio.size else 0
        return SynthesisResult(
            audio=audio,
            sample_rate=sample_rate,
            duration_ms=duration_ms,
        )

    def synthesize_stream(
        self,
        text: str,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        abort_event: Optional[threading.Event] = None,
    ) -> Iterator[SynthesisChunk]:
        if abort_event is not None and abort_event.is_set():
            return
        if ref_audio:
            LOGGER.debug(
                "gemini_tts: ref_audio is ignored (Voice ID / prebuilt voice only)."
            )
        api_key, key_source = self._resolve_api_key_with_source()
        if not api_key:
            raise RuntimeError(
                "gemini_tts: API key not configured. Set addon param "
                "'gemini_api_key' or environment variable 'GEMINI_API_KEY' "
                "(fallback: 'GEMINI_FREE_API_KEY')."
            )
        if key_source == "GEMINI_FREE_API_KEY":
            LOGGER.info(
                "gemini_tts: using GEMINI_FREE_API_KEY because GEMINI_API_KEY "
                "is not set (free tier has a strict daily TTS quota)."
            )
        voice_id = self._resolve_voice_id(params)
        if not voice_id:
            raise RuntimeError(
                "gemini_tts: voice_id not configured for this persona. "
                "Set 'gemini_voice_id' on the persona's addon settings "
                "(e.g. a Voice Design ID like 'voice_...' or a prebuilt voice like 'Kore')."
            )
        body = self._build_request_body(text, voice_id, params)
        LOGGER.debug(
            "gemini_tts: synthesize model=%s voice=%s key_source=%s len=%d",
            body["model"], voice_id, key_source, len(text),
        )
        # 50 ms ぶん (4800 byte) でバッファリングしてから yield。
        # int16 PCM は 2 byte 境界に揃える必要があるため、端数 1 byte は次回へ持ち越す。
        buf = bytearray()
        current_sr = _PCM_SAMPLE_RATE
        active_response: Dict[str, Any] = {"resp": None}

        def _make_raw_iter() -> Iterator[Tuple[bytes, int]]:
            return self._post_streaming_pcm(
                body,
                api_key,
                abort_event=abort_event,
                active_response=active_response,
            )

        def _on_abort() -> None:
            resp = active_response.get("resp")
            if resp is not None:
                shutdown_httpx_response_socket(resp)

        for raw, sr in iter_cancellable_stream(
            _make_raw_iter,
            abort_event,
            on_abort=_on_abort,
            thread_name="voice-tts-gemini-reader",
        ):
            if buf and sr != current_sr:
                emit_len = len(buf) - (len(buf) % 2)
                if emit_len > 0:
                    audio = self._pcm_bytes_to_audio_np(bytes(buf[:emit_len]))
                    yield SynthesisChunk(audio=audio, sample_rate=current_sr)
                buf.clear()
            current_sr = sr
            buf.extend(raw)
            if len(buf) >= _FLUSH_THRESHOLD_BYTES:
                emit_len = len(buf) - (len(buf) % 2)
                if emit_len > 0:
                    audio = self._pcm_bytes_to_audio_np(bytes(buf[:emit_len]))
                    del buf[:emit_len]
                    yield SynthesisChunk(audio=audio, sample_rate=current_sr)
        if abort_event is not None and abort_event.is_set():
            return
        if buf:
            emit_len = len(buf) - (len(buf) % 2)
            if emit_len > 0:
                audio = self._pcm_bytes_to_audio_np(bytes(buf[:emit_len]))
                yield SynthesisChunk(audio=audio, sample_rate=current_sr)
