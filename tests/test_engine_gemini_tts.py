"""Tests for GeminiTTSEngine.

httpx.stream をモックして:
- リクエスト body の構築 (model / input / speech_metadata / response_format / speech_config / store / stream)
- voice_id とモデルの解決優先順位、manifest の既定値一致
- API key 解決優先順位: addon UI > config > GEMINI_API_KEY (有償) > GEMINI_FREE_API_KEY (無料)
- GEMINI_API_KEY が空文字 / 空白のみなら GEMINI_FREE_API_KEY へフォールバック
- SSE ストリーミングの base64 PCM デコード、奇数 byte 境界跨ぎ、複数行 data、EOF フラッシュ
- SSE 内の error / failed ステータス検出
- 4xx はリトライせず応答本文をログ出力、429 / 5xx は 1 回リトライ
- 音声送出後の通信エラーは重複再生防止のためリトライしない
- create_engine("gemini_tts") と profiles.get_profile() 連携

を検証する。実 API は叩かない。
"""
from __future__ import annotations

import base64
import json
import os
import sys
import types
import unittest
from pathlib import Path
from typing import Iterator, List
from unittest.mock import patch

import httpx
import numpy as np

_PACK_ROOT = Path(__file__).resolve().parent.parent
if str(_PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACK_ROOT))


def _import_engine():
    import importlib
    if "tools.speak.engine.gemini_tts" in sys.modules:
        del sys.modules["tools.speak.engine.gemini_tts"]
    return importlib.import_module("tools.speak.engine.gemini_tts")


def _install_fake_addon_config(get_params_func) -> None:
    pkg = sys.modules.get("saiverse") or types.ModuleType("saiverse")
    sys.modules["saiverse"] = pkg
    fake = types.ModuleType("saiverse.addon_config")
    fake.get_params = get_params_func  # type: ignore[attr-defined]
    sys.modules["saiverse.addon_config"] = fake


def _uninstall_fake_addon_config() -> None:
    sys.modules.pop("saiverse.addon_config", None)


def _make_pcm_bytes(num_samples: int = 1200, sample_value: int = 100) -> bytes:
    return np.full(num_samples, sample_value, dtype=np.int16).tobytes()


def _sse_event(event_name: str, payload: dict) -> List[str]:
    return [
        f"event: {event_name}",
        f"data: {json.dumps(payload)}",
        "",
    ]


def _audio_delta_sse(pcm: bytes, sample_rate: int | None = None) -> List[str]:
    delta = {
        "type": "audio",
        "mime_type": "audio/l16",
        "data": base64.b64encode(pcm).decode("ascii"),
    }
    if sample_rate is not None:
        delta["sample_rate"] = sample_rate
    return _sse_event(
        "step.delta",
        {"index": 0, "delta": delta, "event_type": "step.delta"},
    )


class _FakeSSEResponse:
    """httpx.stream の応答の代わり。本物と同じく ``read()`` まで本文は未読。"""

    def __init__(self, status_code: int, lines: List[str], text: str = ""):
        self.status_code = status_code
        self._lines = lines
        self._text = text
        self._read = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        self._read = True
        return self._text.encode("utf-8")

    def raise_for_status(self):
        if self.status_code >= 400:
            req = httpx.Request(
                "POST",
                "https://generativelanguage.googleapis.com/v1beta/interactions",
            )
            if self._read:
                resp = httpx.Response(self.status_code, request=req, text=self._text)
            else:
                resp = httpx.Response(
                    self.status_code,
                    request=req,
                    stream=httpx.ByteStream(self._text.encode("utf-8")),
                )
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=req, response=resp,
            )

    def iter_lines(self) -> Iterator[str]:
        yield from self._lines


class GeminiTTSRequestBuildTests(unittest.TestCase):
    def setUp(self):
        self.mod = _import_engine()
        self.eng = self.mod.GeminiTTSEngine({})

    def test_voice_id_priority(self):
        self.assertEqual(
            self.eng._resolve_voice_id(
                {"voice_id": "voice_a", "gemini_voice_id": "voice_b", "voice": "Kore"}
            ),
            "voice_a",
        )
        self.assertEqual(
            self.eng._resolve_voice_id(
                {"gemini_voice_id": "  voice_b  ", "voice": "Kore"}
            ),
            "voice_b",
        )
        self.assertEqual(
            self.eng._resolve_voice_id({"voice": "Kore"}),
            "Kore",
        )

    def test_voice_id_none_when_missing_or_blank(self):
        self.assertIsNone(self.eng._resolve_voice_id({}))
        self.assertIsNone(self.eng._resolve_voice_id(None))
        self.assertIsNone(self.eng._resolve_voice_id({"gemini_voice_id": "   "}))

    def test_model_resolution_priority(self):
        self.assertEqual(self.eng._resolve_model(None), "gemini-3.8-flash-tts")
        self.assertEqual(
            self.eng._resolve_model({"gemini_tts_model": "gemini-3.8-flash-lite-tts"}),
            "gemini-3.8-flash-lite-tts",
        )
        self.assertEqual(
            self.eng._resolve_model({
                "model": "gemini-3.8-flash-tts",
                "gemini_tts_model": "gemini-3.8-flash-lite-tts",
            }),
            "gemini-3.8-flash-tts",
        )
        self.assertEqual(
            self.eng._resolve_model({"gemini_tts_model": "   "}),
            "gemini-3.8-flash-tts",
        )

    def test_default_request_body(self):
        body = self.eng._build_request_body("こんにちは", "voice_abc123", None)
        self.assertEqual(body["model"], "gemini-3.8-flash-tts")
        self.assertEqual(
            body["input"],
            [{
                "type": "user_input",
                "content": [{"type": "text", "text": "こんにちは"}],
            }],
        )
        self.assertEqual(
            body["response_format"],
            {"type": "audio", "mime_type": "audio/l16", "sample_rate": 24_000},
        )
        self.assertEqual(
            body["generation_config"],
            {"speech_config": [{"voice": "voice_abc123"}]},
        )
        self.assertIs(body["store"], False)
        self.assertIs(body["stream"], True)

    def test_optional_style_and_language_included_when_set(self):
        body = self.eng._build_request_body(
            "おはよう！",
            "voice_abc123",
            {"style": "cheerful", "language": "ja-JP"},
        )
        content = body["input"][0]["content"][0]
        self.assertEqual(
            content["annotations"],
            [{"type": "speech_metadata", "style": "cheerful"}],
        )
        self.assertEqual(
            body["generation_config"]["speech_config"],
            [{"voice": "voice_abc123", "language": "ja-JP"}],
        )

    def test_manifest_entries_match_engine(self):
        manifest = json.loads((_PACK_ROOT / "addon.json").read_text(encoding="utf-8"))
        schema = {p["key"]: p for p in manifest["params_schema"]}
        self.assertIn("gemini_tts", schema["engine"]["options"])
        self.assertEqual(schema["gemini_tts_model"]["default"], self.mod._DEFAULT_MODEL)
        self.assertIn(self.mod._DEFAULT_MODEL, schema["gemini_tts_model"]["options"])
        self.assertTrue(schema["gemini_tts_model"]["persona_configurable"])
        self.assertTrue(schema["gemini_voice_id"]["persona_configurable"])
        self.assertFalse(schema["gemini_api_key"]["persona_configurable"])
        self.assertEqual(schema["gemini_api_key"]["type"], "password")


class GeminiTTSApiKeyTests(unittest.TestCase):
    def setUp(self):
        self.mod = _import_engine()
        self._orig_paid = os.environ.pop("GEMINI_API_KEY", None)
        self._orig_free = os.environ.pop("GEMINI_FREE_API_KEY", None)

    def tearDown(self):
        _uninstall_fake_addon_config()
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("GEMINI_FREE_API_KEY", None)
        if self._orig_paid is not None:
            os.environ["GEMINI_API_KEY"] = self._orig_paid
        if self._orig_free is not None:
            os.environ["GEMINI_FREE_API_KEY"] = self._orig_free

    def test_addon_ui_key_wins_over_all(self):
        _install_fake_addon_config(
            lambda addon, persona_id=None: {"gemini_api_key": "ui-key"}
        )
        os.environ["GEMINI_API_KEY"] = "paid-env-key"
        os.environ["GEMINI_FREE_API_KEY"] = "free-env-key"
        eng = self.mod.GeminiTTSEngine({"api_key": "config-key"})
        self.assertEqual(eng._resolve_api_key_with_source(), ("ui-key", "addon_config"))

    def test_config_key_wins_over_env(self):
        _install_fake_addon_config(
            lambda addon, persona_id=None: {"gemini_api_key": ""}
        )
        os.environ["GEMINI_API_KEY"] = "paid-env-key"
        os.environ["GEMINI_FREE_API_KEY"] = "free-env-key"
        eng = self.mod.GeminiTTSEngine({"api_key": "config-key"})
        self.assertEqual(
            eng._resolve_api_key_with_source(), ("config-key", "engine_config")
        )

    def test_paid_env_key_wins_over_free_env_key(self):
        _install_fake_addon_config(lambda addon, persona_id=None: {})
        os.environ["GEMINI_API_KEY"] = "paid-env-key"
        os.environ["GEMINI_FREE_API_KEY"] = "free-env-key"
        eng = self.mod.GeminiTTSEngine({})
        self.assertEqual(
            eng._resolve_api_key_with_source(), ("paid-env-key", "GEMINI_API_KEY")
        )

    def test_free_env_key_used_only_when_paid_key_unset_or_blank(self):
        _install_fake_addon_config(lambda addon, persona_id=None: {})
        os.environ["GEMINI_API_KEY"] = "   "
        os.environ["GEMINI_FREE_API_KEY"] = "free-env-key"
        eng = self.mod.GeminiTTSEngine({})
        self.assertEqual(
            eng._resolve_api_key_with_source(), ("free-env-key", "GEMINI_FREE_API_KEY")
        )

    def test_no_key_returns_none(self):
        _install_fake_addon_config(lambda addon, persona_id=None: {})
        eng = self.mod.GeminiTTSEngine({})
        self.assertEqual(eng._resolve_api_key_with_source(), (None, None))
        self.assertIsNone(eng._resolve_api_key())


class GeminiTTSSynthesizeTests(unittest.TestCase):
    def setUp(self):
        self.mod = _import_engine()
        self._orig_paid = os.environ.pop("GEMINI_API_KEY", None)
        self._orig_free = os.environ.pop("GEMINI_FREE_API_KEY", None)
        _install_fake_addon_config(lambda addon, persona_id=None: {})
        os.environ["GEMINI_API_KEY"] = "paid-test-key"

    def tearDown(self):
        _uninstall_fake_addon_config()
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("GEMINI_FREE_API_KEY", None)
        if self._orig_paid is not None:
            os.environ["GEMINI_API_KEY"] = self._orig_paid
        if self._orig_free is not None:
            os.environ["GEMINI_FREE_API_KEY"] = self._orig_free

    def test_synthesize_aggregates_sse_audio_chunks(self):
        lines = (
            _sse_event("interaction.created", {"event_type": "interaction.created", "interaction": {"id": "int_1"}})
            + _sse_event("step.start", {"event_type": "step.start", "index": 0, "step": {"type": "model_output"}})
            + _audio_delta_sse(_make_pcm_bytes(1200, 100))
            + _audio_delta_sse(_make_pcm_bytes(1200, 200))
            + _sse_event("step.stop", {"event_type": "step.stop", "index": 0})
            + _sse_event(
                "interaction.completed",
                {"event_type": "interaction.completed", "interaction": {"id": "int_1", "status": "completed"}},
            )
        )
        fake_resp = _FakeSSEResponse(200, lines)
        eng = self.mod.GeminiTTSEngine({})
        with patch("httpx.stream", return_value=fake_resp) as mock_stream:
            result = eng.synthesize("おはよう", params={"gemini_voice_id": "voice_xyz"})

        call_kwargs = mock_stream.call_args.kwargs
        self.assertEqual(call_kwargs["headers"]["x-goog-api-key"], "paid-test-key")
        self.assertEqual(
            call_kwargs["json"]["generation_config"]["speech_config"],
            [{"voice": "voice_xyz"}],
        )
        self.assertEqual(result.sample_rate, 24_000)
        self.assertEqual(result.audio.shape[0], 2400)
        self.assertEqual(result.duration_ms, 100)

    def test_odd_byte_pcm_boundary_across_sse_events(self):
        # 2400 samples = 4800 bytes を 4799 + 1 byte に割って送っても壊れないこと
        full_pcm = _make_pcm_bytes(2400, 321)
        part1 = full_pcm[:4799]
        part2 = full_pcm[4799:]
        lines = _audio_delta_sse(part1) + _audio_delta_sse(part2)
        fake_resp = _FakeSSEResponse(200, lines)
        eng = self.mod.GeminiTTSEngine({})
        with patch("httpx.stream", return_value=fake_resp):
            chunks = list(eng.synthesize_stream("テスト", params={"voice_id": "voice_1"}))
        combined = np.concatenate([c.audio for c in chunks])
        expected = np.frombuffer(full_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        np.testing.assert_allclose(combined, expected)

    def test_sse_multiline_data_and_eof_flush(self):
        pcm = _make_pcm_bytes(100, 50)
        b64 = base64.b64encode(pcm).decode("ascii")
        lines = [
            ": keepalive comment",
            "event: step.delta",
            'data: {"event_type": "step.delta",',
            f'data: "delta": {{"type": "audio", "data": "{b64}"}}}}',
            # 末尾の空行なしで EOF
        ]
        fake_resp = _FakeSSEResponse(200, lines)
        eng = self.mod.GeminiTTSEngine({})
        with patch("httpx.stream", return_value=fake_resp):
            result = eng.synthesize("テスト", params={"voice_id": "Kore"})
        self.assertEqual(result.audio.shape[0], 100)

    def test_free_key_fallback_logs_notice_and_uses_free_key(self):
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ["GEMINI_FREE_API_KEY"] = "free-only-key"
        fake_resp = _FakeSSEResponse(200, _audio_delta_sse(_make_pcm_bytes(100)))
        eng = self.mod.GeminiTTSEngine({})
        with patch("httpx.stream", return_value=fake_resp) as mock_stream:
            with self.assertLogs(self.mod.LOGGER, level="INFO") as logs:
                eng.synthesize("テスト", params={"gemini_voice_id": "voice_free"})
        self.assertEqual(
            mock_stream.call_args.kwargs["headers"]["x-goog-api-key"],
            "free-only-key",
        )
        self.assertTrue(any("GEMINI_FREE_API_KEY" in line for line in logs.output))

    def test_no_voice_id_raises(self):
        eng = self.mod.GeminiTTSEngine({})
        with self.assertRaises(RuntimeError) as ctx:
            list(eng.synthesize_stream("hi", params={}))
        self.assertIn("voice_id", str(ctx.exception))

    def test_no_api_key_raises(self):
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("GEMINI_FREE_API_KEY", None)
        eng = self.mod.GeminiTTSEngine({})
        with self.assertRaises(RuntimeError) as ctx:
            list(eng.synthesize_stream("hi", params={"gemini_voice_id": "voice_1"}))
        self.assertIn("API key not configured", str(ctx.exception))

    def test_4xx_does_not_retry_and_logs_reason(self):
        reason = '{"error":{"code":404,"message":"Voice voice_missing not found"}}'
        fake_resp = _FakeSSEResponse(404, [], text=reason)
        eng = self.mod.GeminiTTSEngine({})
        with patch("httpx.stream", return_value=fake_resp) as mock_stream:
            with self.assertLogs(self.mod.LOGGER, level="ERROR") as logs:
                with self.assertRaises(httpx.HTTPStatusError):
                    list(eng.synthesize_stream("hi", params={"voice_id": "voice_missing"}))
        self.assertEqual(mock_stream.call_count, 1)
        self.assertTrue(any("voice_missing" in line for line in logs.output))

    def test_429_and_5xx_retry_once(self):
        first = _FakeSSEResponse(429, [], text="rate limited")
        second = _FakeSSEResponse(200, _audio_delta_sse(_make_pcm_bytes(100)))
        eng = self.mod.GeminiTTSEngine({})
        with patch("httpx.stream", side_effect=[first, second]) as mock_stream:
            with patch("time.sleep"):
                chunks = list(eng.synthesize_stream("hi", params={"voice_id": "voice_1"}))
        self.assertEqual(mock_stream.call_count, 2)
        self.assertEqual(len(chunks), 1)

    def test_sse_error_event_raises(self):
        lines = _sse_event(
            "error",
            {
                "event_type": "error",
                "error": {"code": "invalid_argument", "message": "Invalid voice ID"},
            },
        )
        fake_resp = _FakeSSEResponse(200, lines)
        eng = self.mod.GeminiTTSEngine({})
        with patch("httpx.stream", return_value=fake_resp):
            with self.assertRaises(RuntimeError) as ctx:
                list(eng.synthesize_stream("hi", params={"voice_id": "bad"}))
        self.assertIn("Invalid voice ID", str(ctx.exception))

    def test_interaction_completed_failed_raises(self):
        lines = _sse_event(
            "interaction.completed",
            {
                "event_type": "interaction.completed",
                "interaction": {"status": "failed", "error": "safety blocked"},
            },
        )
        fake_resp = _FakeSSEResponse(200, lines)
        eng = self.mod.GeminiTTSEngine({})
        with patch("httpx.stream", return_value=fake_resp):
            with self.assertRaises(RuntimeError) as ctx:
                list(eng.synthesize_stream("hi", params={"voice_id": "voice_1"}))
        self.assertIn("safety blocked", str(ctx.exception))

    def test_mid_stream_network_error_does_not_retry(self):
        class _DropMidStreamResponse(_FakeSSEResponse):
            def iter_lines(self) -> Iterator[str]:
                yield from _audio_delta_sse(_make_pcm_bytes(2400))
                raise httpx.ReadError("connection reset")

        eng = self.mod.GeminiTTSEngine({})
        with patch("httpx.stream", return_value=_DropMidStreamResponse(200, [])) as mock_stream:
            with self.assertRaises(httpx.ReadError):
                list(eng.synthesize_stream("hi", params={"voice_id": "voice_1"}))
        self.assertEqual(mock_stream.call_count, 1)


class GeminiTTSWiringTests(unittest.TestCase):
    def tearDown(self):
        _uninstall_fake_addon_config()

    def test_create_engine_returns_gemini_tts(self):
        from tools.speak.engine import create_engine
        from tools.speak.engine.gemini_tts import GeminiTTSEngine

        eng = create_engine("gemini_tts", {})
        self.assertIsInstance(eng, GeminiTTSEngine)

    def test_profile_recognizes_gemini_tts_without_ref_audio_and_excludes_api_key(self):
        from tools.speak import profiles

        _install_fake_addon_config(
            lambda addon, persona_id=None: {
                "engine": "gemini_tts",
                "gemini_voice_id": "voice_design_01",
                "gemini_tts_model": "gemini-3.8-flash-lite-tts",
                "gemini_api_key": "secret-should-not-leak",
                "ref_audio": None,
            }
        )
        profile = profiles.get_profile("persona_a")
        self.assertIsNotNone(profile)
        assert profile is not None
        self.assertEqual(profile["engine"], "gemini_tts")
        self.assertIsNone(profile["ref_audio"])
        self.assertEqual(profile["params"]["gemini_voice_id"], "voice_design_01")
        self.assertEqual(
            profile["params"]["gemini_tts_model"], "gemini-3.8-flash-lite-tts"
        )
        self.assertNotIn("gemini_api_key", profile["params"])


if __name__ == "__main__":
    unittest.main()
