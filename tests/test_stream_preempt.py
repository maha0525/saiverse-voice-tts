"""Tests for phase stream preemption (commentary -> final_answer) in saiverse-voice-tts.

Covers Entry-Gate acceptance criteria:
  - Idle _MessageState teardown on worker thread (no commentary audio leakage / reuse)
  - Cooperative abort_event wakeup during flow-control wait & generator .close()
  - Stale generation job skipping (streaming & non-streaming)
  - Non-streaming preempt flag propagation & leak-free cleanup on all terminal paths
  - speak_hook guard ordering (_enabled / claim_message_voice / auto_speak before reset)
  - audio_stream version mismatch rejection (?v=OLD -> 404) & lameenc lock safety
  - regenerate_audio DB fallback preferring final_answer from output_phases
  - addon.json stop_audio client_action contract (requires_active_tab=False)
"""
from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
import types
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi import HTTPException

_PACK_ROOT = Path(__file__).resolve().parent.parent
if str(_PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACK_ROOT))

from tools.speak import audio_stream, playback_worker  # noqa: E402


def _make_fake_host_modules(events: list, metadata_writes: list):
    addon_events = types.ModuleType("saiverse.addon_events")

    def emit_addon_event(**kwargs):
        events.append(kwargs)

    addon_events.emit_addon_event = emit_addon_event

    addon_metadata = types.ModuleType("saiverse.addon_metadata")

    def set_metadata(**kwargs):
        metadata_writes.append(kwargs)

    addon_metadata.set_metadata = set_metadata
    return {
        "saiverse.addon_events": addon_events,
        "saiverse.addon_metadata": addon_metadata,
    }


def _make_setup(engine, *, streaming: bool = True):
    return playback_worker._SynthesisSetup(
        profile={"engine": "fake"},
        cfg={},
        effective={
            "_enabled": True,
            "auto_speak": True,
            "streaming": streaming,
            "server_side_playback": False,
        },
        engine_name="fake",
        engine=engine,
        params={},
        ref_audio=None,
        ref_text=None,
    )


class _FakeStreamEngine:
    supports_streaming = True

    def __init__(self, chunks_by_text: dict[str, list[tuple[np.ndarray, int]]]):
        self._chunks_by_text = chunks_by_text
        self.stream_calls: list[str] = []
        self.sync_calls: list[str] = []
        self.closed_generators = 0

    def synthesize_stream(self, text, **_kwargs):
        self.stream_calls.append(text)
        chunks = self._chunks_by_text.get(text, [])
        try:
            for arr, sr in chunks:
                yield SimpleNamespace(audio=arr, sample_rate=sr)
        finally:
            self.closed_generators += 1

    def synthesize(self, text, **_kwargs):
        self.sync_calls.append(text)
        arr, sr = self._chunks_by_text.get(text, [(np.zeros(400, dtype=np.float32), 16000)])[0]
        return SimpleNamespace(audio=arr, sample_rate=sr, duration_ms=int(len(arr) / sr * 1000))


def test_idle_commentary_state_reset_and_final_answer_only_wav(tmp_path):
    events: list = []
    meta: list = []
    host_mods = _make_fake_host_modules(events, meta)

    commentary_audio = np.full(1600, 0.2, dtype=np.float32)  # 100ms @ 16kHz
    final_audio = np.full(3200, 0.5, dtype=np.float32)       # 200ms @ 16kHz
    engine = _FakeStreamEngine({
        "考えるね。": [(commentary_audio, 16000)],
        "答えだよ！": [(final_audio, 16000)],
    })

    worker = playback_worker._TTSWorker()
    with patch.dict(sys.modules, host_mods), \
         patch.object(worker, "_prepare_synthesis", return_value=_make_setup(engine, streaming=True)), \
         patch.object(worker, "_apply_pronunciation", side_effect=lambda t, *_: t), \
         patch.object(playback_worker, "_out_dir", return_value=tmp_path):
        try:
            # 1. Commentary sub_seq=1 completes and worker becomes idle with open _MessageState
            j_comm = worker.enqueue("考えるね。", "p1", message_id="msg-idle-1", pulse_id="pulse-1", sub_seq=1, is_final=False)
            worker._queue.join()
            assert "msg-idle-1" in worker._message_states
            assert audio_stream.has_stream("msg-idle-1", version=j_comm)

            # 2. Phase switches -> reset_message_stream
            new_gen = worker.reset_message_stream("msg-idle-1", pulse_id="pulse-1")
            assert new_gen == 1
            worker._queue.join()
            # Idle state was torn down cleanly on worker thread AND old stream discarded (404 for ?v=OLD)
            assert "msg-idle-1" not in worker._message_states
            assert audio_stream.has_stream("msg-idle-1", version=j_comm) is False

            # 3. Final answer arrives and finishes
            j_final = worker.enqueue("答えだよ！", "p1", message_id="msg-idle-1", pulse_id="pulse-1", sub_seq=2, is_final=False)
            worker.enqueue("", "p1", message_id="msg-idle-1", pulse_id="pulse-1", sub_seq=3, is_final=True)
            worker._queue.join()
        finally:
            worker.shutdown()
            audio_stream.discard_stream("msg-idle-1")
            audio_stream.discard_pcm_stream("msg-idle-1")

    # Verify event sequence: commentary audio_ready -> audio_preempt -> final audio_ready(preempt=True) -> audio_completed
    ev_names = [e["event"] for e in events]
    assert ev_names == ["audio_ready", "audio_preempt", "audio_ready", "audio_completed"]
    assert events[0]["data"].get("preempt") is None
    assert events[0]["data"]["audio_stream_url"].endswith(f"?v={j_comm}")
    assert events[2]["data"]["preempt"] is True
    assert events[2]["data"]["audio_stream_url"].endswith(f"?v={j_final}")
    assert j_final != j_comm

    # Saved wav contains ONLY final_answer (3200 frames, NOT 1600 + 3200!)
    saved_wav = tmp_path / f"{j_final}.wav"
    assert saved_wav.exists()
    with wave.open(str(saved_wav), "rb") as wf:
        assert wf.getnframes() == len(final_audio)
    # Preempt state must not leak after completion
    assert "msg-idle-1" not in worker._preempt_next_gen
    assert engine.sync_calls == []


def test_flow_control_wait_wakes_immediately_on_reset_and_closes_generator(tmp_path):
    events: list = []
    meta: list = []
    host_mods = _make_fake_host_modules(events, meta)

    first_chunk_sent = threading.Event()
    # 10 seconds of audio at 16kHz -> triggers flow-control wait (> 8s high water mark) on chunk 2!
    big_chunk = np.zeros(16000 * 10, dtype=np.float32)

    class _SlowFlowEngine:
        supports_streaming = True
        closed = False
        sync_called = False

        def synthesize_stream(self, text, **_kwargs):
            try:
                yield SimpleNamespace(audio=big_chunk, sample_rate=16000)
                first_chunk_sent.set()
                yield SimpleNamespace(audio=big_chunk, sample_rate=16000)
            finally:
                self.closed = True

        def synthesize(self, text, **_kwargs):
            self.sync_called = True
            raise AssertionError("must not fall back to non-streaming when aborted")

    engine = _SlowFlowEngine()
    worker = playback_worker._TTSWorker()
    with patch.dict(sys.modules, host_mods), \
         patch.object(worker, "_prepare_synthesis", return_value=_make_setup(engine, streaming=True)), \
         patch.object(worker, "_apply_pronunciation", side_effect=lambda t, *_: t), \
         patch.object(playback_worker, "_out_dir", return_value=tmp_path):
        try:
            worker.enqueue("長い独り言だよ。", "p1", message_id="msg-flow-1", pulse_id="pulse-1", sub_seq=1, is_final=False)
            assert first_chunk_sent.wait(timeout=3.0)
            # Give worker a brief moment to enter flow control wait
            time.sleep(0.05)
            t0 = time.monotonic()
            worker.reset_message_stream("msg-flow-1", pulse_id="pulse-1")
            worker._queue.join()
            elapsed = time.monotonic() - t0
        finally:
            worker.shutdown()
            audio_stream.discard_stream("msg-flow-1")
            audio_stream.discard_pcm_stream("msg-flow-1")

    # Flow control would have slept ~7s; abort_event.wait must wake almost immediately
    assert elapsed < 2.0
    assert engine.closed is True
    assert engine.sync_called is False
    assert all(e["event"] != "audio_unavailable" for e in events)
    assert "msg-flow-1" not in worker._message_states


def test_non_streaming_preempt_flag_and_terminal_cleanup(tmp_path):
    events: list = []
    meta: list = []
    host_mods = _make_fake_host_modules(events, meta)

    engine = _FakeStreamEngine({
        "最終回答だよ。": [(np.full(1600, 0.3, dtype=np.float32), 16000)],
        "再生成だよ。": [(np.full(1600, 0.3, dtype=np.float32), 16000)],
    })
    engine.supports_streaming = False

    worker = playback_worker._TTSWorker()
    with patch.dict(sys.modules, host_mods), \
         patch.object(worker, "_prepare_synthesis", return_value=_make_setup(engine, streaming=False)), \
         patch.object(worker, "_apply_pronunciation", side_effect=lambda t, *_: t), \
         patch.object(playback_worker, "_out_dir", return_value=tmp_path):
        try:
            worker.reset_message_stream("msg-ns-1", pulse_id="pulse-1")
            worker.enqueue("最終回答だよ。", "p1", message_id="msg-ns-1", pulse_id="pulse-1", sub_seq=2, is_final=True)
            worker._queue.join()
            # Subsequent manual regenerate must NOT inherit preempt=True
            worker.enqueue("再生成だよ。", "p1", message_id="msg-ns-1")
            worker._queue.join()
        finally:
            worker.shutdown()

    ready_events = [e for e in events if e["event"] == "audio_ready"]
    assert len(ready_events) == 2
    assert ready_events[0]["data"].get("preempt") is True
    assert "preempt" not in ready_events[1]["data"]
    assert "msg-ns-1" not in worker._preempt_next_gen


def test_empty_final_answer_finalize_clears_preempt_state(tmp_path):
    events: list = []
    meta: list = []
    host_mods = _make_fake_host_modules(events, meta)

    worker = playback_worker._TTSWorker()
    with patch.dict(sys.modules, host_mods), \
         patch.object(playback_worker, "_out_dir", return_value=tmp_path):
        try:
            worker.reset_message_stream("msg-empty-1", pulse_id="pulse-1")
            worker.enqueue("", "p1", message_id="msg-empty-1", pulse_id="pulse-1", sub_seq=2, is_final=True)
            worker._queue.join()
        finally:
            worker.shutdown()

    assert any(e["event"] == "audio_unavailable" for e in events)
    assert "msg-empty-1" not in worker._preempt_next_gen


def test_audio_stream_version_mismatch_rejects_stale_subscriber():
    msg_id = "msg-ver-1"
    try:
        audio_stream.open_stream(msg_id, 16000, version="v-commentary")
        assert audio_stream.has_stream(msg_id, version="v-commentary") is True
        audio_stream.close_stream(msg_id)

        audio_stream.open_stream(msg_id, 16000, version="v-final")
        assert audio_stream.has_stream(msg_id, version="v-commentary") is False
        assert audio_stream.subscribe(msg_id, version="v-commentary") is None
        assert audio_stream.has_stream(msg_id, version="v-final") is True
        q = audio_stream.subscribe(msg_id, version="v-final")
        assert q is not None

        # Replacing an unclosed placeholder with a mismatched version sends _SENTINEL to old subscribers
        placeholder_msg = "msg-ver-placeholder"
        try:
            stale_q = audio_stream.subscribe(placeholder_msg, version="v-old")
            assert stale_q is not None
            audio_stream.open_stream(placeholder_msg, 16000, version="v-new")
            assert stale_q.get_nowait() is None
        finally:
            audio_stream.discard_stream(placeholder_msg)
    finally:
        audio_stream.discard_stream(msg_id)


def test_speak_hook_respects_enabled_vessel_and_auto_speak_before_reset():
    fake_pw = types.ModuleType("tools._loaded.speak.playback_worker")
    reset_calls: list = []
    enqueue_calls: list = []
    no_audio_calls: list = []

    state = {"enabled": True, "claimed": False, "auto_speak": True}
    fake_pw.get_effective_params = lambda pid: {
        "_enabled": state["enabled"],
        "auto_speak": state["auto_speak"],
    }
    fake_pw.claim_message_voice = lambda *a, **k: state["claimed"]
    fake_pw.reset_tts_stream = lambda msg_id, pulse_id=None: reset_calls.append((msg_id, pulse_id))
    fake_pw.enqueue_tts = lambda *a, **k: enqueue_calls.append((a, k)) or "job-1"
    fake_pw.notify_no_audio = lambda *a, **k: no_audio_calls.append((a, k))

    fake_cleaner = types.ModuleType("tools._loaded.speak.text_cleaner")
    fake_cleaner.clean_text_for_tts = lambda t: t

    with patch.dict(sys.modules, {
        "tools._loaded.speak.playback_worker": fake_pw,
        "tools._loaded.speak.text_cleaner": fake_cleaner,
    }):
        sys.modules.pop("speak_hook", None)
        import speak_hook

        # 1. Disabled addon -> must NOT reset
        state.update(enabled=False, claimed=False, auto_speak=True)
        speak_hook.on_persona_speak("p1", "", "m1", pulse_id="pu1", sub_seq=2, is_final=False, reset_stream=True)
        assert reset_calls == []

        # 2. Godot Vessel claimed -> must NOT reset
        state.update(enabled=True, claimed=True, auto_speak=True)
        speak_hook.on_persona_speak("p1", "", "m1", pulse_id="pu1", sub_seq=2, is_final=False, reset_stream=True)
        assert reset_calls == []

        # 3. auto_speak=False -> must NOT reset
        state.update(enabled=True, claimed=False, auto_speak=False)
        speak_hook.on_persona_speak("p1", "", "m1", pulse_id="pu1", sub_seq=2, is_final=False, reset_stream=True)
        assert reset_calls == []

        # 4. All checks pass -> reset fires and empty non-final does NOT enqueue
        state.update(enabled=True, claimed=False, auto_speak=True)
        speak_hook.on_persona_speak("p1", "", "m1", pulse_id="pu1", sub_seq=2, is_final=False, reset_stream=True)
        assert reset_calls == [("m1", "pu1")]
        assert enqueue_calls == []


def test_api_routes_stream_version_404_and_regenerate_prefers_final_answer():
    import api_routes

    enqueued: list = []
    fake_pw = SimpleNamespace(enqueue_tts=lambda **kwargs: enqueued.append(kwargs) or "job-regen")
    manager = SimpleNamespace(
        building_histories={
            "b1": [
                {
                    "message_id": "m-regen-1",
                    "persona_id": "p1",
                    "content": "考えるね。\n答えだよ！",
                    "metadata": {
                        "output_phases": [
                            {"phase": "commentary", "text": "考えるね。"},
                            {"phase": "final_answer", "text": "答えだよ！"},
                        ]
                    },
                }
            ]
        }
    )

    msg_id = "msg-route-ver"
    try:
        audio_stream.open_stream(msg_id, 16000, version="v-new")
        with patch.object(api_routes, "_audio_stream_module", return_value=audio_stream):
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(api_routes.stream_audio(msg_id, v="v-old", manager=manager))
            assert exc_info.value.status_code == 404

            resp = asyncio.run(api_routes.stream_audio(msg_id, v="v-new", manager=manager))
            assert resp.media_type == "audio/mpeg"
    finally:
        audio_stream.discard_stream(msg_id)

    with patch.object(api_routes, "_playback_worker_module", return_value=fake_pw):
        res = asyncio.run(api_routes.regenerate_audio({"message_id": "m-regen-1"}, manager=manager))
    assert res["source"] == "history"
    assert enqueued == [{"text": "答えだよ！", "persona_id": "p1", "message_id": "m-regen-1"}]


def test_addon_manifest_declares_stop_audio_client_action():
    manifest = json.loads((_PACK_ROOT / "addon.json").read_text(encoding="utf-8"))
    actions = manifest["ui_extensions"]["client_actions"]
    stop_action = next((a for a in actions if a.get("action") == "stop_audio"), None)
    assert stop_action is not None
    assert stop_action["event"] == "audio_preempt"
    assert stop_action["requires_active_tab"] is False
    assert stop_action["requires_enabled_param"] == "client_side_playback"
    assert "on_failure_endpoint" not in stop_action


def test_normal_finalize_retains_closed_stream_for_late_http_subscribers(tmp_path):
    """Short utterances keep their closed stream context so late HTTP fetches replay and end."""
    import api_routes

    events: list = []
    meta: list = []
    host_mods = _make_fake_host_modules(events, meta)
    audio = np.full(1600, 0.3, dtype=np.float32)
    engine = _FakeStreamEngine({"こんにちは。": [(audio, 16000)]})
    worker = playback_worker._TTSWorker()
    msg_id = "msg-short-finalize"
    with patch.dict(sys.modules, host_mods), \
         patch.object(worker, "_prepare_synthesis", return_value=_make_setup(engine, streaming=True)), \
         patch.object(worker, "_apply_pronunciation", side_effect=lambda t, *_: t), \
         patch.object(playback_worker, "_out_dir", return_value=tmp_path):
        try:
            job_id = worker.enqueue("こんにちは。", "p1", message_id=msg_id, pulse_id="pulse-short", sub_seq=1, is_final=True)
            worker._queue.join()
            assert msg_id not in worker._message_states
            assert audio_stream.has_stream(msg_id, version=job_id) is True

            with patch.object(api_routes, "_audio_stream_module", return_value=audio_stream):
                resp = asyncio.run(api_routes.stream_audio(msg_id, v=job_id, manager=None))

                async def _collect():
                    return [chunk async for chunk in resp.body_iterator]

                chunks = asyncio.run(_collect())
            assert len(chunks) >= 1
            assert b"".join(chunks)
        finally:
            worker.shutdown()
            audio_stream.discard_stream(msg_id)
            audio_stream.discard_pcm_stream(msg_id)


def test_discarded_stream_does_not_create_hanging_placeholder_on_http_subscribe():
    """Discarded streams reject HTTP subscriptions cleanly instead of creating an orphan placeholder."""
    import api_routes

    msg_id = "msg-discarded-race"
    audio_stream.discard_stream(msg_id)
    try:
        with patch.object(api_routes, "_audio_stream_module", return_value=audio_stream):
            async def _collect_body():
                return [c async for c in api_routes._stream_body(msg_id, version="v-old")]

            assert asyncio.run(_collect_body()) == []
            assert audio_stream.has_stream(msg_id) is False

            # Simulate race: has_active_stream succeeded right before discard_stream ran.
            with patch.object(api_routes, "has_active_stream", return_value=True):
                with pytest.raises(HTTPException) as exc_info:
                    asyncio.run(api_routes.stream_audio(msg_id, v="v-old", manager=None))
                assert exc_info.value.status_code == 404
            assert audio_stream.has_stream(msg_id) is False
    finally:
        audio_stream.discard_stream(msg_id)


def test_reset_interrupts_engine_blocked_waiting_for_next_chunk(tmp_path):
    """reset_message_stream wakes a synthesis engine blocked waiting for its next chunk."""
    events: list = []
    meta: list = []
    host_mods = _make_fake_host_modules(events, meta)
    first_chunk_sent = threading.Event()
    wait_interrupted = threading.Event()

    class _BlockingAbortAwareEngine:
        supports_streaming = True

        def synthesize_stream(self, text, ref_audio=None, ref_text=None, params=None, abort_event=None):
            if text == "長い独り言。":
                yield SimpleNamespace(audio=np.full(1600, 0.2, dtype=np.float32), sample_rate=16000)
                first_chunk_sent.set()
                # Simulate a subprocess/HTTP wait up to 30s for the next chunk
                assert abort_event is not None
                if abort_event.wait(timeout=30.0):
                    wait_interrupted.set()
                    return
                yield SimpleNamespace(audio=np.full(1600, 0.2, dtype=np.float32), sample_rate=16000)
            else:
                yield SimpleNamespace(audio=np.full(2400, 0.6, dtype=np.float32), sample_rate=16000)

        def synthesize(self, text, **_kwargs):
            return SimpleNamespace(audio=np.zeros(400, dtype=np.float32), sample_rate=16000, duration_ms=25)

    engine = _BlockingAbortAwareEngine()
    worker = playback_worker._TTSWorker()
    msg_id = "msg-blocked-chunk-wait"
    with patch.dict(sys.modules, host_mods), \
         patch.object(worker, "_prepare_synthesis", return_value=_make_setup(engine, streaming=True)), \
         patch.object(worker, "_apply_pronunciation", side_effect=lambda t, *_: t), \
         patch.object(playback_worker, "_out_dir", return_value=tmp_path):
        try:
            j_comm = worker.enqueue("長い独り言。", "p1", message_id=msg_id, pulse_id="pulse-blk", sub_seq=1, is_final=False)
            assert first_chunk_sent.wait(timeout=5.0)

            t0 = time.monotonic()
            worker.reset_message_stream(msg_id, pulse_id="pulse-blk")
            assert wait_interrupted.wait(timeout=2.0)
            assert time.monotonic() - t0 < 2.0

            j_final = worker.enqueue("答えだよ！", "p1", message_id=msg_id, pulse_id="pulse-blk", sub_seq=2, is_final=True)
            worker._queue.join()
            assert audio_stream.has_stream(msg_id, version=j_comm) is False
            assert audio_stream.has_stream(msg_id, version=j_final) is True
        finally:
            worker.shutdown()
            audio_stream.discard_stream(msg_id)
            audio_stream.discard_pcm_stream(msg_id)

    ev_names = [e["event"] for e in events]
    assert ev_names == ["audio_ready", "audio_preempt", "audio_ready", "audio_completed"]
    assert events[2]["data"]["preempt"] is True
    assert events[2]["data"]["audio_stream_url"].endswith(f"?v={j_final}")


def test_reset_interrupts_non_streaming_server_side_playback(tmp_path):
    """streaming=False + server_side_playback=True stops commentary playback on reset."""
    events: list = []
    meta: list = []
    host_mods = _make_fake_host_modules(events, meta)
    playing_started = threading.Event()
    stopped_count = 0
    play_calls: list[tuple[int, bool]] = []

    class _FakeStream:
        def __init__(self, stay_active: bool):
            self.active = stay_active

    current_stream = _FakeStream(False)

    def _fake_play(audio, sr, device=None, blocking=False):
        nonlocal current_stream
        play_calls.append((len(audio), blocking))
        if len(play_calls) == 1:
            # First (commentary) playback would otherwise play for a long time.
            current_stream = _FakeStream(True)
            playing_started.set()
        else:
            # Second (final_answer) playback finishes cleanly.
            current_stream = _FakeStream(False)

    def _fake_stop():
        nonlocal stopped_count
        stopped_count += 1
        current_stream.active = False

    fake_sd = types.ModuleType("sounddevice")
    fake_sd.play = _fake_play  # type: ignore[attr-defined]
    fake_sd.get_stream = lambda: current_stream  # type: ignore[attr-defined]
    fake_sd.stop = _fake_stop  # type: ignore[attr-defined]

    engine = _FakeStreamEngine({
        "考えるね。": [(np.full(1600, 0.2, dtype=np.float32), 16000)],
        "答えだよ！": [(np.full(2400, 0.5, dtype=np.float32), 16000)],
    })
    setup = _make_setup(engine, streaming=False)
    setup.effective["server_side_playback"] = True

    worker = playback_worker._TTSWorker()
    msg_id = "msg-nonstream-server"
    with patch.dict(sys.modules, {**host_mods, "sounddevice": fake_sd}), \
         patch.object(worker, "_prepare_synthesis", return_value=setup), \
         patch.object(worker, "_apply_pronunciation", side_effect=lambda t, *_: t), \
         patch.object(playback_worker, "_out_dir", return_value=tmp_path):
        try:
            worker.enqueue("考えるね。", "p1", message_id=msg_id, pulse_id="pulse-ns", sub_seq=1, is_final=False)
            assert playing_started.wait(timeout=5.0)

            t0 = time.monotonic()
            worker.reset_message_stream(msg_id, pulse_id="pulse-ns")
            worker.enqueue("答えだよ！", "p1", message_id=msg_id, pulse_id="pulse-ns", sub_seq=2, is_final=True)
            worker._queue.join()
            assert time.monotonic() - t0 < 2.0
        finally:
            worker.shutdown()

    # Commentary playback was interrupted non-blockingly and stopped via sd.stop(),
    # then final_answer played and emitted audio_ready(preempt=True).
    assert len(play_calls) == 2
    assert play_calls[0] == (1600, False)
    assert play_calls[1] == (2400, False)
    assert stopped_count >= 2
    assert [e["event"] for e in events] == ["audio_ready", "audio_preempt", "audio_ready"]
    assert events[2]["data"]["preempt"] is True


@pytest.mark.parametrize("engine_kind", ["openai_tts", "elevenlabs", "gemini_tts"])
def test_cloud_engines_interrupt_blocked_httpx_stream_on_abort(engine_kind):
    """OpenAI / ElevenLabs / Gemini TTS engines all accept abort_event and wake
    immediately from blocked httpx.stream() connects and chunk waits."""
    import base64
    from contextlib import contextmanager
    import httpx
    from tools.speak.engine.elevenlabs import ElevenLabsEngine
    from tools.speak.engine.gemini_tts import GeminiTTSEngine
    from tools.speak.engine.openai_tts import OpenAITTSEngine

    pcm_chunk = (np.full(2400, 0.25, dtype=np.float32) * 32767.0).astype(np.int16).tobytes()
    sse_line = "data: " + json.dumps({
        "event_type": "step.delta",
        "delta": {
            "type": "audio",
            "data": base64.b64encode(pcm_chunk).decode("ascii"),
            "sample_rate": 24000,
        },
    })

    release_stream = threading.Event()
    entered_block = threading.Event()
    closed_stream = threading.Event()

    class _BlockingHttpxResponse:
        status_code = 200
        stream = None

        def raise_for_status(self):
            pass

        def read(self):
            return b""

        def iter_bytes(self):
            yield pcm_chunk
            entered_block.set()
            release_stream.wait(timeout=10.0)
            yield pcm_chunk

        def iter_lines(self):
            yield sse_line
            yield ""
            entered_block.set()
            release_stream.wait(timeout=10.0)
            yield sse_line
            yield ""

    @contextmanager
    def _fake_httpx_stream(*_args, **_kwargs):
        try:
            yield _BlockingHttpxResponse()
        finally:
            closed_stream.set()

    if engine_kind == "openai_tts":
        engine = OpenAITTSEngine({"api_key": "sk-test"})
        params = {"voice": "alloy"}
    elif engine_kind == "elevenlabs":
        engine = ElevenLabsEngine({"api_key": "el-test"})
        params = {"elevenlabs_voice_id": "v-test"}
    else:
        engine = GeminiTTSEngine({"api_key": "gm-test"})
        params = {"gemini_voice_id": "Kore"}

    with patch.object(httpx, "stream", side_effect=_fake_httpx_stream):
        abort_ev = threading.Event()
        gen = engine.synthesize_stream("長い独り言。", params=params, abort_event=abort_ev)
        first = next(gen)
        assert first.audio.size > 0
        assert entered_block.wait(timeout=2.0)

        t0 = time.monotonic()
        abort_ev.set()
        rest = list(gen)
        elapsed = time.monotonic() - t0
        assert rest == []
        assert elapsed < 1.0

        release_stream.set()
        assert closed_stream.wait(timeout=2.0)

        # Also test non-streaming synthesize() interrupted BEFORE first chunk arrives
        release_stream.clear()
        closed_stream.clear()
        abort_ev2 = threading.Event()

        @contextmanager
        def _blocking_connect(*_args, **_kwargs):
            release_stream.wait(timeout=10.0)
            try:
                yield _BlockingHttpxResponse()
            finally:
                closed_stream.set()

        with patch.object(httpx, "stream", side_effect=_blocking_connect):
            threading.Timer(0.1, abort_ev2.set).start()
            t1 = time.monotonic()
            res = engine.synthesize("接続待ち。", params=params, abort_event=abort_ev2)
            assert res is None
            assert time.monotonic() - t1 < 1.0
            release_stream.set()
            assert closed_stream.wait(timeout=2.0)
