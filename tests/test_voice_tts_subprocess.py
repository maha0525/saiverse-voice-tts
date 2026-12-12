"""音声合成別プロセス化 (proxy + IPC) のテスト。

実機の GPT-SoVITS モデルを使わずに検証する:
  1. 通信フレーム (subprocess_ipc) の往復エンコード/デコード。
  2. 偽 worker を起動した proxy の挙動 — ストリーム受信・エラー伝播・
     無応答時のタイムアウトと子プロセス再起動。

設計: docs/out_of_process.md
"""
import io
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

_PACK_ROOT = Path(__file__).resolve().parent.parent
if str(_PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACK_ROOT))

_SPEAK_DIR = _PACK_ROOT / "tools" / "speak"

from tools.speak.engine import subprocess_ipc as ipc  # noqa: E402
from tools.speak.engine import subprocess_proxy  # noqa: E402
from tools.speak.engine.subprocess_proxy import SubprocessTTSEngine  # noqa: E402


# 偽 worker: text="BOOM" でエラー、"HANG" で無応答、それ以外は 3 チャンク返す。
# 別プロセスなので tools/speak を経路に入れて engine.subprocess_ipc を import する
# (実 worker と同じ作法)。
_FAKE_WORKER = '''
import os, sys
sys.path.insert(0, os.environ["VOICE_TTS_FAKE_IPC_DIR"])
import time
import numpy as np
from engine.subprocess_ipc import (
    read_frame, write_frame, decode_request,
    encode_chunk, encode_end, encode_error,
)
proto_out = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
proto_in = os.fdopen(os.dup(sys.stdin.fileno()), "rb", buffering=0)
sys.stdout = sys.stderr
while True:
    p = read_frame(proto_in)
    if p is None:
        break
    req = decode_request(p)
    text = req.get("text", "")
    if text == "BOOM":
        write_frame(proto_out, encode_error("boom"))
        write_frame(proto_out, encode_end())
        continue
    if text == "HANG":
        time.sleep(30)
        continue
    if text == "STALL_AFTER_FIRST":
        write_frame(proto_out, encode_chunk(np.array([77.0], dtype=np.float32), 32000))
        time.sleep(30)
        write_frame(proto_out, encode_end())
        continue
    if text == "FINAL":
        write_frame(proto_out, encode_chunk(np.array([99.0], dtype=np.float32), 32000))
        write_frame(proto_out, encode_end())
        continue
    if text == "WHOAMI":
        # 起動の形を親へ返す: [--engine の値が irodori か, 環境変数の目印]
        is_irodori = 1.0 if sys.argv[sys.argv.index("--engine") + 1] == "irodori" else 0.0
        mark = float(os.environ.get("VOICE_TTS_FAKE_MARK", "0"))
        write_frame(proto_out, encode_chunk(np.array([is_irodori, mark], dtype=np.float32), 32000))
        write_frame(proto_out, encode_end())
        continue
    for i in range(3):
        write_frame(proto_out, encode_chunk(np.array([float(i)], dtype=np.float32), 32000))
    write_frame(proto_out, encode_end())
'''


class IpcRoundTripTests(unittest.TestCase):
    def test_frame_read_write_roundtrip(self):
        buf = io.BytesIO()
        ipc.write_frame(buf, b"hello")
        ipc.write_frame(buf, b"")
        ipc.write_frame(buf, b"world!!")
        buf.seek(0)
        self.assertEqual(ipc.read_frame(buf), b"hello")
        self.assertEqual(ipc.read_frame(buf), b"")
        self.assertEqual(ipc.read_frame(buf), b"world!!")
        self.assertIsNone(ipc.read_frame(buf))  # EOF

    def test_request_roundtrip(self):
        payload = ipc.encode_request("stream", "やあ", "/ref.wav", "ref text", {"speed": 1.2})
        req = ipc.decode_request(payload)
        self.assertEqual(req["method"], "stream")
        self.assertEqual(req["text"], "やあ")
        self.assertEqual(req["ref_audio"], "/ref.wav")
        self.assertEqual(req["params"], {"speed": 1.2})

    def test_chunk_roundtrip_preserves_audio(self):
        audio = np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
        kind, value = ipc.decode_response(ipc.encode_chunk(audio, 32000))
        self.assertEqual(kind, "chunk")
        got_audio, sr = value
        self.assertEqual(sr, 32000)
        np.testing.assert_array_almost_equal(got_audio, audio)

    def test_result_and_end_and_error(self):
        audio = np.array([0.1, 0.2], dtype=np.float32)
        kind, value = ipc.decode_response(ipc.encode_result(audio, 22050, 1234))
        self.assertEqual(kind, "result")
        _a, sr, dur = value
        self.assertEqual((sr, dur), (22050, 1234))
        self.assertEqual(ipc.decode_response(ipc.encode_end()), ("end", None))
        self.assertEqual(ipc.decode_response(ipc.encode_error("oops")), ("error", "oops"))


class SubprocessProxyTests(unittest.TestCase):
    def setUp(self):
        os.environ["VOICE_TTS_FAKE_IPC_DIR"] = str(_SPEAK_DIR)
        fd, path = tempfile.mkstemp(suffix="_fake_worker.py")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(_FAKE_WORKER)
        self._worker_path = Path(path)
        self._orig_worker = subprocess_proxy._WORKER_PATH
        subprocess_proxy._WORKER_PATH = self._worker_path
        # 実機の ~/.saiverse に専用環境があっても使わない (偽 worker は今の Python で)
        self._orig_resolve = subprocess_proxy.resolve_worker_python
        subprocess_proxy.resolve_worker_python = lambda env_name: (sys.executable, None)

    def tearDown(self):
        subprocess_proxy._WORKER_PATH = self._orig_worker
        subprocess_proxy.resolve_worker_python = self._orig_resolve
        try:
            self._worker_path.unlink()
        except OSError:
            pass
        os.environ.pop("VOICE_TTS_FAKE_IPC_DIR", None)

    def test_stream_yields_chunks(self):
        eng = SubprocessTTSEngine("gpt_sovits", {})
        try:
            chunks = list(eng.synthesize_stream("hello", ref_audio="/x.wav"))
            self.assertEqual(len(chunks), 3)
            self.assertEqual(chunks[0].sample_rate, 32000)
            np.testing.assert_array_almost_equal(chunks[2].audio, np.array([2.0], dtype=np.float32))
        finally:
            eng.close()

    def test_worker_error_propagates(self):
        eng = SubprocessTTSEngine("gpt_sovits", {})
        try:
            with self.assertRaises(RuntimeError) as ctx:
                list(eng.synthesize_stream("BOOM", ref_audio="/x.wav"))
            self.assertIn("boom", str(ctx.exception))
        finally:
            eng.close()

    def test_timeout_kills_and_restarts_worker(self):
        orig_first = subprocess_proxy._FIRST_LOAD_TIMEOUT
        orig_frame = subprocess_proxy._FRAME_TIMEOUT
        subprocess_proxy._FIRST_LOAD_TIMEOUT = 1.5
        subprocess_proxy._FRAME_TIMEOUT = 1.5
        eng = SubprocessTTSEngine("gpt_sovits", {})
        try:
            with self.assertRaises(RuntimeError):
                list(eng.synthesize_stream("HANG", ref_audio="/x.wav"))
            # 無応答でタイムアウト -> kill されている
            self.assertIsNone(eng._proc)
            # 再リクエストで自動再起動し、正常に動く
            chunks = list(eng.synthesize_stream("hello", ref_audio="/x.wav"))
            self.assertEqual(len(chunks), 3)
        finally:
            subprocess_proxy._FIRST_LOAD_TIMEOUT = orig_first
            subprocess_proxy._FRAME_TIMEOUT = orig_frame
            eng.close()

    def test_worker_gets_engine_name_and_resolved_env(self):
        """--engine にエンジン名が渡り、解決した環境変数で子プロセスが起動する。"""
        seen = []

        def fake_resolve(env_name):
            seen.append(env_name)
            env = os.environ.copy()
            env["VOICE_TTS_FAKE_MARK"] = "7"
            return sys.executable, env

        subprocess_proxy.resolve_worker_python = fake_resolve
        eng = SubprocessTTSEngine("irodori", {})
        try:
            chunks = list(eng.synthesize_stream("WHOAMI", ref_audio="/x.wav"))
            np.testing.assert_array_almost_equal(
                chunks[0].audio, np.array([1.0, 7.0], dtype=np.float32)
            )
            self.assertEqual(seen, ["irodori"])
        finally:
            eng.close()

    def test_env_error_stops_before_spawning(self):
        """専用環境が壊れているときは子プロセスを作らずに、理由付きで失敗する。"""

        def broken(env_name):
            raise subprocess_proxy.WorkerEnvError("入れ直してください")

        subprocess_proxy.resolve_worker_python = broken
        eng = SubprocessTTSEngine("gpt_sovits", {})
        try:
            with self.assertRaises(subprocess_proxy.WorkerEnvError):
                list(eng.synthesize_stream("hello", ref_audio="/x.wav"))
            self.assertIsNone(eng._proc)
        finally:
            eng.close()

    def test_early_stream_close_drains_leftover_frames_before_next_request(self):
        """途中 close() しても残余フレームを end まで読み捨て、次リクエストに混入しない。"""
        eng = SubprocessTTSEngine("gpt_sovits", {})
        try:
            gen = eng.synthesize_stream("hello", ref_audio="/x.wav")
            first = next(gen)
            np.testing.assert_array_almost_equal(first.audio, np.array([0.0], dtype=np.float32))
            pid_before = eng._proc.pid if eng._proc is not None else None
            gen.close()
            # 正常に end まで読み捨てたので、ウォームな子プロセスがそのまま維持される
            self.assertIsNotNone(eng._proc)
            self.assertEqual(eng._proc.pid, pid_before)

            next_chunks = list(eng.synthesize_stream("FINAL", ref_audio="/x.wav"))
            self.assertEqual(len(next_chunks), 1)
            np.testing.assert_array_almost_equal(
                next_chunks[0].audio, np.array([99.0], dtype=np.float32)
            )
        finally:
            eng.close()

    def test_early_stream_close_kills_stalled_worker_on_drain_timeout(self):
        """残余応答がドレイン期限内に終わらなければ子プロセスを落として次回再起動する。"""
        orig_drain = subprocess_proxy._ABORT_DRAIN_TIMEOUT
        subprocess_proxy._ABORT_DRAIN_TIMEOUT = 0.3
        eng = SubprocessTTSEngine("gpt_sovits", {})
        try:
            gen = eng.synthesize_stream("STALL_AFTER_FIRST", ref_audio="/x.wav")
            first = next(gen)
            np.testing.assert_array_almost_equal(first.audio, np.array([77.0], dtype=np.float32))
            gen.close()
            self.assertIsNone(eng._proc)

            next_chunks = list(eng.synthesize_stream("FINAL", ref_audio="/x.wav"))
            self.assertEqual(len(next_chunks), 1)
            np.testing.assert_array_almost_equal(
                next_chunks[0].audio, np.array([99.0], dtype=np.float32)
            )
        finally:
            subprocess_proxy._ABORT_DRAIN_TIMEOUT = orig_drain
            eng.close()

    def test_error_frame_drains_trailing_end_before_next_request(self):
        """エラー応答の直後の end フレームが次回リクエストへ残らない。"""
        eng = SubprocessTTSEngine("gpt_sovits", {})
        try:
            with self.assertRaises(RuntimeError):
                list(eng.synthesize_stream("BOOM", ref_audio="/x.wav"))
            next_chunks = list(eng.synthesize_stream("hello", ref_audio="/x.wav"))
            self.assertEqual(len(next_chunks), 3)
            np.testing.assert_array_almost_equal(
                next_chunks[2].audio, np.array([2.0], dtype=np.float32)
            )
        finally:
            eng.close()

    def test_abort_event_interrupts_blocked_chunk_wait_immediately(self):
        """フレーム待ち中に abort_event が立つと 120s/600s 待たず即中断し、次回も整合する。"""
        orig_drain = subprocess_proxy._ABORT_DRAIN_TIMEOUT
        subprocess_proxy._ABORT_DRAIN_TIMEOUT = 0.3
        eng = SubprocessTTSEngine("gpt_sovits", {})
        try:
            # 1. 初回フレーム到着前 (HANG: 30s 停止) でも abort_event で即解除される
            ev1 = threading.Event()
            threading.Timer(0.15, ev1.set).start()
            t0 = time.monotonic()
            got1 = list(eng.synthesize_stream("HANG", ref_audio="/x.wav", abort_event=ev1))
            elapsed1 = time.monotonic() - t0
            self.assertEqual(got1, [])
            self.assertLess(elapsed1, 1.5)
            self.assertTrue(eng._needs_resync)

            # 2. 次リクエストは残余をタイムアウト排出・再起動して正常に完了する
            got2 = list(eng.synthesize_stream("FINAL", ref_audio="/x.wav"))
            self.assertEqual(len(got2), 1)
            np.testing.assert_array_almost_equal(got2[0].audio, np.array([99.0], dtype=np.float32))

            # 3. 1 チャンク受信後の次フレーム待ち中でも abort_event で即解除される
            ev2 = threading.Event()
            gen = eng.synthesize_stream("STALL_AFTER_FIRST", ref_audio="/x.wav", abort_event=ev2)
            first = next(gen)
            np.testing.assert_array_almost_equal(first.audio, np.array([77.0], dtype=np.float32))
            threading.Timer(0.15, ev2.set).start()
            t1 = time.monotonic()
            rest = list(gen)
            elapsed2 = time.monotonic() - t1
            self.assertEqual(rest, [])
            self.assertLess(elapsed2, 1.5)

            # 4. 続く final_answer リクエストは汚染されず [99.0] のみ返す
            got3 = list(eng.synthesize_stream("FINAL", ref_audio="/x.wav"))
            self.assertEqual(len(got3), 1)
            np.testing.assert_array_almost_equal(got3[0].audio, np.array([99.0], dtype=np.float32))
        finally:
            subprocess_proxy._ABORT_DRAIN_TIMEOUT = orig_drain
            eng.close()


if __name__ == "__main__":
    unittest.main()
