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
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

_PACK_ROOT = Path(__file__).resolve().parent.parent
if str(_PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACK_ROOT))

_SPEAK_DIR = _PACK_ROOT / "tools" / "speak"

from tools.speak.engine import subprocess_ipc as ipc  # noqa: E402
from tools.speak.engine import subprocess_proxy  # noqa: E402
from tools.speak.engine.interruptible import iter_interruptible  # noqa: E402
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
    if text in ("SLOW", "STALL"):
        write_frame(proto_out, encode_chunk(np.array([77.0], dtype=np.float32), 32000))
        time.sleep(30 if text == "STALL" else 0.5)
        write_frame(proto_out, encode_chunk(np.array([78.0], dtype=np.float32), 32000))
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

    def _assert_final_only(self, eng):
        chunks = list(eng.synthesize_stream("FINAL", ref_audio="/x.wav"))
        self.assertEqual([c.audio.tolist() for c in chunks], [[99.0]])

    def test_stopping_midway_keeps_the_child_and_does_not_leak_into_the_next_request(self):
        """途中でやめても、残りを読み捨てて同じ子プロセス (モデル) を使い続ける。"""
        eng = SubprocessTTSEngine("gpt_sovits", {})
        try:
            gen = eng.synthesize_stream("SLOW", ref_audio="/x.wav")
            self.assertEqual(next(gen).audio.tolist(), [77.0])
            pid = eng._proc.pid
            gen.close()
            self.assertEqual(eng._proc.pid, pid)
            self._assert_final_only(eng)
            self.assertEqual(eng._proc.pid, pid)
        finally:
            eng.close()

    def test_child_that_stops_answering_after_an_early_stop_is_replaced(self):
        """残りが普段の上限を超えても来なければ、子プロセスを作り直す。"""
        eng = SubprocessTTSEngine("gpt_sovits", {})
        try:
            gen = eng.synthesize_stream("STALL", ref_audio="/x.wav")
            next(gen)
            real_next = eng._next_payload
            with mock.patch.object(eng, "_next_payload", lambda _timeout: real_next(0.3)):
                gen.close()
            self.assertIsNone(eng._proc)
            self._assert_final_only(eng)
        finally:
            eng.close()

    def test_error_response_does_not_leak_its_end_frame(self):
        """エラーの後に来る終了フレームが、次の依頼の応答に混ざらない。"""
        eng = SubprocessTTSEngine("gpt_sovits", {})
        try:
            for call in (
                lambda: list(eng.synthesize_stream("BOOM", ref_audio="/x.wav")),
                lambda: eng.synthesize("BOOM", ref_audio="/x.wav"),
            ):
                with self.assertRaises(RuntimeError):
                    call()
                self._assert_final_only(eng)
        finally:
            eng.close()

    def test_interrupted_caller_leaves_at_once_and_next_request_is_clean(self):
        """打ち切りで呼び出し側はすぐ抜け、次の依頼は同じ子プロセスで正しく返る。"""
        eng = SubprocessTTSEngine("gpt_sovits", {})
        try:
            abort = threading.Event()
            stream = iter_interruptible(
                eng, lambda: eng.synthesize_stream("SLOW", ref_audio="/x.wav"), abort,
            )
            self.assertEqual(next(stream).audio.tolist(), [77.0])
            pid = eng._proc.pid
            abort.set()
            self.assertEqual(list(stream), [])
            chunks = list(iter_interruptible(
                eng, lambda: eng.synthesize_stream("FINAL", ref_audio="/x.wav"),
                threading.Event(),
            ))
            self.assertEqual([c.audio.tolist() for c in chunks], [[99.0]])
            self.assertEqual(eng._proc.pid, pid)
        finally:
            eng.close()


if __name__ == "__main__":
    unittest.main()
