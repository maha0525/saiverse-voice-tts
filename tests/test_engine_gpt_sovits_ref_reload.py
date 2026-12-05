"""Tests for local GPTSoVITSEngine reference audio reload on in-place replacement."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

_PACK_ROOT = Path(__file__).resolve().parent.parent
if str(_PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACK_ROOT))


class GPTSoVITSRefAudioReloadTests(unittest.TestCase):
    def _make_engine(self):
        from tools.speak.engine import gpt_sovits

        eng = gpt_sovits.GPTSoVITSEngine({})
        fake_tts = MagicMock()
        fake_tts.run.side_effect = lambda _inputs: [(32000, np.zeros(320, dtype=np.float32))]
        eng._tts = fake_tts
        return gpt_sovits, eng, fake_tts

    def test_same_path_unchanged_reuses_cache(self):
        gpt_sovits, eng, fake_tts = self._make_engine()
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref_audio.wav"
            ref.write_bytes(b"RIFF1234WAVE")
            with patch.object(gpt_sovits, "_EXTERNAL_REPO", Path(tmp)):
                eng.synthesize("テスト1", ref_audio=str(ref), ref_text="a")
                eng.synthesize("テスト2", ref_audio=str(ref), ref_text="a")
        self.assertEqual(fake_tts.set_ref_audio.call_count, 1)

    def test_same_path_overwritten_reloads_ref_audio(self):
        gpt_sovits, eng, fake_tts = self._make_engine()
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref_audio.wav"
            ref.write_bytes(b"RIFF1234WAVE")
            with patch.object(gpt_sovits, "_EXTERNAL_REPO", Path(tmp)):
                eng.synthesize("テスト1", ref_audio=str(ref), ref_text="a")
                # 同名パスに別内容で上書き差し替え (サイズ・mtime 両方変化)
                ref.write_bytes(b"RIFF1234WAVE_REPLACED_LONGER")
                st = ref.stat()
                os.utime(ref, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
                list(eng.synthesize_stream("テスト2", ref_audio=str(ref), ref_text="b"))
        self.assertEqual(fake_tts.set_ref_audio.call_count, 2)


if __name__ == "__main__":
    unittest.main()
