"""TTS engine abstraction.

All concrete engines must inherit from TTSEngine and implement synthesize().
Engines return 16-bit or float32 PCM waveform as numpy array + sample rate.

Engines that can produce audio incrementally (chunk-by-chunk) may also set
``supports_streaming = True`` and implement ``synthesize_stream()`` to yield
``SynthesisChunk`` objects as they become available. Callers can then play
audio in real time while synthesis is still in progress, dramatically
reducing time-to-first-sound.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import queue
import socket
import threading
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

import numpy as np

_CANCEL_POLL_INTERVAL = 0.05


def shutdown_httpx_response_socket(resp: Any) -> None:
    """Best-effort TCP shutdown of an httpx/httpcore response socket without
    blocking on ``resp.close()``. Signals disconnect to the remote server and
    unblocks blocked socket reads on POSIX immediately.
    """
    cur = getattr(resp, "stream", None)
    for _ in range(8):
        if cur is None:
            return
        if isinstance(cur, socket.socket):
            try:
                cur.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return
        nxt = None
        for attr in ("_sock", "_network_stream", "_connection", "_httpcore_stream", "_stream"):
            val = getattr(cur, attr, None)
            if val is not None and val is not cur:
                nxt = val
                break
        cur = nxt


def iter_cancellable_stream(
    make_iter: Callable[[], Iterator[Any]],
    abort_event: Optional[threading.Event],
    *,
    on_abort: Optional[Callable[[], None]] = None,
    thread_name: str = "voice-tts-stream-reader",
) -> Iterator[Any]:
    """Iterate ``make_iter()`` while allowing ``abort_event`` to interrupt blocking waits.

    When ``abort_event`` is ``None``, yields directly from ``make_iter()`` on the
    calling thread with zero overhead. When ``abort_event`` is provided, pulls
    items on a daemon thread so blocking connects, header waits, chunk reads,
    and retry sleeps never block the caller once ``abort_event`` is set.
    """
    if abort_event is None:
        yield from make_iter()
        return
    if abort_event.is_set():
        return

    q: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
    stop_flag = threading.Event()

    def _producer() -> None:
        gen = None
        try:
            gen = make_iter()
            for item in gen:
                if stop_flag.is_set() or abort_event.is_set():
                    return
                q.put(("item", item))
            q.put(("end", None))
        except BaseException as exc:
            if not (stop_flag.is_set() or abort_event.is_set()):
                q.put(("err", exc))
        finally:
            close_fn = getattr(gen, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    producer = threading.Thread(target=_producer, name=thread_name, daemon=True)
    producer.start()

    try:
        while True:
            if abort_event.is_set():
                return
            try:
                kind, payload = q.get(timeout=_CANCEL_POLL_INTERVAL)
            except queue.Empty:
                continue
            if abort_event.is_set():
                return
            if kind == "item":
                yield payload
            elif kind == "err":
                raise payload
            else:
                return
    finally:
        if producer.is_alive():
            stop_flag.set()
            if on_abort is not None:
                try:
                    on_abort()
                except Exception:
                    pass
            producer.join(timeout=0.05)


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    duration_ms: int


@dataclass
class SynthesisChunk:
    """A partial audio chunk yielded during streaming synthesis."""
    audio: np.ndarray
    sample_rate: int


class TTSEngine(ABC):
    name: str = "base"
    supports_streaming: bool = False

    def __init__(self, engine_config: Dict[str, Any]):
        self.config = engine_config or {}

    @abstractmethod
    def synthesize(
        self,
        text: str,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> SynthesisResult:
        raise NotImplementedError

    def synthesize_stream(
        self,
        text: str,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Iterator[SynthesisChunk]:
        """Yield audio chunks as synthesis progresses.

        Default implementation wraps ``synthesize()`` and yields the whole
        result as a single chunk. Override in subclasses that natively
        support streaming inference.
        """
        result = self.synthesize(text, ref_audio, ref_text, params)
        yield SynthesisChunk(audio=result.audio, sample_rate=result.sample_rate)

    def close(self) -> None:
        pass
