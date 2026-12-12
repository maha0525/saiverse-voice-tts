"""In-process audio stream registry for HTTP Chunked Transfer.

The playback worker (sync thread) pushes PCM chunks for a given ``message_id``
while synthesis progresses. The FastAPI ``/audio/{message_id}/stream`` endpoint
(async coroutine) consumes the same registry and writes MP3 bytes to the HTTP
response as a single ``audio/mpeg`` chunked body. The client ``<audio>`` element
begins playback as soon as the first MP3 frame arrives, which mirrors the
server-side ``sounddevice`` real-time experience for remote listeners
(e.g. Tailscale-connected phones).

Design notes:
  - Multiple consumers can subscribe to the same ``message_id``. Each consumer
    receives a private queue seeded with all MP3 frames accumulated so far,
    then receives new frames as they're produced. This broadcast model
    handles three common realities cleanly:
      1. The browser may fire multiple parallel stream requests for the same
         src (HTML ``<audio>`` occasionally does this for progressive audio).
      2. Connection drops cause the browser to re-fetch; the new request
         replays from the start.
      3. Debug clients (curl, second tab) can peek at the live stream without
         stealing frames from the primary playback consumer.
  - Container is MP3 (audio/mpeg). Progressive WAV with 0xFFFFFFFF header
    was previously used but rejected by some browsers with "The operation
    is not supported". MP3 is a pure concatenation of frames with no
    container-level size requirement, so chunked transfer works natively.
  - Encoding is done via ``lameenc`` (libmp3lame wheel bundled in PyPI).
  - Streams are buffered only in memory; the registry entry is GC'd when
    ``close_stream`` runs after synthesis completes.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import Any, Dict, List, Optional

LOGGER = logging.getLogger(__name__)

_STREAMS_LOCK = threading.Lock()


@dataclass
class _StreamContext:
    """Per-stream state: encoder + accumulated frames + live consumer queues."""
    encoder: Optional[Any]  # lameenc.Encoder instance (or None if unavailable)
    sample_rate: int
    # Optional stream version (e.g. initial_job_id). When both stream and
    # subscriber specify a version, mismatches are rejected so a late `?v=OLD`
    # fetch never attaches to a newly reopened final_answer stream.
    version: Optional[str] = None
    # Serializes C-extension lameenc.Encoder encode() / flush() calls.
    encode_lock: threading.Lock = field(default_factory=threading.Lock)
    # すべての MP3 frame を溜めておき、late-joining consumer に先頭から配れる
    # ようにする。メモリ使用量は 1 発話あたり数百KB 程度なので許容。
    frames: List[bytes] = field(default_factory=list)
    # 各 consumer 専用の queue。push_chunk は全 consumer の queue に frame を
    # 流す (= broadcast)。
    consumers: List["Queue[Optional[bytes]]"] = field(default_factory=list)
    closed: bool = False


_STREAMS: Dict[str, _StreamContext] = {}

# Sentinel pushed on close_stream to tell consumers that no more data will
# arrive.
_SENTINEL: Optional[bytes] = None


@dataclass
class _PcmStreamContext:
    """PCM 経路用の per-stream state. MP3 経路 (_StreamContext) と独立。

    encoder は持たず、PCM bytes を生のまま frames に蓄積 + consumers に broadcast。
    物理 vessel (Stack-chan 等) が MP3 decode を省略して playRaw に直結できるよう、
    voice-tts が PCM を圧縮なしで配信する用途。
    """
    sample_rate: int
    channels: int = 1
    frames: List[bytes] = field(default_factory=list)
    consumers: List["Queue[Optional[bytes]]"] = field(default_factory=list)
    closed: bool = False


_PCM_STREAMS: Dict[str, _PcmStreamContext] = {}

# MP3 encoding parameters. 128 kbps mono is a good quality/bandwidth trade-off
# for speech synthesis output.
_MP3_BITRATE = 128
_MP3_QUALITY = 2  # 2-7 in lameenc; lower = higher quality / slower

# PCM は、この秒数ごとに刻んで購読者の Queue に入れる。一文が丸ごと一つの断片で
# 来るエンジンでも、購読者が受け取り済みの音を短く保ち、まだ受け取っていない音を
# rewind_pcm_stream で捨てられるようにするため。
_PCM_PIECE_SECONDS = 0.1


def _make_encoder(sample_rate: int) -> Optional[Any]:
    """Create a new lameenc Encoder configured for mono 16-bit PCM input."""
    try:
        import lameenc  # type: ignore
    except ImportError:
        LOGGER.warning(
            "lameenc not installed; /audio/*/stream will not work. "
            "Run `pip install lameenc` or rerun setup.bat."
        )
        return None
    enc = lameenc.Encoder()
    enc.set_bit_rate(_MP3_BITRATE)
    enc.set_in_sample_rate(sample_rate)
    enc.set_channels(1)
    enc.set_quality(_MP3_QUALITY)
    return enc


def open_stream(
    message_id: str, sample_rate: int, version: Optional[str] = None
) -> None:
    """Allocate a new broadcast stream for ``message_id``.

    If a placeholder context already exists (created by an early
    ``subscribe()`` call before this ``open_stream()`` arrived) with a
    compatible version, reuse it: fill in the encoder/sample_rate and preserve
    any consumers that subscribed before this point. Otherwise allocate a fresh
    context.

    Reuse only applies to not-yet-closed placeholders whose version matches (or
    either side omitted version). A closed or different-version stream context
    is replaced cleanly.
    """
    if not message_id:
        return
    encoder = _make_encoder(sample_rate)
    stale_consumers: List["Queue[Optional[bytes]]"] = []
    with _STREAMS_LOCK:
        existing = _STREAMS.get(str(message_id))
        version_compatible = (
            existing is not None
            and (
                existing.version is None
                or version is None
                or existing.version == version
            )
        )
        if (
            existing is not None
            and not existing.closed
            and existing.sample_rate == 0
            and existing.encoder is None
            and version_compatible
        ):
            # Reuse placeholder created by subscribe-before-open: fill in
            # encoder/sample_rate/version while preserving pre-registered consumers.
            existing.encoder = encoder
            existing.sample_rate = sample_rate
            if version is not None:
                existing.version = version
            LOGGER.debug(
                "audio_stream open (reuse placeholder): message_id=%s sr=%d "
                "version=%s consumers=%d",
                message_id, sample_rate, version, len(existing.consumers),
            )
            return
        if existing is not None and not existing.closed:
            # Replacing an unclosed prior/mismatched context: close it and
            # collect its consumers so waiting HTTP generators exit cleanly.
            existing.closed = True
            stale_consumers = list(existing.consumers)
        ctx = _StreamContext(encoder=encoder, sample_rate=sample_rate, version=version)
        _STREAMS[str(message_id)] = ctx
    for q in stale_consumers:
        q.put(_SENTINEL)
    LOGGER.debug(
        "audio_stream open: message_id=%s sr=%d version=%s encoder=%s",
        message_id, sample_rate, version, "lameenc" if encoder is not None else "none",
    )


def push_chunk(message_id: str, pcm_bytes: bytes) -> None:
    """Encode PCM to MP3 and broadcast to all subscribed consumers.

    Also accumulates emitted MP3 frames in ``ctx.frames`` so that consumers
    who subscribe later can replay from the start.
    """
    if not message_id or not pcm_bytes:
        return
    with _STREAMS_LOCK:
        ctx = _STREAMS.get(str(message_id))
    if ctx is None:
        return
    with ctx.encode_lock:
        if ctx.closed:
            return
        if ctx.encoder is None:
            # No encoder — treat input as already-encoded bytes (pass-through).
            frame = pcm_bytes
        else:
            try:
                mp3_frames = ctx.encoder.encode(pcm_bytes)
            except Exception as exc:
                LOGGER.warning("MP3 encode error for msg=%s: %s", message_id, exc)
                return
            if not mp3_frames:
                return
            frame = bytes(mp3_frames)
    # 蓄積 + 全 consumer に broadcast
    with _STREAMS_LOCK:
        if ctx.closed:
            return
        ctx.frames.append(frame)
        consumers = list(ctx.consumers)
    for q in consumers:
        q.put(frame)


def close_stream(message_id: str) -> None:
    """Flush encoder, mark stream closed, and signal all consumers."""
    if not message_id:
        return
    with _STREAMS_LOCK:
        ctx = _STREAMS.get(str(message_id))
        if ctx is None:
            return
        if ctx.closed:
            return
        ctx.closed = True
        consumers = list(ctx.consumers)
    # flush encoder (serialized per context so C extension never races push_chunk)
    final_frame: bytes = b""
    with ctx.encode_lock:
        if ctx.encoder is not None:
            try:
                tail = ctx.encoder.flush()
            except Exception as exc:
                LOGGER.warning("MP3 flush error for msg=%s: %s", message_id, exc)
                tail = b""
            if tail:
                final_frame = bytes(tail)
    with _STREAMS_LOCK:
        if final_frame:
            ctx.frames.append(final_frame)
    if final_frame:
        for q in consumers:
            q.put(final_frame)
    for q in consumers:
        q.put(_SENTINEL)
    LOGGER.debug("audio_stream close: message_id=%s consumers=%d", message_id, len(consumers))


def subscribe(
    message_id: str,
    version: Optional[str] = None,
    *,
    create_placeholder: bool = True,
) -> "Optional[Queue[Optional[bytes]]]":
    """Subscribe a new consumer. Returns a queue seeded with all frames so far.

    If ``version`` is supplied and the active stream carries a different
    version, returns ``None`` so stale clients cannot consume a reopened stream.
    When ``create_placeholder`` is ``False`` and no stream context exists (e.g.
    already discarded during preemption), returns ``None`` instead of creating
    an empty placeholder that would never receive frames.
    """
    if not message_id:
        return None
    q: "Queue[Optional[bytes]]" = Queue()
    with _STREAMS_LOCK:
        ctx = _STREAMS.get(str(message_id))
        if ctx is None:
            if not create_placeholder:
                LOGGER.debug(
                    "audio_stream subscribe rejected missing stream: msg=%s version=%s",
                    message_id, version,
                )
                return None
            # subscribe-before-open: create empty placeholder context so the
            # consumer queue is registered and ready when open_stream()
            # arrives. encoder/sample_rate will be filled by open_stream().
            ctx = _StreamContext(encoder=None, sample_rate=0, version=version)
            _STREAMS[str(message_id)] = ctx
            LOGGER.debug(
                "audio_stream subscribe (before-open): message_id=%s version=%s "
                "(placeholder ctx created)",
                message_id, version,
            )
        elif version is not None and ctx.version is not None and ctx.version != version:
            LOGGER.debug(
                "audio_stream subscribe rejected version mismatch: msg=%s want=%s have=%s",
                message_id, version, ctx.version,
            )
            return None
        # Replay already-emitted frames
        for frame in ctx.frames:
            q.put(frame)
        if ctx.closed:
            q.put(_SENTINEL)
        else:
            ctx.consumers.append(q)
    return q


def has_stream(message_id: str, version: Optional[str] = None) -> bool:
    """Return True if a stream context exists (open or closed) for ``message_id``.

    When ``version`` is provided and the stream carries a different version,
    returns False so the HTTP endpoint replies 404 to stale `?v=OLD` fetches.
    """
    if not message_id:
        return False
    with _STREAMS_LOCK:
        ctx = _STREAMS.get(str(message_id))
        if ctx is None:
            return False
        if version is not None and ctx.version is not None and ctx.version != version:
            return False
        return True


def discard_stream(message_id: str, only_closed: bool = False) -> None:
    """Remove a stream context from the registry (after all consumers drained).

    Called by the final consumer or by a cleanup task when the stream is no
    longer needed. Kept separate from ``close_stream`` so that late joiners
    can still replay a recently-finished stream.

    ``only_closed=True`` leaves an open stream (including a placeholder whose
    consumers are still waiting for ``open_stream``) untouched.
    """
    if not message_id:
        return
    with _STREAMS_LOCK:
        ctx = _STREAMS.get(str(message_id))
        if ctx is None or (only_closed and not ctx.closed):
            return
        _STREAMS.pop(str(message_id), None)


def get_queue(message_id: str) -> "Optional[Queue[Optional[bytes]]]":
    """Backwards-compat alias for ``subscribe``.

    Kept so existing callers (e.g. older api_routes.py check) keep working.
    New code should prefer ``subscribe`` for clarity.
    """
    return subscribe(message_id)


def active_stream_count() -> int:
    with _STREAMS_LOCK:
        return len(_STREAMS)


__all__ = [
    "open_stream",
    "push_chunk",
    "close_stream",
    "subscribe",
    "get_queue",
    "has_stream",
    "discard_stream",
    "active_stream_count",
    # PCM 経路 (物理 vessel 等、decoder を持たない consumer 向け)
    "open_pcm_stream",
    "push_pcm_chunk",
    "close_pcm_stream",
    "subscribe_pcm",
    "get_pcm_stream_info",
    "discard_pcm_stream",
    "rewind_pcm_stream",
]


# ============================================================================
# PCM 経路 (decoder を持たない consumer 向け、Stack-chan 等の物理 vessel 用)
# ============================================================================
# MP3 経路 (上の open_stream / push_chunk / ...) と完全に独立。
# voice-tts は両方に並列で push する (playback_worker)。MP3 経路は HTTP/WS で
# decoder ありの consumer 向け、PCM 経路は ESP32 等のシンプルな再生器向け。


def open_pcm_stream(
    message_id: str, sample_rate: int, channels: int = 1
) -> None:
    """Allocate a new broadcast stream for ``message_id`` (PCM)."""
    if not message_id:
        return
    with _STREAMS_LOCK:
        existing = _PCM_STREAMS.get(str(message_id))
        if existing is not None and not existing.closed:
            existing.sample_rate = sample_rate
            existing.channels = channels
            LOGGER.debug(
                "audio_stream open_pcm (reuse placeholder): message_id=%s "
                "sr=%d ch=%d consumers=%d",
                message_id, sample_rate, channels, len(existing.consumers),
            )
            return
        ctx = _PcmStreamContext(sample_rate=sample_rate, channels=channels)
        _PCM_STREAMS[str(message_id)] = ctx
    LOGGER.debug(
        "audio_stream open_pcm: message_id=%s sr=%d ch=%d",
        message_id, sample_rate, channels,
    )


def push_pcm_chunk(message_id: str, pcm_bytes: bytes) -> None:
    """Broadcast PCM bytes to all subscribed consumers (PCM path).

    ``pcm_bytes`` is raw signed 16-bit little-endian PCM. No header,
    no metadata. The sample_rate / channels are conveyed via
    ``open_pcm_stream`` / ``get_pcm_stream_info``.
    """
    if not message_id or not pcm_bytes:
        return
    with _STREAMS_LOCK:
        ctx = _PCM_STREAMS.get(str(message_id))
        if ctx is None:
            return
        step = int(ctx.sample_rate * _PCM_PIECE_SECONDS) * 2 * ctx.channels
        if step <= 0:  # 開く前の仮の登録 (sample_rate=0)
            step = len(pcm_bytes)
        pieces = [pcm_bytes[i:i + step] for i in range(0, len(pcm_bytes), step)]
        ctx.frames.extend(pieces)
        consumers = list(ctx.consumers)
    for q in consumers:
        for piece in pieces:
            q.put(piece)


def rewind_pcm_stream(message_id: str) -> None:
    """Drop the PCM sent so far but keep the stream and its consumers open.

    For a message whose speech is replaced midway (commentary -> final_answer).
    Physical vessels subscribe once per message and are not told about a second
    stream, so closing this one would leave them silent for the replacement.
    Chunks not yet picked up by a consumer are dropped too.
    """
    if not message_id:
        return
    with _STREAMS_LOCK:
        ctx = _PCM_STREAMS.get(str(message_id))
        if ctx is None or ctx.closed:
            return
        ctx.frames.clear()
        consumers = list(ctx.consumers)
    for q in consumers:
        try:
            while True:
                q.get_nowait()
        except Empty:
            pass


def close_pcm_stream(message_id: str) -> None:
    """Mark PCM stream closed and signal all consumers."""
    if not message_id:
        return
    with _STREAMS_LOCK:
        ctx = _PCM_STREAMS.get(str(message_id))
        if ctx is None or ctx.closed:
            return
        ctx.closed = True
        consumers = list(ctx.consumers)
    for q in consumers:
        q.put(_SENTINEL)
    LOGGER.debug(
        "audio_stream close_pcm: message_id=%s consumers=%d",
        message_id, len(consumers),
    )


def subscribe_pcm(message_id: str) -> "Optional[Queue[Optional[bytes]]]":
    """Subscribe a new consumer to the PCM broadcast.

    Supports subscribe-before-open: if no open_pcm_stream has happened yet,
    creates a placeholder context so this consumer's queue is registered.
    A later open_pcm_stream will fill in sample_rate / channels while
    preserving the queue.
    """
    if not message_id:
        return None
    q: "Queue[Optional[bytes]]" = Queue()
    with _STREAMS_LOCK:
        ctx = _PCM_STREAMS.get(str(message_id))
        if ctx is None:
            ctx = _PcmStreamContext(sample_rate=0, channels=0)
            _PCM_STREAMS[str(message_id)] = ctx
            LOGGER.debug(
                "audio_stream subscribe_pcm (before-open): message_id=%s "
                "(placeholder ctx created)",
                message_id,
            )
        for frame in ctx.frames:
            q.put(frame)
        if ctx.closed:
            q.put(_SENTINEL)
        else:
            ctx.consumers.append(q)
    return q


def get_pcm_stream_info(message_id: str):
    """Return ``(sample_rate, channels)`` if the PCM stream is open with
    valid metadata, else ``None``. Used by consumers that subscribed
    before open and need to wait for the open_pcm_stream to fill metadata.
    """
    if not message_id:
        return None
    with _STREAMS_LOCK:
        ctx = _PCM_STREAMS.get(str(message_id))
        if ctx is None or ctx.sample_rate == 0:
            return None
        return (ctx.sample_rate, ctx.channels)


def discard_pcm_stream(message_id: str) -> None:
    """Remove the PCM stream context."""
    if not message_id:
        return
    with _STREAMS_LOCK:
        _PCM_STREAMS.pop(str(message_id), None)
