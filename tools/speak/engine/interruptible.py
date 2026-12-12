"""合成を「待っている側だけ先に抜けられる」形で呼ぶ、全エンジン共通の呼び出し口。

再生ワーカーは 1 本のスレッドで発話を順に処理する。合成エンジンの中の待ち
(子プロセスの次の断片・HTTP の接続・応答ヘッダ・次のデータ) でそのスレッドが
止まると、発話の打ち切り (``playback_worker.reset_message_stream``) も、その次の
発話も動けない。ここでは合成を別スレッドで回し、``abort_event`` が立ったら
呼び出し側だけがすぐに抜ける。エンジンは打ち切りのことを何も知らなくてよい。

置いていかれた側のスレッドは、エンジンが次に制御を返したところでジェネレータを
閉じて終わる。エンジンの後片づけ (接続を閉じる・子プロセスの残りの応答を読み
捨てる) は、必ずそのスレッドが最後まで済ませる。待ち時間の上限は、打ち切りが
無いときと同じ、エンジン自身のタイムアウト。

同じエンジンを同時に二つの合成で使わないこと: 以前は再生ワーカーが 1 本しか
ないことがこれを守っていたが、先に抜けるとその守りが消える。そこで、合成が後片
づけまで終わるのを次の合成が待つ (``exclusive_use``)。合成ごとに独立していて
同時に使ってよいエンジン (``TTSEngine.concurrent_requests``) は待たない。
"""
from __future__ import annotations

import logging
import queue
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

LOGGER = logging.getLogger(__name__)

# 打ち切りに気づくまでの最長の遅れ (秒)
_POLL_INTERVAL = 0.05

_lock_creation = threading.Lock()


def _engine_lock(engine: Any) -> Optional[threading.Lock]:
    if getattr(engine, "concurrent_requests", False):
        return None
    with _lock_creation:
        lock = getattr(engine, "_exclusive_use_lock", None)
        if lock is None:
            lock = threading.Lock()
            engine._exclusive_use_lock = lock
        return lock


@contextmanager
def exclusive_use(engine: Any) -> Iterator[None]:
    """打ち切られた合成の後片づけが残っていれば、終わるのを待ってから使う。"""
    lock = _engine_lock(engine)
    if lock is None:
        yield
        return
    with lock:
        yield


def iter_interruptible(
    engine: Any,
    make_iter: Callable[[], Iterator[Any]],
    abort_event: threading.Event,
) -> Iterator[Any]:
    """``make_iter()`` の要素を順に返す。``abort_event`` が立ったら黙って終わる。

    エンジンの例外は、そのまま呼び出し側で上がる。打ち切りで終わったのか最後まで
    終わったのかは、呼び出し側が ``abort_event`` を見て区別する。途中で閉じた
    ときも、打ち切りと同じく後片づけを待たずに抜ける。
    """
    # 1 件だけ先に作っておく。消費側が流量制御で待つ間は、エンジンも待たせる。
    items: "queue.Queue[tuple]" = queue.Queue(maxsize=1)
    abandoned = threading.Event()

    def stopped() -> bool:
        return abandoned.is_set() or abort_event.is_set()

    def put(item: tuple) -> bool:
        while not stopped():
            try:
                items.put(item, timeout=_POLL_INTERVAL)
                return True
            except queue.Full:
                continue
        return False

    def produce() -> None:
        lock = _engine_lock(engine)
        if lock is not None:
            # 順番を待つ間に打ち切られたら、エンジンに触らずにやめる
            while not lock.acquire(timeout=_POLL_INTERVAL):
                if stopped():
                    return
        outcome = ("end", None)
        source = None
        try:
            if stopped():
                return
            source = make_iter()
            for item in source:
                if not put(("item", item)):
                    return
        except BaseException as exc:  # 呼び出し側は必ず結末を受け取る
            outcome = ("error", exc)
        finally:
            close = getattr(source, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    LOGGER.warning("voice-tts: closing a synthesis failed", exc_info=True)
            if lock is not None:
                lock.release()
        if not put(outcome) and outcome[0] == "error":
            LOGGER.debug("voice-tts: an abandoned synthesis failed: %s", outcome[1])

    threading.Thread(target=produce, name="voice-tts-synthesis", daemon=True).start()
    try:
        while not abort_event.is_set():
            try:
                kind, value = items.get(timeout=_POLL_INTERVAL)
            except queue.Empty:
                continue
            if abort_event.is_set() or kind == "end":
                return
            if kind == "error":
                raise value
            yield value
    finally:
        abandoned.set()


def call_interruptible(
    engine: Any, fn: Callable[[], Any], abort_event: threading.Event,
) -> Any:
    """``fn()`` の戻り値を返す。終わる前に ``abort_event`` が立ったら ``None``。"""

    def once() -> Iterator[Any]:
        yield fn()

    for result in iter_interruptible(engine, once, abort_event):
        return result
    return None
