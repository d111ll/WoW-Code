from __future__ import annotations

import asyncio
import fnmatch
import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime

from pydantic import BaseModel

from kama_claude.core.bus.envelope import EventPushEnvelope
from kama_claude.core.trace.record import TraceRecord
from kama_claude.core.trace.writer import TraceWriter
from kama_claude.core.transport._writer_lock import write_frame

logger = logging.getLogger(__name__)

_DEFAULT_QUEUE_MAXSIZE = 256
_DEFAULT_DRAIN_TIMEOUT_S = 10.0


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class _Subscription:
    sub_id: str
    writer: asyncio.StreamWriter
    topics: list[str]
    scope: str
    queue: asyncio.Queue[tuple[bytes, str | None, str]] = field(
        default_factory=lambda: asyncio.Queue(maxsize=_DEFAULT_QUEUE_MAXSIZE)
    )
    pump_task: asyncio.Task[None] | None = None
    dropped: int = 0


class IpcEventBroadcaster:
    # 初始化事件广播器，按订阅者建立有界队列与独立写协程消除慢客户端队头阻塞
    def __init__(
        self,
        trace: TraceWriter | None = None,
        *,
        queue_maxsize: int = _DEFAULT_QUEUE_MAXSIZE,
        drain_timeout_s: float = _DEFAULT_DRAIN_TIMEOUT_S,
    ) -> None:
        self._subscriptions: list[_Subscription] = []
        self._trace = trace
        self._queue_maxsize = queue_maxsize
        self._drain_timeout_s = drain_timeout_s

    # 注册一个客户端订阅并启动其独立推送协程（若事件循环运行中），返回 subscription_id
    def subscribe(
        self,
        writer: asyncio.StreamWriter,
        topics: list[str],
        scope: str = "global",
    ) -> str:
        sub_id = f"sub-{uuid.uuid4().hex[:8]}"
        sub = _Subscription(
            sub_id=sub_id,
            writer=writer,
            topics=topics,
            scope=scope,
            queue=asyncio.Queue(maxsize=self._queue_maxsize),
        )
        self._subscriptions.append(sub)
        self._ensure_pump(sub)
        return sub_id

    # 确保指定订阅者的消费协程已启动
    def _ensure_pump(self, sub: _Subscription) -> None:
        if sub.pump_task is not None and not sub.pump_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        sub.pump_task = loop.create_task(self._pump(sub))

    # 移除指定 writer 的所有订阅并取消其消费协程
    def unsubscribe(self, writer: asyncio.StreamWriter) -> None:
        kept: list[_Subscription] = []
        removed: list[_Subscription] = []
        for sub in self._subscriptions:
            if sub.writer is writer:
                removed.append(sub)
            else:
                kept.append(sub)
        self._subscriptions = kept
        try:
            current = asyncio.current_task()
        except RuntimeError:
            current = None
        for sub in removed:
            if sub.pump_task is not None and not sub.pump_task.done():
                if sub.pump_task is not current:
                    sub.pump_task.cancel()

    # 取消并等待所有订阅消费协程退出，用于服务端优雅停机
    async def close(self) -> None:
        tasks = [
            sub.pump_task
            for sub in self._subscriptions
            if sub.pump_task is not None and not sub.pump_task.done()
        ]
        self._subscriptions.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # 非阻塞将事件投递至各匹配订阅者的有界队列；队满时丢弃最旧事件防止反压 EventBus
    async def handle(self, event: BaseModel) -> None:
        event_dict = event.model_dump()
        event_type: str = event_dict.get("type", "")
        run_id: str | None = event_dict.get("run_id")
        payload: bytes | None = None
        enqueued = False

        for sub in list(self._subscriptions):
            if not self._matches_topic(event_type, sub.topics):
                continue
            if not self._matches_scope(run_id, sub.scope):
                continue
            self._ensure_pump(sub)
            if payload is None:
                envelope = EventPushEnvelope(event=event_dict)
                payload = envelope.model_dump_json().encode() + b"\n"
            if sub.queue.full():
                if event_type == "llm.token":
                    # 流式 token 优先丢弃自身，防止挤掉 permission.requested 等关键控制面事件
                    sub.dropped += 1
                    continue
                try:
                    sub.queue.get_nowait()
                    sub.dropped += 1
                    logger.warning(
                        "slow subscriber %s queue full; dropped oldest event (total=%d)",
                        sub.sub_id,
                        sub.dropped,
                    )
                except asyncio.QueueEmpty:
                    pass
            try:
                sub.queue.put_nowait((payload, run_id, event_type))
                enqueued = True
            except asyncio.QueueFull:
                sub.dropped += 1

        # 让出一次调度片，使快速客户端与单元测试可即时完成写入，而不阻塞于慢客户端 drain
        if enqueued:
            await asyncio.sleep(0)

    # 单订阅者独立写协程：在连接写锁下顺序发送帧，写入失败或超时自动清理死连接
    async def _pump(self, sub: _Subscription) -> None:
        try:
            while True:
                payload, run_id, event_type = await sub.queue.get()
                try:
                    if self._drain_timeout_s > 0:
                        await asyncio.wait_for(
                            write_frame(sub.writer, payload),
                            timeout=self._drain_timeout_s,
                        )
                    else:
                        await write_frame(sub.writer, payload)
                    if self._trace is not None:
                        client_id = str(sub.writer.get_extra_info("peername", "<unknown>"))
                        self._trace.emit(
                            TraceRecord(
                                ts=_now(),
                                direction="CORE→CLIENT",
                                layer="ipc",
                                kind="push",
                                run_id=run_id,
                                client_id=client_id,
                                data={"sub_id": sub.sub_id, "event_type": event_type},
                            )
                        )
                except (ConnectionResetError, BrokenPipeError, OSError, TimeoutError):
                    logger.debug("dead or stalled connection for sub %s, cleaning up", sub.sub_id)
                    self.unsubscribe(sub.writer)
                    return
        except asyncio.CancelledError:
            return

    # 检查事件类型是否匹配订阅的 topic 列表（支持 fnmatch glob 模式）
    @staticmethod
    def _matches_topic(event_type: str, topics: list[str]) -> bool:
        return any(fnmatch.fnmatch(event_type, pattern) for pattern in topics)

    # 检查事件 run_id 是否匹配订阅的 scope（global 全通，run:<id> 精确匹配）
    @staticmethod
    def _matches_scope(run_id: str | None, scope: str) -> bool:
        if scope == "global":
            return True
        if scope.startswith("run:"):
            return run_id == scope[4:]
        return False
