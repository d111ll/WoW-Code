from __future__ import annotations

import asyncio
import json
from typing import cast
from unittest.mock import AsyncMock, MagicMock

from kama_claude.core.bus.events import RunStartedEvent, StepStartedEvent
from kama_claude.core.transport.ipc_broadcaster import IpcEventBroadcaster


def _make_writer(*, drain_raises: Exception | None = None) -> asyncio.StreamWriter:
    writer = MagicMock(spec=asyncio.StreamWriter)
    if drain_raises is not None:
        writer.drain = AsyncMock(side_effect=drain_raises)
    else:
        writer.drain = AsyncMock()
    return cast(asyncio.StreamWriter, writer)


def _run_started(run_id: str = "r1") -> RunStartedEvent:
    return RunStartedEvent(run_id=run_id, goal="test", ts="2026-01-01T00:00:00Z")


# 功能：验证 subscribe 后 handle 将匹配 topic 的事件写入 writer，且内容是合法的 EventPushEnvelope
# 设计：用 MagicMock writer 捕获写入的字节，反序列化后断言 kind 和 event.type，排除对网络层的依赖
async def test_subscriber_receives_matching_event() -> None:
    broadcaster = IpcEventBroadcaster()
    writer = _make_writer()
    broadcaster.subscribe(writer, topics=["run.*"])

    await broadcaster.handle(_run_started())

    writer.write.assert_called_once()  # type: ignore[attr-defined]
    data = json.loads(writer.write.call_args[0][0].rstrip(b"\n"))  # type: ignore[attr-defined]
    assert data["kind"] == "event"
    assert data["event"]["type"] == "run.started"


# 功能：验证无订阅时 handle 不向任何 writer 写入数据
# 设计：创建 broadcaster 但不 subscribe，调用 handle 后断言 write 从未被调用，验证空 fan-out 的边界情况
async def test_no_subscription_no_write() -> None:
    broadcaster = IpcEventBroadcaster()
    writer = _make_writer()

    await broadcaster.handle(_run_started())

    writer.write.assert_not_called()  # type: ignore[attr-defined]


# 功能：验证 topic glob "step.*" 匹配 step.started 但不匹配 run.started
# 设计：向同一 broadcaster 发布两种事件，断言 write 只被调用一次，验证 fnmatch 语义的 glob 边界行为
async def test_topic_glob_matches_step_not_run() -> None:
    broadcaster = IpcEventBroadcaster()
    writer = _make_writer()
    broadcaster.subscribe(writer, topics=["step.*"])

    step_event = StepStartedEvent(run_id="r1", step=1, ts="2026-01-01T00:00:00Z")
    run_event = _run_started()

    await broadcaster.handle(step_event)
    await broadcaster.handle(run_event)

    assert writer.write.call_count == 1  # type: ignore[attr-defined]
    data = json.loads(writer.write.call_args[0][0].rstrip(b"\n"))  # type: ignore[attr-defined]
    assert data["event"]["type"] == "step.started"


# 功能：验证 scope="global" 的订阅能收到任意 run_id 的事件
# 设计：发布两个不同 run_id 的事件，断言两次都写入，确认 global scope 不过滤 run_id 字段
async def test_scope_global_receives_all_run_ids() -> None:
    broadcaster = IpcEventBroadcaster()
    writer = _make_writer()
    broadcaster.subscribe(writer, topics=["run.*"], scope="global")

    await broadcaster.handle(_run_started("r1"))
    await broadcaster.handle(_run_started("r2"))

    assert writer.write.call_count == 2  # type: ignore[attr-defined]


# 功能：验证 scope="run:<id>" 只接收匹配 run_id 的事件，过滤其他 run_id
# 设计：订阅 scope="run:abc"，发布 run_id="abc" 和 run_id="xyz"，断言只写入一次，验证 run-specific scope 的过滤语义
async def test_scope_run_specific_filters_other_run_ids() -> None:
    broadcaster = IpcEventBroadcaster()
    writer = _make_writer()
    broadcaster.subscribe(writer, topics=["run.*"], scope="run:abc")

    await broadcaster.handle(_run_started("abc"))
    await broadcaster.handle(_run_started("xyz"))

    assert writer.write.call_count == 1  # type: ignore[attr-defined]


# 功能：验证 unsubscribe 后 handle 不再向该 writer 发送事件
# 设计：先 subscribe 再 unsubscribe，再调用 handle，断言 write 从未被调用，验证订阅生命周期的正确性
async def test_unsubscribe_stops_delivery() -> None:
    broadcaster = IpcEventBroadcaster()
    writer = _make_writer()
    broadcaster.subscribe(writer, topics=["run.*"])
    broadcaster.unsubscribe(writer)

    await broadcaster.handle(_run_started())

    writer.write.assert_not_called()  # type: ignore[attr-defined]


# 功能：验证写入失败（ConnectionResetError）后订阅自动移除，下次 handle 不再尝试写入
# 设计：drain() 抛出 ConnectionResetError 触发死连接清理；断言第二次 handle 时 write 未被调用；
#       第一次 write 在 drain 前已执行，call_count==1 是预期行为而非被测点
async def test_dead_connection_removed_after_failure() -> None:
    broadcaster = IpcEventBroadcaster()
    writer = _make_writer(drain_raises=ConnectionResetError())
    broadcaster.subscribe(writer, topics=["run.*"])

    event = _run_started()
    await broadcaster.handle(event)  # drain fails → subscription removed

    assert writer.write.call_count == 1  # type: ignore[attr-defined]

    writer.write.reset_mock()  # type: ignore[attr-defined]
    await broadcaster.handle(event)  # no subscribers remain
    writer.write.assert_not_called()  # type: ignore[attr-defined]


# 功能：验证慢客户端阻塞 drain 时不会阻塞 handle() 返回，也不会拖慢其他快速客户端的推送
# 设计：同时订阅一个 drain 休眠 5s 的慢 writer 和一个快速 writer，断言 handle 在 0.5s 内返回且快速 writer 立即收到帧
async def test_slow_client_does_not_block_fast_client_or_handle() -> None:
    import time

    slow_writer = _make_writer()

    # 模拟 TCP 背压阻塞 5 秒
    async def _slow_drain() -> None:
        await asyncio.sleep(5.0)

    slow_writer.drain = AsyncMock(side_effect=_slow_drain)  # type: ignore[method-assign]
    fast_writer = _make_writer()

    broadcaster = IpcEventBroadcaster(drain_timeout_s=5.0)
    broadcaster.subscribe(slow_writer, topics=["run.*"])
    broadcaster.subscribe(fast_writer, topics=["run.*"])

    t0 = time.monotonic()
    await broadcaster.handle(_run_started("r-fast"))
    elapsed = time.monotonic() - t0

    try:
        assert elapsed < 0.5
        fast_writer.write.assert_called_once()  # type: ignore[attr-defined]
    finally:
        await broadcaster.close()


# 功能：验证 write_frame 通过单连接写锁串行化同一 StreamWriter 上的并发 write+drain
# 设计：并发触发两个 write_frame，在 drain 中检测最大并发深度，断言绝不超过 1
async def test_write_frame_serializes_concurrent_writes_on_same_writer() -> None:
    from kama_claude.core.transport._writer_lock import write_frame

    active = 0
    max_active = 0
    writer = _make_writer()

    # 记录 drain 并发深度，若无锁保护将达到 2
    async def _tracked_drain() -> None:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.02)
        active -= 1

    writer.drain = AsyncMock(side_effect=_tracked_drain)  # type: ignore[method-assign]
    await asyncio.gather(
        write_frame(writer, b'{"a":1}\n'),
        write_frame(writer, b'{"b":2}\n'),
    )
    assert max_active == 1
    assert writer.write.call_count == 2  # type: ignore[attr-defined]


# 功能：验证订阅者有界队列满时采用丢弃最旧事件策略，既不阻塞也不无限膨胀内存
# 设计：queue_maxsize=2 搭配阻塞的慢客户端连发 4 条事件，断言 handle 即时返回且 dropped 计数递增
async def test_queue_full_drops_oldest_without_blocking() -> None:
    blocked = asyncio.Event()
    writer = _make_writer()

    # 模拟长时间阻塞的客户端写通道
    async def _block_drain() -> None:
        await blocked.wait()

    writer.drain = AsyncMock(side_effect=_block_drain)  # type: ignore[method-assign]
    broadcaster = IpcEventBroadcaster(queue_maxsize=2, drain_timeout_s=5.0)
    broadcaster.subscribe(writer, topics=["run.*"])

    try:
        for idx in range(5):
            await broadcaster.handle(_run_started(f"r-{idx}"))
        assert broadcaster._subscriptions[0].dropped >= 1
    finally:
        blocked.set()
        await broadcaster.close()


# 功能：验证队满时高频 llm.token 优先丢弃自身，不会挤掉已在队列中的 permission.requested 等关键控制面事件
# 设计：queue_maxsize=2 且首条控制面事件阻塞在 drain 后入队第二条控制面事件，随后推入多条 llm.token，放行后断言关键事件完整送达
async def test_queue_full_drops_incoming_token_and_preserves_control_events() -> None:
    from kama_claude.core.bus.events import LlmTokenEvent, PermissionRequestedEvent

    first_started = asyncio.Event()
    release = asyncio.Event()
    written_types: list[str] = []
    writer = _make_writer()

    # 记录每帧写入的 event.type 并在首帧阻塞以填满队列
    def _record_write(data: bytes) -> None:
        parsed = json.loads(data.rstrip(b"\n"))
        written_types.append(parsed["event"]["type"])

    # 首帧阻塞等待放行，后续帧立即返回
    async def _gated_drain() -> None:
        if not first_started.is_set():
            first_started.set()
            await release.wait()

    writer.write.side_effect = _record_write  # type: ignore[attr-defined]
    writer.drain = AsyncMock(side_effect=_gated_drain)  # type: ignore[method-assign]

    broadcaster = IpcEventBroadcaster(queue_maxsize=2, drain_timeout_s=5.0)
    broadcaster.subscribe(writer, topics=["*"])

    try:
        await broadcaster.handle(_run_started("r1"))
        await asyncio.wait_for(first_started.wait(), timeout=1.0)
        # 队列容量为 2，填入两条关键事件使其满队
        await broadcaster.handle(
            PermissionRequestedEvent(
                run_id="r1",
                tool_use_id="tu-1",
                tool_name="bash",
                params={"command": "echo"},
                param_preview="command='echo'",
                session_id="s1",
                ts="t",
            )
        )
        await broadcaster.handle(StepStartedEvent(run_id="r1", step=1, ts="t"))
        # 此时队列已满，连续涌入多条 llm.token，应只丢弃 token 而不驱逐 permission.requested
        for i in range(4):
            await broadcaster.handle(LlmTokenEvent(run_id="r1", token=f"t{i}", ts="t"))

        assert broadcaster._subscriptions[0].dropped == 4
        release.set()
        await asyncio.sleep(0.05)
        assert "permission.requested" in written_types
        assert "step.started" in written_types
        assert "llm.token" not in written_types
    finally:
        release.set()
        await broadcaster.close()
