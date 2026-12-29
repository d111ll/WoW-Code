from __future__ import annotations

from pathlib import Path

import pytest

from kama_claude.core.bus.envelope import HandlerError
from kama_claude.core.events.bus import EventBus
from kama_claude.core.runner import RunOutcome
from kama_claude.core.session.manager import SESSION_CLOSED, SESSION_NOT_FOUND, SessionManager
from kama_claude.core.session.model import Session
from kama_claude.core.session.store import SessionStore


class _Runner:
    # 模拟 AgentRunner，将 run 新消息写入 thread 后返回成功
    async def run_and_capture(
        self,
        goal: str,
        *,
        run_id: str | None = None,
        session: Session | None = None,
        store: SessionStore | None = None,
        system_prompt_override: str | None = None,
        tool_whitelist: list[str] | None = None,
    ) -> RunOutcome:
        assert run_id is not None
        assert session is not None
        assert store is not None
        store.append_messages(
            session.id,
            [{"role": "assistant", "content": [{"type": "text", "text": f"done {goal}"}]}],
            run_id,
        )
        return RunOutcome(status="success", result="done", reason=None)


# 功能：验证 create 会创建 active session、写入 meta 并发布 session.created 事件
# 设计：用真实 SessionStore + EventBus 收集事件，覆盖 manager 与 store/bus 的协作边界
async def test_create_session_writes_meta_and_event(tmp_path: Path) -> None:
    events: list[object] = []
    bus = EventBus()

    async def collect(event: object) -> None:
        events.append(event)

    bus.subscribe(collect)
    store = SessionStore(tmp_path)
    manager = SessionManager(store, lambda: _Runner(), bus)  # type: ignore[arg-type]

    session = await manager.create("chat", "title")

    assert session.status == "active"
    assert store.read_meta(session.id).title == "title"
    assert [e.type for e in events] == ["session.created"]  # type: ignore[attr-defined]


# 功能：验证 chat session 处理一条消息后进入 waiting_for_input，并保留 user/assistant thread
# 设计：mock runner 主动追加 assistant 消息，确认 send_message 负责 user 消息、状态流转和 run_id 记录
async def test_send_message_chat_enters_waiting_and_writes_thread(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    manager = SessionManager(store, lambda: _Runner(), EventBus())  # type: ignore[arg-type]
    session = await manager.create("chat")

    run_id = await manager.send_message(session.id, "hello")

    loaded = store.read_meta(session.id)
    assert loaded.status == "waiting_for_input"
    assert loaded.run_ids == [run_id]
    messages = store.read_messages(session.id)
    assert messages[0] == {"role": "user", "content": "hello"}
    assert messages[1]["role"] == "assistant"


# 功能：验证 one_shot session 在单次消息完成后自动 closed
# 设计：复用 mock runner 的成功路径，聚焦 mode 对最终状态的影响，保证 kama run 的统一路径正确
async def test_one_shot_auto_closes(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    manager = SessionManager(store, lambda: _Runner(), EventBus())  # type: ignore[arg-type]
    session = await manager.create("one_shot")

    await manager.send_message(session.id, "hello")

    assert store.read_meta(session.id).status == "closed"


# 功能：验证不存在的 session_id 返回 session_not_found 错误码
# 设计：直接调用 get_history 的查找路径，断言 HandlerError code，覆盖 IPC handler 可结构化返回错误
async def test_missing_session_raises_handler_error(tmp_path: Path) -> None:
    manager = SessionManager(SessionStore(tmp_path), lambda: _Runner(), EventBus())  # type: ignore[arg-type]
    with pytest.raises(HandlerError) as exc:
        await manager.get_history("missing")
    assert exc.value.code == SESSION_NOT_FOUND


# 功能：验证 closed session 不能继续 send_message
# 设计：先显式 close，再发送消息，断言 session_closed 错误码，覆盖状态机拒绝路径
async def test_closed_session_rejects_message(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    manager = SessionManager(store, lambda: _Runner(), EventBus())  # type: ignore[arg-type]
    session = await manager.create("chat")
    await manager.close(session.id)

    with pytest.raises(HandlerError) as exc:
        await manager.send_message(session.id, "again")
    assert exc.value.code == SESSION_CLOSED


# 功能：验证调用 /skill args 时将 $ARGUMENTS 渲染进 system_prompt_override 而非保留原模板占位符
# 设计：自定义捕获 runner，向内建 /review 传入目标路径，断言 system_prompt_override 包含参数且不含 "$ARGUMENTS"
async def test_skill_renders_arguments_into_system_prompt(tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    class _CapturingRunner:
        # 捕获 runner 收到的 goal 和 system_prompt_override
        async def run_and_capture(
            self,
            goal: str,
            *,
            run_id: str | None = None,
            session: Session | None = None,
            store: SessionStore | None = None,
            system_prompt_override: str | None = None,
            tool_whitelist: list[str] | None = None,
        ) -> RunOutcome:
            captured["goal"] = goal
            captured["system_prompt_override"] = system_prompt_override
            return RunOutcome(status="success", result="ok", reason=None)

    store = SessionStore(tmp_path)
    manager = SessionManager(store, lambda: _CapturingRunner(), EventBus())  # type: ignore[arg-type]
    session = await manager.create("chat")
    await manager.send_message(session.id, "/review src/core")

    sys_prompt = str(captured["system_prompt_override"])
    assert "src/core" in sys_prompt
    assert "$ARGUMENTS" not in sys_prompt


# 功能：验证手动 compact 支持空历史早退保护、延迟加载 provider_factory 并发布 ContextCompactedEvent
# 设计：先对空会话调用 compact 断言报错，再写入消息并用 provider_factory 压缩，断言发出事件且写入 summary 文件
async def test_manual_compact_empty_guard_lazy_provider_and_event(tmp_path: Path) -> None:
    from kama_claude.core.llm.types import LlmResponse, UsageStats

    class _FakeProvider:
        # 返回固定摘要用于测试手动压缩
        async def chat(
            self,
            messages: list[dict[str, object]],
            tool_schemas: list[dict[str, object]],
            bus: EventBus,
            run_id: str,
            *,
            step: int = 0,
            system: str | None = None,
        ) -> LlmResponse:
            return LlmResponse(
                stop_reason="end_turn",
                text="## 1. Original Goal\nSummary",
                usage=UsageStats(input_tokens=50, output_tokens=15),
            )

    events: list[object] = []
    bus = EventBus()

    # 收集事件用于断言 context.compacted
    async def collect(e: object) -> None:
        events.append(e)

    bus.subscribe(collect)
    factory_calls = 0

    # 记录延迟工厂调用次数
    def _factory() -> _FakeProvider:
        nonlocal factory_calls
        factory_calls += 1
        return _FakeProvider()

    store = SessionStore(tmp_path)
    manager = SessionManager(
        store,
        lambda: _Runner(),  # type: ignore[arg-type]
        bus,
        provider_factory=_factory,  # type: ignore[arg-type]
    )
    session = await manager.create("chat")
    assert factory_calls == 0

    with pytest.raises(HandlerError) as exc:
        await manager.compact(session.id)
    assert exc.value.code == -32021
    assert factory_calls == 1

    store.append_message(session.id, "user", "hello")
    store.append_message(session.id, "assistant", "world")
    res = await manager.compact(session.id, focus="keep hello")
    assert res.summary_tokens == 15
    assert factory_calls == 1  # 已缓存，不重复构造
    assert any(getattr(e, "type", None) == "context.compacted" for e in events)
    assert len(list(store.session_dir(session.id).glob("summary_*.md"))) == 1


# 功能：验证 SessionManager 重启后自动从磁盘恢复历史会话索引、支持 list_sessions 与 resume（含越界拦截）
# 设计：在第一个 manager 创建/关闭会话并模拟崩溃遗留 active 状态，再新建第二个 manager 验证恢复、过滤与安全校验
async def test_session_manager_hydrates_lists_and_resumes_after_restart(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    mgr1 = SessionManager(store, lambda: _Runner(), EventBus())  # type: ignore[arg-type]

    s_chat_crashed = await mgr1.create("chat", "crashed chat")
    s_chat_closed = await mgr1.create("chat", "closed chat")
    await mgr1.close(s_chat_closed.id)
    s_oneshot_closed = await mgr1.create("one_shot", "one shot")
    await mgr1.close(s_oneshot_closed.id)

    # 模拟守护进程重启：用同一 SessionStore 构造全新 SessionManager
    events: list[object] = []
    bus2 = EventBus()

    # 收集恢复事件
    async def collect(e: object) -> None:
        events.append(e)

    bus2.subscribe(collect)
    mgr2 = SessionManager(store, lambda: _Runner(), bus2)  # type: ignore[arg-type]

    open_list = mgr2.list_sessions(include_closed=False)
    assert [x["session_id"] for x in open_list] == [s_chat_crashed.id]
    assert open_list[0]["status"] == "waiting_for_input"

    all_list = mgr2.list_sessions(include_closed=True)
    assert len(all_list) == 3

    reopened = await mgr2.resume(s_chat_closed.id)
    assert reopened.status == "waiting_for_input"
    assert any(getattr(e, "type", None) == "session.resumed" for e in events)

    with pytest.raises(HandlerError) as exc_one:
        await mgr2.resume(s_oneshot_closed.id)
    assert exc_one.value.code == SESSION_CLOSED

    for bad_sid in ("../evil", "D:evil", ".", "bad\x00id"):
        with pytest.raises(HandlerError) as exc_trav:
            await mgr2.resume(bad_sid)
        assert exc_trav.value.code == SESSION_NOT_FOUND


# 功能：验证 cancel_run 实时取消运行中的 run，并使 chat 会话优雅恢复为 waiting_for_input（可继续发送消息）
# 设计：构造阻塞在 asyncio.Event 的慢 runner，运行中途调用 cancel_run(session_id=...)，断言取消命中且会话解锁
async def test_cancel_run_interrupts_active_run_and_restores_waiting_state(tmp_path: Path) -> None:
    import asyncio

    started = asyncio.Event()
    cancelled_inside = asyncio.Event()

    class _SlowRunner:
        # 模拟长耗时执行并在被取消时标记事件
        async def run_and_capture(
            self,
            goal: str,
            *,
            run_id: str | None = None,
            session: Session | None = None,
            store: SessionStore | None = None,
            system_prompt_override: str | None = None,
            tool_whitelist: list[str] | None = None,
        ) -> RunOutcome:
            started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled_inside.set()
                raise
            return RunOutcome(status="success", result="ok", reason=None)

    events: list[object] = []
    bus = EventBus()

    # 收集事件用于验证 waiting_for_input 恢复
    async def collect(e: object) -> None:
        events.append(e)

    bus.subscribe(collect)
    store = SessionStore(tmp_path)
    mgr = SessionManager(store, lambda: _SlowRunner(), bus)  # type: ignore[arg-type]
    session = await mgr.create("chat", "cancel test")

    send_task = asyncio.create_task(mgr.send_message(session.id, "long job"))
    await asyncio.wait_for(started.wait(), timeout=2.0)

    cancelled, target_rid = mgr.cancel_run(session_id=session.id)
    assert cancelled is True
    assert target_rid != ""

    returned_rid = await asyncio.wait_for(send_task, timeout=2.0)
    assert returned_rid == target_rid
    assert cancelled_inside.is_set()
    assert store.read_meta(session.id).status == "waiting_for_input"
    assert any(getattr(e, "type", None) == "session.waiting_for_input" for e in events)
    # 取消不存在的活跃任务应安全返回 False
    assert mgr.cancel_run(session_id=session.id) == (False, "")


# 功能：验证父 AgentRunner 被取消时自动级联取消已派生的后台 subagent
# 设计：向 runner._task_registry 注册一个长休眠后台任务，取消父 run，断言后台任务同时被取消
async def test_runner_cancellation_cascades_to_background_subagents(tmp_path: Path) -> None:
    import asyncio

    from kama_claude.core.config import KamaConfig
    from kama_claude.core.context import ExecutionContext
    from kama_claude.core.llm.types import LlmResponse
    from kama_claude.core.runner import AgentRunner

    entered = asyncio.Event()

    class _HangingProvider:
        # 挂起等待取消信号
        async def chat(
            self,
            messages: list[dict[str, object]],
            tool_schemas: list[dict[str, object]],
            bus: EventBus,
            run_id: str,
            *,
            step: int = 0,
            system: str | None = None,
        ) -> LlmResponse:
            entered.set()
            await asyncio.sleep(60)
            return LlmResponse(stop_reason="end_turn", text="")

    # 模拟长时间运行的后台 subagent 任务
    async def _bg_work() -> None:
        await asyncio.sleep(60)

    runner = AgentRunner(
        KamaConfig(),
        provider=_HangingProvider(),  # type: ignore[arg-type]
        runs_dir=tmp_path,
    )
    bg_task = asyncio.create_task(_bg_work())
    runner._task_registry.register("sub-1", bg_task, ExecutionContext("sub-1", "bg", 1))

    parent_task = asyncio.create_task(runner.run_and_capture("parent"))
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    parent_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await parent_task

    assert bg_task.cancelled()
