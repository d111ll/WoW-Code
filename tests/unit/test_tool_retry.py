from __future__ import annotations

import pytest

import kama_claude.core.tools.invocation as inv_mod
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.types import ToolCallBlock
from kama_claude.core.tools.base import BaseTool, ToolResult
from kama_claude.core.tools.errors import RateLimitedError
from kama_claude.core.tools.invocation import invoke_tool
from kama_claude.core.tools.registry import ToolRegistry

# --- stub tools --------------------------------------------------------------

class _FailNTimes(BaseTool):
    """Fails with runtime_error for the first n calls, then succeeds."""
    idempotent = True
    name = "fail_n"
    description = "Fails n times then succeeds"
    input_schema: dict[str, object] = {"type": "object", "properties": {}, "required": []}

    def __init__(self, n: int, *, error_type: str = "runtime_error") -> None:
        self._remaining = n
        self._error_type = error_type

    async def invoke(self, params: dict[str, object]) -> ToolResult:
        if self._remaining > 0:
            self._remaining -= 1
            return ToolResult(content="transient error", is_error=True, error_type=self._error_type)
        return ToolResult(content="ok")


class _RateLimitedNTimes(BaseTool):
    """Raises RateLimitedError for the first n calls, then succeeds."""
    name = "rate_n"
    description = "Rate-limits n times then succeeds"
    input_schema: dict[str, object] = {"type": "object", "properties": {}, "required": []}

    def __init__(self, n: int) -> None:
        self._remaining = n

    async def invoke(self, params: dict[str, object]) -> ToolResult:
        if self._remaining > 0:
            self._remaining -= 1
            raise RateLimitedError("429 Too Many Requests")
        return ToolResult(content="ok")


class _AlwaysFails(BaseTool):
    idempotent = True
    name = "always_fail"
    description = "Always fails"
    input_schema: dict[str, object] = {"type": "object", "properties": {}, "required": []}

    def __init__(self, error_type: str = "runtime_error") -> None:
        self._error_type = error_type

    async def invoke(self, params: dict[str, object]) -> ToolResult:
        return ToolResult(content="permanent error", is_error=True, error_type=self._error_type)


# --- helper ------------------------------------------------------------------

def _call(name: str) -> ToolCallBlock:
    return ToolCallBlock(id="t1", name=name, input={})


async def _run(tool: BaseTool, *, monkeypatch: pytest.MonkeyPatch) -> tuple[ToolResult, list]:
    monkeypatch.setattr(inv_mod, "_RETRY_BASE_S", 0.0)
    registry = ToolRegistry()
    registry.register(tool)
    bus = EventBus()
    events: list = []

    async def _collect(e: object) -> None:
        events.append(e)

    bus.subscribe(_collect)
    result = await invoke_tool(registry, _call(tool.name), bus, run_id="r")
    return result, events


# --- tests -------------------------------------------------------------------


# 功能：验证 runtime_error 在首次失败后自动重试，最多 2 次，第 2 次成功时返回 ok
# 设计：_FailNTimes(1) 第一次返回 runtime_error，第二次成功；monkeypatch 消除 sleep 延迟
async def test_runtime_error_retries_and_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    result, events = await _run(_FailNTimes(1), monkeypatch=monkeypatch)
    assert not result.is_error
    assert result.content == "ok"
    failed_events = [e for e in events if e.type == "tool.call_failed"]  # type: ignore[attr-defined]
    assert len(failed_events) == 1
    assert failed_events[0].attempt == 1  # type: ignore[attr-defined]


# 功能：验证 rate_limited 异常触发重试，重试成功后返回正常结果
# 设计：_RateLimitedNTimes(1) 抛 RateLimitedError 一次，第二次成功；检查 error_class 字段
async def test_rate_limited_retries_and_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    result, events = await _run(_RateLimitedNTimes(1), monkeypatch=monkeypatch)
    assert not result.is_error
    failed_events = [e for e in events if e.type == "tool.call_failed"]  # type: ignore[attr-defined]
    assert len(failed_events) == 1
    assert failed_events[0].error_class == "rate_limited"  # type: ignore[attr-defined]


# 功能：验证 runtime_error 超过 2 次重试后最终返回失败，attempt 字段递增
# 设计：_AlwaysFails 三次都失败；断言最终结果 is_error + 收到 3 个 failed 事件，attempt 为 1/2/3
async def test_runtime_error_exhausts_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    result, events = await _run(_AlwaysFails("runtime_error"), monkeypatch=monkeypatch)
    assert result.is_error
    assert result.error_type == "runtime_error"
    failed_events = [e for e in events if e.type == "tool.call_failed"]  # type: ignore[attr-defined]
    assert len(failed_events) == 3
    attempts = [e.attempt for e in failed_events]  # type: ignore[attr-defined]
    assert attempts == [1, 2, 3]


# 功能：验证 rate_limited 耗尽重试后最终返回失败，error_class 为 rate_limited
# 设计：_RateLimitedNTimes(10) 始终抛异常，断言 3 个 failed 事件且 error_class 统一
async def test_rate_limited_exhausts_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    result, events = await _run(_RateLimitedNTimes(10), monkeypatch=monkeypatch)
    assert result.is_error
    assert result.error_type == "rate_limited"
    failed_events = [e for e in events if e.type == "tool.call_failed"]  # type: ignore[attr-defined]
    assert len(failed_events) == 3
    assert all(e.error_class == "rate_limited" for e in failed_events)  # type: ignore[attr-defined]


# 功能：验证 schema_error 不触发重试，直接失败
# 设计：_AlwaysFails("schema_error") 首次即 schema 错误，断言只发一次 failed 事件且 attempt=1
async def test_schema_error_no_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    result, events = await _run(_AlwaysFails("schema_error"), monkeypatch=monkeypatch)
    assert result.is_error
    assert result.error_type == "schema_error"
    failed_events = [e for e in events if e.type == "tool.call_failed"]  # type: ignore[attr-defined]
    assert len(failed_events) == 1
    assert failed_events[0].attempt == 1  # type: ignore[attr-defined]


# 功能：验证 timeout_error 不触发重试，直接失败
# 设计：SlowTool 配合极短超时触发 TimeoutError；断言只发一次 failed 事件，不重试（重试会再次超时）
async def test_timeout_no_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    class _SlowTool(BaseTool):
        name = "slow"
        description = "sleeps"
        input_schema: dict[str, object] = {"type": "object", "properties": {}, "required": []}

        async def invoke(self, params: dict[str, object]) -> ToolResult:
            await asyncio.sleep(60)
            return ToolResult(content="done")

    monkeypatch.setattr(inv_mod, "_RETRY_BASE_S", 0.0)
    registry = ToolRegistry()
    registry.register(_SlowTool())
    bus = EventBus()
    events: list = []

    async def _collect(e: object) -> None:
        events.append(e)

    bus.subscribe(_collect)
    result = await invoke_tool(registry, _call("slow"), bus, run_id="r", timeout=0.05)

    assert result.is_error
    assert result.error_type == "timeout"
    failed_events = [e for e in events if e.type == "tool.call_failed"]  # type: ignore[attr-defined]
    assert len(failed_events) == 1


# 功能：验证成功后的 tool.call_failed 事件中 error_class 字段存在且取值合法
# 设计：_FailNTimes(2) 两次失败后成功，检查所有 failed 事件的 error_class 均在合法枚举内
async def test_failed_event_has_valid_error_class(monkeypatch: pytest.MonkeyPatch) -> None:
    valid_classes = {
        "runtime_error",
        "transient_error",
        "command_failed",
        "subagent_failed",
        "not_found",
        "permission_error",
        "validation_error",
        "timeout",
        "schema_error",
        "permission_denied",
        "rate_limited",
    }
    result, events = await _run(_FailNTimes(2), monkeypatch=monkeypatch)
    assert not result.is_error
    for e in events:
        if e.type == "tool.call_failed":  # type: ignore[attr-defined]
            assert e.error_class in valid_classes  # type: ignore[attr-defined]


# 功能：验证非幂等工具（默认 idempotent=False）遇到 runtime_error 时绝不自动重试
# 设计：统计 invoke 调用次数并断言恰好为 1，防止有副作用的工具被重复执行
async def test_non_idempotent_runtime_error_does_not_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    class _NonIdempotentTool(BaseTool):
        name = "side_effect"
        description = "Has side effects"
        input_schema: dict[str, object] = {"type": "object", "properties": {}, "required": []}

        # 记录调用次数并返回 runtime_error
        async def invoke(self, params: dict[str, object]) -> ToolResult:
            nonlocal calls
            calls += 1
            return ToolResult(content="boom", is_error=True, error_type="runtime_error")

    result, events = await _run(_NonIdempotentTool(), monkeypatch=monkeypatch)
    assert result.is_error
    assert result.error_type == "runtime_error"
    assert calls == 1
    failed_events = [e for e in events if e.type == "tool.call_failed"]  # type: ignore[attr-defined]
    assert len(failed_events) == 1


# 功能：验证非幂等工具遇到 rate_limited 异常时仍允许重试（限流在副作用发生前触发）
# 设计：_RateLimitedNTimes 默认 idempotent=False，首次抛 RateLimitedError、第二次成功，验证重试安全生效
async def test_non_idempotent_rate_limited_still_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    tool = _RateLimitedNTimes(1)
    assert tool.idempotent is False
    result, events = await _run(tool, monkeypatch=monkeypatch)
    assert not result.is_error
    assert result.content == "ok"
    failed_events = [e for e in events if e.type == "tool.call_failed"]  # type: ignore[attr-defined]
    assert len(failed_events) == 1
    assert failed_events[0].error_class == "rate_limited"  # type: ignore[attr-defined]


# 功能：验证 BashTool 非零退出码分类为 command_failed 且通过 invoke_tool 时不触发重试
# 设计：执行 `exit 2` 走真实 BashTool + invoke_tool 链路，断言 error_type 和 failed 事件仅发 1 次
async def test_bash_nonzero_exit_command_failed_no_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    from kama_claude.core.tools.builtin.bash import BashTool

    monkeypatch.setattr(inv_mod, "_RETRY_BASE_S", 0.0)
    registry = ToolRegistry()
    registry.register(BashTool())
    bus = EventBus()
    events: list[object] = []

    # 收集事件用于断言重试次数
    async def _collect(e: object) -> None:
        events.append(e)

    bus.subscribe(_collect)
    tc = ToolCallBlock(id="b1", name="bash", input={"command": "exit 2"})
    result = await invoke_tool(registry, tc, bus, run_id="r")

    assert result.is_error
    assert result.error_type == "command_failed"
    failed_events = [e for e in events if e.type == "tool.call_failed"]  # type: ignore[attr-defined]
    assert len(failed_events) == 1
    assert failed_events[0].attempt == 1  # type: ignore[attr-defined]


# 功能：验证幂等工具抛出 FileNotFoundError / PermissionError / ValueError 时归类为确定性错误且不重试
# 设计：构造 idempotent=True 且抛出确定性异常的工具，断言对应 error_type 且 invoke 仅调用一次
@pytest.mark.parametrize(
    ("exc", "expected_class"),
    [
        (FileNotFoundError("no file"), "not_found"),
        (PermissionError("denied"), "permission_error"),
        (ValueError("bad value"), "validation_error"),
    ],
)
async def test_deterministic_exceptions_classified_and_not_retried(
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    expected_class: str,
) -> None:
    calls = 0

    class _RaisingIdempotentTool(BaseTool):
        idempotent = True
        name = "raising_ro"
        description = "Raises deterministic error"
        input_schema: dict[str, object] = {"type": "object", "properties": {}, "required": []}

        # 记录调用次数并抛出指定确定性异常
        async def invoke(self, params: dict[str, object]) -> ToolResult:
            nonlocal calls
            calls += 1
            raise exc

    result, events = await _run(_RaisingIdempotentTool(), monkeypatch=monkeypatch)
    assert result.is_error
    assert result.error_type == expected_class
    assert calls == 1
    failed_events = [e for e in events if e.type == "tool.call_failed"]  # type: ignore[attr-defined]
    assert len(failed_events) == 1
    assert failed_events[0].error_class == expected_class  # type: ignore[attr-defined]


# 功能：验证 transient_error 仅对幂等工具触发重试，非幂等工具不重试
# 设计：构造 idempotent=True 和 False 两个返回 transient_error 的工具，断言前者重试成功而后者只执行一次
async def test_transient_error_retries_only_when_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    idempotent_tool = _FailNTimes(1, error_type="transient_error")
    res_ok, events_ok = await _run(idempotent_tool, monkeypatch=monkeypatch)
    assert not res_ok.is_error
    assert res_ok.content == "ok"
    assert len([e for e in events_ok if e.type == "tool.call_failed"]) == 1  # type: ignore[attr-defined]

    calls = 0

    class _NonIdempotentTransient(BaseTool):
        idempotent = False
        name = "non_idem_transient"
        description = "Non-idempotent transient failure"
        input_schema: dict[str, object] = {"type": "object", "properties": {}, "required": []}

        # 记录调用次数并返回 transient_error
        async def invoke(self, params: dict[str, object]) -> ToolResult:
            nonlocal calls
            calls += 1
            return ToolResult(content="temp fail", is_error=True, error_type="transient_error")

    res_fail, events_fail = await _run(_NonIdempotentTransient(), monkeypatch=monkeypatch)
    assert res_fail.is_error
    assert res_fail.error_type == "transient_error"
    assert calls == 1
    assert len([e for e in events_fail if e.type == "tool.call_failed"]) == 1  # type: ignore[attr-defined]


# 功能：验证 AgentResultTool 对已取消或异常终止的后台任务归类为 subagent_failed 且不触发重试
# 设计：分别注册 cancelled 和抛异常的 asyncio.Task，经 invoke_tool 调用断言 failed 事件仅发 1 次
async def test_agent_result_terminal_states_do_not_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from kama_claude.core.context import ExecutionContext
    from kama_claude.core.subagent.registry import BackgroundTaskRegistry
    from kama_claude.core.subagent.tool import AgentResultTool

    monkeypatch.setattr(inv_mod, "_RETRY_BASE_S", 0.0)
    task_reg = BackgroundTaskRegistry()

    # 模拟长时间运行以便被取消的后台协程
    async def _hang() -> None:
        await asyncio.sleep(60)

    # 模拟执行失败抛出异常的后台协程
    async def _crash() -> None:
        raise RuntimeError("subagent boom")

    cancelled_task = asyncio.create_task(_hang())
    cancelled_task.cancel()
    try:
        await cancelled_task
    except asyncio.CancelledError:
        pass
    task_reg.register("r-cancel", cancelled_task, ExecutionContext("r-cancel", "g", 1))

    crashed_task = asyncio.create_task(_crash())
    try:
        await crashed_task
    except RuntimeError:
        pass
    task_reg.register("r-crash", crashed_task, ExecutionContext("r-crash", "g", 1))

    registry = ToolRegistry()
    registry.register(AgentResultTool(task_reg))

    for target_id in ("r-cancel", "r-crash"):
        bus = EventBus()
        events: list[object] = []

        # 收集事件用于验证不重试
        async def _collect(e: object) -> None:
            events.append(e)

        bus.subscribe(_collect)
        tc = ToolCallBlock(id=f"tc-{target_id}", name="agent_result", input={"run_id": target_id})
        result = await invoke_tool(registry, tc, bus, run_id="r-parent")
        assert result.is_error
        assert result.error_type == "subagent_failed"
        failed = [e for e in events if e.type == "tool.call_failed"]  # type: ignore[attr-defined]
        assert len(failed) == 1


# 功能：验证 TaskGetTool 缺失必填参数 task_id 时直接返回 schema_error 且不重试
# 设计：通过 invoke_tool 传空字典给 TaskGetTool，确认 params_model 拦截缺参而非抛 KeyError 重试
async def test_task_get_missing_param_returns_schema_error_no_retry(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    from kama_claude.core.task.manager import TaskManager
    from kama_claude.core.tools.builtin.task_get import TaskGetTool

    assert isinstance(tmp_path, Path)
    monkeypatch.setattr(inv_mod, "_RETRY_BASE_S", 0.0)
    registry = ToolRegistry()
    registry.register(TaskGetTool(TaskManager(tmp_path)))
    bus = EventBus()
    events: list[object] = []

    # 收集事件用于确认无重试
    async def _collect(e: object) -> None:
        events.append(e)

    bus.subscribe(_collect)
    result = await invoke_tool(registry, ToolCallBlock(id="tg1", name="task_get", input={}), bus, run_id="r")
    assert result.is_error
    assert result.error_type == "schema_error"
    failed = [e for e in events if e.type == "tool.call_failed"]  # type: ignore[attr-defined]
    assert len(failed) == 1


# 功能：验证 McpTool 默认非幂等，MCP 错误不会触发自动重试
# 设计：用 stub client 抛 McpToolError 并计数，确认经 invoke_tool 调用仅执行 1 次
async def test_mcp_tool_default_non_idempotent_no_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    from kama_claude.core.mcp.client import McpToolDef, McpToolError
    from kama_claude.core.mcp.tool import McpTool

    calls = 0

    class _StubClient:
        # 模拟 MCP 工具调用失败并计数
        async def call_tool(self, name: str, arguments: dict[str, object]) -> str:
            nonlocal calls
            calls += 1
            raise McpToolError("boom")

    tool = McpTool(
        _StubClient(),  # type: ignore[arg-type]
        "srv",
        McpToolDef(name="mutate", description="mutates external state"),
    )
    assert tool.idempotent is False
    result, events = await _run(tool, monkeypatch=monkeypatch)
    assert result.is_error
    assert calls == 1
    assert len([e for e in events if e.type == "tool.call_failed"]) == 1  # type: ignore[attr-defined]
