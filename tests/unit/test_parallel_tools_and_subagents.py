from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from kama_claude.core.bus.events import SubagentFinishedEvent
from kama_claude.core.context import ExecutionContext
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.types import LlmResponse, ToolCallBlock, UsageStats
from kama_claude.core.loop import AgentLoop, _partition_tool_calls
from kama_claude.core.permissions.policy import PermissionDecision, evaluate
from kama_claude.core.subagent.registry import BackgroundTaskRegistry
from kama_claude.core.subagent.tool import SpawnAgentTool, WaitAgentsTool
from kama_claude.core.tools.base import BaseTool, ToolResult
from kama_claude.core.tools.builtin.read_file import ReadFileTool
from kama_claude.core.tools.registry import ToolRegistry

# --- helpers -----------------------------------------------------------------


# 模拟带可控延迟与并发度追踪的只读工具
class _SlowReadTool(BaseTool):
    idempotent = True
    read_only = True
    name = "slow_read"
    description = "Sleeps briefly and returns tag"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"tag": {"type": "string"}, "delay": {"type": "number"}},
        "required": ["tag"],
    }

    # 初始化并发计数器和事件时间线记录
    def __init__(self, timeline: list[str] | None = None) -> None:
        self.in_flight = 0
        self.max_in_flight = 0
        self.cancelled_tags: list[str] = []
        self._timeline = timeline if timeline is not None else []

    # 休眠指定时长，记录起止事件并追踪最大并发数
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        tag = str(params["tag"])
        delay = float(params.get("delay", 0.08))  # type: ignore[arg-type]
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self._timeline.append(f"start:{tag}")
        try:
            await asyncio.sleep(delay)
            self._timeline.append(f"end:{tag}")
            return ToolResult(content=f"res:{tag}")
        except asyncio.CancelledError:
            self.cancelled_tags.append(tag)
            raise
        finally:
            self.in_flight -= 1


# 模拟写操作工具（read_only=False），用于验证与只读批次之间的严格因果隔离
class _WriteTool(BaseTool):
    idempotent = False
    read_only = False
    name = "mut_write"
    description = "Mutating write tool"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"tag": {"type": "string"}},
        "required": ["tag"],
    }

    # 绑定共享时间线记录列表
    def __init__(self, timeline: list[str]) -> None:
        self._timeline = timeline

    # 执行写操作并在时间线记录起止顺序
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        tag = str(params["tag"])
        self._timeline.append(f"start:{tag}")
        await asyncio.sleep(0.03)
        self._timeline.append(f"end:{tag}")
        return ToolResult(content=f"wrote:{tag}")


# 按预设响应队列依次返回的测试 Provider
class _SeqProvider:
    # 初始化响应迭代器
    def __init__(self, responses: list[LlmResponse]) -> None:
        self._iter = iter(responses)

    # 返回下一条预设响应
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
        return next(self._iter)


# --- Parallel Read-Only Tool Execution tests ---------------------------------


# 功能：验证同一 step 内多个只读工具真正并发执行，且按原始 LLM tool_calls 顺序回填 tool_result
# 设计：3 个分别耗时 0.15s/0.05s/0.02s 的只读调用同批触发，断言总耗时显著低于串行之和、并发度 >1 且消息结果严格按 t1/t2/t3 排序
async def test_parallel_read_only_tools_run_concurrently_and_preserve_order() -> None:
    read_tool = _SlowReadTool()
    reg = ToolRegistry()
    reg.register(read_tool)

    provider = _SeqProvider(
        [
            LlmResponse(
                stop_reason="tool_use",
                tool_calls=[
                    ToolCallBlock(id="t1", name="slow_read", input={"tag": "first", "delay": 0.15}),
                    ToolCallBlock(
                        id="t2", name="slow_read", input={"tag": "second", "delay": 0.05}
                    ),
                    ToolCallBlock(id="t3", name="slow_read", input={"tag": "third", "delay": 0.02}),
                ],
            ),
            LlmResponse(stop_reason="end_turn", text="ok"),
        ]
    )

    loop = AgentLoop(provider, reg, EventBus())
    ctx = ExecutionContext(run_id="r-par", goal="read 3", max_steps=5)
    t0 = time.monotonic()
    await loop.run(ctx)
    elapsed = time.monotonic() - t0

    assert ctx.status == "success"
    assert read_tool.max_in_flight == 3
    assert elapsed < 0.35
    blocks = ctx.messages[2]["content"]
    assert [b["tool_use_id"] for b in blocks] == ["t1", "t2", "t3"]
    assert [b["content"] for b in blocks] == ["res:first", "res:second", "res:third"]


# 功能：验证混合读写工具序列严格按因果分段（前只读并行 -> 写串行 -> 后只读并行），且越界只读路径强制串行
# 设计：单步下发 [r1, r2, w1, r3, r4]，通过共享 timeline 断言 w1 开始于 r1/r2 全部结束之后、r3/r4 开始于 w1 结束之后，并检验越界 read_file 分区
async def test_mixed_read_write_causal_order_and_outside_cwd_sequential() -> None:
    timeline: list[str] = []
    read_tool = _SlowReadTool(timeline)
    write_tool = _WriteTool(timeline)
    reg = ToolRegistry()
    reg.register(read_tool)
    reg.register(write_tool)
    reg.register(ReadFileTool())

    # 校验越界 read_file 不会被划入并发批次
    parts = _partition_tool_calls(
        [
            ToolCallBlock(id="a", name="read_file", input={"path": "README.md"}),
            ToolCallBlock(id="b", name="read_file", input={"path": "../outside.txt"}),
        ],
        reg,
    )
    assert [(is_par, [tc.id for tc in batch]) for is_par, batch in parts] == [
        (True, ["a"]),
        (False, ["b"]),
    ]

    provider = _SeqProvider(
        [
            LlmResponse(
                stop_reason="tool_use",
                tool_calls=[
                    ToolCallBlock(id="r1", name="slow_read", input={"tag": "r1", "delay": 0.05}),
                    ToolCallBlock(id="r2", name="slow_read", input={"tag": "r2", "delay": 0.05}),
                    ToolCallBlock(id="w1", name="mut_write", input={"tag": "w1"}),
                    ToolCallBlock(id="r3", name="slow_read", input={"tag": "r3", "delay": 0.05}),
                    ToolCallBlock(id="r4", name="slow_read", input={"tag": "r4", "delay": 0.05}),
                ],
            ),
            LlmResponse(stop_reason="end_turn", text="done"),
        ]
    )
    loop = AgentLoop(provider, reg, EventBus())
    ctx = ExecutionContext(run_id="r-mix", goal="mixed", max_steps=5)
    await loop.run(ctx)

    assert ctx.status == "success"
    w_start = timeline.index("start:w1")
    w_end = timeline.index("end:w1")
    assert timeline.index("end:r1") < w_start
    assert timeline.index("end:r2") < w_start
    assert w_end < timeline.index("start:r3")
    assert w_end < timeline.index("start:r4")


# 功能：验证 max_parallel_tools 信号量上限生效，且并发批次被取消时级联取消所有兄弟工具任务
# 设计：分别测试 5 个并行调用受 max_parallel_tools=2 限制；以及运行中 cancel loop 任务时所有慢读任务均收到 CancelledError
async def test_parallel_semaphore_cap_and_cancellation_cleanup() -> None:
    read_tool = _SlowReadTool()
    reg = ToolRegistry()
    reg.register(read_tool)

    provider = _SeqProvider(
        [
            LlmResponse(
                stop_reason="tool_use",
                tool_calls=[
                    ToolCallBlock(id=f"t{i}", name="slow_read", input={"tag": f"r{i}", "delay": 0.04})
                    for i in range(5)
                ],
            ),
            LlmResponse(stop_reason="end_turn", text="ok"),
        ]
    )
    loop = AgentLoop(provider, reg, EventBus(), max_parallel_tools=2)
    ctx = ExecutionContext(run_id="r-cap", goal="cap", max_steps=5)
    await loop.run(ctx)
    assert read_tool.max_in_flight == 2

    # 测试取消信号级联终止所有并发中的兄弟任务
    cancel_tool = _SlowReadTool()
    reg2 = ToolRegistry()
    reg2.register(cancel_tool)
    provider2 = _SeqProvider(
        [
            LlmResponse(
                stop_reason="tool_use",
                tool_calls=[
                    ToolCallBlock(id="c1", name="slow_read", input={"tag": "c1", "delay": 5.0}),
                    ToolCallBlock(id="c2", name="slow_read", input={"tag": "c2", "delay": 5.0}),
                ],
            ),
        ]
    )
    loop2 = AgentLoop(provider2, reg2, EventBus())
    ctx2 = ExecutionContext(run_id="r-cancel", goal="cancel", max_steps=5)
    task = asyncio.create_task(loop2.run(ctx2))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ctx2.status == "failed"
    assert ctx2.reason == "cancelled"
    assert sorted(cancel_tool.cancelled_tags) == ["c1", "c2"]


# --- WaitAgentsTool tests ----------------------------------------------------


# 功能：验证 wait_agents 支持 mode=any 提前唤醒、mode=all 全部汇总、超时不取消子任务以及参数/未知 ID 校验
# 设计：在 BackgroundTaskRegistry 注入受 Event 控制的快/慢后台任务，验证 any/all/timeout/去重/非法参数及默认 ALLOW 策略
async def test_wait_agents_tool_modes_timeout_and_validation() -> None:
    assert evaluate("wait_agents", {"run_ids": ["r1"]}) == PermissionDecision.ALLOW

    registry = BackgroundTaskRegistry()
    fast_gate = asyncio.Event()
    slow_gate = asyncio.Event()

    # 构造受控后台任务协程
    async def _worker(gate: asyncio.Event, ctx: ExecutionContext, text: str) -> None:
        await gate.wait()
        ctx.result = text
        ctx.mark_success()

    ctx_fast = ExecutionContext(run_id="bg-fast", goal="fast", max_steps=1)
    ctx_slow = ExecutionContext(run_id="bg-slow", goal="slow", max_steps=1)
    t_fast = asyncio.create_task(_worker(fast_gate, ctx_fast, "fast answer"))
    t_slow = asyncio.create_task(_worker(slow_gate, ctx_slow, "slow answer"))
    registry.register("bg-fast", t_fast, ctx_fast)
    registry.register("bg-slow", t_slow, ctx_slow)

    tool = WaitAgentsTool(registry)

    # 1. 参数校验：空列表、非法 timeout_s（含 bool True）、全未知 run_ids 与 registry 底层 nan 拦截
    bad_empty = await tool.invoke({"run_ids": []})
    assert bad_empty.is_error and bad_empty.error_type == "validation_error"
    bad_timeout = await tool.invoke({"run_ids": ["bg-fast"], "timeout_s": float("nan")})
    assert bad_timeout.is_error and bad_timeout.error_type == "validation_error"
    bad_bool = await tool.invoke({"run_ids": ["bg-fast"], "timeout_s": True})
    assert bad_bool.is_error and bad_bool.error_type == "validation_error"
    with pytest.raises(ValueError):
        await registry.wait(["bg-fast"], timeout_s=float("nan"))
    bad_unknown = await tool.invoke({"run_ids": ["missing-1"]})
    assert bad_unknown.is_error and bad_unknown.error_type == "not_found"

    # 1b. 通过 invoke_tool 调用 wait_agents：外层小 timeout 不得提前截断内部 timeout_s，且 bool 报 schema_error
    from kama_claude.core.tools.invocation import invoke_tool

    reg_wait = ToolRegistry()
    reg_wait.register(tool)
    bool_via_inv = await invoke_tool(
        reg_wait,
        ToolCallBlock(id="w-bool", name="wait_agents", input={"run_ids": ["bg-fast"], "timeout_s": True}),
        EventBus(),
        "r-wait",
    )
    assert bool_via_inv.is_error and bool_via_inv.error_type == "schema_error"

    via_inv = await invoke_tool(
        reg_wait,
        ToolCallBlock(id="w-t", name="wait_agents", input={"run_ids": ["bg-fast"], "timeout_s": 0.12}),
        EventBus(),
        "r-wait",
        timeout=0.05,
    )
    assert not via_inv.is_error
    assert "[running] bg-fast" in via_inv.content

    # 2. 超时返回 running 状态，但绝不取消仍在运行的后台任务
    timed = await tool.invoke({"run_ids": ["bg-fast", "bg-slow"], "mode": "all", "timeout_s": 0.05})
    assert not timed.is_error
    assert "[running] bg-fast" in timed.content
    assert not t_fast.cancelled() and not t_slow.cancelled()

    # 3. mode=any：放行 fast 后立即唤醒返回 fast 结果与 slow 运行中
    fast_gate.set()
    res_any = await tool.invoke(
        {"run_ids": ["bg-fast", "bg-slow", "bg-fast"], "mode": "any", "timeout_s": 5.0}
    )
    assert not res_any.is_error
    assert "[completed] bg-fast:\nfast answer" in res_any.content
    assert "[running] bg-slow: still running" in res_any.content

    # 4. mode=all：放行 slow 后返回两者结果并兼容部分未知 ID
    slow_gate.set()
    res_all = await tool.invoke(
        {"run_ids": ["bg-fast", "bg-slow", "missing-x"], "mode": "all", "timeout_s": 5.0}
    )
    assert not res_all.is_error
    assert "completed=2 running=0 unknown=1" in res_all.content
    assert "[completed] bg-slow:\nslow answer" in res_all.content
    assert "[unknown] missing-x: not registered" in res_all.content

    # 5. 验证 cancelled 与未捕获异常后台任务分别报告 [cancelled] 与 [failed]
    ctx_c = ExecutionContext(run_id="bg-cancel", goal="c", max_steps=1)
    t_cancel: asyncio.Task[None] = asyncio.create_task(asyncio.sleep(10.0))  # type: ignore[arg-type]
    t_cancel.cancel()
    await asyncio.gather(t_cancel, return_exceptions=True)
    registry.register("bg-cancel", t_cancel, ctx_c)

    # 抛出未捕获异常的后台任务
    async def _boom() -> None:
        raise RuntimeError("boom!")

    ctx_e = ExecutionContext(run_id="bg-err", goal="e", max_steps=1)
    t_err = asyncio.create_task(_boom())
    await asyncio.gather(t_err, return_exceptions=True)
    registry.register("bg-err", t_err, ctx_e)

    res_term = await tool.invoke({"run_ids": ["bg-cancel", "bg-err"], "mode": "all", "timeout_s": 1.0})
    assert not res_term.is_error
    assert "[cancelled] bg-cancel:" in res_term.content
    assert "[failed] bg-err: Subagent raised an exception: boom!" in res_term.content


# 功能：验证启用 PermissionManager 且只读工具策略为 ASK 时，同批调用串行执行使第 1 次 always_allow 惠及后续调用
# 设计：配置 slow_read 为 ASK，单步下发 3 次 slow_read，首弹窗回复 always_allow，断言仅弹出 1 次审批请求而非 3 次
async def test_parallel_partition_serializes_ask_tools_so_always_allow_reuses() -> None:
    from kama_claude.core.bus.events import PermissionRequestedEvent
    from kama_claude.core.permissions.manager import PermissionManager
    from kama_claude.core.permissions.policy import ToolPolicy

    read_tool = _SlowReadTool()
    reg = ToolRegistry()
    reg.register(read_tool)

    pm = PermissionManager(policies={"slow_read": ToolPolicy(default=PermissionDecision.ASK)})
    bus = EventBus()
    prompt_ids: list[str] = []

    # 监听权限请求并在收到首条后回复 always_allow
    async def _auto_approve(e: BaseModel) -> None:
        if isinstance(e, PermissionRequestedEvent):
            prompt_ids.append(e.tool_use_id)
            pm.respond(e.tool_use_id, "always_allow")

    bus.subscribe(_auto_approve)
    provider = _SeqProvider(
        [
            LlmResponse(
                stop_reason="tool_use",
                tool_calls=[
                    ToolCallBlock(id="p1", name="slow_read", input={"tag": "a", "delay": 0.01}),
                    ToolCallBlock(id="p2", name="slow_read", input={"tag": "b", "delay": 0.01}),
                    ToolCallBlock(id="p3", name="slow_read", input={"tag": "c", "delay": 0.01}),
                ],
            ),
            LlmResponse(stop_reason="end_turn", text="done"),
        ]
    )
    loop = AgentLoop(provider, reg, bus, permission_manager=pm, session_id="s-ask")
    ctx = ExecutionContext(run_id="r-ask", goal="ask once", max_steps=5)
    await loop.run(ctx)

    assert ctx.status == "success"
    assert prompt_ids == ["p1"]


# --- Subagent Capability Parity tests ----------------------------------------


# 功能：验证 SpawnAgentTool 令子代理继承 global/project context、按 profile 注入 MCP 工具、挂载独立 Compactor 且取消时发布 finished 事件
# 设计：向 SpawnAgentTool 注入上下文、虚拟 MCP 工具与触发自动压缩的 provider，断言子系统提示词、工具表、独立摘要落盘及取消清理
async def test_subagent_inherits_context_mcp_tools_compactor_and_finish_event(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_systems: list[str] = []
    captured_tool_names: list[list[str]] = []

    class _DummyMcpTool(BaseTool):
        # 初始化可控名称的虚拟 MCP 工具
        def __init__(self, tool_name: str) -> None:
            self.name = tool_name
            self.description = "Mock MCP tool"
            self.input_schema: dict[str, Any] = {"type": "object", "properties": {}}

        # 返回固定 MCP 结果
        async def invoke(self, params: dict[str, object]) -> ToolResult:
            return ToolResult(content="mcp ok")

    class _SubagentCompactProvider:
        # 初始化步数计数
        def __init__(self) -> None:
            self._n = 0

        # 捕获子代理 system 与 tools，首步触发子代理独立自动压缩，次步结束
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
            if run_id == "compact":
                return LlmResponse(
                    stop_reason="end_turn",
                    text="## 1. Original Goal\nChild summary",
                    usage=UsageStats(40, 15, context_pct=0.01),
                )
            self._n += 1
            captured_systems.append(system or "")
            captured_tool_names.append([str(t.get("name", "")) for t in tool_schemas])
            if self._n == 1:
                return LlmResponse(
                    stop_reason="tool_use",
                    tool_calls=[ToolCallBlock(id="m1", name="mcp_docs__search", input={})],
                    usage=UsageStats(180_000, 20, context_pct=0.90),
                )
            return LlmResponse(stop_reason="end_turn", text="child finished cleanly")

    # 在临时项目写入带 allowed_tools 过滤的自定义角色，验证仅允许的 MCP 工具被注入
    agents_dir = tmp_path / ".kama" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "mcp_reader.toml").write_text(
        '[agent]\n'
        'description = "mcp reader"\n'
        'system_prompt = "Read via MCP."\n'
        'allowed_tools = ["mcp_docs__search", "wait_agents"]\n'
        'model = ""\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    bus = EventBus()
    finished_events: list[SubagentFinishedEvent] = []

    # 收集父总线收到的子代理结束事件
    async def _collect(e: BaseModel) -> None:
        if isinstance(e, SubagentFinishedEvent):
            finished_events.append(e)

    bus.subscribe(_collect)

    task_reg = BackgroundTaskRegistry()
    tool = SpawnAgentTool(
        provider=_SubagentCompactProvider(),
        parent_bus=bus,
        parent_run_id="parent-1",
        permission_manager=None,
        max_steps=5,
        task_registry=task_reg,
        runs_dir=tmp_path / "runs",
        session_id="sess-sub",
        global_context="GLOBAL_RULE_XYZ",
        project_context="PROJECT_CONVENTION_ABC",
        mcp_tools=[_DummyMcpTool("mcp_docs__search"), _DummyMcpTool("mcp_secret__drop")],
        compact_threshold=0.80,
    )
    res = await tool.invoke(
        {"description": "check parity", "prompt": "do work", "subagent_type": "mcp_reader"}
    )

    assert not res.is_error
    assert "child finished cleanly" in res.content
    assert "GLOBAL_RULE_XYZ" in captured_systems[0]
    assert "PROJECT_CONVENTION_ABC" in captured_systems[0]
    assert "mcp_docs__search" in captured_tool_names[0]
    assert "mcp_secret__drop" not in captured_tool_names[0]
    assert "wait_agents" in captured_tool_names[0]
    # 子代理独立 Compactor 应在子 run 目录写出 summary_*.md
    summaries = list((tmp_path / "runs").rglob("summary_*.md"))
    assert len(summaries) == 1
    assert len(finished_events) == 1
    assert finished_events[0].status == "success"

    # 验证后台子代理在启动瞬间（tick-0）即被 cancel_all() 取消时，仍发布配对的 SubagentFinishedEvent(failed)
    bg_res = await tool.invoke(
        {
            "description": "instant cancel",
            "prompt": "work",
            "run_in_background": True,
        }
    )
    assert not bg_res.is_error
    await task_reg.cancel_all()
    assert len(finished_events) == 2
    assert finished_events[1].status == "failed"
