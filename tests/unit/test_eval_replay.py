from __future__ import annotations

import json
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from kama_claude.cli.commands.eval_cmd import cmd_eval, cmd_replay
from kama_claude.core.config import KamaConfig
from kama_claude.core.context import ExecutionContext
from kama_claude.core.eval import (
    EvalHarness,
    EvalTask,
    EvalVariant,
    RecordedLlmTurn,
    RecordedToolOutcome,
    ReplayDivergenceError,
    ReplayLLMProvider,
    ReplayTool,
    TraceRunSnapshot,
    compute_percentile,
    default_comparison_variants,
    get_builtin_tasks,
    load_trace_run,
    load_trace_runs,
    render_comparison_markdown,
    replay_run,
)
from kama_claude.core.eval.harness import _ascii_bar, _materialize_workspace
from kama_claude.core.eval.tasks import _run_with_module
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.types import LlmResponse, ToolCallBlock, UsageStats
from kama_claude.core.loop import AgentLoop
from kama_claude.core.tools.base import BaseTool, ToolResult
from kama_claude.core.tools.invocation import invoke_tool
from kama_claude.core.tools.registry import ToolRegistry
from kama_claude.core.trace.provider import TracingProvider
from kama_claude.core.trace.record import TraceRecord
from kama_claude.core.trace.writer import TraceWriter


# 模拟一个支持思考块和工具调用的假 LLMProvider，用于录制真实 Trace 文件
class _RecordableProvider:
    # 初始化待依次返回的响应序列
    def __init__(self, responses: list[LlmResponse]) -> None:
        self._responses = list(responses)
        self._idx = 0

    # 按序返回预设 LlmResponse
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
        resp = self._responses[self._idx]
        self._idx += 1
        return resp


# 模拟一个会返回大文本的工具，用于验证录制与回放中的 Observation Masking 节省率
class _EchoLargeTool(BaseTool):
    name = "inspect_blob"
    description = "Inspect large blob"
    input_schema: dict[str, object] = {
        "type": "object",
        "properties": {"key": {"type": "string"}},
    }

    # 返回按 key 区分的大字符串内容
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        key = str(params.get("key", "default"))
        return ToolResult(content=f"[{key}] " + ("A" * 2400))


# 功能：验证真实 TracingProvider + TraceWriter 录制完整 Run（含 thinking_blocks、工具调用与大输出）后可零成本确定性回放且指标一致
# 设计：先通过真实 AgentLoop + TracingProvider 写出 daemon.jsonl，再调用 load_trace_run 与 replay_run 验证状态/步数/工具序列匹配及遮蔽压缩节省
@pytest.mark.asyncio
async def test_record_then_deterministic_replay_end_to_end(tmp_path: Path) -> None:
    trace_path = tmp_path / "daemon.jsonl"
    writer = TraceWriter(trace_path)
    await writer.start()
    bus = EventBus()

    # 将 EventBus 事件写入 TraceWriter，模拟 CoreApp 的全链路录制
    async def _trace_event(event: Any) -> None:
        d = event.model_dump()
        writer.emit(
            TraceRecord(
                ts=str(d.get("ts", "2026-01-01T00:00:00Z")),
                direction="CORE",
                layer="event",
                kind="event",
                run_id=d.get("run_id"),
                data=d,
            )
        )

    bus.subscribe(_trace_event)

    inner = _RecordableProvider(
        [
            LlmResponse(
                stop_reason="tool_use",
                thinking_blocks=[{"type": "thinking", "thinking": "step1 thought"}],
                tool_calls=[
                    ToolCallBlock(id="tc-1", name="inspect_blob", input={"key": "first"})
                ],
                usage=UsageStats(input_tokens=500, output_tokens=80, context_pct=0.05),
            ),
            LlmResponse(
                stop_reason="tool_use",
                tool_calls=[
                    ToolCallBlock(id="tc-2", name="inspect_blob", input={"key": "second"})
                ],
                usage=UsageStats(input_tokens=1500, output_tokens=90, context_pct=0.10),
            ),
            LlmResponse(
                stop_reason="tool_use",
                tool_calls=[
                    ToolCallBlock(id="tc-3", name="inspect_blob", input={"key": "third"})
                ],
                usage=UsageStats(input_tokens=2500, output_tokens=90, context_pct=0.15),
            ),
            LlmResponse(
                stop_reason="end_turn",
                text="All three blobs inspected.",
                usage=UsageStats(input_tokens=3500, output_tokens=50, context_pct=0.20),
            ),
        ]
    )
    traced = TracingProvider(inner, writer, include_payload=True)
    reg = ToolRegistry()
    reg.register(_EchoLargeTool())
    ctx = ExecutionContext(run_id="run-record-001", goal="inspect three blobs", max_steps=10)
    loop = AgentLoop(traced, reg, bus, mask_keep_recent=0)
    await loop.run(ctx)
    # 模拟 RunFinishedEvent（与 Runner 对齐）
    from kama_claude.core.bus.events import RunFinishedEvent, RunStartedEvent

    await bus.publish(RunStartedEvent(run_id=ctx.run_id, goal=ctx.goal, ts="2026-01-01T00:00:00Z"))
    await bus.publish(
        RunFinishedEvent(
            run_id=ctx.run_id,
            status=ctx.status,
            reason=ctx.reason,
            steps=ctx.step,
            ts="2026-01-01T00:00:05Z",
        )
    )
    await writer.stop()

    # 校验短前缀查找与 thinking_blocks 还原
    snap = load_trace_run(trace_path, run_id="run-record")
    assert snap.run_id == "run-record-001"
    assert len(snap.llm_turns) == 4
    assert snap.llm_turns[0].thinking_blocks == [
        {"type": "thinking", "thinking": "step1 thought"}
    ]
    assert len(snap.tool_outcomes) == 3

    # 开启 Observation Masking 回放，验证状态/步数/工具序列完全匹配且请求字符显著下降
    report = await replay_run(
        snap,
        mock_tools=True,
        strict=True,
        mask_keep_recent=1,
        mask_threshold=500,
        artifacts_dir=tmp_path / "replay_artifacts",
    )
    assert report.matched
    assert report.tool_sequence_match
    assert report.replayed_status == "success"
    assert report.replayed_steps == 4
    assert report.replayed_result == "All three blobs inspected."
    assert report.replayed_total_request_chars < report.original_total_request_chars
    assert report.context_chars_saved_pct > 0.0
    assert any(ev.get("type") == "llm.token" for ev in report.emitted_events)


# 功能：验证 load_trace_runs 能跳过坏行、合并同一 tool_use_id 重试后的最终结果并支持短前缀歧义报错
# 设计：手工写入含非 JSON 行、两次失败后最终成功的 tool_use_id 以及同前缀双 run 的 trace 文件进行边界断言
def test_load_trace_runs_malformed_lines_retries_and_prefix_disambiguation(tmp_path: Path) -> None:
    tp = tmp_path / "mixed.jsonl"
    records = [
        "{bad json line",
        json.dumps(
            {
                "ts": "2026-01-01T00:00:00Z",
                "direction": "CORE",
                "layer": "event",
                "kind": "event",
                "run_id": "abc-111",
                "data": {"type": "tool.call_started", "tool_use_id": "u1", "tool_name": "read", "params": {"p": "a"}},
            }
        ),
        json.dumps(
            {
                "ts": "2026-01-01T00:00:01Z",
                "direction": "CORE",
                "layer": "event",
                "kind": "event",
                "run_id": "abc-111",
                "data": {"type": "tool.call_failed", "tool_use_id": "u1", "tool_name": "read", "error_class": "transient_error", "error_message": "retry1", "elapsed_ms": 10},
            }
        ),
        json.dumps(
            {
                "ts": "2026-01-01T00:00:02Z",
                "direction": "CORE",
                "layer": "event",
                "kind": "event",
                "run_id": "abc-111",
                "data": {"type": "tool.call_finished", "tool_use_id": "u1", "tool_name": "read", "output": "final-ok", "elapsed_ms": 20},
            }
        ),
        json.dumps(
            {
                "ts": "2026-01-01T00:00:03Z",
                "direction": "LLM→CORE",
                "layer": "llm",
                "kind": "api_response",
                "run_id": "abc-222",
                "step": 1,
                "data": {"stop_reason": "end_turn", "text": "hi", "tool_calls": []},
            }
        ),
    ]
    tp.write_text("\n".join(records) + "\n", encoding="utf-8")

    runs = load_trace_runs(tp)
    assert set(runs.keys()) == {"abc-111", "abc-222"}
    assert len(runs["abc-111"].tool_outcomes) == 1
    assert not runs["abc-111"].tool_outcomes[0].is_error
    assert runs["abc-111"].tool_outcomes[0].output == "final-ok"

    # 不传 run_id 时优先选最新带 llm_turns 的 run
    latest = load_trace_run(tp)
    assert latest.run_id == "abc-222"

    # 模糊前缀必须报错提示歧义
    with pytest.raises(ValueError, match="ambiguous"):
        load_trace_run(tp, run_id="abc-")
    with pytest.raises(KeyError):
        load_trace_run(tp, run_id="missing")


# 功能：验证 ReplayTool 精确参数匹配、FIFO 回退、strict 模式报错，以及 ReplayLLMProvider 在压缩调用时不消耗游标
# 设计：分别测试 ReplayTool 的参数乱序命中与 strict 拒配，再测试 ReplayLLMProvider 遇到 step=0 无工具压缩请求后仍能正确返回下一录制轮次
@pytest.mark.asyncio
async def test_replay_tool_matching_and_compactor_cursor_isolation() -> None:
    outcomes = [
        RecordedToolOutcome(tool_use_id="1", tool_name="calc", params={"a": 1, "b": 2}, output="3"),
        RecordedToolOutcome(tool_use_id="2", tool_name="calc", params={"a": 5, "b": 6}, output="11"),
    ]
    tool_loose = ReplayTool("calc", outcomes, strict=False)
    # 先调用第 2 个参数（键顺序不同），应按规范化 JSON 精确命中
    r1 = await tool_loose.invoke({"b": 6, "a": 5})
    assert not r1.is_error and r1.content == "11"
    # 未知参数在非 strict 模式下回退 FIFO 剩余项
    r2 = await tool_loose.invoke({"a": 99})
    assert not r2.is_error and r2.content == "3"

    tool_strict = ReplayTool("calc", outcomes, strict=True)
    r_bad = await tool_strict.invoke({"a": 99})
    assert r_bad.is_error

    provider = ReplayLLMProvider(
        [RecordedLlmTurn(step=1, stop_reason="end_turn", text="real-answer")],
        strict=True,
    )
    bus = EventBus()
    # Compactor 请求（step=0 且 tool_schemas=[]）不得消耗录制轮次
    comp_resp = await provider.chat([{"role": "user", "content": "summarize"}], [], bus, "r1", step=0)
    assert "Compacted" in comp_resp.text
    real_resp = await provider.chat([{"role": "user", "content": "go"}], [{"name": "x"}], bus, "r1", step=1)
    assert real_resp.text == "real-answer"
    # 耗尽后 strict 模式抛 ReplayDivergenceError
    with pytest.raises(ReplayDivergenceError):
        await provider.chat([{"role": "user", "content": "more"}], [{"name": "x"}], bus, "r1", step=2)


# 功能：验证内置 24 题基准套件结构完整，且每道题的 verifier 在未修改初始代码前必定失败（非空壳断言）
# 设计：将全部 24 题初始文件物化到各自临时目录并立即运行 verifier，确保 0 道题不改代码就能侥幸通过
def test_builtin_24_tasks_coverage_and_non_tautological_verifiers(tmp_path: Path) -> None:
    tasks = get_builtin_tasks()
    assert len(tasks) == 24
    assert len({t.id for t in tasks}) == 24
    by_cat: dict[str, int] = {}
    for task in tasks:
        by_cat[task.category] = by_cat.get(task.category, 0) + 1
        ws = tmp_path / task.id
        ws.mkdir()
        _materialize_workspace(task, ws)
        passed, _ = task.verifier(ws)
        assert not passed, f"Task {task.id} verifier passed before any agent edits!"
    assert by_cat == {"bugfix": 6, "feature": 6, "refactor": 6, "multi_file": 6}


# 功能：验证 EvalHarness 在离线模式下对全部 24 题执行 A/B 对比（无遮蔽 vs Observation Masking）并生成量化 Markdown 报告
# 设计：运行默认双变体对比，验证 24/24 Pass@1、优化变体真实降低 prompt 字符数、指标统计与 Markdown/JSON 渲染完整
@pytest.mark.asyncio
async def test_eval_harness_24_tasks_ab_comparison_and_markdown_report() -> None:
    tasks = get_builtin_tasks()
    variants = default_comparison_variants()
    harness = EvalHarness()
    report = await harness.compare_variants(tasks, variants, mode="offline")

    assert report.task_count == 24
    assert len(report.summaries) == 2
    base, opt = report.summaries[0], report.summaries[1]
    assert base.passed_tasks == 24 and base.pass_at_1 == 1.0
    assert opt.passed_tasks == 24 and opt.pass_at_1 == 1.0
    assert opt.total_prompt_chars < base.total_prompt_chars
    assert base.cache_hit_rate > 0.0
    assert base.p95_latency_ms >= base.p50_latency_ms > 0.0
    assert set(base.by_category.keys()) == {"bugfix", "feature", "refactor", "multi_file"}

    md = render_comparison_markdown(report)
    assert "# KamaClaude Eval Report" in md
    assert "`baseline_no_mask`" in md
    assert "`obs_mask_optimized`" in md
    assert "Breakdown by Category" in md
    data = report.to_dict()
    assert len(data["results"]) == 48


# 功能：验证 _materialize_workspace 拦截路径穿越文件并验证 compute_percentile 边界行为
# 设计：构造含 ../evil.py 的 EvalTask 确认抛 PermissionError；测试空列表、单元素、含 NaN 的百分位计算
def test_materialize_path_traversal_blocked_and_percentiles(tmp_path: Path) -> None:
    evil_task = EvalTask(
        id="evil",
        category="bugfix",
        title="evil",
        goal="evil",
        files={"../escape.py": "print('bad')"},
        verifier=lambda _p: (False, "no"),
        reference_turns=(),
    )
    with pytest.raises(PermissionError):
        _materialize_workspace(evil_task, tmp_path / "ws")

    assert compute_percentile([], 95) == 0.0
    assert compute_percentile([42], 95) == 42.0
    assert compute_percentile([10, 20, 30, 40, 50], 50) == 30.0
    assert abs(compute_percentile([10, 20, 30, 40, 50], 95) - 48.0) < 1e-6


# 功能：验证 CLI 子命令 cmd_replay 与 cmd_eval 的 JSON 输出、文件落盘与非法参数退出码
# 设计：用 capsys 与 tmp_path 端到端调用 cmd_replay（含严格分歧退出）和 cmd_eval（含 --compare 与 --output）
def test_cli_cmd_replay_and_cmd_eval(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trace_file = tmp_path / "daemon.jsonl"
    trace_file.write_text(
        json.dumps(
            {
                "ts": "2026-01-01T00:00:00Z",
                "direction": "CORE",
                "layer": "event",
                "kind": "event",
                "run_id": "cli-run-1",
                "data": {"type": "run.started", "goal": "hello"},
            }
        )
        + "\n"
        + json.dumps(
            {
                "ts": "2026-01-01T00:00:01Z",
                "direction": "LLM→CORE",
                "layer": "llm",
                "kind": "api_response",
                "run_id": "cli-run-1",
                "step": 1,
                "data": {"stop_reason": "end_turn", "text": "done", "tool_calls": []},
            }
        )
        + "\n"
        + json.dumps(
            {
                "ts": "2026-01-01T00:00:02Z",
                "direction": "CORE",
                "layer": "event",
                "kind": "event",
                "run_id": "cli-run-1",
                "data": {"type": "run.finished", "status": "success", "steps": 1},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = KamaConfig()
    cmd_replay("cli-run-1", cfg, trace_file=str(trace_file), strict=True, json_output=True)
    replay_out = json.loads(capsys.readouterr().out)
    assert replay_out["matched"] is True
    assert replay_out["replayed_steps"] == 1

    out_md = tmp_path / "eval_report.md"
    cmd_eval(cfg, mode="offline", category="bugfix", limit=2, compare=True, output=str(out_md))
    assert out_md.exists()
    content = out_md.read_text(encoding="utf-8")
    assert "baseline_no_mask" in content and "obs_mask_optimized" in content

    with pytest.raises(SystemExit):
        cmd_eval(cfg, limit=0)
    with pytest.raises(SystemExit):
        cmd_replay("nonexistent", cfg, trace_file=str(trace_file))

    # 验证 cmd_replay 在 strict 模式下步数/状态分歧时以非零退出码退出
    div_trace = tmp_path / "div.jsonl"
    div_trace.write_text(
        json.dumps(
            {
                "ts": "2026-01-01T00:00:00Z",
                "direction": "LLM→CORE",
                "layer": "llm",
                "kind": "api_response",
                "run_id": "div-1",
                "step": 1,
                "data": {"stop_reason": "end_turn", "text": "ok", "tool_calls": []},
            }
        )
        + "\n"
        + json.dumps(
            {
                "ts": "2026-01-01T00:00:01Z",
                "direction": "CORE",
                "layer": "event",
                "kind": "event",
                "run_id": "div-1",
                "data": {"type": "run.finished", "status": "failed", "steps": 5},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc_info:
        cmd_replay("div-1", cfg, trace_file=str(div_trace), strict=True)
    assert exc_info.value.code == 1

    # 验证自定义 EvalVariant 构造字段完整
    custom_var = EvalVariant(name="custom", mask_keep_recent=2, mask_threshold=800)
    assert custom_var.name == "custom"

    # 验证 TraceRunSnapshot 在 strict 模式下步数不匹配字段正确
    snap_mismatch = TraceRunSnapshot(
        run_id="div-1",
        goal="div",
        status="failed",
        steps=5,
        llm_turns=[RecordedLlmTurn(step=1, stop_reason="end_turn", text="ok")],
    )
    assert snap_mismatch.steps == 5

    # 验证 --output 空白路径与目标为已存在目录时清晰报错退出而非裸抛 OSError
    with pytest.raises(SystemExit) as bad_out_space:
        cmd_eval(cfg, mode="offline", limit=1, output="   ")
    assert bad_out_space.value.code == 2
    with pytest.raises(SystemExit) as bad_out_dir:
        cmd_eval(cfg, mode="offline", limit=1, output=str(tmp_path))
    assert bad_out_dir.value.code == 1


# 功能：验证 ReplayTool 回放 rate_limited 错误不触发退避休眠或偷取后续结果，且 strict=True 能捕获参数漂移与轮次耗尽分歧
# 设计：构造两条同工具录制记录（第 1 条 rate_limited、第 2 条成功）经 invoke_tool 验证零串味；构造参数失配与空轮次快照验证 strict 必判 matched=False
@pytest.mark.asyncio
async def test_replay_rate_limited_no_retry_and_strict_divergence_detection() -> None:
    outcomes = [
        RecordedToolOutcome(
            tool_use_id="1",
            tool_name="api",
            params={"q": "first"},
            is_error=True,
            output="429 limited",
            error_class="rate_limited",
        ),
        RecordedToolOutcome(
            tool_use_id="2",
            tool_name="api",
            params={"q": "second"},
            is_error=False,
            output="SECOND_OK",
        ),
    ]
    tool = ReplayTool("api", outcomes, strict=True)
    reg = ToolRegistry()
    reg.register(tool)
    bus = EventBus()

    r1 = await invoke_tool(reg, ToolCallBlock(id="1", name="api", input={"q": "first"}), bus, "r")
    assert r1.is_error
    assert r1.content == "429 limited"
    assert len(tool.invocations) == 1

    r2 = await invoke_tool(reg, ToolCallBlock(id="2", name="api", input={"q": "second"}), bus, "r")
    assert not r2.is_error
    assert r2.content == "SECOND_OK"

    # strict=True 参数漂移：即使后续 end_turn 且工具名序列一致，仍必须判定 matched=False
    drift_snap = TraceRunSnapshot(
        run_id="drift-1",
        goal="drift",
        status="success",
        steps=2,
        llm_turns=[
            RecordedLlmTurn(
                step=1,
                stop_reason="tool_use",
                tool_calls=[ToolCallBlock(id="u1", name="api", input={"q": "changed"})],
            ),
            RecordedLlmTurn(step=2, stop_reason="end_turn", text="done"),
        ],
        tool_outcomes=[
            RecordedToolOutcome(
                tool_use_id="u1",
                tool_name="api",
                params={"q": "original"},
                output="ok",
            )
        ],
    )
    drift_rep = await replay_run(drift_snap, mock_tools=True, strict=True)
    assert not drift_rep.matched
    assert any("no recorded outcome matching" in d for d in drift_rep.divergences)

    # strict=True 截断快照（status="unknown", steps=0, llm_turns=[]）不得假阳性 matched=True
    empty_snap = TraceRunSnapshot(run_id="empty-1", status="unknown", steps=0, llm_turns=[])
    empty_rep = await replay_run(empty_snap, mock_tools=True, strict=True)
    assert not empty_rep.matched
    assert any("Replay exhausted" in d for d in empty_rep.divergences)


# 功能：验证 load_trace_run 过滤 run_id="compact" 伪 Run、回填缺失 tool.call_started 的 params、支持重复 step FIFO 配对与默认临时目录自动压缩
# 设计：构造包含 compact 伪 run、缺失 tool.call_started 与重复 step 的 trace，校验加载后在未传 artifacts_dir 时 compact_threshold=0.05 真实触发压缩
@pytest.mark.asyncio
async def test_replay_filters_compact_run_backfills_params_and_auto_compacts(
    tmp_path: Path,
) -> None:
    tp = tmp_path / "compact_trace.jsonl"
    lines = [
        json.dumps(
            {
                "ts": "2026-01-01T00:00:00Z",
                "direction": "CORE→LLM",
                "layer": "llm",
                "kind": "api_call",
                "run_id": "real-1",
                "step": 1,
                "data": {"messages": [{"role": "user", "content": "a" * 100}], "tool_schemas": [{"name": "r"}]},
            }
        ),
        json.dumps(
            {
                "ts": "2026-01-01T00:00:01Z",
                "direction": "CORE→LLM",
                "layer": "llm",
                "kind": "api_call",
                "run_id": "real-1",
                "step": 1,
                "data": {"messages": [{"role": "user", "content": "b" * 200}], "tool_schemas": [{"name": "r"}]},
            }
        ),
        json.dumps(
            {
                "ts": "2026-01-01T00:00:02Z",
                "direction": "LLM→CORE",
                "layer": "llm",
                "kind": "api_response",
                "run_id": "real-1",
                "step": 1,
                "data": {
                    "stop_reason": "tool_use",
                    "text": "",
                    "tool_calls": [{"id": "u1", "name": "read_file", "input": {"path": "x.py"}}],
                    "usage": {"input_tokens": 500, "output_tokens": 50, "context_pct": 0.20},
                },
            }
        ),
        # 故意不写 tool.call_started，仅写 tool.call_finished 验证从 api_response.tool_calls 回填参数
        json.dumps(
            {
                "ts": "2026-01-01T00:00:03Z",
                "direction": "CORE",
                "layer": "event",
                "kind": "event",
                "run_id": "real-1",
                "data": {"type": "tool.call_finished", "tool_use_id": "u1", "tool_name": "read_file", "output": "content", "elapsed_ms": 5},
            }
        ),
        json.dumps(
            {
                "ts": "2026-01-01T00:00:04Z",
                "direction": "LLM→CORE",
                "layer": "llm",
                "kind": "api_response",
                "run_id": "real-1",
                "step": 1,
                "data": {"stop_reason": "end_turn", "text": "done", "tool_calls": []},
            }
        ),
        # Compactor 写入的 run_id="compact" 伪 Run 必须被过滤，不得被 load_trace_run() 默认选中
        json.dumps(
            {
                "ts": "2026-01-01T00:00:05Z",
                "direction": "LLM→CORE",
                "layer": "llm",
                "kind": "api_response",
                "run_id": "compact",
                "step": 0,
                "data": {"stop_reason": "end_turn", "text": "summary", "tool_calls": []},
            }
        ),
    ]
    tp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    snap = load_trace_run(tp)
    assert snap.run_id == "real-1"
    assert snap.tool_outcomes[0].params == {"path": "x.py"}
    assert all(t.request_chars > 0 for t in snap.llm_turns)

    # 未传 artifacts_dir 时 compact_threshold=0.05 仍须自动创建临时目录并触发真实 context.compacted
    rep = await replay_run(snap, mock_tools=True, strict=True, compact_threshold=0.05)
    assert rep.matched
    assert any(ev.get("type") == "context.compacted" for ev in rep.emitted_events)


# 功能：验证 _run_with_module 线程安全并发隔离、不被宿主同名模块遮蔽、不误删标准库模块且拦截越界路径
# 设计：在 sys.modules 注入同名宿主模块 models，双线程并发加载不同工作区并首次导入标准库 colorsys，校验各自读到正确值、宿主模块还原、colorsys 仍在 sys.modules
def test_run_with_module_concurrency_host_isolation_and_stdlib_preservation(
    tmp_path: Path,
) -> None:
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    (ws1 / "models.py").write_text("VAL = 1\n", encoding="utf-8")
    (ws1 / "app.py").write_text("import colorsys\nfrom models import VAL\nOUT = VAL\n", encoding="utf-8")
    (ws2 / "models.py").write_text("VAL = 2\n", encoding="utf-8")
    (ws2 / "app.py").write_text("from models import VAL\nOUT = VAL\n", encoding="utf-8")

    host_mod = types.ModuleType("models")
    host_mod.__dict__["VAL"] = 999
    had_models = "models" in sys.modules
    prev_models = sys.modules.get("models")
    sys.modules["models"] = host_mod
    results: dict[str, tuple[bool, str]] = {}

    # 线程入口：在独立工作区执行模块导入断言
    def _worker(key: str, ws: Path, expected: int) -> None:
        # 校验导入的模块输出与预期一致
        def _check(m: types.ModuleType) -> tuple[bool, str]:
            ok = getattr(m, "OUT", None) == expected
            return ok, f"got={getattr(m, 'OUT', None)}"

        results[key] = _run_with_module(ws, "app.py", _check)

    try:
        t1 = threading.Thread(target=_worker, args=("t1", ws1, 1))
        t2 = threading.Thread(target=_worker, args=("t2", ws2, 2))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert results["t1"] == (True, "got=1")
        assert results["t2"] == (True, "got=2")
        # 宿主同名模块完整恢复，标准库 colorsys 未被误删
        assert sys.modules["models"] is host_mod
        assert "colorsys" in sys.modules
        # 越界路径被安全拦截
        bad_ok, bad_msg = _run_with_module(ws1, "../ws2/app.py", lambda _m: (True, "ok"))
        assert not bad_ok and "security" in bad_msg
    finally:
        if had_models and prev_models is not None:
            sys.modules["models"] = prev_models
        else:
            sys.modules.pop("models", None)


# 功能：验证 compute_percentile 与 _ascii_bar 对 NaN/Inf/bool 的安全防线，以及 _materialize_workspace 拦截绝对路径和目录本体
# 设计：分别传入 NaN/bool 校验异常或安全降级，传入绝对路径与 "." 校验 PermissionError
def test_numeric_nan_bool_guards_and_materialize_absolute_or_dot_blocked(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        compute_percentile([1, 2, 3], float("nan"))
    with pytest.raises(ValueError):
        compute_percentile([1, 2, 3], True)  # type: ignore[arg-type]
    assert compute_percentile([True, float("nan"), float("inf"), 10, 20], 50) == 15.0
    assert _ascii_bar(float("nan"), 10) == "----------"
    assert _ascii_bar(float("inf"), 10) == "----------"

    abs_task = EvalTask(
        id="abs/../bad",
        category="bugfix",
        title="t",
        goal="g",
        files={str(tmp_path / "abs.py"): "x = 1"},
        verifier=lambda _p: (False, "no"),
        reference_turns=(),
    )
    with pytest.raises(PermissionError):
        _materialize_workspace(abs_task, tmp_path / "ws")

    dot_task = EvalTask(
        id="dot",
        category="bugfix",
        title="t",
        goal="g",
        files={".": "x = 1"},
        verifier=lambda _p: (False, "no"),
        reference_turns=(),
    )
    with pytest.raises(PermissionError):
        _materialize_workspace(dot_task, tmp_path / "ws")
