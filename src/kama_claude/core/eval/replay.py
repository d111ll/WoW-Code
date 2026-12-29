from __future__ import annotations

import json
import math
import tempfile
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from kama_claude.core.bus.events import LlmTokenEvent, LlmUsageEvent
from kama_claude.core.compact.compactor import Compactor
from kama_claude.core.context import ExecutionContext
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.types import LlmResponse, ToolCallBlock, UsageStats
from kama_claude.core.loop import AgentLoop
from kama_claude.core.tools.base import BaseTool, ToolResult
from kama_claude.core.tools.builtin import (
    EditFileTool,
    GlobFilesTool,
    GrepSearchTool,
    ListDirTool,
    ReadFileTool,
    WriteFileTool,
)
from kama_claude.core.tools.registry import ToolRegistry
from kama_claude.core.trace.record import TraceRecord


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.now(UTC).isoformat()


# 将参数字典规范化为稳定 JSON 字符串，用于回放时按参数精确匹配工具结果
def _canonical_params(params: dict[str, Any]) -> str:
    try:
        return json.dumps(params, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except TypeError:
        return repr(sorted((str(k), repr(v)) for k, v in params.items()))


# 安全计算单次 LLM 请求载荷（system + messages）的序列化字符长度
def _estimate_request_chars(
    messages: list[dict[str, object]],
    system: str | None,
) -> int:
    try:
        msg_len = len(json.dumps(messages, ensure_ascii=False))
    except TypeError:
        msg_len = len(str(messages))
    return msg_len + len(system or "")


# 安全解析非负整数（拒绝布尔值与非法类型）
def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        return default
    return max(0, val)


# 安全解析有限非负浮点数（拒绝布尔值、NaN 与 Inf）
def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    f = float(val)
    if not math.isfinite(f) or f < 0:
        return default
    return f


class ReplayDivergenceError(RuntimeError):
    pass


@dataclass
class RecordedToolOutcome:
    tool_use_id: str
    tool_name: str
    params: dict[str, Any] = field(default_factory=dict)
    is_error: bool = False
    output: str = ""
    error_class: str | None = None
    elapsed_ms: int = 0


@dataclass
class RecordedLlmTurn:
    step: int
    stop_reason: str
    text: str = ""
    tool_calls: list[ToolCallBlock] = field(default_factory=list)
    usage: UsageStats | None = None
    latency_ms: int = 0
    thinking_blocks: list[dict[str, object]] = field(default_factory=list)
    request_chars: int = 0


@dataclass
class TraceRunSnapshot:
    run_id: str
    goal: str = ""
    status: str = "unknown"
    reason: str | None = None
    steps: int = 0
    llm_turns: list[RecordedLlmTurn] = field(default_factory=list)
    tool_outcomes: list[RecordedToolOutcome] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    total_latency_ms: int = 0


@dataclass
class CapturedLlmRequest:
    step: int
    message_count: int
    tool_count: int
    request_chars: int
    messages: list[dict[str, object]]
    system: str | None


@dataclass
class ReplayReport:
    run_id: str
    goal: str
    original_status: str
    replayed_status: str
    original_steps: int
    replayed_steps: int
    original_tool_sequence: list[str]
    replayed_tool_sequence: list[str]
    tool_sequence_match: bool
    matched: bool
    replayed_result: str
    original_total_request_chars: int
    replayed_total_request_chars: int
    context_chars_saved_pct: float
    emitted_events: list[dict[str, Any]] = field(default_factory=list)
    divergences: list[str] = field(default_factory=list)


# 从单个 Usage 字典重建 UsageStats 对象
def _parse_usage(raw: Any) -> UsageStats | None:
    if not isinstance(raw, dict) or not raw:
        return None
    return UsageStats(
        input_tokens=_safe_int(raw.get("input_tokens")),
        output_tokens=_safe_int(raw.get("output_tokens")),
        cache_read_input_tokens=_safe_int(raw.get("cache_read_input_tokens")),
        cache_creation_input_tokens=_safe_int(raw.get("cache_creation_input_tokens")),
        context_pct=_safe_float(raw.get("context_pct")),
        cost_usd=_safe_float(raw.get("cost_usd")),
    )


# 从 daemon.jsonl 解析所有 run 的 TraceRunSnapshot，按出现顺序返回 run_id 映射
def load_trace_runs(trace_path: Path) -> dict[str, TraceRunSnapshot]:
    if not trace_path.exists():
        raise FileNotFoundError(f"trace file not found: {trace_path}")

    runs: dict[str, TraceRunSnapshot] = {}
    pending_req_chars: dict[tuple[str, int], deque[int]] = {}
    started_tools: dict[tuple[str, str], dict[str, Any]] = {}
    api_tool_inputs: dict[tuple[str, str], dict[str, Any]] = {}
    recorded_tool_idx: dict[tuple[str, str], int] = {}

    # 按 run_id 获取或初始化 TraceRunSnapshot 容器
    def _ensure_run(rid: str) -> TraceRunSnapshot:
        snap = runs.get(rid)
        if snap is None:
            snap = TraceRunSnapshot(run_id=rid)
            runs[rid] = snap
        return snap

    with open(trace_path, encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = TraceRecord.model_validate(json.loads(line))
            except Exception:
                continue
            if not rec.run_id or rec.run_id == "compact":
                continue
            snap = _ensure_run(rec.run_id)
            data = rec.data

            if rec.layer == "event" and rec.kind == "event":
                snap.events.append(dict(data))
                etype = data.get("type")
                if etype == "run.started":
                    snap.goal = str(data.get("goal", ""))
                elif etype == "run.finished":
                    snap.status = str(data.get("status", "unknown"))
                    raw_reason = data.get("reason")
                    snap.reason = str(raw_reason) if raw_reason is not None else None
                    snap.steps = _safe_int(data.get("steps"), snap.steps)
                elif etype == "tool.call_started":
                    tid = str(data.get("tool_use_id", ""))
                    if tid:
                        raw_params = data.get("params")
                        started_tools[(rec.run_id, tid)] = (
                            dict(raw_params) if isinstance(raw_params, dict) else {}
                        )
                elif etype == "tool.call_finished":
                    tid = str(data.get("tool_use_id", ""))
                    tname = str(data.get("tool_name", ""))
                    outcome = RecordedToolOutcome(
                        tool_use_id=tid,
                        tool_name=tname,
                        params=started_tools.get((rec.run_id, tid), {}),
                        is_error=False,
                        output=str(data.get("output", "")),
                        error_class=None,
                        elapsed_ms=_safe_int(data.get("elapsed_ms")),
                    )
                    key = (rec.run_id, tid)
                    if tid and key in recorded_tool_idx:
                        snap.tool_outcomes[recorded_tool_idx[key]] = outcome
                    else:
                        if tid:
                            recorded_tool_idx[key] = len(snap.tool_outcomes)
                        snap.tool_outcomes.append(outcome)
                elif etype == "tool.call_failed":
                    tid = str(data.get("tool_use_id", ""))
                    tname = str(data.get("tool_name", ""))
                    outcome = RecordedToolOutcome(
                        tool_use_id=tid,
                        tool_name=tname,
                        params=started_tools.get((rec.run_id, tid), {}),
                        is_error=True,
                        output=str(data.get("error_message", "")),
                        error_class=str(data.get("error_class", "runtime_error")),
                        elapsed_ms=_safe_int(data.get("elapsed_ms")),
                    )
                    key = (rec.run_id, tid)
                    # 重试失败会连续发射多次 failed 事件，保留同一 tool_use_id 的最终结果
                    if tid and key in recorded_tool_idx:
                        snap.tool_outcomes[recorded_tool_idx[key]] = outcome
                    else:
                        if tid:
                            recorded_tool_idx[key] = len(snap.tool_outcomes)
                        snap.tool_outcomes.append(outcome)

            elif rec.layer == "llm" and rec.kind == "api_call":
                # 忽略 Compactor 产生的 step=0 无工具压缩调用
                raw_schemas = data.get("tool_schemas")
                if rec.step == 0 and (
                    (isinstance(raw_schemas, list) and not raw_schemas)
                    or data.get("tool_count") == 0
                ):
                    continue
                step_no = rec.step if rec.step is not None else len(snap.llm_turns) + 1
                msgs = data.get("messages")
                sys_prompt = data.get("system")
                if isinstance(msgs, list):
                    pending_req_chars.setdefault((rec.run_id, step_no), deque()).append(
                        _estimate_request_chars(
                            msgs, sys_prompt if isinstance(sys_prompt, str) else None
                        )
                    )

            elif rec.layer == "llm" and rec.kind == "api_response":
                raw_tcs = data.get("tool_calls")
                if rec.step == 0 and (not isinstance(raw_tcs, list) or not raw_tcs):
                    continue
                step_no = rec.step if rec.step is not None else len(snap.llm_turns) + 1
                tcs: list[ToolCallBlock] = []
                if isinstance(raw_tcs, list):
                    for item in raw_tcs:
                        if not isinstance(item, dict):
                            continue
                        raw_inp = item.get("input")
                        inp_dict = dict(raw_inp) if isinstance(raw_inp, dict) else {}
                        tc_id = str(item.get("id", ""))
                        if tc_id:
                            api_tool_inputs[(rec.run_id, tc_id)] = dict(inp_dict)
                        tcs.append(
                            ToolCallBlock(
                                id=tc_id,
                                name=str(item.get("name", "")),
                                input=inp_dict,
                            )
                        )
                raw_thinking = data.get("thinking_blocks")
                thinking: list[dict[str, object]] = (
                    [dict(b) for b in raw_thinking if isinstance(b, dict)]
                    if isinstance(raw_thinking, list)
                    else []
                )
                latency = _safe_int(data.get("latency_ms"))
                char_q = pending_req_chars.get((rec.run_id, step_no))
                req_chars = char_q.popleft() if char_q else 0
                snap.llm_turns.append(
                    RecordedLlmTurn(
                        step=step_no,
                        stop_reason=str(data.get("stop_reason", "end_turn")),
                        text=str(data.get("text", "")),
                        tool_calls=tcs,
                        usage=_parse_usage(data.get("usage")),
                        latency_ms=latency,
                        thinking_blocks=thinking,
                        request_chars=req_chars,
                    )
                )
                snap.total_latency_ms += latency

    for snap in runs.values():
        # 若 Trace 缺失 tool.call_started，利用 api_response.tool_calls 按 tool_use_id 回填参数
        for outcome in snap.tool_outcomes:
            if not outcome.params and outcome.tool_use_id:
                fallback = api_tool_inputs.get((snap.run_id, outcome.tool_use_id))
                if fallback:
                    outcome.params = dict(fallback)
        if snap.steps == 0 and snap.llm_turns:
            snap.steps = len(snap.llm_turns)
    return runs


# 从 daemon.jsonl 加载指定 run_id（或最新一条含 LLM 轮次的 run）的回放快照
def load_trace_run(trace_path: Path, run_id: str | None = None) -> TraceRunSnapshot:
    runs = load_trace_runs(trace_path)
    if not runs:
        raise ValueError(f"no runs found in trace file: {trace_path}")
    if run_id is not None:
        if run_id in runs:
            return runs[run_id]
        # 支持短前缀匹配（与 kama trace 展示的 8 位 run_id 对齐）
        matches = [snap for rid, snap in runs.items() if rid.startswith(run_id)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"ambiguous run_id prefix '{run_id}' ({len(matches)} matches)")
        raise KeyError(f"run_id not found in trace: {run_id}")

    with_turns = [snap for snap in runs.values() if snap.llm_turns]
    if with_turns:
        return with_turns[-1]
    return list(runs.values())[-1]


# 确定性离线回放 LLMProvider：按录制轨迹逐步吐出响应并捕获实际输入上下文指标
class ReplayLLMProvider:
    # 初始化回放提供者，可设置严格模式与压缩摘要固定响应
    def __init__(
        self,
        turns: list[RecordedLlmTurn],
        *,
        strict: bool = False,
        compaction_summary: str = (
            "## Goal\nContinue task.\n## Progress\nCompacted during deterministic replay."
        ),
    ) -> None:
        self._turns = list(turns)
        self._cursor = 0
        self._strict = strict
        self._compaction_summary = compaction_summary
        self.captured_requests: list[CapturedLlmRequest] = []
        self.replayed_latencies_ms: list[int] = []
        self.divergences: list[str] = []

    # 按录制轮次返回 LlmResponse，同时向 EventBus 发布真实 LlmTokenEvent 与 LlmUsageEvent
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
        # Compactor 的无工具总结调用（step=0 且 tool_schemas=[]）不消耗录制轮次游标
        if step == 0 and not tool_schemas:
            return LlmResponse(
                stop_reason="end_turn",
                text=self._compaction_summary,
                usage=UsageStats(input_tokens=100, output_tokens=40, context_pct=0.05),
            )

        req_chars = _estimate_request_chars(messages, system)
        self.captured_requests.append(
            CapturedLlmRequest(
                step=step,
                message_count=len(messages),
                tool_count=len(tool_schemas),
                request_chars=req_chars,
                messages=[dict(m) for m in messages],
                system=system,
            )
        )

        if self._cursor >= len(self._turns):
            msg = f"Replay exhausted at step {step}: recorded {len(self._turns)} turn(s)"
            self.divergences.append(msg)
            if self._strict:
                raise ReplayDivergenceError(msg)
            return LlmResponse(stop_reason="end_turn", text="[replay exhausted]")

        turn = self._turns[self._cursor]
        self._cursor += 1
        self.replayed_latencies_ms.append(turn.latency_ms)

        if turn.text:
            await bus.publish(LlmTokenEvent(run_id=run_id, token=turn.text, ts=_now()))
        if turn.usage is not None:
            await bus.publish(
                LlmUsageEvent(
                    run_id=run_id,
                    input_tokens=turn.usage.input_tokens,
                    output_tokens=turn.usage.output_tokens,
                    cache_read_input_tokens=turn.usage.cache_read_input_tokens,
                    cache_creation_input_tokens=turn.usage.cache_creation_input_tokens,
                    context_pct=turn.usage.context_pct,
                    cost_usd=turn.usage.cost_usd,
                    ts=_now(),
                )
            )

        return LlmResponse(
            stop_reason=turn.stop_reason,
            tool_calls=[
                ToolCallBlock(id=tc.id, name=tc.name, input=dict(tc.input))
                for tc in turn.tool_calls
            ],
            text=turn.text,
            usage=turn.usage,
            thinking_blocks=[dict(b) for b in turn.thinking_blocks],
        )


# 基于录制轨迹的确定性模拟工具：零副作用按参数匹配或 FIFO 回放历史工具输出
class ReplayTool(BaseTool):
    params_model = None
    idempotent = False
    read_only = False

    # 绑定工具名与该工具的历史输出队列（支持严格参数匹配模式）
    def __init__(
        self,
        tool_name: str,
        outcomes: list[RecordedToolOutcome],
        *,
        strict: bool = False,
    ) -> None:
        self.name = tool_name
        self.description = f"Recorded replay stub for tool '{tool_name}'"
        self.input_schema: dict[str, object] = {"type": "object", "properties": {}}
        self._remaining: list[RecordedToolOutcome] = list(outcomes)
        self._strict = strict
        self.invocations: list[dict[str, object]] = []
        self.divergences: list[str] = []

    # 优先按规范化参数精确匹配历史工具结果，非严格模式下回退 FIFO 队列；禁止触发重试休眠
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        self.invocations.append(dict(params))
        want = _canonical_params(dict(params))
        matched_idx: int | None = None
        for idx, item in enumerate(self._remaining):
            if _canonical_params(item.params) == want:
                matched_idx = idx
                break
        if matched_idx is None:
            if self._strict or not self._remaining:
                err_msg = (
                    f"replay tool '{self.name}' had no recorded outcome matching params={want}"
                )
                self.divergences.append(err_msg)
                return ToolResult(
                    content=err_msg,
                    is_error=True,
                    error_type="runtime_error",
                )
            matched_idx = 0

        outcome = self._remaining.pop(matched_idx)
        # 避免 rate_limited 触发 invoke_tool 强制退避重试并错位消费后续录制结果
        err_type: str | None = None
        if outcome.is_error:
            raw_cls = outcome.error_class or "runtime_error"
            err_type = "replay_rate_limited" if raw_cls == "rate_limited" else raw_cls
        return ToolResult(
            content=outcome.output,
            is_error=outcome.is_error,
            error_type=err_type,
        )


# 根据 TraceRunSnapshot 构造完整的零副作用模拟工具注册表
def build_replay_registry(
    snapshot: TraceRunSnapshot,
    *,
    strict: bool = False,
) -> ToolRegistry:
    grouped: dict[str, list[RecordedToolOutcome]] = {}
    for outcome in snapshot.tool_outcomes:
        if outcome.tool_name:
            grouped.setdefault(outcome.tool_name, []).append(outcome)
    # 兜底收集仅出现在 tool_calls 中但无结束事件的工具名
    for turn in snapshot.llm_turns:
        for tc in turn.tool_calls:
            if tc.name and tc.name not in grouped:
                grouped[tc.name] = []

    registry = ToolRegistry()
    for tool_name, outcomes in grouped.items():
        registry.register(ReplayTool(tool_name, outcomes, strict=strict))
    return registry


# 构造绑定指定工作区目录的真实文件工具注册表（用于离线基准测试或混合回放）
def build_workspace_tool_registry(workspace_root: Path) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in (
        ReadFileTool(workspace_root=workspace_root),
        EditFileTool(workspace_root=workspace_root),
        WriteFileTool(workspace_root=workspace_root),
        ListDirTool(workspace_root=workspace_root),
        GrepSearchTool(workspace_root=workspace_root),
        GlobFilesTool(workspace_root=workspace_root),
    ):
        registry.register(tool)
    return registry


# 基于录制 TraceRunSnapshot 驱动真实 AgentLoop 进行确定性离线回放并返回对比报告
async def replay_run(
    snapshot: TraceRunSnapshot,
    *,
    mock_tools: bool = True,
    workspace_root: Path | None = None,
    strict: bool = False,
    mask_keep_recent: int = 3,
    mask_threshold: int = 1_500,
    tool_result_limit: int = 0,
    tool_result_keep: int = 0,
    compact_threshold: float = 0.0,
    max_steps: int | None = None,
    artifacts_dir: Path | None = None,
) -> ReplayReport:
    if isinstance(mask_keep_recent, bool) or mask_keep_recent < 0:
        raise ValueError(f"mask_keep_recent must be >= 0, got {mask_keep_recent!r}")
    if isinstance(mask_threshold, bool) or mask_threshold <= 0:
        raise ValueError(f"mask_threshold must be > 0, got {mask_threshold!r}")
    if (
        isinstance(compact_threshold, bool)
        or not isinstance(compact_threshold, (int, float))
        or not math.isfinite(compact_threshold)
        or not (0.0 <= compact_threshold <= 1.0)
    ):
        raise ValueError(f"compact_threshold must be in [0, 1], got {compact_threshold!r}")

    bus = EventBus()
    emitted: list[dict[str, Any]] = []
    replayed_tools: list[str] = []

    # 收集回放过程中发射的全部事件并追踪实际调用的工具序列
    async def _capture(event: BaseModel) -> None:
        dumped = event.model_dump()
        emitted.append(dumped)
        if dumped.get("type") == "tool.call_started":
            replayed_tools.append(str(dumped.get("tool_name", "")))

    bus.subscribe(_capture)

    provider = ReplayLLMProvider(snapshot.llm_turns, strict=strict)
    if mock_tools:
        registry = build_replay_registry(snapshot, strict=strict)
    else:
        if workspace_root is None:
            raise ValueError("workspace_root is required when mock_tools=False")
        registry = build_workspace_tool_registry(workspace_root)

    effective_max_steps = (
        max_steps
        if max_steps is not None
        else max(snapshot.steps + 2, len(snapshot.llm_turns) + 2, 10)
    )
    context = ExecutionContext(
        run_id=f"replay-{snapshot.run_id}",
        goal=snapshot.goal or "Replay recorded run",
        max_steps=effective_max_steps,
    )

    with ExitStack() as stack:
        eff_artifacts_dir = artifacts_dir
        if compact_threshold > 0 and eff_artifacts_dir is None:
            tmp_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="kama_replay_"))
            eff_artifacts_dir = Path(tmp_dir)

        compactor: Compactor | None = None
        if compact_threshold > 0 and eff_artifacts_dir is not None:
            compactor = Compactor(bus, eff_artifacts_dir, session_id="replay")

        loop = AgentLoop(
            provider,
            registry,
            bus,
            compactor=compactor,
            compact_threshold=float(compact_threshold),
            tool_result_limit=tool_result_limit,
            tool_result_keep=tool_result_keep,
            mask_keep_recent=mask_keep_recent,
            mask_threshold=mask_threshold,
            artifacts_dir=eff_artifacts_dir,
        )
        await loop.run(context)

    original_tools = [tc.name for turn in snapshot.llm_turns for tc in turn.tool_calls]
    orig_chars = sum(t.request_chars for t in snapshot.llm_turns)
    replayed_chars = sum(req.request_chars for req in provider.captured_requests)
    saved_pct = (
        ((orig_chars - replayed_chars) / orig_chars) * 100.0 if orig_chars > 0 else 0.0
    )

    divergences: list[str] = list(provider.divergences)
    for tool in registry.active_tools():
        if isinstance(tool, ReplayTool) and tool.divergences:
            divergences.extend(tool.divergences)
    if snapshot.status != "unknown" and context.status != snapshot.status:
        divergences.append(
            f"status mismatch: original={snapshot.status!r} vs replayed={context.status!r}"
        )
    if snapshot.steps > 0 and context.step != snapshot.steps:
        divergences.append(f"steps mismatch: original={snapshot.steps} vs replayed={context.step}")
    tool_match = original_tools == replayed_tools
    if not tool_match:
        divergences.append(
            f"tool sequence mismatch: original={original_tools} vs replayed={replayed_tools}"
        )
    if strict and context.status == "failed" and not divergences:
        divergences.append(
            f"strict replay failed unexpectedly (reason={context.reason!r})"
        )

    return ReplayReport(
        run_id=snapshot.run_id,
        goal=snapshot.goal,
        original_status=snapshot.status,
        replayed_status=context.status,
        original_steps=snapshot.steps,
        replayed_steps=context.step,
        original_tool_sequence=original_tools,
        replayed_tool_sequence=replayed_tools,
        tool_sequence_match=tool_match,
        matched=not divergences,
        replayed_result=context.result,
        original_total_request_chars=orig_chars,
        replayed_total_request_chars=replayed_chars,
        context_chars_saved_pct=round(saved_pct, 2),
        emitted_events=emitted,
        divergences=divergences,
    )
