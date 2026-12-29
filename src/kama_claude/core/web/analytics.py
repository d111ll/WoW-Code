from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kama_claude.core.llm.pricing import estimate_cost_usd, get_model_pricing

_MAX_TRACE_LINES = 100_000
_MAX_PREVIEW_CHARS = 300
_MAX_RAW_EVENTS_PER_RUN = 500
_MAX_TREE_DEPTH = 16


# 将 ISO 8601 时间戳解析为毫秒 epoch 浮点值；格式异常时返回 None
def _parse_ts_ms(ts: Any) -> float | None:
    if not isinstance(ts, str) or not ts.strip():
        return None
    raw = ts.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp() * 1000.0


# 将任意数值清洗为安全非负整数（拒绝 bool、NaN、Inf 与负数）
def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    if not math.isfinite(val):
        return default
    return max(0, int(val))


# 将任意数值清洗为安全有限浮点值（拒绝 bool、NaN、Inf，并可选按 min_val 钳制下界）
def _safe_float(val: Any, default: float = 0.0, *, min_val: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    f = float(val)
    if not math.isfinite(f):
        return default
    if min_val is not None and f < min_val:
        return min_val
    return f


# 截断超长预览字符串并保留省略提示
def _truncate(text: Any, limit: int = _MAX_PREVIEW_CHARS) -> str:
    s = str(text) if text is not None else ""
    if len(s) <= limit:
        return s
    return s[: max(0, limit - 3)] + "..."


# 收集主 trace 文件及其轮转备份（按从旧到新顺序），保证跨轮转不丢记录
def _collect_trace_files(trace_path: Path) -> list[Path]:
    if not trace_path.parent.exists():
        return []
    backups: list[tuple[int, Path]] = []
    prefix = f"{trace_path.name}."
    try:
        for entry in trace_path.parent.iterdir():
            if not entry.is_file() or not entry.name.startswith(prefix):
                continue
            suffix = entry.name[len(prefix) :]
            if suffix.isdigit():
                backups.append((int(suffix), entry))
    except OSError:
        pass
    # 编号越大的备份越旧（.3 -> .2 -> .1 -> 主文件）
    backups.sort(key=lambda item: -item[0])
    files = [p for _, p in backups]
    if trace_path.is_file():
        files.append(trace_path)
    return files


# 从 trace JSONL 文件（含轮转备份）流式加载最近有界条数的 TraceRecord 字典
def load_trace_records(
    trace_path: Path | None,
    *,
    max_lines: int = _MAX_TRACE_LINES,
) -> list[dict[str, Any]]:
    if trace_path is None:
        return []
    files = _collect_trace_files(trace_path)
    if not files:
        return []
    ring: deque[dict[str, Any]] = deque(maxlen=max(1, max_lines))
    for fpath in files:
        try:
            with open(fpath, encoding="utf-8", errors="replace") as f:
                for raw in f:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        ring.append(obj)
        except OSError:
            continue
    return list(ring)


# 将实时 EventBus 事件转换为与 TraceRecord 兼容的规范字典，便于与磁盘 trace 统一聚合
def event_to_trace_record(event: dict[str, Any]) -> dict[str, Any]:
    return {
        "ts": str(event.get("ts") or datetime.now(UTC).isoformat()),
        "direction": "CORE",
        "layer": "event",
        "kind": "event",
        "run_id": event.get("run_id"),
        "step": event.get("step"),
        "data": dict(event),
    }


@dataclass
class _RunAccumulator:
    run_id: str
    session_id: str = ""
    parent_run_id: str = ""
    goal: str = ""
    description: str = ""
    status: str = "running"
    reason: str | None = None
    started_ts: str = ""
    finished_ts: str = ""
    started_ms: float | None = None
    finished_ms: float | None = None
    steps: int = 0
    current_step: int = 0
    current_model: str = ""
    models_used: list[str] | None = None
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read: int = 0
    total_cache_create: int = 0
    total_cost_usd: float = 0.0
    max_context_pct: float = 0.0
    tool_calls: int = 0
    tool_errors: int = 0
    compactions: int = 0
    records: list[dict[str, Any]] | None = None

    # 初始化可变列表字段
    def __post_init__(self) -> None:
        if self.models_used is None:
            self.models_used = []
        if self.records is None:
            self.records = []


# 为单条 TraceRecord 构建规范化去重指纹（统一事件内层 ts 与 step，避免盘/内存双写 2× 计数）
def _record_fingerprint(rec: dict[str, Any]) -> tuple[Any, ...]:
    data = rec.get("data")
    data_d = data if isinstance(data, dict) else {}
    layer = str(rec.get("layer", ""))
    kind = str(rec.get("kind", ""))
    run_id = str(rec.get("run_id") or data_d.get("run_id") or "")
    raw_step = rec.get("step")
    step_val = raw_step if raw_step is not None else data_d.get("step")
    if layer == "event":
        ts = str(data_d.get("ts") or rec.get("ts") or "")
        etype = str(data_d.get("type", ""))
        return (
            "event",
            ts,
            run_id,
            etype,
            step_val,
            str(data_d.get("tool_use_id", "")),
            str(data_d.get("parent_run_id", "")),
            str(data_d.get("model", "")),
            str(data_d.get("decision", "")),
            str(data_d.get("status", "")),
            _safe_int(data_d.get("input_tokens")),
            _safe_int(data_d.get("output_tokens")),
            _safe_int(data_d.get("cache_read_input_tokens")),
            _safe_int(data_d.get("original_tokens")),
            round(_safe_float(data_d.get("cost_usd"), min_val=0.0), 8),
        )
    return (
        layer,
        kind,
        str(rec.get("ts", "")),
        run_id,
        step_val,
    )


# 用磁盘指纹计数对磁盘 trace 与内存实时缓冲做增量合并，消除双计数且不误删磁盘合法记录
def merge_trace_records(
    disk_records: Sequence[dict[str, Any]],
    live_records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not live_records:
        return list(disk_records)
    if not disk_records:
        return list(live_records)
    from collections import Counter

    disk_counts: Counter[tuple[Any, ...]] = Counter()
    merged: list[dict[str, Any]] = []
    for rec in disk_records:
        merged.append(rec)
        data = rec.get("data")
        if isinstance(data, dict) and data.get("type") == "llm.token":
            continue
        disk_counts[_record_fingerprint(rec)] += 1

    for rec in live_records:
        data = rec.get("data")
        if isinstance(data, dict) and data.get("type") == "llm.token":
            merged.append(rec)
            continue
        fp = _record_fingerprint(rec)
        if disk_counts[fp] > 0:
            disk_counts[fp] -= 1
            continue
        merged.append(rec)
    return merged


class TraceAnalytics:
    # 基于一组 TraceRecord 构建内存索引，支持瀑布流、子代理树、上下文曲线与费用归因查询
    def __init__(self, records: Iterable[dict[str, Any]]) -> None:
        self._runs: dict[str, _RunAccumulator] = {}
        self._children: dict[str, list[str]] = defaultdict(list)
        self._ingest(records)

    # 获取或创建指定 run_id 的聚合累加器
    def _get_run(self, run_id: str) -> _RunAccumulator:
        acc = self._runs.get(run_id)
        if acc is None:
            acc = _RunAccumulator(run_id=run_id)
            self._runs[run_id] = acc
        return acc

    # 按时间顺序遍历所有 trace 记录并归类到对应 run_id
    def _ingest(self, records: Iterable[dict[str, Any]]) -> None:
        for rec in records:
            if not isinstance(rec, dict):
                continue
            data = rec.get("data")
            if not isinstance(data, dict):
                continue
            layer = rec.get("layer")
            kind = rec.get("kind")
            raw_rid = rec.get("run_id") or data.get("run_id")
            if not isinstance(raw_rid, str) or not raw_rid.strip() or raw_rid == "compact":
                continue
            run_id = raw_rid.strip()
            acc = self._get_run(run_id)
            assert acc.records is not None and acc.models_used is not None
            ts_str = str(rec.get("ts") or data.get("ts") or "")
            ts_ms = _parse_ts_ms(ts_str)
            if ts_ms is not None:
                if acc.started_ms is None or ts_ms < acc.started_ms:
                    acc.started_ms = ts_ms
                    acc.started_ts = ts_str
                if acc.finished_ms is None or ts_ms > acc.finished_ms:
                    acc.finished_ms = ts_ms
                    acc.finished_ts = ts_str

            if layer == "event":
                etype = str(data.get("type", ""))
                if etype != "llm.token":
                    acc.records.append(rec)
                if etype == "run.started":
                    acc.goal = str(data.get("goal", acc.goal))
                    sid = data.get("session_id")
                    if isinstance(sid, str) and sid:
                        acc.session_id = sid
                elif etype == "run.finished":
                    acc.status = str(data.get("status", "success"))
                    reason = data.get("reason")
                    acc.reason = str(reason) if reason is not None else None
                    acc.steps = max(acc.steps, _safe_int(data.get("steps")))
                elif etype == "step.started":
                    st = _safe_int(data.get("step"))
                    if st > 0:
                        acc.current_step = st
                        acc.steps = max(acc.steps, st)
                elif etype == "step.finished":
                    st = _safe_int(data.get("step"))
                    if st > 0:
                        acc.steps = max(acc.steps, st)
                elif etype == "tool.call_started":
                    acc.tool_calls += 1
                elif etype == "tool.call_failed":
                    acc.tool_errors += 1
                elif etype == "llm.model_selected":
                    model = str(data.get("model", "")).strip()
                    if model:
                        acc.current_model = model
                        if model not in acc.models_used:
                            acc.models_used.append(model)
                elif etype == "llm.usage":
                    inp = _safe_int(data.get("input_tokens"))
                    out = _safe_int(data.get("output_tokens"))
                    cr = _safe_int(data.get("cache_read_input_tokens"))
                    cc = _safe_int(data.get("cache_creation_input_tokens"))
                    pct = _safe_float(data.get("context_pct"), min_val=0.0)
                    cost = _safe_float(data.get("cost_usd"), min_val=0.0)
                    if cost <= 0.0 and acc.current_model:
                        cost = estimate_cost_usd(
                            acc.current_model,
                            input_tokens=inp,
                            output_tokens=out,
                            cache_read_input_tokens=cr,
                            cache_creation_input_tokens=cc,
                        )
                    acc.total_input_tokens += inp
                    acc.total_output_tokens += out
                    acc.total_cache_read += cr
                    acc.total_cache_create += cc
                    acc.total_cost_usd += cost
                    acc.max_context_pct = max(acc.max_context_pct, pct)
                elif etype == "context.compacted":
                    acc.compactions += 1
                    sid = data.get("session_id")
                    if isinstance(sid, str) and sid and not acc.session_id:
                        acc.session_id = sid
                elif etype == "subagent.started":
                    parent_id = str(data.get("parent_run_id", "")).strip()
                    desc = str(data.get("description", ""))
                    if desc and not acc.description:
                        acc.description = desc
                    if not acc.goal and desc:
                        acc.goal = desc
                    if parent_id and parent_id != run_id:
                        acc.parent_run_id = parent_id
                        parent_acc = self._get_run(parent_id)
                        assert parent_acc.records is not None
                        parent_acc.records.append(rec)
                        if run_id not in self._children[parent_id]:
                            self._children[parent_id].append(run_id)
                elif etype == "subagent.finished":
                    parent_id = str(data.get("parent_run_id", "")).strip()
                    acc.status = str(data.get("status", acc.status))
                    if parent_id and parent_id != run_id:
                        if not acc.parent_run_id:
                            acc.parent_run_id = parent_id
                        parent_acc = self._get_run(parent_id)
                        assert parent_acc.records is not None
                        parent_acc.records.append(rec)
                        if run_id not in self._children[parent_id]:
                            self._children[parent_id].append(run_id)
            elif layer == "llm" and kind in ("api_call", "api_response"):
                acc.records.append(rec)
                step_val = _safe_int(rec.get("step"))
                if step_val > 0:
                    acc.steps = max(acc.steps, step_val)

    # 生成单个 Run 的紧凑摘要字典（含耗时、缓存命中率、子代理数量与费用）
    def _summarize_run(self, acc: _RunAccumulator) -> dict[str, Any]:
        duration_ms = 0
        if acc.started_ms is not None and acc.finished_ms is not None:
            duration_ms = max(0, int(round(acc.finished_ms - acc.started_ms)))
        total_prompt = acc.total_input_tokens + acc.total_cache_read + acc.total_cache_create
        cache_hit_rate = (
            round(acc.total_cache_read / total_prompt, 4) if total_prompt > 0 else 0.0
        )
        assert acc.models_used is not None
        return {
            "run_id": acc.run_id,
            "session_id": acc.session_id,
            "parent_run_id": acc.parent_run_id,
            "goal": acc.goal or acc.description or "(untitled run)",
            "description": acc.description,
            "status": acc.status,
            "reason": acc.reason,
            "started_at": acc.started_ts,
            "finished_at": acc.finished_ts,
            "duration_ms": duration_ms,
            "steps": acc.steps,
            "tool_calls": acc.tool_calls,
            "tool_errors": acc.tool_errors,
            "compactions": acc.compactions,
            "child_count": len(self._children.get(acc.run_id, ())),
            "models": list(acc.models_used),
            "input_tokens": acc.total_input_tokens,
            "output_tokens": acc.total_output_tokens,
            "cache_read_tokens": acc.total_cache_read,
            "cache_create_tokens": acc.total_cache_create,
            "cache_hit_rate": cache_hit_rate,
            "max_context_pct": round(acc.max_context_pct, 4),
            "cost_usd": round(acc.total_cost_usd, 6),
        }

    # 按开始时间倒序列出所有 Run（默认只展示顶层 Run，可选包含子代理）
    def list_runs(
        self,
        *,
        limit: int = 50,
        include_subagents: bool = False,
    ) -> list[dict[str, Any]]:
        capped = max(1, min(limit, 500))
        candidates = [
            acc
            for acc in self._runs.values()
            if include_subagents or not acc.parent_run_id
        ]
        candidates.sort(
            key=lambda a: (a.started_ms if a.started_ms is not None else -1.0, a.run_id),
            reverse=True,
        )
        return [self._summarize_run(a) for a in candidates[:capped]]

    # 按完整 run_id 或唯一前缀解析目标 Run（模糊前缀返回 None）
    def resolve_run_id(self, run_id_or_prefix: str) -> str | None:
        key = run_id_or_prefix.strip()
        if not key:
            return None
        if key in self._runs:
            return key
        matches = [rid for rid in self._runs if rid.startswith(key)]
        return matches[0] if len(matches) == 1 else None

    # 为指定 Run 生成完整的观测详情（摘要 + 火焰图瀑布流 + 子代理树 + 上下文曲线 + 费用归因）
    def get_run_detail(self, run_id_or_prefix: str) -> dict[str, Any] | None:
        run_id = self.resolve_run_id(run_id_or_prefix)
        if run_id is None:
            return None
        acc = self._runs[run_id]
        base_ms = acc.started_ms or 0.0
        end_ms = acc.finished_ms if acc.finished_ms is not None else base_ms
        total_duration_ms = max(1, int(round(end_ms - base_ms)))

        waterfall = self._build_waterfall(acc, base_ms=base_ms, end_ms=end_ms)
        root_id = self._find_root_run_id(run_id)
        root_acc = self._runs[root_id]
        tree_base_ms = root_acc.started_ms or base_ms
        subagent_tree, max_concurrency = self._build_subagent_tree(
            root_id, base_ms=tree_base_ms
        )
        context_curve = self._build_context_curve(acc, base_ms=base_ms)
        cost_attribution = self._build_cost_attribution(run_id)
        raw_events = self._build_recent_events(acc, base_ms=base_ms)

        return {
            "summary": self._summarize_run(acc),
            "total_duration_ms": total_duration_ms,
            "waterfall": waterfall,
            "subagent_tree": subagent_tree,
            "max_concurrency": max_concurrency,
            "context_curve": context_curve,
            "cost_attribution": cost_attribution,
            "events": raw_events,
        }

    # 沿 parent_run_id 向上回溯找到根节点（带环检测防死循环）
    def _find_root_run_id(self, run_id: str) -> str:
        cur = run_id
        visited: set[str] = {cur}
        for _ in range(_MAX_TREE_DEPTH):
            acc = self._runs.get(cur)
            if acc is None or not acc.parent_run_id or acc.parent_run_id not in self._runs:
                break
            nxt = acc.parent_run_id
            if nxt in visited:
                break
            visited.add(nxt)
            cur = nxt
        return cur

    # 构建单个 Run 的火焰图/瀑布流 Span 列表（Step、LLM 调用、Tool 调用、权限等待、压缩与子代理）
    def _build_waterfall(
        self,
        acc: _RunAccumulator,
        *,
        base_ms: float,
        end_ms: float,
    ) -> list[dict[str, Any]]:
        assert acc.records is not None
        spans: list[dict[str, Any]] = []
        run_dur = max(1, int(round(end_ms - base_ms)))
        spans.append(
            {
                "id": f"run:{acc.run_id}",
                "kind": "run",
                "label": f"Run {acc.run_id[:8]}",
                "detail": _truncate(acc.goal or acc.description or "", 140),
                "depth": 0,
                "offset_ms": 0,
                "duration_ms": run_dur,
                "status": acc.status,
                "meta": {"run_id": acc.run_id, "steps": acc.steps, "reason": acc.reason},
            }
        )

        open_steps: dict[int, dict[str, Any]] = {}
        open_tools: dict[str, dict[str, Any]] = {}
        open_perms: dict[str, dict[str, Any]] = {}
        open_subagents: dict[str, dict[str, Any]] = {}
        open_llm: dict[int, deque[dict[str, Any]]] = defaultdict(deque)
        cur_step = 0
        cur_model = ""

        for idx, rec in enumerate(acc.records):
            layer = rec.get("layer")
            kind = rec.get("kind")
            data = rec.get("data")
            if not isinstance(data, dict):
                continue
            ts_ms = _parse_ts_ms(rec.get("ts") or data.get("ts"))
            rel_ms = max(0, int(round((ts_ms - base_ms) if ts_ms is not None else 0.0)))

            if layer == "llm":
                st = _safe_int(rec.get("step"), cur_step)
                if kind == "api_call":
                    span: dict[str, Any] = {
                        "id": f"llm:{acc.run_id}:{st}:{idx}",
                        "kind": "llm",
                        "label": f"LLM call (step {st})",
                        "detail": cur_model or "llm",
                        "depth": 2,
                        "offset_ms": rel_ms,
                        "duration_ms": 1,
                        "status": "running",
                        "meta": {"step": st, "model": cur_model},
                    }
                    open_llm[st].append(span)
                    spans.append(span)
                elif kind == "api_response":
                    latency = _safe_int(data.get("latency_ms"))
                    raw_usage = data.get("usage")
                    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
                    stop_reason = str(data.get("stop_reason", ""))
                    if open_llm[st]:
                        llm_span = open_llm[st].popleft()
                        dur = (
                            latency
                            if latency > 0
                            else max(1, rel_ms - _safe_int(llm_span["offset_ms"]))
                        )
                        llm_span["duration_ms"] = dur
                        llm_span["status"] = "success"
                        llm_span["detail"] = f"{cur_model or 'llm'} · {stop_reason}"
                        llm_meta = llm_span["meta"]
                        if isinstance(llm_meta, dict):
                            llm_meta.update(
                                {
                                    "stop_reason": stop_reason,
                                    "latency_ms": dur,
                                    "input_tokens": _safe_int(usage.get("input_tokens")),
                                    "output_tokens": _safe_int(usage.get("output_tokens")),
                                    "cache_read_tokens": _safe_int(
                                        usage.get("cache_read_input_tokens")
                                    ),
                                    "cost_usd": round(
                                        _safe_float(usage.get("cost_usd"), min_val=0.0), 6
                                    ),
                                }
                            )
                    else:
                        start_off = max(0, rel_ms - latency)
                        spans.append(
                            {
                                "id": f"llm:{acc.run_id}:{st}:{idx}",
                                "kind": "llm",
                                "label": f"LLM call (step {st})",
                                "detail": f"{cur_model or 'llm'} · {stop_reason}",
                                "depth": 2,
                                "offset_ms": start_off,
                                "duration_ms": max(1, latency),
                                "status": "success",
                                "meta": {
                                    "step": st,
                                    "model": cur_model,
                                    "stop_reason": stop_reason,
                                    "latency_ms": latency,
                                    "cost_usd": round(
                                        _safe_float(usage.get("cost_usd"), min_val=0.0), 6
                                    ),
                                },
                            }
                        )
                continue

            if layer != "event":
                continue
            etype = str(data.get("type", ""))
            if etype == "llm.model_selected":
                model = str(data.get("model", "")).strip()
                if model:
                    cur_model = model
            elif etype == "step.started":
                st = _safe_int(data.get("step"))
                cur_step = st
                step_span: dict[str, Any] = {
                    "id": f"step:{acc.run_id}:{st}",
                    "kind": "step",
                    "label": f"Step {st}",
                    "detail": "",
                    "depth": 1,
                    "offset_ms": rel_ms,
                    "duration_ms": 1,
                    "status": "running",
                    "meta": {"step": st},
                }
                open_steps[st] = step_span
                spans.append(step_span)
            elif etype == "step.finished":
                st = _safe_int(data.get("step"))
                if st in open_steps:
                    fin_step = open_steps.pop(st)
                    fin_step["duration_ms"] = max(1, rel_ms - _safe_int(fin_step["offset_ms"]))
                    fin_step["status"] = "success"
            elif etype == "tool.call_started":
                tid = str(data.get("tool_use_id", f"t{idx}"))
                tname = str(data.get("tool_name", "tool"))
                params = data.get("params")
                tool_span: dict[str, Any] = {
                    "id": f"tool:{tid}",
                    "kind": "tool",
                    "label": tname,
                    "detail": _truncate(params, 120),
                    "depth": 2,
                    "offset_ms": rel_ms,
                    "duration_ms": 1,
                    "status": "running",
                    "meta": {
                        "tool_use_id": tid,
                        "tool_name": tname,
                        "step": cur_step,
                        "params_preview": _truncate(params, _MAX_PREVIEW_CHARS),
                    },
                }
                open_tools[tid] = tool_span
                spans.append(tool_span)
            elif etype == "tool.call_finished":
                tid = str(data.get("tool_use_id", ""))
                elapsed = _safe_int(data.get("elapsed_ms"))
                out_preview = _truncate(data.get("output", ""), _MAX_PREVIEW_CHARS)
                if tid in open_tools:
                    fin_tool = open_tools.pop(tid)
                    fin_tool["duration_ms"] = (
                        elapsed
                        if elapsed > 0
                        else max(1, rel_ms - _safe_int(fin_tool["offset_ms"]))
                    )
                    fin_tool["status"] = "success"
                    fin_tool["meta"]["elapsed_ms"] = fin_tool["duration_ms"]
                    fin_tool["meta"]["output_preview"] = out_preview
            elif etype == "tool.call_failed":
                tid = str(data.get("tool_use_id", ""))
                elapsed = _safe_int(data.get("elapsed_ms"))
                err_cls = str(data.get("error_class", "error"))
                err_msg = _truncate(data.get("error_message", ""), _MAX_PREVIEW_CHARS)
                if tid in open_tools:
                    fail_tool = open_tools[tid]
                    fail_tool["duration_ms"] = (
                        elapsed
                        if elapsed > 0
                        else max(1, rel_ms - _safe_int(fail_tool["offset_ms"]))
                    )
                    fail_tool["status"] = "failed"
                    fail_tool["meta"]["error_class"] = err_cls
                    fail_tool["meta"]["error_message"] = err_msg
            elif etype == "permission.requested":
                tid = str(data.get("tool_use_id", f"p{idx}"))
                tname = str(data.get("tool_name", "tool"))
                perm_span: dict[str, Any] = {
                    "id": f"perm:{tid}",
                    "kind": "permission",
                    "label": f"Approval: {tname}",
                    "detail": _truncate(data.get("param_preview", ""), 100),
                    "depth": 3,
                    "offset_ms": rel_ms,
                    "duration_ms": 1,
                    "status": "waiting",
                    "meta": {"tool_use_id": tid, "tool_name": tname},
                }
                open_perms[tid] = perm_span
                spans.append(perm_span)
            elif etype in ("permission.granted", "permission.denied"):
                tid = str(data.get("tool_use_id", ""))
                decision = str(data.get("decision", ""))
                if tid in open_perms:
                    fin_perm = open_perms.pop(tid)
                    fin_perm["duration_ms"] = max(1, rel_ms - _safe_int(fin_perm["offset_ms"]))
                    fin_perm["status"] = "success" if etype == "permission.granted" else "failed"
                    fin_perm["meta"]["decision"] = decision
            elif etype == "context.compacted":
                orig = _safe_int(data.get("original_tokens"))
                summ = _safe_int(data.get("summary_tokens"))
                spans.append(
                    {
                        "id": f"compact:{acc.run_id}:{idx}",
                        "kind": "compaction",
                        "label": "Context Compacted",
                        "detail": f"{orig} → {summ} tokens",
                        "depth": 1,
                        "offset_ms": rel_ms,
                        "duration_ms": max(1, int(run_dur * 0.01)),
                        "status": "info",
                        "meta": {"original_tokens": orig, "summary_tokens": summ},
                    }
                )
            elif etype == "subagent.started":
                child_id = str(data.get("run_id", "")).strip()
                if child_id and child_id != acc.run_id:
                    desc = str(data.get("description", ""))
                    sub_span: dict[str, Any] = {
                        "id": f"subagent:{child_id}",
                        "kind": "subagent",
                        "label": f"Subagent {child_id[:8]}",
                        "detail": _truncate(desc, 120),
                        "depth": 2,
                        "offset_ms": rel_ms,
                        "duration_ms": 1,
                        "status": "running",
                        "meta": {"child_run_id": child_id, "description": desc},
                    }
                    open_subagents[child_id] = sub_span
                    spans.append(sub_span)
            elif etype == "subagent.finished":
                child_id = str(data.get("run_id", "")).strip()
                if child_id in open_subagents:
                    fin_sub = open_subagents.pop(child_id)
                    fin_sub["duration_ms"] = max(1, rel_ms - _safe_int(fin_sub["offset_ms"]))
                    fin_sub["status"] = str(data.get("status", "success"))

        # 对尚未闭合的 span（含进行中/异常中断的 LLM 调用）补齐至当前 run 终点，避免 1ms 不可见
        unclosed_llm = [sp for q in open_llm.values() for sp in q]
        for dangling in (
            *open_steps.values(),
            *unclosed_llm,
            *open_tools.values(),
            *open_perms.values(),
            *open_subagents.values(),
        ):
            if dangling["status"] in ("running", "waiting"):
                dangling["duration_ms"] = max(1, run_dur - _safe_int(dangling["offset_ms"]))

        return spans

    # 构建递归子代理树并用扫描线算法计算峰值并发数（带深度与环检测）
    def _build_subagent_tree(
        self,
        root_id: str,
        *,
        base_ms: float,
    ) -> tuple[dict[str, Any], int]:
        intervals: list[tuple[float, float]] = []
        visited: set[str] = set()

        # 递归构建单个树节点并登记其活跃时间区间
        def _build_node(rid: str, depth: int) -> dict[str, Any]:
            visited.add(rid)
            acc = self._runs[rid]
            s_ms = acc.started_ms if acc.started_ms is not None else base_ms
            e_ms = acc.finished_ms if acc.finished_ms is not None else s_ms
            offset_ms = max(0, int(round(s_ms - base_ms)))
            dur_ms = max(1, int(round(e_ms - s_ms)))
            intervals.append((s_ms, max(e_ms, s_ms + 1.0)))

            children_nodes: list[dict[str, Any]] = []
            if depth < _MAX_TREE_DEPTH:
                for cid in self._children.get(rid, ()):
                    if cid in self._runs and cid not in visited:
                        children_nodes.append(_build_node(cid, depth + 1))

            summary = self._summarize_run(acc)
            return {
                "run_id": rid,
                "parent_run_id": acc.parent_run_id,
                "label": acc.description or acc.goal or rid[:8],
                "status": acc.status,
                "depth": depth,
                "offset_ms": offset_ms,
                "duration_ms": dur_ms,
                "steps": acc.steps,
                "cost_usd": summary["cost_usd"],
                "models": summary["models"],
                "children": children_nodes,
            }

        tree = _build_node(root_id, 0)

        # 扫描线计算峰值并发数（同一时刻先结束再开始，避免串行误算为并发）
        points: list[tuple[float, int]] = []
        for s_ms, e_ms in intervals:
            points.append((s_ms, 1))
            points.append((e_ms, -1))
        points.sort(key=lambda item: (item[0], item[1]))
        cur = 0
        peak = 0
        for _, delta in points:
            cur += delta
            if cur > peak:
                peak = cur
        return tree, max(1, peak)

    # 提取按步递进的上下文膨胀曲线（含 input/cache/output 构成、context_pct、累计费用与压缩标记）
    def _build_context_curve(
        self,
        acc: _RunAccumulator,
        *,
        base_ms: float,
    ) -> list[dict[str, Any]]:
        assert acc.records is not None
        points: list[dict[str, Any]] = []
        cur_step = 0
        cur_model = ""
        cum_cost = 0.0
        for rec in acc.records:
            if rec.get("layer") != "event":
                continue
            data = rec.get("data")
            if not isinstance(data, dict):
                continue
            etype = str(data.get("type", ""))
            ts_ms = _parse_ts_ms(rec.get("ts") or data.get("ts"))
            rel_ms = max(0, int(round((ts_ms - base_ms) if ts_ms is not None else 0.0)))
            if etype == "step.started":
                cur_step = _safe_int(data.get("step"), cur_step)
            elif etype == "llm.model_selected":
                m = str(data.get("model", "")).strip()
                if m:
                    cur_model = m
            elif etype == "llm.usage":
                inp = _safe_int(data.get("input_tokens"))
                out = _safe_int(data.get("output_tokens"))
                cr = _safe_int(data.get("cache_read_input_tokens"))
                cc = _safe_int(data.get("cache_creation_input_tokens"))
                pct = _safe_float(data.get("context_pct"), min_val=0.0)
                cost = _safe_float(data.get("cost_usd"), min_val=0.0)
                if cost <= 0.0 and cur_model:
                    cost = estimate_cost_usd(
                        cur_model,
                        input_tokens=inp,
                        output_tokens=out,
                        cache_read_input_tokens=cr,
                        cache_creation_input_tokens=cc,
                    )
                cum_cost += cost
                step_num = cur_step if cur_step > 0 else (len(points) + 1)
                points.append(
                    {
                        "step": step_num,
                        "offset_ms": rel_ms,
                        "model": cur_model,
                        "input_tokens": inp,
                        "output_tokens": out,
                        "cache_read_tokens": cr,
                        "cache_create_tokens": cc,
                        "total_context_tokens": inp + cr + cc,
                        "context_pct": round(pct, 4),
                        "cost_usd": round(cost, 6),
                        "cumulative_cost_usd": round(cum_cost, 6),
                        "compacted": False,
                    }
                )
            elif etype == "context.compacted" and points:
                points[-1]["compacted"] = True
        return points

    # 聚合当前 Run 及其整棵子代理树的费用归因（按模型、按子代理、按 Token 类别及缓存节省额）
    def _build_cost_attribution(self, run_id: str) -> dict[str, Any]:
        # 收集当前节点及全部后代 run_id
        subtree_ids: list[str] = []
        visited: set[str] = set()
        queue: deque[str] = deque([run_id])
        while queue and len(subtree_ids) < 256:
            rid = queue.popleft()
            if rid in visited or rid not in self._runs:
                continue
            visited.add(rid)
            subtree_ids.append(rid)
            for cid in self._children.get(rid, ()):
                if cid not in visited:
                    queue.append(cid)

        by_model: dict[str, dict[str, Any]] = {}
        by_run: list[dict[str, Any]] = []
        token_cost = {
            "input_usd": 0.0,
            "output_usd": 0.0,
            "cache_read_usd": 0.0,
            "cache_create_usd": 0.0,
            "cache_savings_usd": 0.0,
        }
        grand_total = 0.0

        for rid in subtree_ids:
            acc = self._runs[rid]
            assert acc.records is not None
            cur_model = ""
            run_cost = 0.0
            for rec in acc.records:
                if rec.get("layer") != "event":
                    continue
                data = rec.get("data")
                if not isinstance(data, dict):
                    continue
                etype = str(data.get("type", ""))
                if etype == "llm.model_selected":
                    m = str(data.get("model", "")).strip()
                    if m:
                        cur_model = m
                elif etype == "llm.usage":
                    model_key = cur_model or "unknown"
                    inp = _safe_int(data.get("input_tokens"))
                    out = _safe_int(data.get("output_tokens"))
                    cr = _safe_int(data.get("cache_read_input_tokens"))
                    cc = _safe_int(data.get("cache_creation_input_tokens"))
                    cost = _safe_float(data.get("cost_usd"), min_val=0.0)
                    if cost <= 0.0 and cur_model:
                        cost = estimate_cost_usd(
                            cur_model,
                            input_tokens=inp,
                            output_tokens=out,
                            cache_read_input_tokens=cr,
                            cache_creation_input_tokens=cc,
                        )
                    run_cost += cost
                    grand_total += cost

                    entry = by_model.setdefault(
                        model_key,
                        {
                            "model": model_key,
                            "calls": 0,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "cache_read_tokens": 0,
                            "cache_create_tokens": 0,
                            "cost_usd": 0.0,
                        },
                    )
                    entry["calls"] += 1
                    entry["input_tokens"] += inp
                    entry["output_tokens"] += out
                    entry["cache_read_tokens"] += cr
                    entry["cache_create_tokens"] += cc
                    entry["cost_usd"] += cost

                    pricing = get_model_pricing(model_key)
                    if pricing is not None:
                        in_usd = inp * pricing.input_per_m / 1_000_000.0
                        out_usd = out * pricing.output_per_m / 1_000_000.0
                        cr_usd = cr * pricing.cache_read_per_m / 1_000_000.0
                        cc_usd = cc * pricing.cache_create_per_m / 1_000_000.0
                        token_cost["input_usd"] += in_usd
                        token_cost["output_usd"] += out_usd
                        token_cost["cache_read_usd"] += cr_usd
                        token_cost["cache_create_usd"] += cc_usd
                        saved = cr * max(0.0, pricing.input_per_m - pricing.cache_read_per_m)
                        token_cost["cache_savings_usd"] += saved / 1_000_000.0

            by_run.append(
                {
                    "run_id": rid,
                    "label": acc.description or acc.goal or rid[:8],
                    "is_subagent": bool(acc.parent_run_id),
                    "steps": acc.steps,
                    "cost_usd": round(run_cost, 6),
                    "share_pct": 0.0,
                }
            )

        model_list = sorted(by_model.values(), key=lambda x: -float(x["cost_usd"]))
        for m_item in model_list:
            m_cost = float(m_item["cost_usd"])
            m_item["cost_usd"] = round(m_cost, 6)
            m_item["share_pct"] = (
                round((m_cost / grand_total) * 100.0, 2) if grand_total > 0 else 0.0
            )
        for r_item in by_run:
            r_cost = float(r_item["cost_usd"])
            r_item["share_pct"] = (
                round((r_cost / grand_total) * 100.0, 2) if grand_total > 0 else 0.0
            )

        return {
            "total_cost_usd": round(grand_total, 6),
            "by_model": model_list,
            "by_run": by_run,
            "by_token_category": {k: round(v, 6) for k, v in token_cost.items()},
        }

    # 返回最近有界条数的结构化事件流摘要供详情面板审查
    def _build_recent_events(
        self,
        acc: _RunAccumulator,
        *,
        base_ms: float,
    ) -> list[dict[str, Any]]:
        assert acc.records is not None
        out: list[dict[str, Any]] = []
        for rec in acc.records[-_MAX_RAW_EVENTS_PER_RUN:]:
            data = rec.get("data")
            if not isinstance(data, dict):
                continue
            ts_ms = _parse_ts_ms(rec.get("ts") or data.get("ts"))
            rel_ms = max(0, int(round((ts_ms - base_ms) if ts_ms is not None else 0.0)))
            etype = str(data.get("type") or rec.get("kind") or "")
            summary_bits: list[str] = []
            for key in (
                "step",
                "tool_name",
                "model",
                "status",
                "reason",
                "error_class",
                "elapsed_ms",
                "latency_ms",
                "decision",
            ):
                if key in data and data[key] is not None:
                    summary_bits.append(f"{key}={data[key]}")
            out.append(
                {
                    "ts": str(rec.get("ts", "")),
                    "offset_ms": rel_ms,
                    "layer": str(rec.get("layer", "")),
                    "type": etype,
                    "summary": ", ".join(summary_bits),
                }
            )
        return out
