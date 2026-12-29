from __future__ import annotations

import math
import re
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from kama_claude.core.compact.compactor import Compactor
from kama_claude.core.config import KamaConfig
from kama_claude.core.context import ExecutionContext
from kama_claude.core.eval.replay import (
    ReplayLLMProvider,
    _estimate_request_chars,
    _safe_float,
    _safe_int,
    build_workspace_tool_registry,
)
from kama_claude.core.eval.tasks import EvalTask
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.base import LLMProvider
from kama_claude.core.llm.router import CostTracker, create_provider
from kama_claude.core.loop import AgentLoop
from kama_claude.core.tools.builtin._paths import resolve_workspace_path

EvalMode = Literal["offline", "live"]


# 计算数值列表的第 p 百分位（0..100），拒绝非法 p 与布尔值，跳过非有限样本，空列表返回 0.0
def compute_percentile(values: Sequence[float | int], p: float) -> float:
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p):
        raise ValueError(f"percentile p must be a finite number, got {p!r}")
    clean = sorted(
        float(v)
        for v in values
        if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
    )
    if not clean:
        return 0.0
    if len(clean) == 1:
        return clean[0]
    ratio = min(max(float(p), 0.0), 100.0) / 100.0
    idx = ratio * (len(clean) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return clean[lo]
    return clean[lo] + (clean[hi] - clean[lo]) * (idx - lo)


# 生成定宽 ASCII 进度条用于可视化对比报告，自动防御 NaN/Inf/非法比例
def _ascii_bar(fraction: float, width: int = 12) -> str:
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(
        fraction
    ):
        clamped = 0.0
    else:
        clamped = min(max(float(fraction), 0.0), 1.0)
    filled = round(clamped * max(1, width))
    return "#" * filled + "-" * (max(1, width) - filled)


@dataclass(frozen=True)
class EvalVariant:
    name: str
    router: str = "static"
    model: str = ""
    mask_keep_recent: int = 3
    mask_threshold: int = 1_500
    compact_threshold: float = 0.80
    tool_result_limit: int = 8_000
    tool_result_keep: int = 4_000
    max_steps: int = 15
    system_prompt_suffix: str = ""


@dataclass
class TaskEvalResult:
    task_id: str
    category: str
    variant: str
    passed: bool
    status: str
    steps: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    cost_usd: float
    prompt_chars_total: int
    step_latencies_ms: list[int] = field(default_factory=list)
    wall_ms: int = 0
    detail: str = ""


@dataclass
class VariantSummary:
    variant: str
    total_tasks: int
    passed_tasks: int
    pass_at_1: float
    avg_steps: float
    total_cost_usd: float
    avg_cost_usd: float
    total_input_tokens: int
    total_output_tokens: int
    total_prompt_chars: int
    cache_hit_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    by_category: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass
class EvalComparisonReport:
    mode: EvalMode
    task_count: int
    summaries: list[VariantSummary]
    results: list[TaskEvalResult]

    # 将对比报告序列化为可持久化/供脚本消费的结构化字典
    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "task_count": self.task_count,
            "summaries": [
                {
                    "variant": s.variant,
                    "total_tasks": s.total_tasks,
                    "passed_tasks": s.passed_tasks,
                    "pass_at_1": round(s.pass_at_1, 4),
                    "avg_steps": round(s.avg_steps, 2),
                    "total_cost_usd": round(s.total_cost_usd, 6),
                    "avg_cost_usd": round(s.avg_cost_usd, 6),
                    "total_input_tokens": s.total_input_tokens,
                    "total_output_tokens": s.total_output_tokens,
                    "total_prompt_chars": s.total_prompt_chars,
                    "cache_hit_rate": round(s.cache_hit_rate, 4),
                    "p50_latency_ms": round(s.p50_latency_ms, 2),
                    "p95_latency_ms": round(s.p95_latency_ms, 2),
                    "by_category": s.by_category,
                }
                for s in self.summaries
            ],
            "results": [
                {
                    "task_id": r.task_id,
                    "category": r.category,
                    "variant": r.variant,
                    "passed": r.passed,
                    "status": r.status,
                    "steps": r.steps,
                    "cost_usd": round(r.cost_usd, 6),
                    "prompt_chars_total": r.prompt_chars_total,
                    "wall_ms": r.wall_ms,
                    "detail": r.detail,
                }
                for r in self.results
            ],
        }


# 返回默认 A/B 对比配置：关闭 Observation Masking 的基线组 vs 开启微压缩遮蔽的优化组
def default_comparison_variants() -> list[EvalVariant]:
    return [
        EvalVariant(
            name="baseline_no_mask",
            mask_keep_recent=0,
            mask_threshold=1_500,
            compact_threshold=0.80,
        ),
        EvalVariant(
            name="obs_mask_optimized",
            mask_keep_recent=1,
            mask_threshold=400,
            compact_threshold=0.75,
        ),
    ]


# 汇总单个评测变体的全部任务结果，计算 Pass@1、平均步数、成本、缓存命中率与 P50/P95 延迟
def aggregate_variant_results(
    variant_name: str,
    results: Sequence[TaskEvalResult],
) -> VariantSummary:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    pass_at_1 = (passed / total) if total > 0 else 0.0
    avg_steps = (sum(r.steps for r in results) / total) if total > 0 else 0.0
    total_cost = sum(r.cost_usd for r in results)
    avg_cost = (total_cost / total) if total > 0 else 0.0
    tot_in = sum(r.input_tokens for r in results)
    tot_out = sum(r.output_tokens for r in results)
    tot_cr = sum(r.cache_read_tokens for r in results)
    tot_cc = sum(r.cache_creation_tokens for r in results)
    tot_prompt_chars = sum(r.prompt_chars_total for r in results)

    cache_denom = tot_in + tot_cr + tot_cc
    cache_hit = (tot_cr / cache_denom) if cache_denom > 0 else 0.0

    all_latencies: list[int] = [ms for r in results for ms in r.step_latencies_ms]
    p50 = compute_percentile(all_latencies, 50.0)
    p95 = compute_percentile(all_latencies, 95.0)

    by_cat: dict[str, dict[str, float]] = {}
    cat_groups: dict[str, list[TaskEvalResult]] = {}
    for r in results:
        cat_groups.setdefault(r.category, []).append(r)
    for cat, items in sorted(cat_groups.items()):
        c_pass = sum(1 for x in items if x.passed)
        by_cat[cat] = {
            "total": float(len(items)),
            "passed": float(c_pass),
            "pass_at_1": round(c_pass / len(items), 4) if items else 0.0,
            "avg_steps": round(sum(x.steps for x in items) / len(items), 2) if items else 0.0,
        }

    return VariantSummary(
        variant=variant_name,
        total_tasks=total,
        passed_tasks=passed,
        pass_at_1=pass_at_1,
        avg_steps=avg_steps,
        total_cost_usd=total_cost,
        avg_cost_usd=avg_cost,
        total_input_tokens=tot_in,
        total_output_tokens=tot_out,
        total_prompt_chars=tot_prompt_chars,
        cache_hit_rate=cache_hit,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        by_category=by_cat,
    )


# 将任务初始文件安全物化到隔离临时目录中（禁止绝对路径、目录本体写入与路径穿越）
def _materialize_workspace(task: EvalTask, ws_root: Path) -> None:
    root_resolved = ws_root.resolve()
    for rel_path, content in task.files.items():
        if Path(rel_path).is_absolute():
            raise PermissionError(f"absolute path not allowed in eval task: {rel_path!r}")
        target = resolve_workspace_path(rel_path, root_resolved)
        if target == root_resolved:
            raise PermissionError(f"invalid file target equal to workspace root: {rel_path!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


# 将 task.id 清洗为安全的临时目录前缀字符，防止路径分隔符注入
def _safe_temp_prefix(task_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id).strip("._")[:40]
    return f"kama_eval_{cleaned or 'task'}_"


# 在隔离工作区中批量执行基准任务并支持多配置 A/B 对比评测的 Harness 引擎
class EvalHarness:
    # 初始化评测引擎，可选传入基础 KamaConfig（live 模式使用其中的 LLM 配置）
    def __init__(self, base_config: KamaConfig | None = None) -> None:
        self._base_config = base_config or KamaConfig()

    # 在隔离临时目录中运行单个任务与变体，返回含指标与校验结果的 TaskEvalResult
    async def run_task(
        self,
        task: EvalTask,
        variant: EvalVariant,
        *,
        mode: EvalMode = "offline",
    ) -> TaskEvalResult:
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=_safe_temp_prefix(task.id)) as tmp_dir:
            root = Path(tmp_dir)
            ws_root = root / "workspace"
            artifacts_dir = root / "artifacts"
            ws_root.mkdir(parents=True, exist_ok=True)
            artifacts_dir.mkdir(parents=True, exist_ok=True)

            _materialize_workspace(task, ws_root)

            bus = EventBus()
            tot_in = 0
            tot_out = 0
            tot_cr = 0
            tot_cc = 0
            tot_cost = 0.0
            live_latencies: list[int] = []

            # 从真实 llm.usage 事件安全汇总 token 与费用消耗（忽略 NaN/Inf/bool）
            async def _on_event(ev: Any) -> None:
                nonlocal tot_in, tot_out, tot_cr, tot_cc, tot_cost
                data = ev.model_dump()
                if data.get("type") == "llm.usage":
                    tot_in += _safe_int(data.get("input_tokens"))
                    tot_out += _safe_int(data.get("output_tokens"))
                    tot_cr += _safe_int(data.get("cache_read_input_tokens"))
                    tot_cc += _safe_int(data.get("cache_creation_input_tokens"))
                    tot_cost += _safe_float(data.get("cost_usd"))

            bus.subscribe(_on_event)

            replay_provider: ReplayLLMProvider | None = None
            provider: LLMProvider
            if mode == "offline":
                replay_provider = ReplayLLMProvider(list(task.reference_turns))
                provider = replay_provider
            else:
                llm_cfg = KamaConfig().llm
                llm_cfg.default_model = variant.model or self._base_config.llm.default_model
                llm_cfg.router = variant.router or self._base_config.llm.router
                llm_cfg.provider = self._base_config.llm.provider
                llm_cfg.base_url = self._base_config.llm.base_url
                llm_cfg.fast_model = self._base_config.llm.fast_model
                llm_cfg.max_cost_usd = self._base_config.llm.max_cost_usd
                llm_cfg.budget_downgrade_ratio = self._base_config.llm.budget_downgrade_ratio
                raw_provider = create_provider(llm_cfg, cost_tracker=CostTracker())
                provider = _LatencyMeasuringProvider(raw_provider, live_latencies)

            registry = build_workspace_tool_registry(ws_root)
            context = ExecutionContext(
                run_id=f"eval-{variant.name}-{task.id}",
                goal=task.goal,
                max_steps=variant.max_steps,
                project_context=variant.system_prompt_suffix,
            )
            compactor = Compactor(
                bus,
                artifacts_dir,
                session_id=f"eval-{variant.name}",
                tool_result_limit=variant.tool_result_limit,
                tool_result_keep=variant.tool_result_keep,
            )
            loop = AgentLoop(
                provider,
                registry,
                bus,
                compactor=compactor,
                compact_threshold=variant.compact_threshold,
                tool_result_limit=variant.tool_result_limit,
                tool_result_keep=variant.tool_result_keep,
                mask_keep_recent=variant.mask_keep_recent,
                mask_threshold=variant.mask_threshold,
                artifacts_dir=artifacts_dir,
                mask_batch_size=1,
            )
            await loop.run(context)

            passed, detail = task.verifier(ws_root)
            wall_ms = int((time.monotonic() - t0) * 1000)
            if replay_provider is not None:
                prompt_chars = sum(r.request_chars for r in replay_provider.captured_requests)
                step_latencies = list(replay_provider.replayed_latencies_ms)
            else:
                assert isinstance(provider, _LatencyMeasuringProvider)
                prompt_chars = provider.total_prompt_chars
                step_latencies = list(live_latencies)

            return TaskEvalResult(
                task_id=task.id,
                category=task.category,
                variant=variant.name,
                passed=passed and context.status == "success",
                status=context.status,
                steps=context.step,
                input_tokens=tot_in,
                output_tokens=tot_out,
                cache_read_tokens=tot_cr,
                cache_creation_tokens=tot_cc,
                cost_usd=tot_cost,
                prompt_chars_total=prompt_chars,
                step_latencies_ms=step_latencies,
                wall_ms=wall_ms,
                detail=detail,
            )

    # 顺序执行一个变体下的全部任务并返回汇总与明细
    async def run_variant(
        self,
        tasks: Sequence[EvalTask],
        variant: EvalVariant,
        *,
        mode: EvalMode = "offline",
    ) -> tuple[VariantSummary, list[TaskEvalResult]]:
        results: list[TaskEvalResult] = []
        for task in tasks:
            results.append(await self.run_task(task, variant, mode=mode))
        return aggregate_variant_results(variant.name, results), results

    # 对多个评测变体运行同一任务集，生成完整 A/B 对比报告
    async def compare_variants(
        self,
        tasks: Sequence[EvalTask],
        variants: Sequence[EvalVariant],
        *,
        mode: EvalMode = "offline",
    ) -> EvalComparisonReport:
        summaries: list[VariantSummary] = []
        all_results: list[TaskEvalResult] = []
        for variant in variants:
            summary, res_list = await self.run_variant(tasks, variant, mode=mode)
            summaries.append(summary)
            all_results.extend(res_list)
        return EvalComparisonReport(
            mode=mode,
            task_count=len(tasks),
            summaries=summaries,
            results=all_results,
        )


# 包裹真实 LLMProvider 以统计 live 评测模式下的单步延迟与请求字符量
class _LatencyMeasuringProvider:
    # 绑定底层 LLMProvider 与延迟采集列表
    def __init__(self, inner: LLMProvider, latencies_ms: list[int]) -> None:
        self._inner = inner
        self._latencies_ms = latencies_ms
        self.total_prompt_chars = 0

    # 转发 chat() 调用并记录耗时与序列化上下文长度
    async def chat(
        self,
        messages: list[dict[str, object]],
        tool_schemas: list[dict[str, object]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> Any:
        self.total_prompt_chars += _estimate_request_chars(messages, system)
        t0 = time.monotonic()
        resp = await self._inner.chat(
            messages, tool_schemas, bus, run_id, step=step, system=system
        )
        self._latencies_ms.append(int((time.monotonic() - t0) * 1000))
        return resp


# 将评测对比报告渲染为带表格与 ASCII 可视化条的 Markdown 文档
def render_comparison_markdown(report: EvalComparisonReport) -> str:
    lines: list[str] = [
        f"# KamaClaude Eval Report (`mode={report.mode}`, tasks={report.task_count})",
        "",
        "## Variant Comparison",
        "",
        "| Variant | Pass@1 | Visual | Avg Steps | Prompt Chars | Delta vs Base | "
        "Cache Hit | Total Cost (USD) | P95 Latency (ms) |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    base_chars = report.summaries[0].total_prompt_chars if report.summaries else 0
    for s in report.summaries:
        delta_str = "baseline"
        if base_chars > 0 and s is not report.summaries[0]:
            pct = ((s.total_prompt_chars - base_chars) / base_chars) * 100.0
            delta_str = f"{pct:+.1f}%"
        bar = f"`[{_ascii_bar(s.pass_at_1, 10)}]`"
        lines.append(
            f"| `{s.variant}` | {s.passed_tasks}/{s.total_tasks} ({s.pass_at_1 * 100:.1f}%) | "
            f"{bar} | {s.avg_steps:.2f} | {s.total_prompt_chars:,} | {delta_str} | "
            f"{s.cache_hit_rate * 100:.1f}% | ${s.total_cost_usd:.4f} | {s.p95_latency_ms:.0f} |"
        )

    lines.append("")
    lines.append("## Breakdown by Category")
    lines.append("")
    lines.append("| Variant | Category | Pass@1 | Avg Steps |")
    lines.append("| :--- | :--- | :---: | :---: |")
    for s in report.summaries:
        for cat, stats in sorted(s.by_category.items()):
            p = int(stats["passed"])
            t = int(stats["total"])
            lines.append(
                f"| `{s.variant}` | `{cat}` | {p}/{t} ({stats['pass_at_1'] * 100:.1f}%) | "
                f"{stats['avg_steps']:.2f} |"
            )

    failed = [r for r in report.results if not r.passed]
    if failed:
        lines.append("")
        lines.append("## Failed Tasks")
        lines.append("")
        for r in failed:
            lines.append(f"- `{r.variant}` / `{r.task_id}` ({r.status}): {r.detail}")
    return "\n".join(lines) + "\n"
