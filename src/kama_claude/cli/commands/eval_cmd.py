from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from kama_claude.core.config import KamaConfig
from kama_claude.core.eval.harness import (
    EvalHarness,
    EvalMode,
    EvalVariant,
    default_comparison_variants,
    render_comparison_markdown,
)
from kama_claude.core.eval.replay import ReplayDivergenceError, load_trace_run, replay_run
from kama_claude.core.eval.tasks import EvalCategory, get_builtin_tasks


# kama replay 子命令：从 daemon.jsonl 零 API 成本确定性回放历史 Run 并输出对比结果
def cmd_replay(
    run_id: str | None,
    config: KamaConfig,
    *,
    trace_file: str | None = None,
    strict: bool = False,
    mask_keep_recent: int | None = None,
    mask_threshold: int | None = None,
    json_output: bool = False,
) -> None:
    trace_path = (
        Path(trace_file).expanduser()
        if trace_file
        else Path(config.trace.file).expanduser()
    )
    if mask_keep_recent is not None and mask_keep_recent < 0:
        print("error: --mask-keep-recent must be >= 0", file=sys.stderr)
        sys.exit(2)
    if mask_threshold is not None and mask_threshold <= 0:
        print("error: --mask-threshold must be > 0", file=sys.stderr)
        sys.exit(2)

    try:
        snapshot = load_trace_run(trace_path, run_id=run_id)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"replay error: {exc}", file=sys.stderr)
        sys.exit(1)

    eff_keep = (
        mask_keep_recent
        if mask_keep_recent is not None
        else config.compaction.mask_keep_recent
    )
    eff_thresh = (
        mask_threshold if mask_threshold is not None else config.compaction.mask_threshold
    )

    try:
        report = asyncio.run(
            replay_run(
                snapshot,
                mock_tools=True,
                strict=strict,
                mask_keep_recent=eff_keep,
                mask_threshold=eff_thresh,
            )
        )
    except (ReplayDivergenceError, ValueError) as exc:
        print(f"replay error: {exc}", file=sys.stderr)
        sys.exit(1)

    if json_output:
        payload: dict[str, Any] = {
            "run_id": report.run_id,
            "goal": report.goal,
            "original_status": report.original_status,
            "replayed_status": report.replayed_status,
            "original_steps": report.original_steps,
            "replayed_steps": report.replayed_steps,
            "tool_sequence_match": report.tool_sequence_match,
            "matched": report.matched,
            "original_total_request_chars": report.original_total_request_chars,
            "replayed_total_request_chars": report.replayed_total_request_chars,
            "context_chars_saved_pct": report.context_chars_saved_pct,
            "divergences": report.divergences,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        status_label = "MATCH" if report.matched else "DIVERGED"
        print(f"Replay [{status_label}] run_id={report.run_id}")
        print(f"  goal:     {report.goal}")
        print(f"  status:   {report.original_status} -> {report.replayed_status}")
        print(f"  steps:    {report.original_steps} -> {report.replayed_steps}")
        print(f"  tools:    {report.replayed_tool_sequence}")
        print(
            f"  context:  {report.original_total_request_chars} -> "
            f"{report.replayed_total_request_chars} chars "
            f"(saved {report.context_chars_saved_pct:+.1f}%)"
        )
        for div in report.divergences:
            print(f"  [!] {div}")

    if strict and not report.matched:
        sys.exit(1)


# kama eval 子命令：运行内置仓库基准套件并输出单配置或 A/B 对比评测报告
def cmd_eval(
    config: KamaConfig,
    *,
    mode: EvalMode = "offline",
    category: EvalCategory | None = None,
    limit: int | None = None,
    compare: bool = False,
    output: str | None = None,
    json_output: bool = False,
) -> None:
    if limit is not None and limit <= 0:
        print("error: --limit must be a positive integer", file=sys.stderr)
        sys.exit(2)

    tasks = get_builtin_tasks(category=category, limit=limit)
    if not tasks:
        print("error: no benchmark tasks matched the filter", file=sys.stderr)
        sys.exit(1)

    if compare:
        variants = default_comparison_variants()
    else:
        variants = [
            EvalVariant(
                name=f"current_{config.llm.router}",
                router=config.llm.router,
                model=config.llm.default_model,
                mask_keep_recent=config.compaction.mask_keep_recent,
                mask_threshold=config.compaction.mask_threshold,
                compact_threshold=config.compaction.auto_threshold,
                tool_result_limit=config.compaction.tool_result_limit,
                tool_result_keep=config.compaction.tool_result_keep,
                max_steps=config.agent.max_steps,
            )
        ]

    harness = EvalHarness(base_config=config)
    report = asyncio.run(harness.compare_variants(tasks, variants, mode=mode))

    rendered = (
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
        if json_output
        else render_comparison_markdown(report)
    )

    if output is not None:
        cleaned_out = output.strip()
        if not cleaned_out or "\x00" in cleaned_out:
            print("error: --output must be a valid non-empty file path", file=sys.stderr)
            sys.exit(2)
        out_path = Path(cleaned_out).expanduser()
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered, encoding="utf-8")
        except OSError as exc:
            print(f"eval error: failed to write report to {out_path}: {exc}", file=sys.stderr)
            sys.exit(1)
        print(f"Eval report written to: {out_path}")
    else:
        print(rendered)
