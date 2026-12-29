from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kama_claude.core.bus.events import LogLineEvent
from kama_claude.core.events.bus import EventBus
from kama_claude.core.hooks.loader import HookEvent, HookRule

_DEFAULT_MAX_OUTPUT_CHARS = 8_000
_EXPLICIT_BLOCK_EXIT_CODE = 2

log = logging.getLogger(__name__)


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.now(UTC).isoformat()


# 跨平台终止超时或被取消的钩子进程树（Windows 用 taskkill /T，POSIX 用 killpg）
async def _kill_hook_process_tree(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if sys.platform == "win32":
        try:
            await asyncio.to_thread(
                subprocess.run,
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError:
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=2.0)
    except (TimeoutError, OSError):
        pass


# 截断过长的钩子标准输出/错误输出，防止噪声日志撑爆上下文
def _clip_output(text: str, limit: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    omitted = len(cleaned) - limit
    return cleaned[:limit] + f"\n[... {omitted} chars omitted]"


# 合并非空 stderr 与 stdout（避免如 uv/pytest 将环境信息写到 stderr 而吞掉 stdout 真实报错栈）
def _combine_streams(stderr: str, stdout: str, limit: int) -> str:
    parts = [p for p in (stderr.strip(), stdout.strip()) if p]
    if not parts:
        return ""
    return _clip_output("\n".join(parts), limit)


# 递归清洗字符串中的孤立 UTF-16 代理码点，保证输出严格符合 RFC 8259 JSON
def _sanitize_surrogates(value: Any) -> Any:
    if isinstance(value, str):
        return value.encode("utf-8", errors="replace").decode("utf-8")
    if isinstance(value, dict):
        return {
            _sanitize_surrogates(str(k)): _sanitize_surrogates(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_surrogates(v) for v in value]
    return value


# 尝试从退出码 0 的 stdout 解析结构化 JSON 决策；返回 (是否结构化决策, 是否阻断, reason, feedback)
def _parse_json_decision(stdout: str) -> tuple[bool, bool, str, str]:
    text = stdout.strip()
    if not text.startswith("{"):
        return False, False, "", ""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return False, False, "", ""
    if not isinstance(data, dict):
        return False, False, "", ""
    if "decision" not in data and "feedback" not in data:
        return False, False, "", ""
    raw_decision = data.get("decision")
    raw_reason = data.get("reason")
    raw_feedback = data.get("feedback")
    decision = str(raw_decision).strip().lower() if raw_decision is not None else ""
    reason = str(raw_reason).strip() if raw_reason is not None else ""
    feedback = str(raw_feedback).strip() if raw_feedback is not None else ""
    return True, decision in ("block", "deny"), reason, feedback


@dataclass
class HookOutcome:
    blocked: bool = False
    reason: str = ""
    feedback: str = ""
    hook_count: int = 0


class HookRunner:
    # 初始化确定性生命周期钩子执行器，保存已加载规则、工作目录与输出上限
    def __init__(
        self,
        rules: Sequence[HookRule],
        *,
        workspace_root: Path | None = None,
        max_output_chars: int = _DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        self._rules: list[HookRule] = list(rules)
        self._workspace_root = workspace_root
        self._max_output_chars = max(256, max_output_chars)

    # 返回仅含 PreToolUse/PostToolUse 规则的子执行器（供子代理继承工具护栏而不触发主流程 Stop 门禁）
    def tool_hooks_only(self) -> HookRunner | None:
        tool_rules = [r for r in self._rules if r.event in ("PreToolUse", "PostToolUse")]
        if not tool_rules:
            return None
        return HookRunner(
            tool_rules,
            workspace_root=self._workspace_root,
            max_output_chars=self._max_output_chars,
        )

    # 判断是否存在匹配指定事件与工具名的钩子规则
    def has_hooks_for(self, event: HookEvent, tool_name: str = "") -> bool:
        return any(rule.matches(event, tool_name) for rule in self._rules)

    # 执行所有匹配的 PreToolUse 钩子；任一拦截即短路返回 blocked=True
    async def run_pre_tool_use(
        self,
        tool_name: str,
        params: dict[str, Any],
        *,
        tool_use_id: str,
        run_id: str,
        session_id: str,
        bus: EventBus | None = None,
    ) -> HookOutcome:
        payload: dict[str, Any] = {
            "event": "PreToolUse",
            "run_id": run_id,
            "session_id": session_id,
            "tool_use_id": tool_use_id,
            "tool_name": tool_name,
            "params": params,
        }
        return await self._run_matching(
            "PreToolUse",
            tool_name=tool_name,
            payload=payload,
            run_id=run_id,
            session_id=session_id,
            short_circuit_on_block=True,
            bus=bus,
        )

    # 执行所有匹配的 PostToolUse 钩子，收集诊断反馈（如 lint/typecheck 输出）与阻断标记
    async def run_post_tool_use(
        self,
        tool_name: str,
        params: dict[str, Any],
        *,
        tool_use_id: str,
        run_id: str,
        session_id: str,
        output: str,
        is_error: bool,
        bus: EventBus | None = None,
    ) -> HookOutcome:
        payload: dict[str, Any] = {
            "event": "PostToolUse",
            "run_id": run_id,
            "session_id": session_id,
            "tool_use_id": tool_use_id,
            "tool_name": tool_name,
            "params": params,
            "output": output[: self._max_output_chars],
            "is_error": is_error,
        }
        return await self._run_matching(
            "PostToolUse",
            tool_name=tool_name,
            payload=payload,
            run_id=run_id,
            session_id=session_id,
            short_circuit_on_block=False,
            bus=bus,
        )

    # 执行所有 Stop 钩子（如结单前自动跑测试门禁），任一阻断即回喂失败诊断阻止提前结单
    async def run_stop(
        self,
        *,
        run_id: str,
        session_id: str,
        goal: str,
        result: str,
        step: int,
        bus: EventBus | None = None,
    ) -> HookOutcome:
        payload: dict[str, Any] = {
            "event": "Stop",
            "run_id": run_id,
            "session_id": session_id,
            "goal": goal,
            "result": result[: self._max_output_chars],
            "step": step,
        }
        return await self._run_matching(
            "Stop",
            tool_name="",
            payload=payload,
            run_id=run_id,
            session_id=session_id,
            short_circuit_on_block=True,
            bus=bus,
        )

    # 顺序执行匹配给定事件的全部钩子，聚合诊断反馈并按退出码/策略决定是否阻断
    async def _run_matching(
        self,
        event: HookEvent,
        *,
        tool_name: str,
        payload: dict[str, Any],
        run_id: str,
        session_id: str,
        short_circuit_on_block: bool,
        bus: EventBus | None,
    ) -> HookOutcome:
        matched = [r for r in self._rules if r.matches(event, tool_name)]
        if not matched:
            return HookOutcome()

        feedback_parts: list[str] = []
        blocked = False
        block_reason = ""
        executed = 0

        for rule in matched:
            executed += 1
            rc, stdout, stderr, timed_out = await self._exec_single(
                rule,
                payload=payload,
                tool_name=tool_name,
                run_id=run_id,
                session_id=session_id,
            )
            rule_blocked = False
            rule_reason = ""
            rule_feedback = ""

            if timed_out:
                msg = f"Hook '{rule.name}' timed out after {rule.timeout_s:.1f}s"
                if rule.blocking:
                    rule_blocked = True
                    rule_reason = msg
                else:
                    rule_feedback = msg
            elif rc == 0:
                is_json, json_block, json_reason, json_fb = _parse_json_decision(stdout)
                if is_json:
                    if json_block:
                        rule_blocked = True
                        rule_reason = (
                            _clip_output(json_reason, self._max_output_chars)
                            if json_reason
                            else f"Blocked by hook '{rule.name}'"
                        )
                    elif json_fb:
                        rule_feedback = _clip_output(json_fb, self._max_output_chars)
                elif stdout.strip():
                    rule_feedback = _clip_output(stdout, self._max_output_chars)
            elif rc == _EXPLICIT_BLOCK_EXIT_CODE:
                detail = _combine_streams(stderr, stdout, self._max_output_chars)
                rule_blocked = True
                rule_reason = detail or f"Blocked by hook '{rule.name}' (exit 2)"
            else:
                detail = _combine_streams(stderr, stdout, self._max_output_chars)
                if rule.blocking:
                    rule_blocked = True
                    rule_reason = detail or f"Hook '{rule.name}' failed (exit {rc})"
                elif detail:
                    rule_feedback = f"(exit {rc}) {detail}"

            if rule_blocked:
                blocked = True
                block_reason = rule_reason
                feedback_parts.append(f"[Hook {rule.name} blocked]: {rule_reason}")
                if bus is not None:
                    await bus.publish(
                        LogLineEvent(
                            run_id=run_id,
                            level="WARNING",
                            source="kama_claude.core.hooks",
                            message=f"{event} blocked by {rule.name}: {rule_reason[:200]}",
                            ts=_now(),
                        )
                    )
                if short_circuit_on_block:
                    break
            elif rule_feedback:
                feedback_parts.append(f"[Hook {rule.name}]: {rule_feedback}")
                if bus is not None:
                    await bus.publish(
                        LogLineEvent(
                            run_id=run_id,
                            level="INFO",
                            source="kama_claude.core.hooks",
                            message=f"{event} feedback from {rule.name}",
                            ts=_now(),
                        )
                    )

        return HookOutcome(
            blocked=blocked,
            reason=block_reason,
            feedback="\n".join(feedback_parts),
            hook_count=executed,
        )

    # 以纯 ASCII JSON stdin 与受控环境变量启动钩子子进程，兼容 GBK 并在超时/取消时清理进程树
    async def _exec_single(
        self,
        rule: HookRule,
        *,
        payload: dict[str, Any],
        tool_name: str,
        run_id: str,
        session_id: str,
    ) -> tuple[int, str, str, bool]:
        safe_payload = _sanitize_surrogates(payload)
        stdin_bytes = json.dumps(safe_payload, ensure_ascii=True, default=str).encode("ascii")
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env["KAMA_HOOK_EVENT"] = rule.event
        env["KAMA_TOOL_NAME"] = tool_name
        env["KAMA_RUN_ID"] = run_id
        env["KAMA_SESSION_ID"] = session_id

        cwd = str(self._workspace_root) if self._workspace_root is not None else None
        extra_kwargs: dict[str, Any] = {}
        if sys.platform != "win32":
            extra_kwargs["start_new_session"] = True

        try:
            proc = await asyncio.create_subprocess_shell(
                rule.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=env,
                **extra_kwargs,
            )
        except OSError as exc:
            return 127, "", f"failed to launch hook '{rule.name}': {exc}", False

        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(input=stdin_bytes),
                timeout=rule.timeout_s,
            )
            rc = proc.returncode if proc.returncode is not None else 1
            return (
                rc,
                stdout_b.decode("utf-8", errors="replace"),
                stderr_b.decode("utf-8", errors="replace"),
                False,
            )
        except TimeoutError:
            await _kill_hook_process_tree(proc)
            return -1, "", "", True
        except BaseException:
            await _kill_hook_process_tree(proc)
            raise
