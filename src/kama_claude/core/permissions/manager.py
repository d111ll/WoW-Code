from __future__ import annotations

import asyncio
import datetime
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import Any

from kama_claude.core.permissions.policy import (
    DEFAULT_POLICIES,
    PermissionDecision,
    ToolPolicy,
    is_file_tool_outside_cwd,
    matches_outside_cwd,
    param_preview,
)
from kama_claude.core.permissions.rules import (
    PermissionRule,
    allow_rules_cover,
    rule_matches_any,
)
from kama_claude.core.permissions.storage import (
    load_policy_file,
    load_policy_rules,
    save_policy_file,
)

logger = logging.getLogger(__name__)


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.datetime.now(UTC).isoformat()


@dataclass
class _PendingRequest:
    future: asyncio.Future[str]
    session_id: str
    tool_name: str


# 管理工具调用权限：细粒度规则评估、用户审批挂起、session 级和持久化 always 缓存、超时
class PermissionManager:
    # 初始化权限管理器，加载全局/项目细粒度规则与持久化 always 策略并配置超时和工作区根目录
    def __init__(
        self,
        policies: dict[str, ToolPolicy] | None = None,
        *,
        policy_file: Path | None = None,
        project_policy_file: Path | None = None,
        rules: Sequence[PermissionRule] | None = None,
        timeout_s: float = 60.0,
        workspace_root: Path | None = None,
    ) -> None:
        self._policies: dict[str, ToolPolicy] = policies or dict(DEFAULT_POLICIES)
        # tool_use_id → pending Future + metadata
        self._pending: dict[str, _PendingRequest] = {}
        # (session_id, tool_name) → "allow" | "deny"（session 内存，重启丢失）
        self._session_always: dict[tuple[str, str], str] = {}
        # tool_name → "allow" | "deny"（持久化，仅从全局 policy_file 加载）
        self._policy_file = policy_file
        self._project_policy_file = project_policy_file
        self._workspace_root = workspace_root
        self._persistent_always: dict[str, str] = (
            load_policy_file(policy_file) if policy_file is not None else {}
        )
        self._rules: list[PermissionRule] = (
            list(rules)
            if rules is not None
            else load_policy_rules(
                policy_file=policy_file,
                project_policy_file=project_policy_file,
                workspace_root=workspace_root,
            )
        )
        # 0 表示不超时
        self._timeout_s = timeout_s

    # 对工具名 + 参数执行静态评估（含细粒度规则），不挂起
    def evaluate(self, tool_name: str, params: dict[str, Any]) -> PermissionDecision:
        from kama_claude.core.permissions.policy import evaluate

        policy = self._policies.get(tool_name)
        return evaluate(
            tool_name,
            params,
            policy,
            workspace_root=self._workspace_root,
            rules=self._rules,
        )

    # 统一执行 Tier 1~6 非阻塞策略裁决，保证 is_auto_allowed 与 check_and_wait 零漂移
    def _resolve_static(
        self,
        tool_name: str,
        params: dict[str, Any],
        session_id: str,
    ) -> tuple[PermissionDecision, str]:
        command = str(params.get("command", "")) if tool_name == "bash" else ""
        policy = self._policies.get(tool_name)

        # Tier 1: 结构化 deny 规则 + 旧版 deny_patterns（最高优先级，不可被任何缓存绕过）
        for rule in self._rules:
            if rule.action == "deny" and rule_matches_any(
                rule, tool_name, params, workspace_root=self._workspace_root
            ):
                logger.debug(
                    "permission: deny rule hit tool=%s pattern=%r", tool_name, rule.pattern
                )
                return PermissionDecision.DENY, "auto_deny"
        if command and policy:
            for pat in policy.deny_patterns:
                if re.search(pat, command):
                    logger.debug("permission: deny_pattern hit tool=%s", tool_name)
                    return PermissionDecision.DENY, "auto_deny"

        # Tier 2: OUTSIDE_CWD（bash 启发式 + 文件工具越界，强制 ASK，不可被任何缓存或 allow 绕过）
        outside_cwd = (
            bool(command and matches_outside_cwd(command))
            or is_file_tool_outside_cwd(tool_name, params, self._workspace_root)
        )
        if outside_cwd:
            return PermissionDecision.ASK, "outside_cwd"

        # 计算 session / persistent always 缓存（session 级优先于 persistent 级）
        session_key = (session_id, tool_name)
        cached_always = self._session_always.get(session_key)
        if cached_always is None:
            cached_always = self._persistent_always.get(tool_name)

        # Tier 2.5: always_deny 优先于显式 ask 规则，防止项目级 ask 规则削弱用户永久拒绝
        if cached_always == "deny":
            logger.debug("permission: always_deny cache hit tool=%s", tool_name)
            return PermissionDecision.DENY, "auto_deny"

        # Tier 3: 显式结构化 ask 规则（可收紧 always_allow，例如敏感文件强制每次确认）
        for rule in self._rules:
            if rule.action == "ask" and rule_matches_any(
                rule, tool_name, params, workspace_root=self._workspace_root
            ):
                logger.debug("permission: ask rule hit tool=%s pattern=%r", tool_name, rule.pattern)
                return PermissionDecision.ASK, "ask_rule"

        # Tier 4: session / persistent always_allow 缓存
        if cached_always == "allow":
            logger.debug("permission: always_allow cache hit tool=%s", tool_name)
            return PermissionDecision.ALLOW, "auto_allow"

        # Tier 5: 结构化 allow 规则（bash 要求无高危语法且全部子命令命中）+ 旧版 allow_patterns
        if allow_rules_cover(
            self._rules, tool_name, params, workspace_root=self._workspace_root
        ):
            return PermissionDecision.ALLOW, "auto_allow"
        if command and policy:
            for pat in policy.allow_patterns:
                if re.search(pat, command):
                    return PermissionDecision.ALLOW, "auto_allow"

        # Tier 6: tool default
        if policy is not None:
            if policy.default == PermissionDecision.ALLOW:
                return PermissionDecision.ALLOW, "auto_allow"
            if policy.default == PermissionDecision.DENY:
                return PermissionDecision.DENY, "auto_deny"
        return PermissionDecision.ASK, "default_ask"

    # 非阻塞预判该次调用是否可自动放行（无需弹窗审批），供只读并发调度避免审批竞态
    def is_auto_allowed(
        self,
        tool_name: str,
        params: dict[str, Any],
        session_id: str = "",
    ) -> bool:
        decision, _ = self._resolve_static(tool_name, params, session_id)
        return decision == PermissionDecision.ALLOW

    # 检查权限；如需 ask 则向客户端发事件并等待响应；返回 (allowed, decision_str)
    async def check_and_wait(
        self,
        tool_use_id: str,
        tool_name: str,
        params: dict[str, Any],
        session_id: str,
        event_emitter: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> tuple[bool, str]:
        static_decision, reason = self._resolve_static(tool_name, params, session_id)
        if static_decision == PermissionDecision.ALLOW:
            return True, reason
        if static_decision == PermissionDecision.DENY:
            return False, reason

        # ASK 路径（来自 OUTSIDE_CWD、显式 ask 规则或 default=ASK）
        loop = asyncio.get_event_loop()
        future: asyncio.Future[str] = loop.create_future()
        self._pending[tool_use_id] = _PendingRequest(
            future=future,
            session_id=session_id,
            tool_name=tool_name,
        )

        await event_emitter(
            {
                "type": "permission.requested",
                "tool_use_id": tool_use_id,
                "tool_name": tool_name,
                "params": params,
                "param_preview": param_preview(tool_name, params),
                "session_id": session_id,
                "ts": _now(),
            }
        )

        try:
            if self._timeout_s > 0:
                raw = await asyncio.wait_for(future, timeout=self._timeout_s)
            else:
                raw = await future
        except TimeoutError:
            logger.info("permission: timeout tool_use_id=%s tool=%s", tool_use_id, tool_name)
            return False, "timeout"
        finally:
            self._pending.pop(tool_use_id, None)

        allowed = self._apply_response(raw, session_id, tool_name)
        return allowed, raw

    # 处理客户端返回的审批决策，resolve 对应 Future
    def respond(self, tool_use_id: str, decision: str) -> None:
        req = self._pending.pop(tool_use_id, None)
        if req is None:
            logger.warning("permission.respond: unknown tool_use_id=%s", tool_use_id)
            return
        if not req.future.done():
            req.future.set_result(decision)

    # 应用审批决策，更新 session + persistent 缓存，返回是否放行
    def _apply_response(self, decision: str, session_id: str, tool_name: str) -> bool:
        allow = decision in ("allow_once", "always_allow")
        if decision == "always_allow":
            self._session_always[(session_id, tool_name)] = "allow"
            self._persistent_always[tool_name] = "allow"
            logger.info(
                "permission: always allow tool=%s policy_file=%s persistent=%s",
                tool_name, self._policy_file, self._persistent_always,
            )
            if self._policy_file is not None:
                try:
                    save_policy_file(self._persistent_always, self._policy_file)
                    logger.info("permission: policy.toml written path=%s", self._policy_file)
                except Exception:
                    logger.exception(
                        "permission: failed to write policy.toml path=%s", self._policy_file
                    )
            else:
                logger.warning("permission: policy_file is None, skipping persistence")
        elif decision == "always_deny":
            self._session_always[(session_id, tool_name)] = "deny"
            self._persistent_always[tool_name] = "deny"
            logger.info(
                "permission: always deny tool=%s policy_file=%s persistent=%s",
                tool_name, self._policy_file, self._persistent_always,
            )
            if self._policy_file is not None:
                try:
                    save_policy_file(self._persistent_always, self._policy_file)
                    logger.info("permission: policy.toml written path=%s", self._policy_file)
                except Exception:
                    logger.exception(
                        "permission: failed to write policy.toml path=%s", self._policy_file
                    )
            else:
                logger.warning("permission: policy_file is None, skipping persistence")
        return allow

    # 客户端断连时拒绝该 session 所有待审批请求，防止 Future 永久挂起
    def cancel_session(self, session_id: str, reason: str = "client_disconnected") -> None:
        to_cancel = [
            uid for uid, req in self._pending.items()
            if req.session_id == session_id
        ]
        for uid in to_cancel:
            req = self._pending.pop(uid)
            if not req.future.done():
                logger.debug(
                    "permission: cancel pending tool_use_id=%s reason=%s", uid, reason
                )
                req.future.set_result("deny_once")
