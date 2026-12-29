from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from kama_claude.core.permissions.rules import (
    PermissionRule,
    allow_rules_cover,
    rule_matches_any,
)
from kama_claude.core.tools.builtin._paths import resolve_workspace_path


class PermissionDecision(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


# 检测 bash 命令是否操作 cwd 之外路径的正则规则列表（强制触发 ASK，不可被 allow_patterns 绕过）
OUTSIDE_CWD_HEURISTICS: list[str] = [
    r"(^|\s)/[^\s]",                           # POSIX absolute path
    r"(^|\s)~",                                # tilde home
    r"(^|\s)\.\.(/|\\|$|\s)",                  # parent traversal (POSIX & Windows)
    r"\$\{?HOME\b",                            # $HOME variable
    r"\$\{?PWD\b",                             # $PWD variable
    r"(^|\s|;|&&|\|\|)cd(\s|$)",               # explicit cd
    r"(^|\s|[\"'])[A-Za-z]:[/\\]",             # Windows drive absolute path
    r"(?i)%(?:USERPROFILE|HOMEPATH|HOMEDRIVE)%",   # Windows home env vars (case-insensitive)
]

_OUTSIDE_CWD_RE: list[re.Pattern[str]] = [re.compile(p) for p in OUTSIDE_CWD_HEURISTICS]
_FILE_PATH_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "write_file",
        "edit_file",
        "list_dir",
        "grep_search",
        "glob_files",
        "go_to_definition",
        "find_references",
        "get_diagnostics",
        "repo_map",
    }
)


# 判断 bash 命令是否命中 outside-cwd 启发式规则
def matches_outside_cwd(command: str) -> bool:
    return any(pat.search(command) for pat in _OUTSIDE_CWD_RE)


# 判断文件类工具的 path 参数是否指向工作区之外（委托统一工作区路径校验避免规则漂移）
def is_file_tool_outside_cwd(
    tool_name: str,
    params: dict[str, Any],
    workspace_root: Path | None = None,
) -> bool:
    if tool_name not in _FILE_PATH_TOOLS:
        return False
    raw_path = params.get("path")
    if isinstance(raw_path, str) and raw_path:
        try:
            resolve_workspace_path(raw_path, workspace_root)
        except PermissionError:
            return True
    if tool_name == "repo_map":
        focus_files = params.get("focus_files")
        if isinstance(focus_files, list):
            for item in focus_files:
                if isinstance(item, str) and item:
                    try:
                        resolve_workspace_path(item, workspace_root)
                    except PermissionError:
                        return True
    return False


@dataclass
class ToolPolicy:
    default: PermissionDecision
    allow_patterns: list[str] = field(default_factory=list)
    deny_patterns: list[str] = field(default_factory=list)


DEFAULT_POLICIES: dict[str, ToolPolicy] = {
    "bash":         ToolPolicy(default=PermissionDecision.ASK),
    "write_file":   ToolPolicy(default=PermissionDecision.ASK),
    "edit_file":    ToolPolicy(default=PermissionDecision.ASK),
    "read_file":    ToolPolicy(default=PermissionDecision.ALLOW),
    "list_dir":     ToolPolicy(default=PermissionDecision.ALLOW),
    "grep_search":  ToolPolicy(default=PermissionDecision.ALLOW),
    "glob_files":   ToolPolicy(default=PermissionDecision.ALLOW),
    "load_skill":   ToolPolicy(default=PermissionDecision.ALLOW),
    "note_save":    ToolPolicy(default=PermissionDecision.ALLOW),
    "task_create":  ToolPolicy(default=PermissionDecision.ALLOW),
    "task_update":  ToolPolicy(default=PermissionDecision.ALLOW),
    "task_list":    ToolPolicy(default=PermissionDecision.ALLOW),
    "task_get":     ToolPolicy(default=PermissionDecision.ALLOW),
    "agent_result": ToolPolicy(default=PermissionDecision.ALLOW),
    "wait_agents":  ToolPolicy(default=PermissionDecision.ALLOW),
    "mcp_search_tools": ToolPolicy(default=PermissionDecision.ALLOW),
    "go_to_definition": ToolPolicy(default=PermissionDecision.ALLOW),
    "find_references": ToolPolicy(default=PermissionDecision.ALLOW),
    "get_diagnostics": ToolPolicy(default=PermissionDecision.ALLOW),
    "repo_map": ToolPolicy(default=PermissionDecision.ALLOW),
}

# 未在 DEFAULT_POLICIES 中登记的工具的兜底策略
_UNKNOWN_TOOL_DEFAULT = PermissionDecision.ASK

# 参数中展示用的关键字段映射
_PREVIEW_KEY: dict[str, str] = {
    "bash":        "command",
    "read_file":   "path",
    "write_file":  "path",
    "edit_file":   "path",
    "list_dir":    "path",
    "grep_search": "pattern",
    "glob_files":  "pattern",
    "load_skill":  "name",
    "note_save":   "content",
    "mcp_search_tools": "query",
    "mcp_read_resource": "uri",
    "mcp_get_prompt": "name",
    "go_to_definition": "path",
    "find_references": "path",
    "get_diagnostics": "path",
    "repo_map": "path",
}
_PREVIEW_MAX = 60


# 为权限审批事件生成人类可读的参数摘要
def param_preview(tool_name: str, params: dict[str, Any]) -> str:
    key = _PREVIEW_KEY.get(tool_name)
    if key and key in params:
        val = str(params[key])
        if len(val) > _PREVIEW_MAX:
            val = val[:_PREVIEW_MAX] + "…"
        return f"{key}={val!r}"
    snippet = str(params)
    return snippet[:_PREVIEW_MAX] if len(snippet) > _PREVIEW_MAX else snippet


# 对工具 + 参数执行多层静态策略评估（支持结构化 rules 与旧版 patterns），返回 ALLOW/DENY/ASK
def evaluate(
    tool_name: str,
    params: dict[str, Any],
    policy: ToolPolicy | None = None,
    *,
    workspace_root: Path | None = None,
    rules: Sequence[PermissionRule] = (),
) -> PermissionDecision:
    if policy is None:
        policy = DEFAULT_POLICIES.get(tool_name)

    command = str(params.get("command", "")) if tool_name == "bash" else ""

    # Tier 1: 结构化 deny 规则 + 旧版 deny_patterns（最高优先级，不可被绕过）
    for rule in rules:
        if rule.action == "deny" and rule_matches_any(
            rule, tool_name, params, workspace_root=workspace_root
        ):
            return PermissionDecision.DENY
    if command and policy is not None:
        for pat in policy.deny_patterns:
            if re.search(pat, command):
                return PermissionDecision.DENY

    # Tier 2: OUTSIDE_CWD — bash 启发式与文件工具工作区越界均强制 ASK，不可被任何 allow 绕过
    if (command and matches_outside_cwd(command)) or is_file_tool_outside_cwd(
        tool_name, params, workspace_root
    ):
        return PermissionDecision.ASK

    # Tier 2.5: 显式结构化 ask 规则（例如敏感文件强制确认）
    for rule in rules:
        if rule.action == "ask" and rule_matches_any(
            rule, tool_name, params, workspace_root=workspace_root
        ):
            return PermissionDecision.ASK

    # Tier 3: 结构化 allow 规则（bash 要求无高危语法且全部子命令覆盖）+ 旧版 allow_patterns
    if allow_rules_cover(rules, tool_name, params, workspace_root=workspace_root):
        return PermissionDecision.ALLOW
    if command and policy is not None:
        for pat in policy.allow_patterns:
            if re.search(pat, command):
                return PermissionDecision.ALLOW

    # Tier 4: tool default（未知工具保守回退 ASK）
    if policy is None:
        return _UNKNOWN_TOOL_DEFAULT
    return policy.default
