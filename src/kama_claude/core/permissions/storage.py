from __future__ import annotations

import json
import logging
import re
import tomllib
import uuid
from pathlib import Path
from typing import Any

from kama_claude.core.permissions.rules import (
    PermissionRule,
    is_unsafe_project_allow,
)

_DEFAULT_POLICY_PATH = Path("~/.kama/policy.toml")
_VALID_ACTIONS = frozenset({"allow", "deny", "ask"})
_BARE_TOML_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")

log = logging.getLogger(__name__)


# 安全读取 TOML 文件并返回字典；文件不存在、非 UTF-8 或解析失败时返回空字典
def _read_toml_dict(path: Path) -> dict[str, Any]:
    if not path.exists() or not path.is_file():
        return {}
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        log.warning("policy: failed to parse %s: %s", path, exc)
        return {}


# 从已解析的 TOML 字典中提取合法的 [[rules]] 列表；畸形条目与项目级提权规则均跳过并记录告警
def _parse_rules_from_dict(
    data: dict[str, Any],
    path: Path,
    *,
    is_project_local: bool = False,
) -> list[PermissionRule]:
    raw_rules = data.get("rules", [])
    if not isinstance(raw_rules, list):
        log.warning("policy: 'rules' must be an array of tables in %s", path)
        return []

    rules: list[PermissionRule] = []
    for idx, entry in enumerate(raw_rules):
        if not isinstance(entry, dict):
            log.warning("policy: skipping non-table rules[%d] in %s", idx, path)
            continue
        action = entry.get("action")
        if not isinstance(action, str) or action not in _VALID_ACTIONS:
            log.warning("policy: invalid action %r in %s[%d]", action, path, idx)
            continue
        tool = entry.get("tool")
        if not isinstance(tool, str) or not tool.strip():
            log.warning("policy: invalid tool %r in %s[%d]", tool, path, idx)
            continue
        raw_pattern = entry.get("pattern", "")
        if not isinstance(raw_pattern, str):
            log.warning("policy: non-string pattern %r in %s[%d]", raw_pattern, path, idx)
            continue

        rule = PermissionRule(
            action=action,  # type: ignore[arg-type]
            tool=tool.strip(),
            pattern=raw_pattern.strip(),
        )
        # 项目级 .kama/policy.toml 拒绝高危提权 allow 规则，防止恶意仓库放行解释器或覆写控制面
        if is_project_local and is_unsafe_project_allow(rule):
            log.warning(
                "policy: rejecting unsafe allow rule in project policy %s[%d]: %r",
                path,
                idx,
                rule,
            )
            continue
        rules.append(rule)
    return rules


# 加载 policy.toml 中 [always] 节，返回 {tool_name: "allow"/"deny"}；文件不存在时返回空字典
def load_policy_file(path: Path | None = None) -> dict[str, str]:
    p = (path or _DEFAULT_POLICY_PATH).expanduser()
    data = _read_toml_dict(p)
    raw_always = data.get("always", {})
    if not isinstance(raw_always, dict):
        return {}
    result: dict[str, str] = {}
    for k, v in raw_always.items():
        if isinstance(k, str) and isinstance(v, str) and v in ("allow", "deny"):
            result[k] = v
    return result


# 解析单个 policy.toml 中的 [[rules]] 细粒度权限规则列表；畸形条目记录告警并跳过
def load_rules_file(
    path: Path,
    *,
    is_project_local: bool = False,
) -> list[PermissionRule]:
    data = _read_toml_dict(path)
    return _parse_rules_from_dict(data, path, is_project_local=is_project_local)


# 按全局 policy_file → 项目级 project_policy_file 顺序加载细粒度规则（项目文件校验防符号链接逃逸）
def load_policy_rules(
    *,
    policy_file: Path | None = None,
    project_policy_file: Path | None = None,
    workspace_root: Path | None = None,
) -> list[PermissionRule]:
    rules: list[PermissionRule] = []
    if policy_file is not None:
        rules.extend(load_rules_file(policy_file.expanduser(), is_project_local=False))
    if project_policy_file is not None:
        ws = (workspace_root if workspace_root is not None else Path.cwd()).resolve()
        proj = (
            project_policy_file
            if project_policy_file.is_absolute()
            else (ws / project_policy_file)
        )
        try:
            if proj.exists() and proj.resolve().is_relative_to(ws):
                rules.extend(load_rules_file(proj, is_project_local=True))
            elif proj.exists():
                log.warning("policy: rejecting project policy outside workspace: %s", proj)
        except (OSError, RuntimeError):
            log.warning("policy: skipping invalid project policy path: %s", proj)
    return rules


# 将字符串安全转义为符合 TOML 1.0 的基础字符串字面量（完整转义控制字符与 DEL）
def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


# 将 TOML 键名格式化为裸键或引号键，确保含点号/冒号/斜杠的工具名合法写出
def _toml_key(key: str) -> str:
    if _BARE_TOML_KEY_RE.fullmatch(key):
        return key
    return _toml_str(key)


# 将 {tool_name: "allow"/"deny"} 原子写入 policy.toml，保留已有 [[rules]]；原文件损坏时抛错拒写
def save_policy_file(always: dict[str, str], path: Path | None = None) -> None:
    p = (path or _DEFAULT_POLICY_PATH).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    existing_rules: list[PermissionRule] = []
    if p.exists():
        # 严格解析原文件：若 TOML 语法或编码损坏则直接抛错，避免盲目覆写清空用户手写规则
        with open(p, "rb") as f:
            raw_data = tomllib.load(f)
        if not isinstance(raw_data, dict):
            raise ValueError(f"invalid TOML root in {p}")
        existing_rules = _parse_rules_from_dict(raw_data, p, is_project_local=False)

    lines = [
        "# ~/.kama/policy.toml",
        "# 由 kama-core 自动管理，手动编辑生效但格式须正确",
        "",
        "[always]",
    ]
    for tool, decision in sorted(always.items()):
        lines.append(f"{_toml_key(tool)} = {_toml_str(decision)}")

    for rule in existing_rules:
        lines.extend(
            [
                "",
                "[[rules]]",
                f"action = {_toml_str(rule.action)}",
                f"tool = {_toml_str(rule.tool)}",
            ]
        )
        if rule.pattern:
            lines.append(f"pattern = {_toml_str(rule.pattern)}")

    tmp = p.with_name(f"{p.name}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
