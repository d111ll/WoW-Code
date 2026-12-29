from __future__ import annotations

import logging
import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

HookEvent = Literal["PreToolUse", "PostToolUse", "Stop"]
_VALID_EVENTS: frozenset[str] = frozenset({"PreToolUse", "PostToolUse", "Stop"})
_DEFAULT_HOOK_TIMEOUT_S = 15.0
_MAX_HOOK_TIMEOUT_S = 120.0

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class HookRule:
    event: HookEvent
    command: str
    matcher: str = ".*"
    timeout_s: float = _DEFAULT_HOOK_TIMEOUT_S
    blocking: bool = True
    name: str = ""
    compiled_matcher: re.Pattern[str] | None = None

    # 若未显式传入已编译正则，按 matcher 字段自动编译，防止直接构造 HookRule 时匹配失效
    def __post_init__(self) -> None:
        if self.compiled_matcher is None:
            pattern = self.matcher if self.matcher else ".*"
            object.__setattr__(self, "compiled_matcher", re.compile(pattern))

    # 判断该钩子规则是否匹配给定事件名与工具名
    def matches(self, event: HookEvent, tool_name: str = "") -> bool:
        if self.event != event:
            return False
        if event == "Stop":
            return True
        assert self.compiled_matcher is not None
        return bool(self.compiled_matcher.search(tool_name))


# 解析单个 hooks.toml 文件中的 [[hooks]] 规则列表；畸形条目记录告警并跳过，不阻断启动
def load_hooks_file(path: Path) -> list[HookRule]:
    if not path.exists() or not path.is_file():
        return []
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        log.warning("hooks: failed to parse %s: %s", path, exc)
        return []

    raw_hooks = data.get("hooks", [])
    if not isinstance(raw_hooks, list):
        log.warning("hooks: 'hooks' must be an array of tables in %s", path)
        return []

    rules: list[HookRule] = []
    for idx, entry in enumerate(raw_hooks):
        if not isinstance(entry, dict):
            log.warning("hooks: skipping non-table entry[%d] in %s", idx, path)
            continue
        event = entry.get("event")
        if not isinstance(event, str) or event not in _VALID_EVENTS:
            log.warning("hooks: invalid event %r in %s[%d]", event, path, idx)
            continue
        command = entry.get("command")
        if not isinstance(command, str) or not command.strip():
            log.warning("hooks: empty command in %s[%d]", path, idx)
            continue

        raw_matcher = entry.get("matcher", ".*")
        if not isinstance(raw_matcher, str):
            log.warning("hooks: non-string matcher %r in %s[%d]", raw_matcher, path, idx)
            continue
        matcher = raw_matcher if raw_matcher else ".*"
        try:
            compiled = re.compile(matcher)
        except re.error as exc:
            log.warning("hooks: invalid matcher %r in %s[%d]: %s", matcher, path, idx, exc)
            continue

        raw_timeout = entry.get("timeout_s", _DEFAULT_HOOK_TIMEOUT_S)
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, (int, float))
            or not math.isfinite(raw_timeout)
            or not (0.0 < float(raw_timeout) <= _MAX_HOOK_TIMEOUT_S)
        ):
            log.warning("hooks: invalid timeout_s %r in %s[%d]", raw_timeout, path, idx)
            continue

        default_blocking = event in ("PreToolUse", "Stop")
        raw_blocking = entry.get("blocking", default_blocking)
        if not isinstance(raw_blocking, bool):
            log.warning("hooks: invalid blocking flag %r in %s[%d]", raw_blocking, path, idx)
            continue

        raw_name = entry.get("name", "")
        name = raw_name.strip() if isinstance(raw_name, str) else ""

        rules.append(
            HookRule(
                event=event,  # type: ignore[arg-type]
                command=command.strip(),
                matcher=matcher,
                timeout_s=float(raw_timeout),
                blocking=raw_blocking,
                name=name or f"{event}[{idx}]",
                compiled_matcher=compiled,
            )
        )
    return rules


# 按全局 (~/.kama/hooks.toml) → 项目本地 (.kama/hooks.toml) 顺序叠加加载生命周期钩子规则
def load_hooks(
    workspace_root: Path | None = None,
    *,
    include_global: bool = True,
    global_path: Path | None = None,
) -> list[HookRule]:
    rules: list[HookRule] = []
    if include_global:
        gpath = global_path if global_path is not None else Path("~/.kama/hooks.toml").expanduser()
        rules.extend(load_hooks_file(gpath))
    ws = (workspace_root if workspace_root is not None else Path.cwd()).resolve()
    local_path = ws / ".kama" / "hooks.toml"
    try:
        if local_path.exists() and local_path.resolve().is_relative_to(ws):
            rules.extend(load_hooks_file(local_path))
    except (OSError, RuntimeError):
        log.warning("hooks: skipping invalid local hooks path %s", local_path)
    return rules
