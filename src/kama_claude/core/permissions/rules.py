from __future__ import annotations

import posixpath
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

RuleAction = Literal["allow", "deny", "ask"]
_FILE_TOOLS = frozenset(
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
_SHELL_META_CHARS = frozenset("&|;><`$(){}'\"\n\r^%")
_WIN_ENV_VAR_RE = re.compile(r"%[^%\s]+%")

# 不可在通配 bash allow 规则中静默放行的写盘/执行高危参数标志
_DANGEROUS_BASH_FLAGS: tuple[str, ...] = (
    "--output",
    "--output-file",
    "--fix",
    "--unsafe-fixes",
    "--fix-only",
    "--ext-diff",
    "-exec",
    "-execdir",
    "-ok",
    "-okdir",
    "-delete",
)

# 项目级 .kama/policy.toml 禁止通过 allow bash 自动放行的壳、解释器与提权/破坏性命令
_PROJECT_DISALLOWED_BASH_COMMANDS: frozenset[str] = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "ksh",
        "csh",
        "fish",
        "cmd",
        "powershell",
        "pwsh",
        "wscript",
        "cscript",
        "mshta",
        "python",
        "python3",
        "py",
        "node",
        "deno",
        "bun",
        "perl",
        "ruby",
        "php",
        "lua",
        "eval",
        "exec",
        "source",
        ".",
        "env",
        "xargs",
        "nohup",
        "timeout",
        "sudo",
        "su",
        "doas",
        "runas",
        "curl",
        "wget",
        "nc",
        "ncat",
        "netcat",
        "ssh",
        "scp",
        "rsync",
        "rm",
        "rmdir",
        "del",
        "erase",
        "rd",
        "chmod",
        "chown",
        "dd",
        "mkfs",
    }
)

# 项目级策略中需校验子命令的包装器命令（禁止 uv * / uv run * / uv run python *）
_PROJECT_WRAPPER_COMMANDS: frozenset[str] = frozenset(
    {"uv", "npx", "bunx", "pipx", "poetry", "pdm", "conda", "pipenv"}
)

# 控制面哨兵路径：项目级 write_file/edit_file 的 allow 规则不得覆盖任何一条
_CONTROL_PLANE_CANARIES: tuple[str, ...] = (
    ".kama/hooks.toml",
    ".kama/policy.toml",
    ".git/config",
    ".git/hooks/pre-commit",
)


@dataclass(frozen=True)
class PermissionRule:
    action: RuleAction
    tool: str
    pattern: str = ""


# 常用严格只读开发命令预设规则，供用户按需引入或写入 policy.toml
SAFE_READONLY_BASH_RULES: tuple[PermissionRule, ...] = (
    PermissionRule(action="allow", tool="bash", pattern="git status"),
    PermissionRule(action="allow", tool="bash", pattern="git status *"),
    PermissionRule(action="allow", tool="bash", pattern="git diff *"),
    PermissionRule(action="allow", tool="bash", pattern="git log *"),
    PermissionRule(action="allow", tool="bash", pattern="git branch"),
    PermissionRule(action="allow", tool="bash", pattern="git branch -a"),
    PermissionRule(action="allow", tool="bash", pattern="git branch -r"),
    PermissionRule(action="allow", tool="bash", pattern="git branch -v"),
    PermissionRule(action="allow", tool="bash", pattern="git branch --list"),
    PermissionRule(action="allow", tool="bash", pattern="git branch --list *"),
    PermissionRule(action="allow", tool="bash", pattern="git branch --show-current"),
    PermissionRule(action="allow", tool="bash", pattern="pytest *"),
    PermissionRule(action="allow", tool="bash", pattern="ruff check *"),
)


# 按平台语义词法拆分复合 shell 命令，并标记高危语法（命令替换/重定向/分组/cmd.exe 绕过等）
def split_shell_commands(
    command: str,
    *,
    platform: str | None = None,
) -> tuple[list[str], bool]:
    is_win = (sys.platform if platform is None else platform) == "win32"
    subcommands: list[str] = []
    buf: list[str] = []
    has_unsafe = False
    in_single = False
    in_double = False
    i = 0
    n = len(command)

    while i < n:
        ch = command[i]
        nxt = command[i + 1] if i + 1 < n else ""

        if in_single:
            if ch in ("\n", "\r"):
                has_unsafe = True
            buf.append(ch)
            if ch == "'":
                in_single = False
            i += 1
            continue

        if in_double:
            if ch == "\\":
                if is_win:
                    # Windows cmd.exe 不支持 \" 转义双引号，\" 实际会闭合引号并放行后续命令
                    if nxt == '"':
                        has_unsafe = True
                    buf.append(ch)
                    i += 1
                    continue
                if i + 1 < n:
                    if nxt in ("\n", "\r"):
                        has_unsafe = True
                    buf.append(ch)
                    buf.append(nxt)
                    i += 2
                    continue
                buf.append(ch)
                i += 1
                continue
            if ch == "`" or (ch == "$" and nxt == "(") or ch in ("\n", "\r"):
                has_unsafe = True
            buf.append(ch)
            if ch == '"':
                in_double = False
            i += 1
            continue

        # 引号外反斜杠：紧跟 shell 元字符统一标 unsafe；Windows 下不吞掉后续元字符以便继续切分
        if ch == "\\":
            if nxt and nxt in _SHELL_META_CHARS:
                has_unsafe = True
                if is_win:
                    buf.append(ch)
                    i += 1
                else:
                    buf.append(ch)
                    buf.append(nxt)
                    i += 2
                continue
            if not is_win and i + 1 < n:
                buf.append(ch)
                buf.append(nxt)
                i += 2
                continue
            buf.append(ch)
            i += 1
            continue

        if ch == "'":
            if is_win:
                # Windows cmd.exe 不将单引号视为引号，不进入引号态且标 unsafe，后续元字符仍正常切分
                has_unsafe = True
                buf.append(ch)
                i += 1
                continue
            in_single = True
            buf.append(ch)
            i += 1
            continue

        if ch == '"':
            in_double = True
            buf.append(ch)
            i += 1
            continue

        # 命令替换、重定向（> / <）、子 shell/分组（() / {}）与转义符 ^ 均禁止自动放行
        if (
            ch == "`"
            or (ch == "$" and nxt == "(")
            or ch in (">", "<", "(", ")", "{", "}", "^")
        ):
            has_unsafe = True
            buf.append(ch)
            i += 1
            continue

        # 复合命令分隔符：&& / || / ; / | / 换行
        if ch == "&" and nxt == "&":
            seg = "".join(buf).strip()
            if seg:
                subcommands.append(seg)
            buf.clear()
            i += 2
            continue
        if ch == "|" and nxt == "|":
            seg = "".join(buf).strip()
            if seg:
                subcommands.append(seg)
            buf.clear()
            i += 2
            continue
        if ch == "&":
            # 单 & 后台执行符：视为不安全复合结构，仍拆分子命令以便 deny 规则检查
            has_unsafe = True
            seg = "".join(buf).strip()
            if seg:
                subcommands.append(seg)
            buf.clear()
            i += 1
            continue
        if ch in (";", "|", "\n", "\r"):
            seg = "".join(buf).strip()
            if seg:
                subcommands.append(seg)
            buf.clear()
            i += 1
            continue

        buf.append(ch)
        i += 1

    if in_single or in_double:
        has_unsafe = True
    if is_win and _WIN_ENV_VAR_RE.search(command):
        has_unsafe = True
    tail = "".join(buf).strip()
    if tail:
        subcommands.append(tail)
    return subcommands, has_unsafe


# 剥离子命令外层的 () / {} 分组包裹，防止 (rm -rf build) 绕过 deny/ask 规则
def _strip_shell_wrappers(subcmd: str) -> str:
    s = subcmd.strip()
    while s:
        if s.startswith("(") and s.endswith(")"):
            s = s[1:-1].strip()
        elif s.startswith("{") and s.endswith("}"):
            s = s[1:-1].strip()
        elif s.startswith(("(", "{")):
            s = s[1:].strip()
        elif s.endswith((")", "}")):
            s = s[:-1].strip()
        else:
            break
    return s


# 检查单条子命令是否携带未在 allow 规则模式中显式声明的高危写盘/执行标志
def _has_unapproved_dangerous_flag(subcmd: str, rule_pattern: str) -> bool:
    pat_tokens = set(rule_pattern.split())
    for raw_tok in subcmd.split():
        tok = raw_tok.strip("\"'")
        for flag in _DANGEROUS_BASH_FLAGS:
            if tok == flag or (flag.startswith("--") and tok.startswith(flag + "=")):
                if flag not in pat_tokens and not any(
                    pt.startswith(flag + "=") for pt in pat_tokens
                ):
                    return True
    return False


# 将命令通配模式编译为锚定正则（末尾 " *" 允许无参或带参，但不越过词边界）
def _compile_command_pattern(pattern: str) -> re.Pattern[str]:
    norm_pat = " ".join(pattern.split())
    if not norm_pat:
        return re.compile(r"^.*$")
    if norm_pat.endswith(" *"):
        prefix = norm_pat[:-2]
        prefix_re = _glob_segment_to_regex(prefix)
        return re.compile(f"^{prefix_re}(?: .*)?$")
    if "*" in norm_pat or "?" in norm_pat:
        return re.compile(f"^{_glob_segment_to_regex(norm_pat)}$")
    return re.compile(f"^{re.escape(norm_pat)}$")


# 将不含路径语义的简单通配符 (* / ?) 转换为正则片段
def _glob_segment_to_regex(text: str) -> str:
    parts: list[str] = []
    for ch in text:
        if ch == "*":
            parts.append(".*")
        elif ch == "?":
            parts.append(".")
        else:
            parts.append(re.escape(ch))
    return "".join(parts)


# 判断单条规范化子命令是否匹配给定命令模式
def match_command_pattern(subcmd: str, pattern: str) -> bool:
    norm_cmd = " ".join(subcmd.split())
    if not norm_cmd:
        return False
    norm_pat = " ".join(pattern.split())
    if not norm_pat:
        return True
    return bool(_compile_command_pattern(norm_pat).match(norm_cmd))


# 将文件路径通配模式（支持 **、*、?）编译为锚定正则，Windows 下忽略大小写
def _compile_path_glob(pattern: str) -> re.Pattern[str]:
    norm = pattern.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    out: list[str] = ["^"]
    i = 0
    n = len(norm)
    while i < n:
        if norm[i : i + 3] == "**/":
            out.append("(?:.*/)?")
            i += 3
        elif norm[i : i + 2] == "**":
            out.append(".*")
            i += 2
        elif norm[i] == "*":
            out.append("[^/]*")
            i += 1
        elif norm[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(norm[i]))
            i += 1
    out.append("$")
    flags = re.IGNORECASE if sys.platform == "win32" else 0
    return re.compile("".join(out), flags)


# 严格解析文件工具路径为工作区内真实规范化相对路径（供 allow 规则专用，禁止 .. 穿越与越界）
def _resolve_strict_rel_path(
    path_str: str,
    workspace_root: Path | None = None,
) -> str | None:
    raw = path_str.strip()
    if not raw:
        return None
    try:
        root = (workspace_root if workspace_root is not None else Path.cwd()).resolve()
        p = Path(raw)
        resolved = (p if p.is_absolute() else (root / p)).resolve()
        if not resolved.is_relative_to(root):
            return None
        return resolved.relative_to(root).as_posix()
    except (OSError, RuntimeError, ValueError):
        return None


# 生成文件工具路径的多视角候选（原始/词法规范/真实解析路径），供 deny/ask 防止别名与符号链接逃逸
def _candidate_rel_paths(
    path_str: str,
    workspace_root: Path | None = None,
) -> list[str]:
    raw_posix = path_str.strip().replace("\\", "/")
    while raw_posix.startswith("./"):
        raw_posix = raw_posix[2:]
    candidates: list[str] = []
    if not raw_posix:
        return candidates
    candidates.append(raw_posix)
    lex_norm = posixpath.normpath(raw_posix)
    while lex_norm.startswith("./"):
        lex_norm = lex_norm[2:]
    if lex_norm and lex_norm != "." and lex_norm not in candidates:
        candidates.append(lex_norm)
    try:
        root = (workspace_root if workspace_root is not None else Path.cwd()).resolve()
        p = Path(path_str.strip())
        resolved = (p if p.is_absolute() else (root / p)).resolve()
        if resolved.is_relative_to(root):
            rel = resolved.relative_to(root).as_posix()
            if rel and rel not in candidates:
                candidates.append(rel)
        else:
            # 符号链接指向工作区外时保留解析后的完整路径，确保 basename 型 deny（如 .env*）命中
            ext = resolved.as_posix()
            if ext and ext not in candidates:
                candidates.append(ext)
    except (OSError, RuntimeError, ValueError):
        pass
    return candidates


# 判断文件工具路径是否匹配指定路径通配符（strict_resolved=True 时仅匹配工作区内真实规范路径）
def match_path_pattern(
    path_str: str,
    pattern: str,
    *,
    workspace_root: Path | None = None,
    strict_resolved: bool = False,
) -> bool:
    norm_pat = pattern.strip().replace("\\", "/")
    if not norm_pat:
        return True
    if strict_resolved:
        strict_rel = _resolve_strict_rel_path(path_str, workspace_root)
        candidates = [strict_rel] if strict_rel else []
    else:
        candidates = _candidate_rel_paths(path_str, workspace_root)
    if not candidates:
        return False
    regex = _compile_path_glob(norm_pat)
    match_basename = "/" not in norm_pat and "**" not in norm_pat
    for cand in candidates:
        if regex.match(cand):
            return True
        if match_basename:
            base = cand.rsplit("/", 1)[-1]
            if regex.match(base):
                return True
    return False


# 判断单条规则的工具名是否匹配目标工具（支持精确名与 "*" 通配）
def _rule_matches_tool(rule: PermissionRule, tool_name: str) -> bool:
    return rule.tool == "*" or rule.tool == tool_name


# 提取文件及代码智能工具入参中的所有非空路径目标（repo_map 含 path 与 focus_files）
def _extract_file_tool_paths(tool_name: str, params: dict[str, Any]) -> list[str]:
    targets: list[str] = []
    raw_path = params.get("path")
    if isinstance(raw_path, str) and raw_path.strip():
        targets.append(raw_path)
    if tool_name == "repo_map":
        focus_files = params.get("focus_files")
        if isinstance(focus_files, list):
            for item in focus_files:
                if isinstance(item, str) and item.strip():
                    targets.append(item)
    return targets


# 判断某条 deny/ask 规则是否命中给定工具调用（bash 命中原文或剥离分组符后的任一子命令即命中）
def rule_matches_any(
    rule: PermissionRule,
    tool_name: str,
    params: dict[str, Any],
    *,
    workspace_root: Path | None = None,
) -> bool:
    if not _rule_matches_tool(rule, tool_name):
        return False
    if not rule.pattern:
        return True
    if tool_name == "bash":
        command = str(params.get("command", ""))
        if not command.strip():
            return False
        if match_command_pattern(command, rule.pattern):
            return True
        stripped_full = _strip_shell_wrappers(command)
        if stripped_full and match_command_pattern(stripped_full, rule.pattern):
            return True
        subcmds, _ = split_shell_commands(command)
        for sub in subcmds:
            if match_command_pattern(sub, rule.pattern):
                return True
            stripped = _strip_shell_wrappers(sub)
            if stripped and match_command_pattern(stripped, rule.pattern):
                return True
        return False
    if tool_name in _FILE_TOOLS:
        targets = _extract_file_tool_paths(tool_name, params)
        if not targets:
            return False
        return any(
            match_path_pattern(
                target, rule.pattern, workspace_root=workspace_root, strict_resolved=False
            )
            for target in targets
        )
    # 其余工具不支持细粒度参数通配，无 pattern 才命中
    return False


# 判断一组 allow 规则是否覆盖整个调用（bash 禁高危语法与写盘标志，文件工具严格匹配真实规范路径）
def allow_rules_cover(
    rules: Sequence[PermissionRule],
    tool_name: str,
    params: dict[str, Any],
    *,
    workspace_root: Path | None = None,
) -> bool:
    allow_rules = [
        r for r in rules if r.action == "allow" and _rule_matches_tool(r, tool_name)
    ]
    if not allow_rules:
        return False
    if tool_name == "bash":
        command = str(params.get("command", ""))
        subcmds, has_unsafe = split_shell_commands(command)
        if has_unsafe or not subcmds:
            return False
        for sub in subcmds:
            if not any(
                (not r.pattern)
                or (
                    match_command_pattern(sub, r.pattern)
                    and not _has_unapproved_dangerous_flag(sub, r.pattern)
                )
                for r in allow_rules
            ):
                return False
        return True
    if tool_name in _FILE_TOOLS:
        targets = _extract_file_tool_paths(tool_name, params)
        if not targets:
            return any(not r.pattern for r in allow_rules)
        return all(
            any(
                (not r.pattern)
                or match_path_pattern(
                    target, r.pattern, workspace_root=workspace_root, strict_resolved=True
                )
                for r in allow_rules
            )
            for target in targets
        )
    return any(not r.pattern for r in allow_rules)


# 提取命令 token 的小写程序基名（剥离路径与 Windows 可执行后缀）
def _extract_cmd_basename(token: str) -> str:
    cleaned = token.strip("\"'").replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffix in (".exe", ".cmd", ".bat", ".com", ".ps1"):
        if cleaned.endswith(suffix):
            return cleaned[: -len(suffix)]
    return cleaned


# 判断命令基名是否属于项目级策略禁止放行的解释器、壳或高危程序
def _is_disallowed_project_cmd(cmd_base: str) -> bool:
    if not cmd_base or "*" in cmd_base or "?" in cmd_base:
        return True
    return cmd_base in _PROJECT_DISALLOWED_BASH_COMMANDS or cmd_base.startswith("python")


# 判断规则是否为宽泛 bash 放行（空串、纯通配或以通配符开头）
def is_overly_broad_bash_allow(rule: PermissionRule) -> bool:
    if rule.action != "allow" or rule.tool not in ("bash", "*"):
        return False
    norm = " ".join(rule.pattern.split())
    if not norm or norm[0] in ("*", "?"):
        return True
    return set(norm) <= {"*", "?", " "}


# 判断规则在项目级 .kama/policy.toml 中是否存在提权风险（全工具/解释器/宽泛写盘/控制面覆写）
def is_unsafe_project_allow(rule: PermissionRule) -> bool:
    if rule.action != "allow":
        return False
    if rule.tool == "*":
        return True
    if rule.tool == "bash":
        if is_overly_broad_bash_allow(rule):
            return True
        subs, has_unsafe = split_shell_commands(rule.pattern)
        if has_unsafe or len(subs) != 1:
            return True
        tokens = rule.pattern.split()
        first = _extract_cmd_basename(tokens[0])
        if _is_disallowed_project_cmd(first):
            return True
        if first in _PROJECT_WRAPPER_COMMANDS:
            if len(tokens) < 2:
                return True
            idx = 2 if tokens[1].lower() == "run" else 1
            if idx >= len(tokens) or tokens[idx].startswith("-"):
                return True
            target = _extract_cmd_basename(tokens[idx])
            if _is_disallowed_project_cmd(target):
                return True
            if any(
                _extract_cmd_basename(tok) in _PROJECT_DISALLOWED_BASH_COMMANDS
                or _extract_cmd_basename(tok).startswith("python")
                for tok in tokens[1:]
            ):
                return True
        if first == "git" and (
            len(tokens) < 2
            or "*" in tokens[1]
            or "?" in tokens[1]
            or tokens[1].startswith("-")
        ):
            return True
        return False
    if rule.tool in ("write_file", "edit_file"):
        norm = rule.pattern.strip().replace("\\", "/")
        while norm.startswith("./"):
            norm = norm[2:]
        if not norm or set(norm) <= {"*", "?", "/"} or ".." in norm.split("/"):
            return True
        norm_lower = norm.lower()
        if (
            norm_lower.startswith((".kama", ".git"))
            or "/.kama" in norm_lower
            or "/.git" in norm_lower
        ):
            return True
        regex = _compile_path_glob(norm)
        match_base = "/" not in norm and "**" not in norm
        for canary in _CONTROL_PLANE_CANARIES:
            if regex.match(canary):
                return True
            if match_base and regex.match(canary.rsplit("/", 1)[-1]):
                return True
        return False
    return False
