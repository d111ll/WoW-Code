from __future__ import annotations

import difflib
import math
import os
from pathlib import Path
from typing import Any

from rich.markup import escape as escape_markup

from kama_claude.core.tools.builtin._paths import resolve_workspace_path

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".kama",
    }
)
_MAX_EXISTING_DIFF_BYTES = 256 * 1024
_MAX_DIFF_LINE_LEN = 160


# 将单行文本裁切至安全宽度并做 Rich markup 转义，额外隔离末尾反斜杠避免吞掉闭合标签
def _safe_diff_line(line: str, max_len: int = _MAX_DIFF_LINE_LEN) -> str:
    clipped = line[:max_len] + "…" if len(line) > max_len else line
    if clipped.endswith("\\"):
        return escape_markup(clipped + " ")[:-1] + "\u200b"
    return escape_markup(clipped)


# 将统一 diff 行列表着色并截断到最多 max_lines 行，返回可直接嵌入 Rich Static 的标记文本
def _format_diff_lines(lines: list[str], *, max_lines: int = 24) -> str:
    if not lines:
        return ""
    rendered: list[str] = []
    visible = lines[:max_lines]
    for raw in visible:
        safe = _safe_diff_line(raw)
        if raw.startswith("+++") or raw.startswith("---"):
            rendered.append(f"  [bold dim]{safe}[/bold dim]")
        elif raw.startswith("@@"):
            rendered.append(f"  [cyan]{safe}[/cyan]")
        elif raw.startswith("+"):
            rendered.append(f"  [green]{safe}[/green]")
        elif raw.startswith("-"):
            rendered.append(f"  [red]{safe}[/red]")
        else:
            rendered.append(f"  [dim]{safe}[/dim]")
    omitted = len(lines) - len(visible)
    if omitted > 0:
        rendered.append(f"  [dim]… ({omitted} more diff lines)[/dim]")
    return "\n".join(rendered)


# 为 edit_file / write_file 权限审批生成着色统一 diff 预览；其他工具返回空字符串
def build_permission_diff_preview(
    tool_name: str,
    params: dict[str, Any],
    *,
    workspace_root: Path | None = None,
    max_lines: int = 24,
) -> str:
    if tool_name == "edit_file":
        raw_path = str(params.get("path") or "").strip()
        label_path = raw_path or "file"
        old_str = str(params.get("old_string") or "")
        new_str = str(params.get("new_string") or "")
        if not old_str and not new_str:
            return ""
        diff_lines = list(
            difflib.unified_diff(
                old_str.splitlines(),
                new_str.splitlines(),
                fromfile=f"a/{label_path}",
                tofile=f"b/{label_path}",
                lineterm="",
                n=2,
            )
        )
        return _format_diff_lines(diff_lines, max_lines=max_lines)

    if tool_name == "write_file":
        raw_path = str(params.get("path") or "").strip()
        label_path = raw_path or "file"
        new_content = str(params.get("content") or "")
        new_lines = new_content.splitlines()
        old_lines: list[str] | None = None
        outside_workspace = False
        existing_file = False
        if raw_path:
            resolved: Path | None = None
            try:
                resolved = resolve_workspace_path(raw_path, workspace_root=workspace_root)
            except (PermissionError, ValueError):
                outside_workspace = True
            if resolved is not None:
                try:
                    existing_file = resolved.exists()
                    if (
                        resolved.is_file()
                        and resolved.stat().st_size <= _MAX_EXISTING_DIFF_BYTES
                        and len(new_content) <= _MAX_EXISTING_DIFF_BYTES
                    ):
                        raw = resolved.read_bytes()
                        if b"\x00" not in raw:
                            old_lines = raw.decode("utf-8").splitlines()
                except (OSError, UnicodeDecodeError):
                    old_lines = None
        if old_lines is not None:
            diff_lines = list(
                difflib.unified_diff(
                    old_lines,
                    new_lines,
                    fromfile=f"a/{label_path}",
                    tofile=f"b/{label_path}",
                    lineterm="",
                    n=2,
                )
            )
            if not diff_lines:
                return "  [dim](no content changes)[/dim]"
            return _format_diff_lines(diff_lines, max_lines=max_lines)
        if outside_workspace:
            tag = "outside workspace"
        elif existing_file:
            tag = "overwrite existing file"
        else:
            tag = "new file"
        added = [f"+++ b/{label_path} ({tag})"] + [f"+{line}" for line in new_lines]
        return _format_diff_lines(added, max_lines=max_lines)

    return ""


# 从文本与光标偏移提取当前 @file 查询片段 (at_start, token_end, query)；邮箱等非词首 @ 不触发
def extract_at_file_query(
    text: str,
    cursor_offset: int | None = None,
) -> tuple[int, int, str] | None:
    pos = len(text) if cursor_offset is None else max(0, min(cursor_offset, len(text)))
    idx = pos - 1
    while idx >= 0 and not text[idx].isspace():
        idx -= 1
    token_start = idx + 1
    if token_start >= pos or text[token_start] != "@":
        return None
    query = text[token_start + 1 : pos]
    return token_start, pos, query


# 将文本内的 (row, col) 光标位置换算为扁平字符偏移量（与 offset_to_location 严格互逆）
def location_to_offset(text: str, row: int, col: int) -> int:
    lines = text.split("\n")
    clamped_row = max(0, min(row, len(lines) - 1))
    prefix_len = sum(len(line) + 1 for line in lines[:clamped_row])
    return prefix_len + max(0, min(col, len(lines[clamped_row])))


# 将扁平字符偏移量换算回 TextArea 使用的 (row, col) 光标坐标
def offset_to_location(text: str, offset: int) -> tuple[int, int]:
    pos = max(0, min(offset, len(text)))
    prefix = text[:pos]
    row = prefix.count("\n")
    last_nl = prefix.rfind("\n")
    col = pos if last_nl == -1 else pos - last_nl - 1
    return row, col


# 安全扫描工作区内的相对文件路径（跳过构建/依赖目录并按规范路径防目录环），供 @file 补全使用
def scan_workspace_files(
    root: Path | None = None,
    *,
    max_files: int = 1000,
) -> list[str]:
    base = (root or Path.cwd()).resolve()
    results: list[str] = []
    visited_dirs: set[Path] = {base}

    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname in _SKIP_DIRS:
                continue
            dpath = Path(dirpath) / dname
            try:
                resolved = dpath.resolve()
                if not resolved.is_relative_to(base):
                    continue
                if resolved in visited_dirs:
                    continue
                visited_dirs.add(resolved)
            except (OSError, RuntimeError):
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        rel_dir = Path(dirpath).relative_to(base)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            try:
                if not fpath.resolve().is_relative_to(base):
                    continue
            except (OSError, RuntimeError):
                continue
            rel = (rel_dir / fname).as_posix() if rel_dir != Path(".") else fname
            results.append(rel)
            if len(results) >= max_files:
                return results
    return results


# 计算候选路径与查询串的模糊匹配优先级（越小越优；None 表示不匹配）
def _fuzzy_score(path: str, query: str) -> tuple[int, int, int, str] | None:
    q = query.lower()
    p_low = path.lower()
    base_low = p_low.rsplit("/", 1)[-1]
    if base_low == q:
        return (0, 0, len(path), path)
    if base_low.startswith(q):
        return (1, 0, len(path), path)
    if q in base_low:
        return (2, base_low.index(q), len(path), path)
    if q in p_low:
        return (3, p_low.index(q), len(path), path)
    # 顺序子序列模糊匹配（例如 "tuiapp" -> "src/kama_claude/tui/app.py"）
    q_idx = 0
    first_pos = -1
    for i, ch in enumerate(p_low):
        if ch == q[q_idx]:
            if first_pos == -1:
                first_pos = i
            q_idx += 1
            if q_idx == len(q):
                return (4, i - first_pos, len(path), path)
    return None


# 按相关性模糊筛选最多 limit 条工作区文件路径
def fuzzy_match_files(files: list[str], query: str, *, limit: int = 10) -> list[str]:
    q = query.strip()
    if not q:
        return files[:limit]
    scored: list[tuple[tuple[int, int, int, str], str]] = []
    for f in files:
        score = _fuzzy_score(f, q)
        if score is not None:
            scored.append((score, f))
    scored.sort(key=lambda item: item[0])
    return [path for _, path in scored[:limit]]


# 格式化美元费用字符串，对非有限值或负数安全归零，微小费用保留 4 位小数，大额保留 2 位小数
def format_cost_usd(cost_usd: float) -> str:
    safe = cost_usd if math.isfinite(cost_usd) and cost_usd > 0 else 0.0
    if safe >= 1.0:
        return f"${safe:.2f}"
    return f"${safe:.4f}"
