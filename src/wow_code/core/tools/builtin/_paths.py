from __future__ import annotations

from pathlib import Path


# 校验路径是否位于工作区根目录内，拦截空白路径、.. 穿越、~ 展开、越界绝对路径、symlink 逃逸及环
def resolve_workspace_path(
    path_str: str,
    workspace_root: Path | None = None,
) -> Path:
    if not path_str or not path_str.strip() or "\x00" in path_str:
        raise PermissionError(f"invalid path: {path_str!r}")
    raw = Path(path_str)
    if path_str.startswith("~") or ".." in raw.parts:
        raise PermissionError(f"path traversal not allowed: {path_str}")
    root = (workspace_root if workspace_root is not None else Path.cwd()).resolve()
    candidate = raw if raw.is_absolute() else (root / raw)
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError) as exc:
        raise PermissionError(f"cannot resolve path: {path_str}") from exc
    if not resolved.is_relative_to(root):
        raise PermissionError(f"path escapes workspace: {path_str}")
    return resolved
