from __future__ import annotations

import ast
import fnmatch
import os
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from kama_claude.core.codeintel.lsp_client import LspDiagnostic, LspLocation

_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        "target",
        ".kama",
        ".tox",
        ".eggs",
        ".next",
        ".nuxt",
        "coverage",
    }
)

_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".rs",
        ".go",
        ".java",
        ".cs",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
    }
)

_MAX_SCAN_FILES = 1500
_MAX_INDEX_FILE_BYTES = 512 * 1024  # 512 KB
_MAX_STATIC_READ_BYTES = 2 * 1024 * 1024  # 2 MB
_MAX_REGEX_LINE_LEN = 4096
_MAX_SIGNATURE_CHARS = 100
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# 针对非 Python 语言的结构化符号提取正则（轻量零依赖，支持 TS/JS/Rust/Go/Java/C/C++）
_GENERIC_SYMBOL_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "ts_js": [
        (
            "class",
            re.compile(
                r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?"
                r"class\s+([A-Za-z_$][A-Za-z0-9_$]*)"
            ),
        ),
        (
            "interface",
            re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_$][A-Za-z0-9_$]*)"),
        ),
        (
            "type",
            re.compile(r"^\s*(?:export\s+)?type\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*="),
        ),
        (
            "enum",
            re.compile(r"^\s*(?:export\s+)?(?:const\s+)?enum\s+([A-Za-z_$][A-Za-z0-9_$]*)"),
        ),
        (
            "function",
            re.compile(
                r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
                r"function\s*\*?\s*([A-Za-z_$][A-Za-z0-9_$]*)"
            ),
        ),
        (
            "function",
            re.compile(
                r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*="
                r"\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>"
            ),
        ),
    ],
    "rust": [
        (
            "struct",
            re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)"),
        ),
        (
            "enum",
            re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+([A-Za-z_][A-Za-z0-9_]*)"),
        ),
        (
            "trait",
            re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)"),
        ),
        (
            "type",
            re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?type\s+([A-Za-z_][A-Za-z0-9_]*)"),
        ),
        (
            "function",
            re.compile(
                r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?"
                r"fn\s+([A-Za-z_][A-Za-z0-9_]*)"
            ),
        ),
    ],
    "go": [
        ("struct", re.compile(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+struct\b")),
        ("interface", re.compile(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+interface\b")),
        ("type", re.compile(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+\S+")),
        ("method", re.compile(r"^\s*func\s+\([^)]+\)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")),
        ("function", re.compile(r"^\s*func\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")),
    ],
    "c_family": [
        (
            "class",
            re.compile(
                r"^\s*(?:(?:public|private|protected|internal|abstract|final|static)\s+)*"
                r"(?:class|interface|struct|enum)\s+([A-Za-z_][A-Za-z0-9_]*)"
            ),
        ),
        (
            "function",
            re.compile(
                r"^\s*(?:(?:public|private|protected|static|virtual|inline|"
                r"extern|const|unsigned|signed)\s+)*"
                r"[A-Za-z_][A-Za-z0-9_:<>*&]*(?:\s+[A-Za-z_][A-Za-z0-9_:<>*&]*)*"
                r"\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*\)\s*(?:const\s*)?\{"
            ),
        ),
    ],
}

_EXT_FAMILY: dict[str, str] = {
    ".ts": "ts_js",
    ".tsx": "ts_js",
    ".js": "ts_js",
    ".jsx": "ts_js",
    ".mjs": "ts_js",
    ".cjs": "ts_js",
    ".rs": "rust",
    ".go": "go",
    ".java": "c_family",
    ".cs": "c_family",
    ".c": "c_family",
    ".h": "c_family",
    ".cpp": "c_family",
    ".hpp": "c_family",
}


@dataclass(frozen=True)
class SymbolDef:
    name: str
    kind: str  # class/function/method/interface/struct/trait/type/const/enum
    line: int
    end_line: int
    signature: str
    parent: str = ""


@dataclass
class FileSymbolInfo:
    path: Path
    rel_path: str
    definitions: list[SymbolDef] = field(default_factory=list)
    references: Counter[str] = field(default_factory=Counter)
    imports: dict[str, tuple[str, int]] = field(default_factory=dict)  # name -> (mod, level)


# 读取根目录 .gitignore 中的简单忽略规则（跳过注释、否定与空行）
def _load_gitignore_patterns(root: Path) -> list[str]:
    gi = root / ".gitignore"
    if not gi.is_file():
        return []
    patterns: list[str] = []
    try:
        for raw in gi.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue
            patterns.append(line.rstrip("/"))
    except OSError:
        return []
    return patterns


# 判断相对路径是否命中基础 gitignore 规则
def _matches_gitignore(rel_posix: str, name: str, patterns: Sequence[str]) -> bool:
    for pat in patterns:
        if "/" in pat:
            if fnmatch.fnmatch(rel_posix, pat.lstrip("/")):
                return True
        elif fnmatch.fnmatch(name, pat):
            return True
    return False


# 安全枚举工作区内的源代码文件，严格拦截越界符号链接并限制扫描规模
def iter_workspace_code_files(
    workspace_root: Path,
    scan_root: Path | None = None,
    *,
    max_files: int = _MAX_SCAN_FILES,
) -> list[Path]:
    ws_root = workspace_root.resolve()
    start = (scan_root if scan_root is not None else ws_root).resolve()
    if not start.is_relative_to(ws_root):
        return []
    if start.is_file():
        if start.suffix.lower() not in _CODE_EXTENSIONS:
            return []
        try:
            if start.stat().st_size > _MAX_INDEX_FILE_BYTES:
                return []
        except OSError:
            return []
        return [start]

    patterns = _load_gitignore_patterns(ws_root)
    files: list[Path] = []
    visited_dirs: set[str] = set()

    for dirpath, dirnames, filenames in os.walk(start, followlinks=False):
        cur_dir = Path(dirpath)
        try:
            resolved_dir = cur_dir.resolve()
        except OSError:
            dirnames[:] = []
            continue
        if not resolved_dir.is_relative_to(ws_root):
            dirnames[:] = []
            continue
        dir_key = os.path.normcase(str(resolved_dir))
        if dir_key in visited_dirs:
            dirnames[:] = []
            continue
        visited_dirs.add(dir_key)

        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in _SKIP_DIRS or d.startswith("."):
                continue
            child = cur_dir / d
            if child.is_symlink():
                continue
            try:
                rel_d = child.resolve().relative_to(ws_root).as_posix()
            except (OSError, ValueError):
                continue
            if _matches_gitignore(rel_d, d, patterns):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = cur_dir / fname
            if fpath.is_symlink():
                continue
            if fpath.suffix.lower() not in _CODE_EXTENSIONS:
                continue
            try:
                resolved_f = fpath.resolve()
                if not resolved_f.is_relative_to(ws_root):
                    continue
                if resolved_f.stat().st_size > _MAX_INDEX_FILE_BYTES:
                    continue
                rel_f = resolved_f.relative_to(ws_root).as_posix()
            except (OSError, ValueError):
                continue
            if _matches_gitignore(rel_f, fname, patterns):
                continue
            files.append(resolved_f)
            if len(files) >= max_files:
                return files
    return files


# 格式化 Python 函数/方法签名为紧凑单行字符串
def _format_py_func_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    try:
        args_str = ast.unparse(node.args)
    except Exception:
        args_str = "..."
    ret_str = ""
    if node.returns is not None:
        try:
            ret_str = f" -> {ast.unparse(node.returns)}"
        except Exception:
            ret_str = ""
    sig = f"{prefix} {node.name}({args_str}){ret_str}"
    if len(sig) > _MAX_SIGNATURE_CHARS:
        sig = sig[: _MAX_SIGNATURE_CHARS - 3] + "..."
    return sig


# 使用 Python stdlib AST 提取精确的类、方法、函数、常量定义与导入/引用符号
def _extract_python_file(path: Path, rel_path: str, text: str) -> FileSymbolInfo:
    info = FileSymbolInfo(path=path, rel_path=rel_path)
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError:
        return info

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases: list[str] = []
            for base in node.bases:
                try:
                    bases.append(ast.unparse(base))
                except Exception:
                    pass
            base_part = f"({', '.join(bases)})" if bases else ""
            sig = f"class {node.name}{base_part}"
            if len(sig) > _MAX_SIGNATURE_CHARS:
                sig = sig[: _MAX_SIGNATURE_CHARS - 3] + "..."
            info.definitions.append(
                SymbolDef(
                    name=node.name,
                    kind="class",
                    line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    signature=sig,
                )
            )
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    info.definitions.append(
                        SymbolDef(
                            name=item.name,
                            kind="method",
                            line=item.lineno,
                            end_line=item.end_lineno or item.lineno,
                            signature=_format_py_func_signature(item),
                            parent=node.name,
                        )
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info.definitions.append(
                SymbolDef(
                    name=node.name,
                    kind="function",
                    line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    signature=_format_py_func_signature(node),
                )
            )
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper() and len(target.id) >= 3:
                    info.definitions.append(
                        SymbolDef(
                            name=target.id,
                            kind="const",
                            line=node.lineno,
                            end_line=node.end_lineno or node.lineno,
                            signature=f"{target.id} = ...",
                        )
                    )
        elif isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and node.target.id.isupper()
                and len(node.target.id) >= 3
            ):
                info.definitions.append(
                    SymbolDef(
                        name=node.target.id,
                        kind="const",
                        line=node.lineno,
                        end_line=node.end_lineno or node.lineno,
                        signature=f"{node.target.id}: ...",
                    )
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                local = alias.asname or alias.name
                info.imports[local] = (f"{mod}.{alias.name}" if mod else alias.name, node.level)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                info.imports[local] = (alias.name, 0)

    for sub in ast.walk(tree):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            info.references[sub.id] += 1
        elif isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Load):
            info.references[sub.attr] += 1

    return info


# 对非 Python 源码文件执行多语言结构化符号提取与引用统计
def _extract_generic_file(path: Path, rel_path: str, text: str) -> FileSymbolInfo:
    info = FileSymbolInfo(path=path, rel_path=rel_path)
    family = _EXT_FAMILY.get(path.suffix.lower())
    patterns = _GENERIC_SYMBOL_PATTERNS.get(family or "", [])
    lines = text.splitlines()
    for lineno, line in enumerate(lines, start=1):
        if len(line) > _MAX_REGEX_LINE_LEN:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith(("//", "/*", "*", "#")):
            continue
        for kind, pat in patterns:
            m = pat.match(line)
            if m:
                name = m.group(1)
                sig = stripped
                if len(sig) > _MAX_SIGNATURE_CHARS:
                    sig = sig[: _MAX_SIGNATURE_CHARS - 3] + "..."
                info.definitions.append(
                    SymbolDef(
                        name=name,
                        kind=kind,
                        line=lineno,
                        end_line=lineno,
                        signature=sig,
                    )
                )
                break
        for tok in _IDENT_RE.findall(line):
            if len(tok) >= 2:
                info.references[tok] += 1
    return info


# 提取单个源码文件的符号定义和引用信息（超过大小上限跳过以防 OOM）
def extract_file_symbols(path: Path, workspace_root: Path) -> FileSymbolInfo:
    try:
        rel_path = path.resolve().relative_to(workspace_root.resolve()).as_posix()
    except ValueError:
        rel_path = path.name
    try:
        if path.stat().st_size > _MAX_INDEX_FILE_BYTES:
            return FileSymbolInfo(path=path, rel_path=rel_path)
        text = path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return FileSymbolInfo(path=path, rel_path=rel_path)
    if path.suffix.lower() in (".py", ".pyi"):
        return _extract_python_file(path, rel_path, text)
    return _extract_generic_file(path, rel_path, text)


# 使用 Python AST 检查单个 .py/.pyi 文件的语法错误，作为无 LSP 时的零延迟兜底诊断
def python_syntax_diagnostics(path: Path) -> list[LspDiagnostic]:
    if path.suffix.lower() not in (".py", ".pyi"):
        return []
    try:
        if path.stat().st_size > _MAX_STATIC_READ_BYTES:
            return []
        text = path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return []
    try:
        ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        line = max(1, exc.lineno or 1)
        col = max(1, exc.offset or 1)
        end_line = max(line, exc.end_lineno or line)
        end_col = max(col, exc.end_offset or col)
        msg = exc.msg or str(exc)
        return [
            LspDiagnostic(
                path=path.resolve(),
                line=line,
                column=col,
                end_line=end_line,
                end_column=end_col,
                severity="error",
                message=f"SyntaxError: {msg}",
                source="python-ast",
                code="syntax-error",
            )
        ]
    return []


# 对索引后的文件依赖图运行简化 PageRank，优先提升被频繁引用及焦点文件的排名
def _rank_files(
    infos: Sequence[FileSymbolInfo],
    focus_rel_paths: set[str],
) -> list[tuple[FileSymbolInfo, float]]:
    if not infos:
        return []
    sym_to_files: dict[str, set[str]] = defaultdict(set)
    for info in infos:
        for sym in info.definitions:
            if len(sym.name) >= 2 and not sym.name.startswith("__"):
                sym_to_files[sym.name].add(info.rel_path)

    # 过滤过于泛化的通用符号名（在超过 8 个文件中重复定义）
    unique_syms = {s: fs for s, fs in sym_to_files.items() if len(fs) <= 8}

    out_edges: dict[str, Counter[str]] = defaultdict(Counter)
    for info in infos:
        src = info.rel_path
        for ref_sym, count in info.references.items():
            targets = unique_syms.get(ref_sym)
            if not targets:
                continue
            for dst in targets:
                if dst != src:
                    out_edges[src][dst] += min(count, 5)

    n = len(infos)
    damping = 0.85
    base_weights: dict[str, float] = {}
    for info in infos:
        w = 1.0
        if info.rel_path in focus_rel_paths:
            w = 5.0
        elif info.definitions:
            w = 1.2
        base_weights[info.rel_path] = w
    total_w = sum(base_weights.values()) or float(n)
    personalization = {k: v / total_w for k, v in base_weights.items()}

    scores = dict(personalization)
    for _ in range(10):
        next_scores = {k: (1.0 - damping) * personalization[k] for k in scores}
        for src, edge_weights in out_edges.items():
            total_out = sum(edge_weights.values())
            if total_out <= 0:
                continue
            share = damping * scores[src] / total_out
            for dst, weight in edge_weights.items():
                next_scores[dst] = next_scores.get(dst, 0.0) + share * weight
        scores = next_scores

    ranked = sorted(
        [(info, scores.get(info.rel_path, 0.0)) for info in infos],
        key=lambda item: (-item[1], -len(item[0].definitions), item[0].rel_path),
    )
    return ranked


# 生成 Aider 风格的仓库压缩符号依赖地图（受最大文件数与字符预算约束）
def generate_repo_map(
    workspace_root: Path,
    *,
    scan_root: Path | None = None,
    max_files: int = 30,
    max_tokens: int = 2000,
    focus_files: Sequence[Path] = (),
) -> str:
    ws_root = workspace_root.resolve()
    files = iter_workspace_code_files(ws_root, scan_root=scan_root)
    if not files:
        return "(no source files found in scope)"

    infos = [extract_file_symbols(p, ws_root) for p in files]
    focus_rels: set[str] = set()
    for fp in focus_files:
        try:
            focus_rels.add(fp.resolve().relative_to(ws_root).as_posix())
        except ValueError:
            pass

    ranked = _rank_files(infos, focus_rels)
    max_chars = max(400, max_tokens * 4)
    scope_label = (
        scan_root.resolve().relative_to(ws_root).as_posix()
        if scan_root is not None and scan_root.resolve() != ws_root
        else "."
    )

    body_blocks: list[str] = []
    used_chars = 0
    shown_files = 0
    for info, _score in ranked:
        if shown_files >= max_files:
            break
        if not info.definitions and info.rel_path not in focus_rels:
            continue
        block_lines = [f"{info.rel_path}:"]
        if not info.definitions:
            block_lines.append("  (no top-level symbols)")
        else:
            for sym in info.definitions[:40]:
                indent = "    " if sym.parent else "  "
                block_lines.append(f"{indent}{sym.signature}  # L{sym.line}")
            if len(info.definitions) > 40:
                block_lines.append(f"  ... (+{len(info.definitions) - 40} more symbols)")
        block = "\n".join(block_lines)
        if used_chars + len(block) + 2 > max_chars and body_blocks:
            break
        body_blocks.append(block)
        used_chars += len(block) + 1
        shown_files += 1

    header = f"# Repo Map (scope={scope_label}, shown={shown_files}/{len(infos)} files)"
    if not body_blocks:
        return f"{header}\n(no symbols extracted)"
    return header + "\n" + "\n".join(body_blocks)


# 提取文件指定 1-based 行列处的标识符名称；若列位置落在空白或边界则回退一格尝试
def extract_identifier_at(path: Path, line_1based: int, col_1based: int) -> str:
    try:
        if path.stat().st_size > _MAX_STATIC_READ_BYTES:
            return ""
        lines = path.read_bytes().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    if line_1based < 1 or line_1based > len(lines):
        return ""
    line_text = lines[line_1based - 1]
    if not line_text:
        return ""
    idx = max(0, min(col_1based - 1, len(line_text) - 1))
    if not (line_text[idx].isalnum() or line_text[idx] == "_") and idx > 0:
        if line_text[idx - 1].isalnum() or line_text[idx - 1] == "_":
            idx -= 1
    if not (line_text[idx].isalnum() or line_text[idx] == "_"):
        return ""
    start = idx
    while start > 0 and (line_text[start - 1].isalnum() or line_text[start - 1] == "_"):
        start -= 1
    end = idx + 1
    while end < len(line_text) and (line_text[end].isalnum() or line_text[end] == "_"):
        end += 1
    ident = line_text[start:end]
    return ident if _IDENT_RE.fullmatch(ident) else ""


# 尝试将 Python 导入路径解析为工作区内的本地模块文件（用于静态跳转提准）
def _resolve_python_import_file(
    workspace_root: Path,
    source_file: Path,
    module_spec: str,
    level: int,
) -> tuple[Path | None, str]:
    ws_root = workspace_root.resolve()
    parts = [p for p in module_spec.split(".") if p]
    if not parts:
        return None, ""
    symbol_hint = parts[-1]
    mod_parts = parts[:-1]

    candidate_bases: list[Path] = []
    if level > 0:
        base = source_file.resolve().parent
        for _ in range(level - 1):
            base = base.parent
        candidate_bases.append(base)
    else:
        candidate_bases.extend([ws_root, ws_root / "src"])

    for base in candidate_bases:
        if not mod_parts:
            cand = base / f"{symbol_hint}.py"
            if cand.is_file() and cand.resolve().is_relative_to(ws_root):
                return cand.resolve(), ""
            continue
        submod_file = base.joinpath(*parts).with_suffix(".py")
        if submod_file.is_file() and submod_file.resolve().is_relative_to(ws_root):
            return submod_file.resolve(), ""
        mod_file = base.joinpath(*mod_parts).with_suffix(".py")
        if mod_file.is_file() and mod_file.resolve().is_relative_to(ws_root):
            return mod_file.resolve(), symbol_hint
        pkg_init = base.joinpath(*mod_parts, "__init__.py")
        if pkg_init.is_file() and pkg_init.resolve().is_relative_to(ws_root):
            return pkg_init.resolve(), symbol_hint
    return None, symbol_hint


# 无 LSP 时的静态定义跳转兜底：结合本地符号、Python 导入解析与全仓符号索引
def static_go_to_definition(
    workspace_root: Path,
    path: Path,
    line_1based: int,
    col_1based: int,
) -> tuple[str, list[LspLocation]]:
    ident = extract_identifier_at(path, line_1based, col_1based)
    if not ident:
        return "", []
    ws_root = workspace_root.resolve()
    resolved_src = path.resolve()
    src_info = extract_file_symbols(resolved_src, ws_root)

    # 1. 先检查同文件内定义
    local_matches: list[LspLocation] = []
    for sym in src_info.definitions:
        if sym.name == ident:
            local_matches.append(
                LspLocation(
                    path=resolved_src,
                    line=sym.line,
                    column=1,
                    end_line=sym.end_line,
                    end_column=1,
                )
            )
    if local_matches:
        return ident, local_matches

    # 2. 检查 Python 导入目标精确文件
    if ident in src_info.imports:
        mod_spec, level = src_info.imports[ident]
        target_file, sym_hint = _resolve_python_import_file(ws_root, resolved_src, mod_spec, level)
        if target_file is not None:
            target_info = extract_file_symbols(target_file, ws_root)
            if sym_hint:
                imp_hits = [
                    LspLocation(
                        path=target_file,
                        line=s.line,
                        column=1,
                        end_line=s.end_line,
                        end_column=1,
                    )
                    for s in target_info.definitions
                    if s.name == sym_hint
                ]
                if imp_hits:
                    return ident, imp_hits
            return ident, [
                LspLocation(path=target_file, line=1, column=1, end_line=1, end_column=1)
            ]

    # 3. 全仓符号索引检索（同目录优先）
    files = iter_workspace_code_files(ws_root)
    hits: list[tuple[int, LspLocation]] = []
    for fpath in files:
        info = extract_file_symbols(fpath, ws_root)
        for sym in info.definitions:
            if sym.name == ident:
                priority = 0 if fpath.parent == resolved_src.parent else 1
                hits.append(
                    (
                        priority,
                        LspLocation(
                            path=fpath,
                            line=sym.line,
                            column=1,
                            end_line=sym.end_line,
                            end_column=1,
                        ),
                    )
                )
    hits.sort(key=lambda item: (item[0], str(item[1].path), item[1].line))
    return ident, [loc for _, loc in hits[:20]]


# 无 LSP 时的静态全仓引用查找兜底：按词边界扫描源码文件并支持排除声明行
def static_find_references(
    workspace_root: Path,
    path: Path,
    line_1based: int,
    col_1based: int,
    *,
    include_declaration: bool = True,
    max_results: int = 100,
) -> tuple[str, list[LspLocation]]:
    ident = extract_identifier_at(path, line_1based, col_1based)
    if not ident:
        return "", []
    ws_root = workspace_root.resolve()
    resolved_src = path.resolve()
    word_re = re.compile(rf"\b{re.escape(ident)}\b")

    decl_locs: set[tuple[str, int]] = set()
    if not include_declaration:
        _, defs = static_go_to_definition(ws_root, resolved_src, line_1based, col_1based)
        for d in defs:
            decl_locs.add((os.path.normcase(str(d.path.resolve())), d.line))

    results: list[LspLocation] = []
    for fpath in iter_workspace_code_files(ws_root):
        try:
            lines = fpath.read_bytes().decode("utf-8", errors="replace").splitlines()
        except OSError:
            continue
        norm_file = os.path.normcase(str(fpath.resolve()))
        is_py = fpath.suffix.lower() in (".py", ".pyi")
        for lineno, line_text in enumerate(lines, start=1):
            stripped = line_text.lstrip()
            if is_py and stripped.startswith("#"):
                continue
            if not is_py and stripped.startswith("//"):
                continue
            if not include_declaration and (norm_file, lineno) in decl_locs:
                continue
            for m in word_re.finditer(line_text):
                col = m.start() + 1
                results.append(
                    LspLocation(
                        path=fpath,
                        line=lineno,
                        column=col,
                        end_line=lineno,
                        end_column=m.end() + 1,
                    )
                )
                if len(results) >= max_results:
                    return ident, results
    return ident, results
