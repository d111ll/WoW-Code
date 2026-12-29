from __future__ import annotations

import importlib
import importlib.util
import sys
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

from kama_claude.core.eval.replay import RecordedLlmTurn
from kama_claude.core.llm.types import ToolCallBlock, UsageStats
from kama_claude.core.tools.builtin._paths import resolve_workspace_path

EvalCategory = Literal["bugfix", "feature", "refactor", "multi_file"]
_IMPORT_LOCK = threading.Lock()

# 为基准任务生成可读的文档噪声块，使多步读取在评测中真实触发 Observation Masking 差异
_PAD_NOTES = "\n".join(
    f"# design-note-{i:02d}: keep behavior deterministic, handle boundary inputs safely."
    for i in range(1, 22)
)


@dataclass(frozen=True)
class EvalTask:
    id: str
    category: EvalCategory
    title: str
    goal: str
    files: dict[str, str]
    verifier: Callable[[Path], tuple[bool, str]]
    reference_turns: tuple[RecordedLlmTurn, ...]


# 判断模块文件是否位于指定工作区根目录内，防止清理阶段误删标准库或第三方模块
def _module_is_inside_workspace(mod: ModuleType | None, ws_resolved: Path) -> bool:
    if mod is None:
        return False
    mod_file = getattr(mod, "__file__", None)
    if not isinstance(mod_file, str) or not mod_file:
        return False
    try:
        return Path(mod_file).resolve().is_relative_to(ws_resolved)
    except (OSError, RuntimeError):
        return False


# 线程安全地在隔离工作区导入目标模块：校验边界、暂存同名宿主模块、仅回收工作区模块并恢复现场
def _run_with_module(
    ws: Path,
    rel_path: str,
    check: Callable[[ModuleType], tuple[bool, str]],
) -> tuple[bool, str]:
    ws_resolved = ws.resolve()
    try:
        target = resolve_workspace_path(rel_path, ws_resolved)
    except PermissionError as exc:
        return False, f"path security violation: {exc}"
    if not target.is_file():
        return False, f"expected file missing: {rel_path}"

    mod_name = f"_kama_eval_{uuid.uuid4().hex}"
    ws_str = str(ws_resolved)

    with _IMPORT_LOCK:
        # 扫描工作区顶层模块/包名，暂存并临时移出 sys.modules 中的宿主同名模块避免遮蔽
        local_top_names: set[str] = set()
        for entry in ws_resolved.iterdir():
            if entry.is_file() and entry.suffix == ".py":
                local_top_names.add(entry.stem)
            elif entry.is_dir() and (entry / "__init__.py").is_file():
                local_top_names.add(entry.name)

        stashed_host_mods: dict[str, ModuleType] = {}
        for loaded_name in list(sys.modules.keys()):
            top = loaded_name.split(".", 1)[0]
            if top in local_top_names:
                stashed = sys.modules.pop(loaded_name, None)
                if stashed is not None:
                    stashed_host_mods[loaded_name] = stashed

        importlib.invalidate_caches()
        before_mods = set(sys.modules.keys())
        sys.path.insert(0, ws_str)
        try:
            spec = importlib.util.spec_from_file_location(mod_name, target)
            if spec is None or spec.loader is None:
                return False, f"unable to load module spec: {rel_path}"
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return check(mod)
        except (Exception, SystemExit) as exc:
            return False, f"verification raised {type(exc).__name__}: {exc}"
        finally:
            if ws_str in sys.path:
                sys.path.remove(ws_str)
            sys.modules.pop(mod_name, None)
            for name in list(sys.modules.keys()):
                if name not in before_mods and _module_is_inside_workspace(
                    sys.modules.get(name), ws_resolved
                ):
                    sys.modules.pop(name, None)
            sys.modules.update(stashed_host_mods)
            importlib.invalidate_caches()


# 构造带真实 Token/缓存/耗时指标的回放轮次（用于零成本离线基准测试与 A/B 对比）
def _turn(
    step: int,
    *,
    stop_reason: str,
    text: str = "",
    tool_calls: list[ToolCallBlock] | None = None,
    input_tokens: int = 900,
    output_tokens: int = 160,
    cache_read: int = 450,
    cache_create: int = 120,
    cost_usd: float = 0.0042,
    latency_ms: int = 380,
) -> RecordedLlmTurn:
    return RecordedLlmTurn(
        step=step,
        stop_reason=stop_reason,
        text=text,
        tool_calls=tool_calls or [],
        usage=UsageStats(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_create,
            context_pct=min(0.95, (input_tokens + cache_read) / 200_000),
            cost_usd=cost_usd,
        ),
        latency_ms=latency_ms,
    )


# 快速构造标准 4 步（读文件 → 检索/复核 → 局部编辑 → 终结）参考轨迹
def _std_edit_turns(
    read_path: str,
    old_str: str,
    new_str: str,
    *,
    grep_pat: str,
    final_msg: str,
    base_latency: int = 320,
) -> tuple[RecordedLlmTurn, ...]:
    return (
        _turn(
            1,
            stop_reason="tool_use",
            tool_calls=[
                ToolCallBlock(id="t1", name="read_file", input={"path": read_path}),
            ],
            input_tokens=820,
            output_tokens=90,
            cache_read=0,
            cache_create=600,
            cost_usd=0.0038,
            latency_ms=base_latency,
        ),
        _turn(
            2,
            stop_reason="tool_use",
            tool_calls=[
                ToolCallBlock(id="t2", name="grep_search", input={"pattern": grep_pat}),
            ],
            input_tokens=1_250,
            output_tokens=85,
            cache_read=600,
            cache_create=0,
            cost_usd=0.0029,
            latency_ms=base_latency + 60,
        ),
        _turn(
            3,
            stop_reason="tool_use",
            tool_calls=[
                ToolCallBlock(
                    id="t3",
                    name="edit_file",
                    input={"path": read_path, "old_string": old_str, "new_string": new_str},
                ),
            ],
            input_tokens=1_480,
            output_tokens=140,
            cache_read=1_050,
            cache_create=0,
            cost_usd=0.0036,
            latency_ms=base_latency + 140,
        ),
        _turn(
            4,
            stop_reason="tool_use",
            tool_calls=[
                ToolCallBlock(id="t4", name="read_file", input={"path": read_path}),
            ],
            input_tokens=1_620,
            output_tokens=70,
            cache_read=1_300,
            cache_create=0,
            cost_usd=0.0025,
            latency_ms=base_latency + 30,
        ),
        _turn(
            5,
            stop_reason="end_turn",
            text=final_msg,
            input_tokens=1_780,
            output_tokens=110,
            cache_read=1_450,
            cache_create=0,
            cost_usd=0.0031,
            latency_ms=base_latency + 90,
        ),
    )


# 构建 6 项 Bug 修复类基准任务（分页越界、可变默认参数、除零、CSV 转义、LRU 淘汰、路径规范化）
def _build_bugfix_tasks() -> list[EvalTask]:
    tasks: list[EvalTask] = []

    # 校验基准任务 bugfix-01-pagination 的预期行为
    def _v_bf1(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            fn: Any = m.paginate
            ok = fn([1, 2, 3, 4, 5], page=1, size=2) == [1, 2] and fn(
                [1, 2, 3, 4, 5], page=2, size=2
            ) == [3, 4]
            return ok, "ok" if ok else "pagination slice mismatch"

        return _run_with_module(ws, "pagination.py", _chk)

    tasks.append(
        EvalTask(
            id="bugfix-01-pagination",
            category="bugfix",
            title="Fix 1-based pagination off-by-one bug",
            goal="Fix the off-by-one slice offset in pagination.py so page=1 starts at index 0.",
            files={
                "pagination.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def paginate(items: list[int], page: int, size: int) -> list[int]:\n"
                    "    if page < 1 or size <= 0:\n"
                    "        return []\n"
                    "    start = page * size\n"
                    "    return items[start : start + size]\n"
                )
            },
            verifier=_v_bf1,
            reference_turns=_std_edit_turns(
                "pagination.py",
                "    start = page * size",
                "    start = (page - 1) * size",
                grep_pat="def paginate",
                final_msg="Fixed off-by-one page offset in pagination.py.",
                base_latency=300,
            ),
        )
    )

    # 校验基准任务 bugfix-02-mutable-default 的预期行为
    def _v_bf2(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            a = m.append_tag("x")
            b = m.append_tag("y")
            ok = a == ["x"] and b == ["y"]
            return ok, "ok" if ok else f"shared mutable default leaked: a={a}, b={b}"

        return _run_with_module(ws, "tags.py", _chk)

    tasks.append(
        EvalTask(
            id="bugfix-02-mutable-default",
            category="bugfix",
            title="Eliminate mutable default list leak",
            goal="Fix append_tag in tags.py so separate calls do not share a default list.",
            files={
                "tags.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def append_tag(tag: str, existing: list[str] = []) -> list[str]:\n"
                    "    existing.append(tag)\n"
                    "    return existing\n"
                )
            },
            verifier=_v_bf2,
            reference_turns=_std_edit_turns(
                "tags.py",
                "def append_tag(tag: str, existing: list[str] = []) -> list[str]:\n"
                "    existing.append(tag)",
                "def append_tag(tag: str, existing: list[str] | None = None) -> list[str]:\n"
                "    existing = [] if existing is None else existing\n"
                "    existing.append(tag)",
                grep_pat="def append_tag",
                final_msg="Replaced mutable default list with None sentinel in tags.py.",
                base_latency=310,
            ),
        )
    )

    # 校验基准任务 bugfix-03-zero-division 的预期行为
    def _v_bf3(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            ok = m.hit_rate(0, 0) == 0.0 and abs(m.hit_rate(3, 1) - 0.75) < 1e-9
            return ok, "ok" if ok else "hit_rate edge case failed"

        return _run_with_module(ws, "metrics.py", _chk)

    tasks.append(
        EvalTask(
            id="bugfix-03-zero-division",
            category="bugfix",
            title="Guard division-by-zero in cache hit_rate",
            goal="Fix hit_rate in metrics.py to return 0.0 when hits + misses is 0.",
            files={
                "metrics.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def hit_rate(hits: int, misses: int) -> float:\n"
                    "    total = hits + misses\n"
                    "    return hits / total\n"
                )
            },
            verifier=_v_bf3,
            reference_turns=_std_edit_turns(
                "metrics.py",
                "    total = hits + misses\n    return hits / total",
                "    total = hits + misses\n    return 0.0 if total <= 0 else hits / total",
                grep_pat="def hit_rate",
                final_msg="Added zero-total guard to hit_rate in metrics.py.",
                base_latency=290,
            ),
        )
    )

    # 校验基准任务 bugfix-04-csv-escape 的预期行为
    def _v_bf4(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            out = m.format_csv_row(["a,b", 'say "hi"', "plain"])
            ok = out == '"a,b","say ""hi""",plain'
            return ok, "ok" if ok else f"unexpected csv row: {out!r}"

        return _run_with_module(ws, "csv_util.py", _chk)

    tasks.append(
        EvalTask(
            id="bugfix-04-csv-escape",
            category="bugfix",
            title="Fix RFC-4180 quote escaping in CSV formatter",
            goal="Fix format_csv_row in csv_util.py to quote cells with commas or quotes.",
            files={
                "csv_util.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def format_csv_row(cells: list[str]) -> str:\n"
                    '    return ",".join(cells)\n'
                )
            },
            verifier=_v_bf4,
            reference_turns=_std_edit_turns(
                "csv_util.py",
                '    return ",".join(cells)',
                "    escaped: list[str] = []\n"
                "    for c in cells:\n"
                '        if "," in c or \'"\' in c or "\\n" in c:\n'
                '            escaped.append(\'"\' + c.replace(\'"\', \'""\') + \'"\')\n'
                "        else:\n"
                "            escaped.append(c)\n"
                '    return ",".join(escaped)',
                grep_pat="format_csv_row",
                final_msg="Implemented proper RFC-4180 CSV quoting in csv_util.py.",
                base_latency=350,
            ),
        )
    )

    # 校验基准任务 bugfix-05-lru-eviction 的预期行为
    def _v_bf5(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            cache = m.MiniLRU(2)
            cache.put("a", 1)
            cache.put("b", 2)
            assert cache.get("a") == 1
            cache.put("c", 3)
            ok = cache.get("a") == 1 and cache.get("b") is None and cache.get("c") == 3
            return ok, "ok" if ok else "LRU evicted recently accessed key"

        return _run_with_module(ws, "lru.py", _chk)

    tasks.append(
        EvalTask(
            id="bugfix-05-lru-eviction",
            category="bugfix",
            title="Fix LRU cache eviction order on cache hit",
            goal="Fix MiniLRU.get in lru.py so reading a key refreshes its recency.",
            files={
                "lru.py": (
                    f"{_PAD_NOTES}\n\n"
                    "from collections import OrderedDict\n\n"
                    "class MiniLRU:\n"
                    "    def __init__(self, cap: int) -> None:\n"
                    "        self.cap = cap\n"
                    "        self.data: OrderedDict[str, int] = OrderedDict()\n\n"
                    "    def get(self, k: str) -> int | None:\n"
                    "        return self.data.get(k)\n\n"
                    "    def put(self, k: str, v: int) -> None:\n"
                    "        if k in self.data:\n"
                    "            self.data.move_to_end(k)\n"
                    "        self.data[k] = v\n"
                    "        if len(self.data) > self.cap:\n"
                    "            self.data.popitem(last=False)\n"
                )
            },
            verifier=_v_bf5,
            reference_turns=_std_edit_turns(
                "lru.py",
                "    def get(self, k: str) -> int | None:\n        return self.data.get(k)",
                "    def get(self, k: str) -> int | None:\n"
                "        if k not in self.data:\n"
                "            return None\n"
                "        self.data.move_to_end(k)\n"
                "        return self.data[k]",
                grep_pat="class MiniLRU",
                final_msg="Updated MiniLRU.get to move accessed keys to end.",
                base_latency=360,
            ),
        )
    )

    # 校验基准任务 bugfix-06-clamp-bounds 的预期行为
    def _v_bf6(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            ok = m.clamp(15, 0, 10) == 10 and m.clamp(-3, 0, 10) == 0 and m.clamp(5, 0, 10) == 5
            return ok, "ok" if ok else "clamp returned wrong bound"

        return _run_with_module(ws, "math_util.py", _chk)

    tasks.append(
        EvalTask(
            id="bugfix-06-clamp-bounds",
            category="bugfix",
            title="Fix inverted min/max in clamp helper",
            goal="Fix clamp(val, low, high) in math_util.py where min and max are swapped.",
            files={
                "math_util.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def clamp(val: float, low: float, high: float) -> float:\n"
                    "    return max(high, min(low, val))\n"
                )
            },
            verifier=_v_bf6,
            reference_turns=_std_edit_turns(
                "math_util.py",
                "    return max(high, min(low, val))",
                "    return max(low, min(high, val))",
                grep_pat="def clamp",
                final_msg="Swapped low/high bounds in clamp().",
                base_latency=280,
            ),
        )
    )

    return tasks


# 构建 6 项功能新增类基准任务（JSON 导出、TTL 缓存、指数退避、Markdown 表格、Slugify、限流器）
def _build_feature_tasks() -> list[EvalTask]:
    tasks: list[EvalTask] = []

    # 校验基准任务 feature-01-json-serializer 的预期行为
    def _v_ft1(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            import json as _json

            parsed = _json.loads(m.to_json_summary({"passed": 5, "failed": 1}))
            ok = parsed["passed"] == 5 and parsed["total"] == 6
            return ok, "ok" if ok else f"bad json summary: {parsed}"

        return _run_with_module(ws, "report.py", _chk)

    tasks.append(
        EvalTask(
            id="feature-01-json-serializer",
            category="feature",
            title="Add to_json_summary helper with total field",
            goal=(
                "Add to_json_summary(counts) in report.py returning JSON with "
                "total=passed+failed."
            ),
            files={
                "report.py": (
                    f"{_PAD_NOTES}\n\n"
                    "import json\n\n"
                    "def format_text(counts: dict[str, int]) -> str:\n"
                    '    return f"passed={counts.get(\'passed\', 0)}"\n'
                )
            },
            verifier=_v_ft1,
            reference_turns=_std_edit_turns(
                "report.py",
                'def format_text(counts: dict[str, int]) -> str:\n'
                '    return f"passed={counts.get(\'passed\', 0)}"',
                'def format_text(counts: dict[str, int]) -> str:\n'
                '    return f"passed={counts.get(\'passed\', 0)}"\n\n'
                "def to_json_summary(counts: dict[str, int]) -> str:\n"
                '    passed = counts.get("passed", 0)\n'
                '    failed = counts.get("failed", 0)\n'
                '    return json.dumps({"passed": passed, "failed": failed, '
                '"total": passed + failed})',
                grep_pat="format_text",
                final_msg="Added to_json_summary to report.py.",
                base_latency=340,
            ),
        )
    )

    # 校验基准任务 feature-02-ttl-cache 的预期行为
    def _v_ft2(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            c = m.TTLCache()
            c.set("k", "v", ttl=5.0, now=100.0)
            ok = c.get("k", now=104.0) == "v" and c.get("k", now=106.0) is None
            return ok, "ok" if ok else "TTL expiry check failed"

        return _run_with_module(ws, "ttl_cache.py", _chk)

    tasks.append(
        EvalTask(
            id="feature-02-ttl-cache",
            category="feature",
            title="Add TTL expiration support to TTLCache",
            goal="Update TTLCache in ttl_cache.py so entries expire once now >= stored_at + ttl.",
            files={
                "ttl_cache.py": (
                    f"{_PAD_NOTES}\n\n"
                    "class TTLCache:\n"
                    "    def __init__(self) -> None:\n"
                    "        self._store: dict[str, tuple[str, float]] = {}\n\n"
                    "    def set(self, k: str, v: str, ttl: float, now: float) -> None:\n"
                    "        self._store[k] = (v, now + ttl)\n\n"
                    "    def get(self, k: str, now: float) -> str | None:\n"
                    "        item = self._store.get(k)\n"
                    "        return item[0] if item else None\n"
                )
            },
            verifier=_v_ft2,
            reference_turns=_std_edit_turns(
                "ttl_cache.py",
                "    def get(self, k: str, now: float) -> str | None:\n"
                "        item = self._store.get(k)\n"
                "        return item[0] if item else None",
                "    def get(self, k: str, now: float) -> str | None:\n"
                "        item = self._store.get(k)\n"
                "        if item is None or now >= item[1]:\n"
                "            self._store.pop(k, None)\n"
                "            return None\n"
                "        return item[0]",
                grep_pat="class TTLCache",
                final_msg="Enforced TTL expiration in TTLCache.get.",
                base_latency=370,
            ),
        )
    )

    # 校验基准任务 feature-03-backoff-cap 的预期行为
    def _v_ft3(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            ok = (
                m.backoff_delay(1, base=1.0, cap=5.0) == 1.0
                and m.backoff_delay(2, base=1.0, cap=5.0) == 2.0
                and m.backoff_delay(5, base=1.0, cap=5.0) == 5.0
            )
            return ok, "ok" if ok else "backoff cap mismatch"

        return _run_with_module(ws, "retry_util.py", _chk)

    tasks.append(
        EvalTask(
            id="feature-03-backoff-cap",
            category="feature",
            title="Add exponential backoff with cap",
            goal="Implement backoff_delay(attempt, base, cap) in retry_util.py.",
            files={
                "retry_util.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def backoff_delay(\n"
                    "    attempt: int, base: float = 1.0, cap: float = 30.0\n"
                    ") -> float:\n"
                    "    return base\n"
                )
            },
            verifier=_v_ft3,
            reference_turns=_std_edit_turns(
                "retry_util.py",
                "    return base",
                "    exp = base * (2 ** max(0, attempt - 1))\n    return min(exp, cap)",
                grep_pat="backoff_delay",
                final_msg="Added capped exponential backoff in retry_util.py.",
                base_latency=310,
            ),
        )
    )

    # 校验基准任务 feature-04-md-table 的预期行为
    def _v_ft4(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            tbl = m.render_table(["Name", "Score"], [["A", "95"]])
            lines = tbl.strip().splitlines()
            ok = len(lines) == 3 and "| Name | Score |" in lines[0] and "| A | 95 |" in lines[2]
            return ok, "ok" if ok else f"bad table: {tbl!r}"

        return _run_with_module(ws, "markdown_util.py", _chk)

    tasks.append(
        EvalTask(
            id="feature-04-md-table",
            category="feature",
            title="Implement Markdown table renderer",
            goal="Implement render_table(headers, rows) in markdown_util.py.",
            files={
                "markdown_util.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def render_table(headers: list[str], rows: list[list[str]]) -> str:\n"
                    '    return ""\n'
                )
            },
            verifier=_v_ft4,
            reference_turns=_std_edit_turns(
                "markdown_util.py",
                '    return ""',
                '    head = "| " + " | ".join(headers) + " |"\n'
                '    sep = "| " + " | ".join("---" for _ in headers) + " |"\n'
                '    body = ["| " + " | ".join(r) + " |" for r in rows]\n'
                '    return "\\n".join([head, sep, *body])',
                grep_pat="render_table",
                final_msg="Implemented Markdown table rendering in markdown_util.py.",
                base_latency=380,
            ),
        )
    )

    # 校验基准任务 feature-05-slugify 的预期行为
    def _v_ft5(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            ok = m.slugify("Hello, World! 2026") == "hello-world-2026"
            return ok, "ok" if ok else f"unexpected slug: {m.slugify('Hello, World! 2026')!r}"

        return _run_with_module(ws, "text_util.py", _chk)

    tasks.append(
        EvalTask(
            id="feature-05-slugify",
            category="feature",
            title="Implement URL slugify helper",
            goal=(
                "Implement slugify(text) in text_util.py converting text to lowercase "
                "hyphen slug."
            ),
            files={
                "text_util.py": (
                    f"{_PAD_NOTES}\n\n"
                    "import re\n\n"
                    "def slugify(text: str) -> str:\n"
                    "    return text.lower()\n"
                )
            },
            verifier=_v_ft5,
            reference_turns=_std_edit_turns(
                "text_util.py",
                "    return text.lower()",
                '    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower())\n'
                '    return cleaned.strip("-")',
                grep_pat="def slugify",
                final_msg="Implemented slugify in text_util.py.",
                base_latency=320,
            ),
        )
    )

    # 校验基准任务 feature-06-token-bucket 的预期行为
    def _v_ft6(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            b = m.TokenBucket(capacity=2)
            ok = b.allow() and b.allow() and (not b.allow())
            return ok, "ok" if ok else "token bucket limit failed"

        return _run_with_module(ws, "limiter.py", _chk)

    tasks.append(
        EvalTask(
            id="feature-06-token-bucket",
            category="feature",
            title="Implement TokenBucket capacity enforcement",
            goal=(
                "Update TokenBucket.allow() in limiter.py to decrement tokens and deny "
                "when empty."
            ),
            files={
                "limiter.py": (
                    f"{_PAD_NOTES}\n\n"
                    "class TokenBucket:\n"
                    "    def __init__(self, capacity: int) -> None:\n"
                    "        self.tokens = capacity\n\n"
                    "    def allow(self) -> bool:\n"
                    "        return True\n"
                )
            },
            verifier=_v_ft6,
            reference_turns=_std_edit_turns(
                "limiter.py",
                "    def allow(self) -> bool:\n        return True",
                "    def allow(self) -> bool:\n"
                "        if self.tokens <= 0:\n"
                "            return False\n"
                "        self.tokens -= 1\n"
                "        return True",
                grep_pat="TokenBucket",
                final_msg="Enforced capacity decrement in TokenBucket.allow.",
                base_latency=330,
            ),
        )
    )

    return tasks


# 构建 6 项重构类基准任务（提取校验、去全局状态、dataclass 管线、错误层级、纯函数化、注册表封装）
def _build_refactor_tasks() -> list[EvalTask]:
    tasks: list[EvalTask] = []

    # 校验基准任务 refactor-01-extract-validator 的预期行为
    def _v_rf1(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            ok = (
                hasattr(m, "validate_port")
                and m.validate_port(8080) == 8080
                and m.parse_http_port("443") == 443
                and m.parse_rpc_port("7437") == 7437
            )
            return ok, "ok" if ok else "extracted validate_port failed"

        return _run_with_module(ws, "ports.py", _chk)

    tasks.append(
        EvalTask(
            id="refactor-01-extract-validator",
            category="refactor",
            title="Extract shared validate_port helper",
            goal="Extract duplicated port validation into validate_port(port) in ports.py.",
            files={
                "ports.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def parse_http_port(raw: str) -> int:\n"
                    "    p = int(raw)\n"
                    "    if not (1 <= p <= 65535):\n"
                    "        raise ValueError('bad port')\n"
                    "    return p\n\n"
                    "def parse_rpc_port(raw: str) -> int:\n"
                    "    p = int(raw)\n"
                    "    if not (1 <= p <= 65535):\n"
                    "        raise ValueError('bad port')\n"
                    "    return p\n"
                )
            },
            verifier=_v_rf1,
            reference_turns=_std_edit_turns(
                "ports.py",
                "def parse_http_port(raw: str) -> int:\n"
                "    p = int(raw)\n"
                "    if not (1 <= p <= 65535):\n"
                "        raise ValueError('bad port')\n"
                "    return p\n\n"
                "def parse_rpc_port(raw: str) -> int:\n"
                "    p = int(raw)\n"
                "    if not (1 <= p <= 65535):\n"
                "        raise ValueError('bad port')\n"
                "    return p",
                "def validate_port(port: int) -> int:\n"
                "    if not (1 <= port <= 65535):\n"
                "        raise ValueError('bad port')\n"
                "    return port\n\n"
                "def parse_http_port(raw: str) -> int:\n"
                "    return validate_port(int(raw))\n\n"
                "def parse_rpc_port(raw: str) -> int:\n"
                "    return validate_port(int(raw))",
                grep_pat="parse_http_port",
                final_msg="Extracted shared validate_port helper in ports.py.",
                base_latency=390,
            ),
        )
    )

    # 校验基准任务 refactor-02-remove-global-state 的预期行为
    def _v_rf2(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            c1, c2 = m.Counter(), m.Counter()
            c1.inc()
            c1.inc()
            c2.inc()
            ok = c1.value == 2 and c2.value == 1
            return ok, "ok" if ok else "Counter instances still share state"

        return _run_with_module(ws, "counter.py", _chk)

    tasks.append(
        EvalTask(
            id="refactor-02-remove-global-state",
            category="refactor",
            title="Encapsulate global counter into Counter class",
            goal="Refactor counter.py so each Counter instance maintains independent value state.",
            files={
                "counter.py": (
                    f"{_PAD_NOTES}\n\n"
                    "_GLOBAL = 0\n\n"
                    "class Counter:\n"
                    "    @property\n"
                    "    def value(self) -> int:\n"
                    "        return _GLOBAL\n\n"
                    "    def inc(self) -> int:\n"
                    "        global _GLOBAL\n"
                    "        _GLOBAL += 1\n"
                    "        return _GLOBAL\n"
                )
            },
            verifier=_v_rf2,
            reference_turns=_std_edit_turns(
                "counter.py",
                "_GLOBAL = 0\n\n"
                "class Counter:\n"
                "    @property\n"
                "    def value(self) -> int:\n"
                "        return _GLOBAL\n\n"
                "    def inc(self) -> int:\n"
                "        global _GLOBAL\n"
                "        _GLOBAL += 1\n"
                "        return _GLOBAL",
                "class Counter:\n"
                "    def __init__(self) -> None:\n"
                "        self._value = 0\n\n"
                "    @property\n"
                "    def value(self) -> int:\n"
                "        return self._value\n\n"
                "    def inc(self) -> int:\n"
                "        self._value += 1\n"
                "        return self._value",
                grep_pat="class Counter",
                final_msg="Removed global state in favor of per-instance Counter._value.",
                base_latency=410,
            ),
        )
    )

    # 校验基准任务 refactor-03-dataclass-result 的预期行为
    def _v_rf3(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            r = m.make_result(True, "done")
            ok = r.ok is True and r.message == "done"
            return ok, "ok" if ok else "EvalResult dataclass attributes missing"

        return _run_with_module(ws, "result_model.py", _chk)

    tasks.append(
        EvalTask(
            id="refactor-03-dataclass-result",
            category="refactor",
            title="Convert tuple return to typed dataclass",
            goal="Refactor make_result in result_model.py to return an EvalResult dataclass.",
            files={
                "result_model.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def make_result(ok: bool, message: str) -> tuple[bool, str]:\n"
                    "    return (ok, message)\n"
                )
            },
            verifier=_v_rf3,
            reference_turns=_std_edit_turns(
                "result_model.py",
                "def make_result(ok: bool, message: str) -> tuple[bool, str]:\n"
                "    return (ok, message)",
                "from dataclasses import dataclass\n\n"
                "@dataclass\n"
                "class EvalResult:\n"
                "    ok: bool\n"
                "    message: str\n\n"
                "def make_result(ok: bool, message: str) -> EvalResult:\n"
                "    return EvalResult(ok=ok, message=message)",
                grep_pat="make_result",
                final_msg="Refactored make_result to return typed EvalResult dataclass.",
                base_latency=360,
            ),
        )
    )

    # 校验基准任务 refactor-04-error-hierarchy 的预期行为
    def _v_rf4(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            ok = issubclass(m.ConfigError, m.AppError) and issubclass(
                m.TransportError, m.AppError
            )
            return ok, "ok" if ok else "error classes must inherit AppError"

        return _run_with_module(ws, "errors.py", _chk)

    tasks.append(
        EvalTask(
            id="refactor-04-error-hierarchy",
            category="refactor",
            title="Unify exceptions under AppError base class",
            goal=(
                "Introduce AppError base class in errors.py and inherit "
                "ConfigError/TransportError."
            ),
            files={
                "errors.py": (
                    f"{_PAD_NOTES}\n\n"
                    "class ConfigError(Exception):\n"
                    "    pass\n\n"
                    "class TransportError(Exception):\n"
                    "    pass\n"
                )
            },
            verifier=_v_rf4,
            reference_turns=_std_edit_turns(
                "errors.py",
                "class ConfigError(Exception):\n"
                "    pass\n\n"
                "class TransportError(Exception):\n"
                "    pass",
                "class AppError(Exception):\n"
                "    pass\n\n"
                "class ConfigError(AppError):\n"
                "    pass\n\n"
                "class TransportError(AppError):\n"
                "    pass",
                grep_pat="ConfigError",
                final_msg="Unified ConfigError and TransportError under AppError.",
                base_latency=330,
            ),
        )
    )

    # 校验基准任务 refactor-05-pure-normalizer 的预期行为
    def _v_rf5(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            src = [" B ", "a"]
            out = m.normalize_names(src)
            ok = out == ["b", "a"] and src == [" B ", "a"]
            return ok, "ok" if ok else "normalize_names mutated caller list"

        return _run_with_module(ws, "names.py", _chk)

    tasks.append(
        EvalTask(
            id="refactor-05-pure-normalizer",
            category="refactor",
            title="Make normalize_names non-mutating",
            goal=(
                "Refactor normalize_names in names.py so it returns a new list without "
                "mutating input."
            ),
            files={
                "names.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def normalize_names(items: list[str]) -> list[str]:\n"
                    "    for i in range(len(items)):\n"
                    "        items[i] = items[i].strip().lower()\n"
                    "    return items\n"
                )
            },
            verifier=_v_rf5,
            reference_turns=_std_edit_turns(
                "names.py",
                "    for i in range(len(items)):\n"
                "        items[i] = items[i].strip().lower()\n"
                "    return items",
                "    return [item.strip().lower() for item in items]",
                grep_pat="normalize_names",
                final_msg="Made normalize_names return a new list without mutating input.",
                base_latency=310,
            ),
        )
    )

    # 校验基准任务 refactor-06-registry-dispatch 的预期行为
    def _v_rf6(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            ok = (
                hasattr(m, "HANDLERS")
                and m.dispatch("upper", "ab") == "AB"
                and m.dispatch("lower", "AB") == "ab"
            )
            return ok, "ok" if ok else "registry dispatch failed"

        return _run_with_module(ws, "dispatcher.py", _chk)

    tasks.append(
        EvalTask(
            id="refactor-06-registry-dispatch",
            category="refactor",
            title="Replace if-elif chain with HANDLERS dict",
            goal="Refactor dispatch() in dispatcher.py to use a HANDLERS mapping table.",
            files={
                "dispatcher.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def dispatch(op: str, text: str) -> str:\n"
                    '    if op == "upper":\n'
                    "        return text.upper()\n"
                    '    elif op == "lower":\n'
                    "        return text.lower()\n"
                    "    raise KeyError(op)\n"
                )
            },
            verifier=_v_rf6,
            reference_turns=_std_edit_turns(
                "dispatcher.py",
                "def dispatch(op: str, text: str) -> str:\n"
                '    if op == "upper":\n'
                "        return text.upper()\n"
                '    elif op == "lower":\n'
                "        return text.lower()\n"
                "    raise KeyError(op)",
                "from collections.abc import Callable\n\n"
                "HANDLERS: dict[str, Callable[[str], str]] = {\n"
                '    "upper": str.upper,\n'
                '    "lower": str.lower,\n'
                "}\n\n"
                "def dispatch(op: str, text: str) -> str:\n"
                "    return HANDLERS[op](text)",
                grep_pat="def dispatch",
                final_msg="Refactored dispatch() to dictionary table lookup HANDLERS.",
                base_latency=370,
            ),
        )
    )

    return tasks


# 构造跨文件 5 步参考轨迹（读文件 A → 读文件 B → 检索引用 → 编辑目标文件 → 终结）
def _multi_file_turns(
    file_a: str,
    file_b: str,
    edit_target: str,
    old_str: str,
    new_str: str,
    *,
    grep_pat: str,
    final_msg: str,
    base_latency: int = 380,
) -> tuple[RecordedLlmTurn, ...]:
    return (
        _turn(
            1,
            stop_reason="tool_use",
            tool_calls=[
                ToolCallBlock(id="m1", name="read_file", input={"path": file_a}),
                ToolCallBlock(id="m2", name="read_file", input={"path": file_b}),
            ],
            input_tokens=960,
            output_tokens=110,
            cache_read=0,
            cache_create=750,
            cost_usd=0.0044,
            latency_ms=base_latency,
        ),
        _turn(
            2,
            stop_reason="tool_use",
            tool_calls=[ToolCallBlock(id="m3", name="grep_search", input={"pattern": grep_pat})],
            input_tokens=1_640,
            output_tokens=90,
            cache_read=750,
            cache_create=0,
            cost_usd=0.0033,
            latency_ms=base_latency + 80,
        ),
        _turn(
            3,
            stop_reason="tool_use",
            tool_calls=[
                ToolCallBlock(
                    id="m4",
                    name="edit_file",
                    input={"path": edit_target, "old_string": old_str, "new_string": new_str},
                )
            ],
            input_tokens=1_920,
            output_tokens=150,
            cache_read=1_350,
            cache_create=0,
            cost_usd=0.0041,
            latency_ms=base_latency + 170,
        ),
        _turn(
            4,
            stop_reason="tool_use",
            tool_calls=[ToolCallBlock(id="m5", name="read_file", input={"path": edit_target})],
            input_tokens=2_100,
            output_tokens=80,
            cache_read=1_650,
            cache_create=0,
            cost_usd=0.0030,
            latency_ms=base_latency + 40,
        ),
        _turn(
            5,
            stop_reason="end_turn",
            text=final_msg,
            input_tokens=2_250,
            output_tokens=120,
            cache_read=1_850,
            cache_create=0,
            cost_usd=0.0036,
            latency_ms=base_latency + 110,
        ),
    )


# 构建 6 项多文件理解与协同修改基准任务（契约/配置/签名/事件/计费/路由别名）
def _build_multi_file_tasks() -> list[EvalTask]:
    tasks: list[EvalTask] = []

    # 校验基准任务 multi-01-schema-field-sync 的预期行为
    def _v_mf1(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            ok = m.render_user({"user_id": "u42"}) == "user:u42"
            return ok, "ok" if ok else "consumer still reads wrong key"

        return _run_with_module(ws, "consumer.py", _chk)

    tasks.append(
        EvalTask(
            id="multi-01-schema-field-sync",
            category="multi_file",
            title="Reconcile producer/consumer user_id key",
            goal="Align consumer.py with producer.py which emits 'user_id' instead of 'uid'.",
            files={
                "producer.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def build_payload(uid: str) -> dict[str, str]:\n"
                    '    return {"user_id": uid}\n'
                ),
                "consumer.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def render_user(payload: dict[str, str]) -> str:\n"
                    '    return f"user:{payload[\'uid\']}"\n'
                ),
            },
            verifier=_v_mf1,
            reference_turns=_multi_file_turns(
                "producer.py",
                "consumer.py",
                "consumer.py",
                '    return f"user:{payload[\'uid\']}"',
                '    return f"user:{payload[\'user_id\']}"',
                grep_pat="user_id",
                final_msg="Aligned consumer.py with producer.py key 'user_id'.",
                base_latency=390,
            ),
        )
    )

    # 校验基准任务 multi-02-config-key-mismatch 的预期行为
    def _v_mf2(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            ok = m.load_timeout({"timeout_s": 12.5}) == 12.5
            return ok, "ok" if ok else "timeout_s not read from settings"

        return _run_with_module(ws, "client_cfg.py", _chk)

    tasks.append(
        EvalTask(
            id="multi-02-config-key-mismatch",
            category="multi_file",
            title="Fix config key mismatch across schema & loader",
            goal="Fix client_cfg.py to read 'timeout_s' matching defaults.py.",
            files={
                "defaults.py": (
                    f"{_PAD_NOTES}\n\n"
                    'DEFAULT_SETTINGS = {"timeout_s": 30.0, "retries": 2}\n'
                ),
                "client_cfg.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def load_timeout(cfg: dict[str, float]) -> float:\n"
                    '    return float(cfg.get("timeout", 30.0))\n'
                ),
            },
            verifier=_v_mf2,
            reference_turns=_multi_file_turns(
                "defaults.py",
                "client_cfg.py",
                "client_cfg.py",
                '    return float(cfg.get("timeout", 30.0))',
                '    return float(cfg.get("timeout_s", 30.0))',
                grep_pat="timeout_s",
                final_msg="Fixed load_timeout key to 'timeout_s' matching defaults.py.",
                base_latency=370,
            ),
        )
    )

    # 校验基准任务 multi-03-signature-alignment 的预期行为
    def _v_mf3(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            ok = m.run_pipeline("hello") == "HELLO!"
            return ok, "ok" if ok else "pipeline call failed"

        return _run_with_module(ws, "pipeline.py", _chk)

    tasks.append(
        EvalTask(
            id="multi-03-signature-alignment",
            category="multi_file",
            title="Update caller for renamed keyword parameter",
            goal=(
                "Update pipeline.py to pass suffix='!' matching transform.py's "
                "apply_text signature."
            ),
            files={
                "transform.py": (
                    f"{_PAD_NOTES}\n\n"
                    'def apply_text(val: str, *, suffix: str = "") -> str:\n'
                    "    return val.upper() + suffix\n"
                ),
                "pipeline.py": (
                    f"{_PAD_NOTES}\n\n"
                    "from transform import apply_text\n\n"
                    "def run_pipeline(text: str) -> str:\n"
                    '    return apply_text(text, postfix="!")\n'
                ),
            },
            verifier=_v_mf3,
            reference_turns=_multi_file_turns(
                "transform.py",
                "pipeline.py",
                "pipeline.py",
                '    return apply_text(text, postfix="!")',
                '    return apply_text(text, suffix="!")',
                grep_pat="apply_text",
                final_msg="Updated pipeline.py keyword argument from postfix to suffix.",
                base_latency=400,
            ),
        )
    )

    # 校验基准任务 multi-04-event-type-sync 的预期行为
    def _v_mf4(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            ok = m.is_done_event({"type": "run.finished"}) and not m.is_done_event(
                {"type": "run.started"}
            )
            return ok, "ok" if ok else "event type constant mismatch"

        return _run_with_module(ws, "listener.py", _chk)

    tasks.append(
        EvalTask(
            id="multi-04-event-type-sync",
            category="multi_file",
            title="Sync event type name between emitter & listener",
            goal="Fix listener.py to match EVENT_FINISHED='run.finished' from events_def.py.",
            files={
                "events_def.py": (
                    f"{_PAD_NOTES}\n\n"
                    'EVENT_STARTED = "run.started"\n'
                    'EVENT_FINISHED = "run.finished"\n'
                ),
                "listener.py": (
                    f"{_PAD_NOTES}\n\n"
                    "def is_done_event(ev: dict[str, str]) -> bool:\n"
                    '    return ev.get("type") == "run.completed"\n'
                ),
            },
            verifier=_v_mf4,
            reference_turns=_multi_file_turns(
                "events_def.py",
                "listener.py",
                "listener.py",
                '    return ev.get("type") == "run.completed"',
                '    return ev.get("type") == "run.finished"',
                grep_pat="EVENT_FINISHED",
                final_msg="Synced listener.py event filter with 'run.finished'.",
                base_latency=360,
            ),
        )
    )

    # 校验基准任务 multi-05-cost-units-sync 的预期行为
    def _v_mf5(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            cost = m.calc_cost(1_000_000)
            ok = abs(cost - 3.0) < 1e-6
            return ok, "ok" if ok else f"expected 3.0 USD, got {cost}"

        return _run_with_module(ws, "billing.py", _chk)

    tasks.append(
        EvalTask(
            id="multi-05-cost-units-sync",
            category="multi_file",
            title="Fix per-million token pricing unit mismatch",
            goal="Fix billing.py divisor to 1_000_000 matching rates.py (USD per 1M tokens).",
            files={
                "rates.py": (
                    f"{_PAD_NOTES}\n\n"
                    "# USD per 1,000,000 input tokens\n"
                    "INPUT_RATE_PER_MILLION = 3.0\n"
                ),
                "billing.py": (
                    f"{_PAD_NOTES}\n\n"
                    "from rates import INPUT_RATE_PER_MILLION\n\n"
                    "def calc_cost(tokens: int) -> float:\n"
                    "    return (tokens / 1_000) * INPUT_RATE_PER_MILLION\n"
                ),
            },
            verifier=_v_mf5,
            reference_turns=_multi_file_turns(
                "rates.py",
                "billing.py",
                "billing.py",
                "    return (tokens / 1_000) * INPUT_RATE_PER_MILLION",
                "    return (tokens / 1_000_000) * INPUT_RATE_PER_MILLION",
                grep_pat="INPUT_RATE_PER_MILLION",
                final_msg="Corrected billing.py token divisor from 1_000 to 1_000_000.",
                base_latency=420,
            ),
        )
    )

    # 校验基准任务 multi-06-router-alias 的预期行为
    def _v_mf6(ws: Path) -> tuple[bool, str]:
        # 断言任务修改后的模块行为符合预期
        def _chk(m: ModuleType) -> tuple[bool, str]:
            ok = m.pick_model("fast") == "claude-haiku-4-5"
            return ok, "ok" if ok else "alias lookup did not use ALIASES table"

        return _run_with_module(ws, "selector.py", _chk)

    tasks.append(
        EvalTask(
            id="multi-06-router-alias",
            category="multi_file",
            title="Resolve model alias using models.py table",
            goal="Fix selector.py to map 'fast' via ALIASES in models.py.",
            files={
                "models.py": (
                    f"{_PAD_NOTES}\n\n"
                    'ALIASES = {"fast": "claude-haiku-4-5", "smart": "claude-sonnet-4-6"}\n'
                ),
                "selector.py": (
                    f"{_PAD_NOTES}\n\n"
                    "from models import ALIASES\n\n"
                    "def pick_model(name: str) -> str:\n"
                    "    return name\n"
                ),
            },
            verifier=_v_mf6,
            reference_turns=_multi_file_turns(
                "models.py",
                "selector.py",
                "selector.py",
                "    return name",
                "    return ALIASES.get(name, name)",
                grep_pat="ALIASES",
                final_msg="Resolved model alias via ALIASES.get in selector.py.",
                base_latency=350,
            ),
        )
    )

    return tasks


# 返回内置 24 题真实仓库基准套件（支持按类别与数量上限筛选）
def get_builtin_tasks(
    *,
    category: EvalCategory | None = None,
    limit: int | None = None,
) -> list[EvalTask]:
    all_tasks = (
        _build_bugfix_tasks()
        + _build_feature_tasks()
        + _build_refactor_tasks()
        + _build_multi_file_tasks()
    )
    if category is not None:
        all_tasks = [t for t in all_tasks if t.category == category]
    if limit is not None:
        if limit <= 0:
            return []
        all_tasks = all_tasks[:limit]
    return all_tasks
