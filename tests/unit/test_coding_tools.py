from __future__ import annotations

from pathlib import Path

import pytest

from kama_claude.core.config import KamaConfig
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.types import LlmResponse, ToolCallBlock
from kama_claude.core.permissions.policy import PermissionDecision, evaluate
from kama_claude.core.runner import AgentRunner
from kama_claude.core.session.model import Session
from kama_claude.core.session.store import SessionStore
from kama_claude.core.tools.builtin.edit_file import EditFileTool
from kama_claude.core.tools.builtin.glob_files import GlobFilesTool
from kama_claude.core.tools.builtin.grep_search import GrepSearchTool
from kama_claude.core.tools.builtin.read_file import ReadFileTool

# ── edit_file ─────────────────────────────────────────────────────────────────


# 功能：验证 edit_file 对唯一匹配的文本执行精确替换并返回 unified diff
# 设计：构造 3 行代码文件，替换中间一行，断言磁盘内容更新且输出含 diff 增删标记
async def test_edit_file_unique_replacement_and_diff(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")

    result = await EditFileTool(workspace_root=tmp_path).invoke(
        {"path": "app.py", "old_string": "b = 2", "new_string": "b = 42"}
    )

    assert not result.is_error
    assert target.read_text(encoding="utf-8") == "a = 1\nb = 42\nc = 3\n"
    assert "-b = 2" in result.content
    assert "+b = 42" in result.content


# 功能：验证 edit_file 在多处匹配且 replace_all=False 时拒绝修改，replace_all=True 时全部替换
# 设计：文件内出现两次 foo，先默认调用断言 validation_error 且原文不变，再设 replace_all=True 验证两处均替换
async def test_edit_file_ambiguity_and_replace_all(tmp_path: Path) -> None:
    target = tmp_path / "dup.py"
    target.write_text("foo = 1\nbar = foo\n", encoding="utf-8")
    tool = EditFileTool(workspace_root=tmp_path)

    err = await tool.invoke({"path": "dup.py", "old_string": "foo", "new_string": "baz"})
    assert err.is_error
    assert err.error_type == "validation_error"
    assert target.read_text(encoding="utf-8") == "foo = 1\nbar = foo\n"

    ok = await tool.invoke(
        {"path": "dup.py", "old_string": "foo", "new_string": "baz", "replace_all": True}
    )
    assert not ok.is_error
    assert target.read_text(encoding="utf-8") == "baz = 1\nbar = baz\n"


# 功能：验证 edit_file 拦截工作区外路径、空 old_string、未命中文本与不存在文件
# 设计：分别测试 4 种错误边界，确认安全边界和确定性 error_type 准确
async def test_edit_file_error_and_security_cases(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    (ws / "f.py").write_text("hello\n", encoding="utf-8")
    (outside / "ext.py").write_text("hello\n", encoding="utf-8")
    tool = EditFileTool(workspace_root=ws)

    with pytest.raises(PermissionError):
        await tool.invoke({"path": str(outside / "ext.py"), "old_string": "hello", "new_string": "x"})
    with pytest.raises(FileNotFoundError):
        await tool.invoke({"path": "missing.py", "old_string": "a", "new_string": "b"})

    empty_res = await tool.invoke({"path": "f.py", "old_string": "", "new_string": "x"})
    assert empty_res.is_error and empty_res.error_type == "validation_error"

    miss_res = await tool.invoke({"path": "f.py", "old_string": "nope", "new_string": "x"})
    assert miss_res.is_error and miss_res.error_type == "validation_error"


# ── read_file 分页与行号 ───────────────────────────────────────────────────────


# 功能：验证 read_file 支持 start_line/end_line 分页与行号前缀，并拒绝倒置行范围
# 设计：写入 5 行文件，读取 2-4 行断言仅含 2/3/4 行与剩余提示；测试 end_line < start_line 返回 validation_error
async def test_read_file_pagination_and_line_numbers(tmp_path: Path) -> None:
    f = tmp_path / "lines.txt"
    f.write_text("L1\nL2\nL3\nL4\nL5\n", encoding="utf-8")
    tool = ReadFileTool(workspace_root=tmp_path)

    res = await tool.invoke({"path": "lines.txt", "start_line": 2, "end_line": 4})
    assert not res.is_error
    assert res.content == "2: L2\n3: L3\n4: L4\n[showing lines 2-4 of 5]"

    all_num = await tool.invoke({"path": "lines.txt", "line_numbers": True})
    assert all_num.content.startswith("1: L1\n2: L2")
    assert "[showing lines" not in all_num.content

    bad = await tool.invoke({"path": "lines.txt", "start_line": 4, "end_line": 2})
    assert bad.is_error and bad.error_type == "validation_error"

    oob = await tool.invoke({"path": "lines.txt", "start_line": 99})
    assert not oob.is_error and "empty range" in oob.content


# ── grep_search ───────────────────────────────────────────────────────────────


# 功能：验证 grep_search 支持正则/大小写/include 过滤，自动跳过 .git 与二进制文件
# 设计：构造源码目录、.git 干扰文件和含 NUL 字节二进制文件，断言仅命中目标文本文件并返回 path:line 格式
async def test_grep_search_filters_and_skips_ignored_and_binary(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("def Alpha():\n    return 1\n", encoding="utf-8")
    (tmp_path / "src" / "b.md").write_text("alpha docs\n", encoding="utf-8")
    (tmp_path / "src" / "bin.dat").write_bytes(b"\x00\x01alpha\x00")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("alpha hidden\n", encoding="utf-8")

    tool = GrepSearchTool(workspace_root=tmp_path)
    res = await tool.invoke({"pattern": "alpha", "case_sensitive": False, "include": "*.py"})
    assert not res.is_error
    assert res.content == "src/a.py:1: def Alpha():"

    bad_re = await tool.invoke({"pattern": "[unclosed"})
    assert bad_re.is_error and bad_re.error_type == "validation_error"


# ── glob_files ────────────────────────────────────────────────────────────────


# 功能：验证 glob_files 支持 **/*.py 匹配（含顶层文件），跳过 .venv 与越界目录，并拦截非法模式
# 设计：创建顶层与深层 .py、.venv 干扰文件和 .md 文件，断言仅返回有效 .py 路径
async def test_glob_files_matches_recursive_and_skips_ignored(tmp_path: Path) -> None:
    (tmp_path / "top.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    (tmp_path / "pkg" / "sub" / "mod.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "note.md").write_text("", encoding="utf-8")
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "dep.py").write_text("", encoding="utf-8")

    tool = GlobFilesTool(workspace_root=tmp_path)
    res = await tool.invoke({"pattern": "**/*.py"})
    assert not res.is_error
    assert res.content.splitlines() == ["pkg/sub/mod.py", "top.py"]

    with pytest.raises(PermissionError):
        await tool.invoke({"pattern": "../**/*.py"})


# ── 权限策略与 Session 级共享 TaskManager ──────────────────────────────────────


# 功能：验证新工具的默认权限策略（edit_file 为 ASK，grep_search/glob_files 为 ALLOW 且越界强制 ASK）
# 设计：直接调用 policy.evaluate 验证工作区内与越界两种路径的决策结果
def test_new_coding_tools_permission_policies(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()

    assert evaluate("edit_file", {"path": "a.py"}, workspace_root=ws) == PermissionDecision.ASK
    assert evaluate("grep_search", {"path": "."}, workspace_root=ws) == PermissionDecision.ALLOW
    assert evaluate("glob_files", {"path": "."}, workspace_root=ws) == PermissionDecision.ALLOW
    assert (
        evaluate("grep_search", {"path": str(outside)}, workspace_root=ws)
        == PermissionDecision.ASK
    )
    assert (
        evaluate("glob_files", {"path": str(outside)}, workspace_root=ws)
        == PermissionDecision.ASK
    )


# 功能：验证 Session 模式下任务板跨多轮 run 持久化，且父/子 Agent 共享同一任务板
# 设计：第一轮通过 task_create 创建任务，第二轮通过 task_list 查询，断言能读回第一轮创建的任务
async def test_session_tasks_persist_across_turns(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = Session(
        id="sess-task-1",
        mode="chat",
        status="active",
        title="tasks",
        created_at="t",
        updated_at="t",
    )
    store.write_meta(session)

    class _Turn1Provider:
        # 初始化步骤计数
        def __init__(self) -> None:
            self._step = 0

        # 第一步创建任务，第二步结束
        async def chat(
            self,
            messages: list[dict[str, object]],
            tool_schemas: list[dict[str, object]],
            bus: EventBus,
            run_id: str,
            *,
            step: int = 0,
            system: str | None = None,
        ) -> LlmResponse:
            self._step += 1
            if self._step == 1:
                return LlmResponse(
                    stop_reason="tool_use",
                    tool_calls=[
                        ToolCallBlock(
                            id="tc-create",
                            name="task_create",
                            input={"subject": "Implement edit_file"},
                        )
                    ],
                )
            return LlmResponse(stop_reason="end_turn", text="created")

    seen_task_list: list[str] = []

    class _Turn2Provider:
        # 初始化步骤计数
        def __init__(self) -> None:
            self._step = 0

        # 第一步调 task_list，第二步记录工具输出并结束
        async def chat(
            self,
            messages: list[dict[str, object]],
            tool_schemas: list[dict[str, object]],
            bus: EventBus,
            run_id: str,
            *,
            step: int = 0,
            system: str | None = None,
        ) -> LlmResponse:
            self._step += 1
            if self._step == 1:
                return LlmResponse(
                    stop_reason="tool_use",
                    tool_calls=[ToolCallBlock(id="tc-list", name="task_list", input={})],
                )
            seen_task_list.append(str(messages[-1]["content"]))
            return LlmResponse(stop_reason="end_turn", text="listed")

    cfg = KamaConfig()
    store.append_message(session.id, "user", "create task")
    await AgentRunner(cfg, provider=_Turn1Provider(), runs_dir=tmp_path / "runs").run_and_capture(
        "create task", run_id="r1", session=session, store=store
    )

    store.append_message(session.id, "user", "list tasks")
    await AgentRunner(cfg, provider=_Turn2Provider(), runs_dir=tmp_path / "runs").run_and_capture(
        "list tasks", run_id="r2", session=session, store=store
    )

    assert seen_task_list and "Implement edit_file" in seen_task_list[0]
    assert (store.session_dir(session.id) / ".tasks" / "task_1.json").exists()


# 功能：验证 edit_file 在 Windows/POSIX 上严格保留原文件 LF 和 CRLF 行尾，并预检超大文件
# 设计：分别用 write_bytes 写入 LF 与 CRLF 文件，编辑后用 read_bytes 校验行尾不被改写，并测 >1MB 拦截
async def test_edit_file_preserves_line_endings_and_rejects_oversize(tmp_path: Path) -> None:
    tool = EditFileTool(workspace_root=tmp_path)
    lf_file = tmp_path / "unix.py"
    lf_file.write_bytes(b"line1\nline2\nline3\n")
    res_lf = await tool.invoke({"path": "unix.py", "old_string": "line2\n", "new_string": ""})
    assert not res_lf.is_error
    assert lf_file.read_bytes() == b"line1\nline3\n"

    crlf_file = tmp_path / "win.py"
    crlf_file.write_bytes(b"a = 1\r\nb = 2\r\n")
    res_crlf = await tool.invoke({"path": "win.py", "old_string": "b = 2", "new_string": "b = 9"})
    assert not res_crlf.is_error
    assert crlf_file.read_bytes() == b"a = 1\r\nb = 9\r\n"

    big_file = tmp_path / "big.txt"
    big_file.write_bytes(b"a" * (1 * 1024 * 1024 + 10))
    res_big = await tool.invoke({"path": "big.txt", "old_string": "a", "new_string": "b"})
    assert res_big.is_error and res_big.error_type == "validation_error"


# 功能：验证 glob_files 正确支持 src/**/test_*.py（0/1/2 层）、点文件模式（.env/.kama/*.toml）与全路径锚定
# 设计：构造 0/1/2 层测试文件、干扰目录 other/src 与点文件，断言每种模式精确命中无漏报误报
async def test_glob_files_multilevel_dotfiles_and_anchored(tmp_path: Path) -> None:
    (tmp_path / "src" / "a" / "b").mkdir(parents=True)
    (tmp_path / "other" / "src").mkdir(parents=True)
    (tmp_path / ".kama").mkdir()
    (tmp_path / "src" / "test_root.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "a" / "test_one.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "a" / "b" / "test_two.py").write_text("", encoding="utf-8")
    (tmp_path / "other" / "src" / "test_other.py").write_text("", encoding="utf-8")
    (tmp_path / ".env").write_text("X=1\n", encoding="utf-8")
    (tmp_path / ".kama" / "config.toml").write_text("", encoding="utf-8")

    tool = GlobFilesTool(workspace_root=tmp_path)

    r_deep = await tool.invoke({"pattern": "src/**/test_*.py"})
    assert r_deep.content.splitlines() == [
        "src/a/b/test_two.py",
        "src/a/test_one.py",
        "src/test_root.py",
    ]

    r_anchored = await tool.invoke({"pattern": "src/*.py"})
    assert r_anchored.content.splitlines() == ["src/test_root.py"]

    r_env = await tool.invoke({"pattern": ".env"})
    assert r_env.content.splitlines() == [".env"]

    r_dotdir = await tool.invoke({"pattern": ".kama/*.toml"})
    assert r_dotdir.content.splitlines() == [".kama/config.toml"]


# 功能：验证 grep_search 与 glob_files 遇到工作区内部目录环时不死循环、迅速正常返回
# 设计：在 workspace/sub/loop 建指向 workspace 的目录联接（Windows 用 mklink /J，其余用 symlink 或 monkeypatch），断言快速完成
async def test_grep_and_glob_handle_intra_workspace_dir_cycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    import sys

    ws = tmp_path / "ws"
    sub = ws / "sub"
    sub.mkdir(parents=True)
    (ws / "hello.py").write_text("needle = 1\n", encoding="utf-8")
    loop_link = sub / "loop"

    created_real = False
    if sys.platform == "win32":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(loop_link), str(ws)],
            capture_output=True,
            check=False,
        )
        created_real = proc.returncode == 0 and loop_link.exists()
    else:
        try:
            loop_link.symlink_to(ws)
            created_real = True
        except OSError:
            created_real = False

    if not created_real:
        loop_link.mkdir()
        (loop_link / "nested.py").write_text("needle = 2\n", encoding="utf-8")
        orig_resolve = Path.resolve

        # 模拟工作区内目录环解析回根目录
        def _cycle_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "loop":
                return orig_resolve(ws, strict=strict)
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _cycle_resolve)

    glob_res = await GlobFilesTool(workspace_root=ws).invoke({"pattern": "**/*.py"})
    grep_res = await GrepSearchTool(workspace_root=ws).invoke({"pattern": "needle"})
    assert glob_res.content.splitlines() == ["hello.py"]
    assert grep_res.content.splitlines() == ["hello.py:1: needle = 1"]


# 功能：验证多实例 TaskManager 并发创建任务不发生 ID 覆盖冲突，且 SpawnAgentTool 共享父 TaskManager
# 设计：同一 .tasks 目录构造两个 TaskManager 实例分别创建任务，断言 ID 严格递增无覆盖；再通过 SpawnAgentTool 验证子 Agent 创建的任务对父级可见
async def test_task_manager_multi_instance_no_id_collision_and_subagent_shares_board(
    tmp_path: Path,
) -> None:
    from kama_claude.core.subagent.registry import BackgroundTaskRegistry
    from kama_claude.core.subagent.tool import SpawnAgentTool
    from kama_claude.core.task.manager import TaskManager

    tasks_dir = tmp_path / ".tasks"
    tm1 = TaskManager(tasks_dir)
    tm2 = TaskManager(tasks_dir)
    t1 = tm1.create("任务一（中文）")
    t2 = tm2.create("background task")
    t3 = tm1.create("turn2 parent task")
    assert [t1.id, t2.id, t3.id] == [1, 2, 3]
    assert len(tm1.list_all()) == 3

    class _ChildTaskProvider:
        # 初始化步骤计数
        def __init__(self) -> None:
            self._step = 0

        # 子 agent 第一步调 task_create，第二步结束
        async def chat(
            self,
            messages: list[dict[str, object]],
            tool_schemas: list[dict[str, object]],
            bus: EventBus,
            run_id: str,
            *,
            step: int = 0,
            system: str | None = None,
        ) -> LlmResponse:
            self._step += 1
            if self._step == 1:
                return LlmResponse(
                    stop_reason="tool_use",
                    tool_calls=[
                        ToolCallBlock(
                            id="sub-tc",
                            name="task_create",
                            input={"subject": "from child subagent"},
                        )
                    ],
                )
            return LlmResponse(stop_reason="end_turn", text="child done")

    spawn = SpawnAgentTool(
        provider=_ChildTaskProvider(),  # type: ignore[arg-type]
        parent_bus=EventBus(),
        parent_run_id="r-parent",
        permission_manager=None,
        max_steps=4,
        task_registry=BackgroundTaskRegistry(),
        runs_dir=tmp_path / "runs",
        session_id="sess-shared",
        task_manager=tm1,
    )
    res = await spawn.invoke({"description": "create sub task", "prompt": "add task"})
    assert not res.is_error
    subjects = [t.subject for t in tm1.list_all()]
    assert "from child subagent" in subjects
