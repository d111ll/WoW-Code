from __future__ import annotations

from pathlib import Path

import pytest
from rich.markdown import Markdown
from textual.widget import Widget

from kama_claude.tui.app import (
    KamaTuiApp,
    LLMStreamBlock,
    ToolCallBlock,
    _param_summary,
    _preview,
)


# 功能：验证 _preview 超出长度时截断并追加省略号
# 设计：不依赖任何 TUI 组件，纯函数测试
def test_preview_truncates() -> None:
    assert _preview("abcde", 3) == "abc…"
    assert _preview("ab", 5) == "ab"


# 功能：验证工具参数摘要优先展示工具最关键字段
# 设计：覆盖 read_file/bash/note_save 三类常见工具，避免工具块摘要退化成整段 JSON
def test_param_summary_prefers_key_fields() -> None:
    assert _param_summary("read_file", {"path": "README.md"}) == "path='README.md'"
    assert _param_summary("bash", {"command": "echo hi", "timeout": 1}) == "command='echo hi'"
    assert _param_summary("note_save", {"content": "Python 3.12"}) == "content='Python 3.12'"


# 功能：验证 llm.token 事件累积到 LLMStreamBlock，不连续 token 各自新开一块
# 设计：monkey-patch _append 收集追加的 widgets，断言 token 追加到同一块；
#       发送非 token 事件后新 block 被重置，下一个 token 开启新块
def test_llm_tokens_accumulate_in_block() -> None:
    app = KamaTuiApp("127.0.0.1", 9999)
    appended: list[Widget] = []
    app._append = lambda w: appended.append(w)  # type: ignore[method-assign]

    app._handle_event({"type": "llm.token", "token": "Hello", "run_id": "r", "ts": "t"})
    app._handle_event({"type": "llm.token", "token": " world", "run_id": "r", "ts": "t"})

    assert len(appended) == 1  # same block reused
    assert isinstance(appended[0], LLMStreamBlock)
    assert appended[0]._text == "Hello world"  # type: ignore[attr-defined]


# 功能：验证 LLMStreamBlock 结束时会把累积文本渲染为 Rich Markdown
# 设计：直接调用 finalize_markdown，断言 renderable 类型，覆盖 Markdown polish 的核心行为
def test_llm_block_finalize_renders_markdown() -> None:
    block = LLMStreamBlock()
    block.append_token("## Title\n\n- one\n\n```python\nprint('hi')\n```")
    block.finalize_markdown()
    assert isinstance(block.content, Markdown)


# 功能：验证非 token 事件后 _current_llm 被重置，下一个 token 开启新块
# 设计：插入 step.started 中断流，验证之前的 block 被 finalize，之后的 llm.token 创建新 LLMStreamBlock
def test_llm_block_resets_after_non_token_event() -> None:
    app = KamaTuiApp("127.0.0.1", 9999)
    appended: list[Widget] = []
    app._append = lambda w: appended.append(w)  # type: ignore[method-assign]

    app._handle_event({"type": "llm.token", "token": "A", "run_id": "r", "ts": "t"})
    app._handle_event({"type": "step.started", "run_id": "r", "step": 2, "ts": "t"})
    app._handle_event({"type": "llm.token", "token": "B", "run_id": "r", "ts": "t"})

    llm_blocks = [w for w in appended if isinstance(w, LLMStreamBlock)]
    assert len(llm_blocks) == 2
    assert llm_blocks[0]._finalized  # type: ignore[attr-defined]


# 功能：验证 run.started 事件追加 Static widget 且包含 run_id 和 goal
# 设计：monkey-patch _append，断言追加的 widget 的 renderable 包含关键字段
def test_run_started_appends_widget_with_content() -> None:
    app = KamaTuiApp("127.0.0.1", 9999)
    appended: list[Widget] = []
    app._append = lambda w: appended.append(w)  # type: ignore[method-assign]

    app._handle_event({
        "type": "run.started", "run_id": "run-abc", "goal": "do the thing", "ts": "t"
    })

    assert len(appended) == 1
    rendered = appended[0].content
    assert "run-abc" in rendered
    assert "do the thing" in rendered


# 功能：验证 run.finished success 追加包含 "completed" 的 widget
# 设计：monkey-patch _append，检查 rendered 内容包含 completed 和 green
def test_run_finished_success_shows_completed() -> None:
    app = KamaTuiApp("127.0.0.1", 9999)
    appended: list[Widget] = []
    app._append = lambda w: appended.append(w)  # type: ignore[method-assign]

    app._handle_event({
        "type": "run.finished", "run_id": "r", "status": "success", "steps": 3, "ts": "t"
    })

    rendered = appended[0].content
    assert "completed" in rendered
    assert "green" in rendered


# 功能：验证 run.finished failed 追加包含 "failed" 和 red 的 widget
# 设计：与 success 对称，检查颜色标记差异
def test_run_finished_failed_shows_red() -> None:
    app = KamaTuiApp("127.0.0.1", 9999)
    appended: list[Widget] = []
    app._append = lambda w: appended.append(w)  # type: ignore[method-assign]

    app._handle_event({
        "type": "run.finished", "run_id": "r", "status": "failed",
        "steps": 1, "reason": "llm_error", "ts": "t"
    })

    rendered = appended[0].content
    assert "failed" in rendered
    assert "red" in rendered


# 功能：验证 tool.call_started 追加 ToolCallBlock，call_finished 更新其结果
# 设计：直接调用 _handle_event 两次，通过 _pending_tool_blocks 验证状态流转
def test_tool_call_started_and_finished() -> None:
    app = KamaTuiApp("127.0.0.1", 9999)
    appended: list[Widget] = []
    app._append = lambda w: appended.append(w)  # type: ignore[method-assign]

    app._handle_event({
        "type": "tool.call_started",
        "tool_use_id": "uid-1",
        "tool_name": "bash",
        "params": {"command": "echo hi"},
        "run_id": "r", "ts": "t",
    })
    assert "uid-1" in app._pending_tool_blocks  # type: ignore[attr-defined]

    app._handle_event({
        "type": "tool.call_finished",
        "tool_use_id": "uid-1",
        "tool_name": "bash",
        "elapsed_ms": 42,
        "output": "hi",
        "run_id": "r", "ts": "t",
    })
    assert "uid-1" not in app._pending_tool_blocks  # type: ignore[attr-defined]
    block = appended[0]
    assert isinstance(block, ToolCallBlock)
    assert block._finished  # type: ignore[attr-defined]
    assert block._output == "hi"  # type: ignore[attr-defined]


# 功能：验证 note_save 成功完成时工具块摘要显示 remembered
# 设计：直接操作 ToolCallBlock，覆盖 note_save 的特殊低噪声展示策略
def test_note_save_tool_block_shows_remembered() -> None:
    block = ToolCallBlock("note_save", {"content": "Python 3.12"})
    block.set_result("saved", 3)
    assert "remembered" in block._summary()  # type: ignore[attr-defined]


# 功能：验证提交用户输入时会追加 user turn，并进入 busy 状态
# 设计：用 fake client 替代 SocketClient，直接调用 on_chat_text_area_submitted，
#       覆盖 TextArea 清空内容 + 设置 busy 占位符的核心状态迁移
async def test_input_submit_appends_user_turn_and_disables_prompt() -> None:
    class _FakeArea:
        def __init__(self) -> None:
            self.disabled = False
            self.border_title = ""
            self.text = "hello"

    class _FakeEvent:
        def __init__(self, area: _FakeArea) -> None:
            self.value = area.text
            self.text_area = area

    class _FakeClient:
        async def send_command(self, method: str, params: dict) -> dict:
            return {"run_id": "run-1"}

    app = KamaTuiApp("127.0.0.1", 9999)
    appended: list[Widget] = []
    app._append = lambda w: appended.append(w)  # type: ignore[method-assign]
    app._update_header = lambda state: None  # type: ignore[method-assign]
    app._client = _FakeClient()  # type: ignore[assignment]
    app._session_id = "sess-1"

    area = _FakeArea()
    event = _FakeEvent(area)
    await app.on_chat_text_area_submitted(event)  # type: ignore[arg-type]

    assert app._busy  # type: ignore[attr-defined]
    assert area.disabled
    assert area.text == ""
    assert "agent is working" in area.border_title.lower()
    assert appended[0].content == "[bold]>[/bold] hello"


# 功能：验证未知事件类型不抛异常也不追加任何 widget
# 设计：发送 type 为 unknown 的事件，断言 appended 为空
def test_unknown_event_silently_ignored() -> None:
    app = KamaTuiApp("127.0.0.1", 9999)
    appended: list[Widget] = []
    app._append = lambda w: appended.append(w)  # type: ignore[method-assign]

    app._handle_event({"type": "some.unknown.type", "run_id": "r", "ts": "t"})
    assert appended == []


# 功能：验证用户输入及工具摘要中的方括号被 Rich 转义，防止 markup 注入或崩溃
# 设计：提交含 "[red]bad[/red]" 的内容及工具输出，检查生成的 Static 文本已转义方括号
async def test_tui_escapes_rich_markup_in_user_and_tool_text() -> None:
    class _FakeArea:
        # 初始化模拟输入框状态
        def __init__(self) -> None:
            self.disabled = False
            self.read_only = False
            self.border_title = ""
            self.text = "check [red]x[/red]"

    class _FakeEvent:
        # 初始化模拟提交事件
        def __init__(self, area: _FakeArea) -> None:
            self.value = area.text
            self.text_area = area

    class _FakeClient:
        # 模拟发送命令成功
        async def send_command(self, method: str, params: dict) -> dict:
            return {"run_id": "r1"}

    app = KamaTuiApp("127.0.0.1", 9999)
    appended: list[Widget] = []
    app._append = lambda w: appended.append(w)  # type: ignore[method-assign]
    app._update_header = lambda state: None  # type: ignore[method-assign]
    app._client = _FakeClient()  # type: ignore[assignment]
    app._session_id = "s1"

    await app.on_chat_text_area_submitted(_FakeEvent(_FakeArea()))  # type: ignore[arg-type]
    assert "\\[red]" in str(appended[0].content)

    tc = ToolCallBlock("bash", {"command": "echo [bold]hi[/bold]"})
    assert "\\[bold]" in tc._summary()


# 功能：验证不同 run_id 的并发 llm.token 不会混入同一个 LLMStreamBlock
# 设计：交替发送 parent 与 child run_id 的 token，断言创建独立块并自动 finalize 前一块
def test_llm_tokens_separated_by_run_id() -> None:
    app = KamaTuiApp("127.0.0.1", 9999)
    appended: list[Widget] = []
    app._append = lambda w: appended.append(w)  # type: ignore[method-assign]

    app._handle_event({"type": "llm.token", "token": "P1", "run_id": "parent", "ts": "t"})
    app._handle_event({"type": "llm.token", "token": "C1", "run_id": "child", "ts": "t"})
    app._handle_event({"type": "llm.token", "token": "C2", "run_id": "child", "ts": "t"})

    blocks = [w for w in appended if isinstance(w, LLMStreamBlock)]
    assert len(blocks) == 2
    assert blocks[0]._text == "P1"  # type: ignore[attr-defined]
    assert blocks[0]._finalized  # type: ignore[attr-defined]
    assert blocks[1]._text == "C1C2"  # type: ignore[attr-defined]


# 功能：验证多个并发权限请求按 FIFO 排队，一次仅挂载一个 PermissionSelect，且 busy 期间审批后不提前解锁输入框
# 设计：连续发送两个 permission.requested，断言仅挂载第一个选择框；第一个决策后自动挂载第二个且输入框在 busy=True 时保持禁用
async def test_concurrent_permissions_queued_and_respect_busy() -> None:
    from kama_claude.tui.app import PermissionSelect

    class _FakePrompt:
        # 初始化模拟输入框状态
        def __init__(self) -> None:
            self.disabled = True
            self.read_only = False
            self.border_title = "agent is working..."
            self.focused = False

        # 记录 focus 调用
        def focus(self) -> None:
            self.focused = True

    class _FakeClient:
        # 初始化记录发送命令列表
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        # 记录权限回复调用
        async def send_command(self, method: str, params: dict) -> dict:
            self.calls.append((method, params))
            return {"ok": True}

    app = KamaTuiApp("127.0.0.1", 9999)
    mounted: list[PermissionSelect] = []
    fake_prompt = _FakePrompt()
    fake_client = _FakeClient()
    app._append = lambda w: None  # type: ignore[method-assign]
    app._mount_permission_select = lambda s: mounted.append(s)  # type: ignore[method-assign]
    app._prompt = lambda: fake_prompt  # type: ignore[method-assign,return-value]
    app._client = fake_client  # type: ignore[assignment]
    app._busy = True

    app._handle_event({
        "type": "permission.requested",
        "tool_use_id": "p1",
        "tool_name": "bash",
        "param_preview": "command='ls'",
        "run_id": "r1",
        "ts": "t",
    })
    app._handle_event({
        "type": "permission.requested",
        "tool_use_id": "p2",
        "tool_name": "write_file",
        "param_preview": "path='a.py'",
        "run_id": "r2",
        "ts": "t",
    })
    assert len(mounted) == 1
    assert mounted[0]._tool_use_id == "p1"

    mounted[0].remove = lambda: None  # type: ignore[method-assign,assignment]
    await app.on_permission_select_decided(PermissionSelect.Decided(mounted[0], "p1", "allow_once"))
    assert len(mounted) == 2
    assert mounted[1]._tool_use_id == "p2"

    mounted[1].remove = lambda: None  # type: ignore[method-assign,assignment]
    await app.on_permission_select_decided(PermissionSelect.Decided(mounted[1], "p2", "allow_once"))
    # agent 仍在 busy 状态，审批完毕后输入框仍应保持禁用
    assert fake_prompt.disabled is True
    assert "working" in fake_prompt.border_title.lower()


# 功能：验证 /compact <focus> 将焦点参数正确透传给 session.compact，且进度条对 >100% 钳制在 20 格内
# 设计：提交 "/compact auth logic" 并检查 worker 捕获参数；同时检查 _render_ctx_bar(1.5) 方块数量不超过 20
async def test_compact_with_focus_and_ctx_bar_clamped() -> None:
    class _FakeArea:
        # 初始化模拟输入框
        def __init__(self) -> None:
            self.text = "/compact auth logic"

    class _FakeEvent:
        # 初始化模拟提交事件
        def __init__(self, area: _FakeArea) -> None:
            self.value = area.text
            self.text_area = area

    class _FakeClient:
        # 初始化命令记录
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        # 模拟返回压缩结果
        async def send_command(self, method: str, params: dict) -> dict:
            self.calls.append((method, params))
            return {"summary_tokens": 50, "saved_tokens": 500}

    app = KamaTuiApp("127.0.0.1", 9999)
    client = _FakeClient()
    app._client = client  # type: ignore[assignment]
    app._session_id = "s1"
    app._append = lambda w: None  # type: ignore[method-assign]

    scheduled = []

    # 截获协程用于同步执行断言
    def _capture_worker(coro: object, **kwargs: object) -> None:
        scheduled.append(coro)

    app.run_worker = _capture_worker  # type: ignore[method-assign]
    await app.on_chat_text_area_submitted(_FakeEvent(_FakeArea()))  # type: ignore[arg-type]
    assert len(scheduled) == 1
    await scheduled[0]
    assert client.calls == [("session.compact", {"session_id": "s1", "focus": "auth logic"})]

    bar = app._render_ctx_bar(1.5)
    assert bar.count("█") == 20
    assert bar.count("░") == 0


# 功能：验证 LLMStreamBlock 流式输出含非法 Rich 闭合标签（如 [/invalid]）时不抛 MarkupError 且正常渲染
# 设计：追加含 [red] 和 [/invalid] 的 token 后调用 render()，断言不抛 MarkupError 且原文完整保留供 finalize_markdown
def test_llm_stream_block_handles_brackets_without_markup_error() -> None:
    block = LLMStreamBlock()
    block.append_token("code: arr[0] and [/invalid] and [red]open")
    rendered = block.render()
    assert "[/invalid]" in str(rendered)
    block.finalize_markdown()
    assert isinstance(block.content, Markdown)


# 功能：验证 on_permission_select_decided 在 await send_command 窗口期新到权限请求不会双挂载或孤立控件
# 设计：tu-1 活跃、tu-2 排队，在 send_command 挂起期间注入 tu-3，断言仅挂载 tu-2 且 tu-3 留在队列等待，无双挂载
async def test_permission_decided_await_window_no_double_mount() -> None:
    import asyncio

    from kama_claude.tui.app import PermissionSelect

    app = KamaTuiApp("127.0.0.1", 9999)
    mounted: list[PermissionSelect] = []
    app._append = lambda w: None  # type: ignore[method-assign]
    app._mount_permission_select = lambda s: mounted.append(s)  # type: ignore[method-assign]
    app._busy = True

    class _SlowClient:
        # 在 send_command 挂起期间注入第三个权限请求模拟竞态
        async def send_command(self, method: str, params: dict) -> dict:
            await asyncio.sleep(0)
            app._handle_event({
                "type": "permission.requested",
                "tool_use_id": "tu-3",
                "tool_name": "bash",
                "param_preview": "command='echo 3'",
                "run_id": "r3",
                "ts": "t",
            })
            return {"ok": True}

    app._client = _SlowClient()  # type: ignore[assignment]
    for tid in ("tu-1", "tu-2"):
        app._handle_event({
            "type": "permission.requested",
            "tool_use_id": tid,
            "tool_name": "bash",
            "param_preview": f"command='{tid}'",
            "run_id": tid,
            "ts": "t",
        })
    assert [m._tool_use_id for m in mounted] == ["tu-1"]

    mounted[0].remove = lambda: None  # type: ignore[method-assign,assignment]
    await app.on_permission_select_decided(PermissionSelect.Decided(mounted[0], "tu-1", "allow_once"))

    assert [m._tool_use_id for m in mounted] == ["tu-1", "tu-2"]
    assert app._active_permission_select is mounted[1]
    assert app._permission_queue == ["tu-3"]


# 功能：验证 TUI 的 Esc 中断、/sessions 与 /resume 命令正确发送对应 IPC 并更新 session 状态
# 设计：使用 stub client 拦截命令，验证 action_cancel_run、/sessions、/resume 的命令参数与状态迁移
async def test_tui_cancel_sessions_and_resume_commands() -> None:
    class _FakeArea:
        # 初始化模拟输入框
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeEvent:
        # 初始化模拟提交事件
        def __init__(self, area: _FakeArea) -> None:
            self.value = area.text
            self.text_area = area

    class _FakeClient:
        # 初始化命令记录
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        # 模拟响应 run.cancel / session.list / session.resume
        async def send_command(self, method: str, params: dict) -> dict:
            self.calls.append((method, params))
            if method == "run.cancel":
                return {"cancelled": True, "run_id": "r-1"}
            if method == "session.list":
                return {
                    "sessions": [
                        {"session_id": "sess-old", "status": "waiting_for_input", "title": "old"}
                    ]
                }
            if method == "session.resume":
                return {
                    "session_id": params["session_id"],
                    "status": "waiting_for_input",
                    "title": "old",
                    "message_count": 4,
                }
            return {}

    app = KamaTuiApp("127.0.0.1", 9999)
    client = _FakeClient()
    app._client = client  # type: ignore[assignment]
    app._session_id = "sess-cur"
    app._append = lambda w: None  # type: ignore[method-assign]
    app._update_header = lambda state: None  # type: ignore[method-assign]
    scheduled: list[object] = []

    # 收集 worker 协程以同步驱动
    def _capture_worker(coro: object, **kwargs: object) -> None:
        scheduled.append(coro)

    app.run_worker = _capture_worker  # type: ignore[method-assign]

    # busy=True 时 Esc 触发 run.cancel
    app._busy = True
    app.action_cancel_run()
    assert len(scheduled) == 1
    await scheduled.pop()  # type: ignore[misc]
    assert client.calls[-1] == ("run.cancel", {"session_id": "sess-cur"})

    # 空闲时 /sessions 和 /resume
    app._busy = False
    await app.on_chat_text_area_submitted(_FakeEvent(_FakeArea("/sessions")))  # type: ignore[arg-type]
    await scheduled.pop()  # type: ignore[misc]
    assert client.calls[-1] == ("session.list", {"include_closed": True})

    await app.on_chat_text_area_submitted(
        _FakeEvent(_FakeArea("/resume sess-old"))  # type: ignore[arg-type]
    )
    await scheduled.pop()  # type: ignore[misc]
    assert client.calls[-1] == ("session.resume", {"session_id": "sess-old"})
    assert app._session_id == "sess-old"
    assert app._last_session_id == "sess-old"


# 功能：验证权限弹框打开期间收到取消结束与 waiting_for_input 事件后，审批框被清除且输入框解锁
# 设计：依次发送 permission.requested → run.finished(cancelled) → session.waiting_for_input，断言无残留控件且 prompt 可用
def test_permission_dialog_cleared_and_prompt_unlocked_on_cancel() -> None:
    from kama_claude.tui.app import PermissionSelect

    class _FakePrompt:
        # 初始化输入框禁用状态
        def __init__(self) -> None:
            self.disabled = True
            self.read_only = False
            self.border_title = ""
            self.focused = False

        # 记录获得焦点
        def focus(self) -> None:
            self.focused = True

    app = KamaTuiApp("127.0.0.1", 9999)
    mounted: list[PermissionSelect] = []
    removed: list[str] = []
    fake_prompt = _FakePrompt()
    app._append = lambda w: None  # type: ignore[method-assign]
    app._update_header = lambda state: None  # type: ignore[method-assign]
    app._prompt = lambda: fake_prompt  # type: ignore[method-assign,return-value]

    # 捕获挂载并打桩 remove 方法记录移除
    def _mount(s: PermissionSelect) -> None:
        s.remove = lambda tid=s._tool_use_id: removed.append(tid)  # type: ignore[method-assign,assignment,misc]
        mounted.append(s)

    app._mount_permission_select = _mount  # type: ignore[method-assign]
    app._busy = True

    app._handle_event({
        "type": "permission.requested",
        "tool_use_id": "tu-hang",
        "tool_name": "bash",
        "param_preview": "command='ls'",
        "run_id": "r1",
        "ts": "t",
    })
    assert app._active_permission_select is not None
    app._handle_event({
        "type": "run.finished",
        "run_id": "r1",
        "status": "failed",
        "reason": "cancelled",
        "steps": 1,
        "ts": "t",
    })
    app._handle_event({
        "type": "session.waiting_for_input",
        "session_id": "s1",
        "last_run_id": "r1",
        "ts": "t",
    })

    assert removed == ["tu-hang"]
    assert app._active_permission_select is None
    assert app._pending_permission_blocks == {}
    assert fake_prompt.disabled is False
    assert fake_prompt.focused is True


# 功能：验证 TUI 的 /checkpoints 与 /rewind 斜杠命令及 checkpoint.rewound 事件渲染
# 设计：stub client 捕获命令参数，分别测试 /checkpoints、/rewind last code 与非法 mode 拦截，并验证事件渲染
async def test_tui_checkpoints_and_rewind_commands() -> None:
    class _FakeArea:
        # 初始化模拟输入框
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeEvent:
        # 初始化模拟提交事件
        def __init__(self, area: _FakeArea) -> None:
            self.value = area.text
            self.text_area = area

    class _FakeClient:
        # 初始化命令记录
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        # 模拟响应 checkpoint.list / checkpoint.rewind
        async def send_command(self, method: str, params: dict) -> dict:
            self.calls.append((method, params))
            if method == "checkpoint.list":
                return {
                    "checkpoints": [
                        {"checkpoint_id": "cp-0001", "file_count": 2, "label": "edit app"}
                    ]
                }
            return {
                "checkpoint_id": params["checkpoint_id"],
                "mode": params["mode"],
                "restored_files": ["a.py"],
                "deleted_files": [],
                "conversation_restored": params["mode"] != "code",
            }

    app = KamaTuiApp("127.0.0.1", 9999)
    client = _FakeClient()
    appended: list[Widget] = []
    app._client = client  # type: ignore[assignment]
    app._session_id = "s1"
    app._append = lambda w: appended.append(w)  # type: ignore[method-assign]
    scheduled: list[object] = []

    # 收集 worker 协程以同步驱动
    def _capture_worker(coro: object, **kwargs: object) -> None:
        scheduled.append(coro)

    app.run_worker = _capture_worker  # type: ignore[method-assign]

    await app.on_chat_text_area_submitted(_FakeEvent(_FakeArea("/checkpoints")))  # type: ignore[arg-type]
    await scheduled.pop()  # type: ignore[misc]
    assert client.calls[-1] == ("checkpoint.list", {"session_id": "s1"})

    await app.on_chat_text_area_submitted(_FakeEvent(_FakeArea("/rewind last code")))  # type: ignore[arg-type]
    await scheduled.pop()  # type: ignore[misc]
    assert client.calls[-1] == (
        "checkpoint.rewind",
        {"session_id": "s1", "checkpoint_id": "last", "mode": "code"},
    )

    # 非法 mode 应被前端拦截不发 RPC
    count_before = len(client.calls)
    await app.on_chat_text_area_submitted(_FakeEvent(_FakeArea("/rewind last badmode")))  # type: ignore[arg-type]
    await scheduled.pop()  # type: ignore[misc]
    assert len(client.calls) == count_before

    app._last_context_pct = 0.75
    app._handle_event({
        "type": "checkpoint.rewound",
        "session_id": "s1",
        "checkpoint_id": "cp-0001",
        "mode": "both",
        "restored_files": ["a.py"],
        "deleted_files": ["b.py"],
        "conversation_restored": True,
        "ts": "t",
    })
    assert app._last_context_pct == 0.0
    assert "Rewound to cp-0001" in str(appended[-1].content)


# 功能：验证 edit_file 与 write_file 权限审批在待审批态展示安全转义的着色 diff，并在决策后折叠回单行
# 设计：分别测试 edit_file 替换、write_file 覆盖已有文件/新建文件/越界路径与超长截断，断言 Rich 转义、越界不读盘及折叠行为
def test_permission_diff_preview_and_collapse(tmp_path: Path) -> None:
    from kama_claude.tui._helpers import build_permission_diff_preview
    from kama_claude.tui.app import PermissionBlock

    existing = tmp_path / "demo.py"
    existing.write_text("x = 1\ny = 2\n", encoding="utf-8")

    # 1. edit_file 着色 diff 与方括号转义
    edit_diff = build_permission_diff_preview(
        "edit_file",
        {
            "path": "demo.py",
            "old_string": "arr[0] = '[red]old[/red]'",
            "new_string": "arr[0] = '[green]new[/green]'",
        },
        workspace_root=tmp_path,
    )
    assert "\\[red]old\\[/red]" in edit_diff
    assert "\\[green]new\\[/green]" in edit_diff
    assert "[red]-arr[0]" in edit_diff
    assert "[green]+arr[0]" in edit_diff

    # 2. write_file 覆盖已有工作区文件展示真实 unified diff
    overwrite_diff = build_permission_diff_preview(
        "write_file",
        {"path": "demo.py", "content": "x = 1\ny = 99\n"},
        workspace_root=tmp_path,
    )
    assert "[red]-y = 2[/red]" in overwrite_diff
    assert "[green]+y = 99[/green]" in overwrite_diff

    # 3. write_file 越界路径不得读取工作区外文件且标注 outside workspace
    outside_diff = build_permission_diff_preview(
        "write_file",
        {"path": "../secret.txt", "content": "hello"},
        workspace_root=tmp_path,
    )
    assert "outside workspace" in outside_diff

    # 4. 超出 max_lines 时截断并显示省略行数
    long_content = "\n".join(f"line {i}" for i in range(40))
    truncated_diff = build_permission_diff_preview(
        "write_file",
        {"path": "new.txt", "content": long_content},
        workspace_root=tmp_path,
        max_lines=10,
    )
    assert "more diff lines" in truncated_diff

    # 5. write_file 覆盖已有二进制/超大文件应标为 overwrite existing file；空 path 不误读 ./file
    (tmp_path / "file").write_text("DO_NOT_READ\n", encoding="utf-8")
    empty_path_diff = build_permission_diff_preview(
        "write_file",
        {"path": "", "content": "fresh"},
        workspace_root=tmp_path,
    )
    assert "DO_NOT_READ" not in empty_path_diff

    bin_file = tmp_path / "data.bin"
    bin_file.write_bytes(b"\x00\x01\x02binary")
    bin_diff = build_permission_diff_preview(
        "write_file",
        {"path": "data.bin", "content": "text replacement"},
        workspace_root=tmp_path,
    )
    assert "overwrite existing file" in bin_diff
    assert "(new file)" not in bin_diff

    big_file = tmp_path / "huge.txt"
    big_file.write_text("A" * (300 * 1024), encoding="utf-8")
    big_diff = build_permission_diff_preview(
        "write_file",
        {"path": "huge.txt", "content": "small"},
        workspace_root=tmp_path,
    )
    assert "overwrite existing file" in big_diff

    # 6. 行尾反斜杠（如 Python 续行或 Windows 路径）不得破坏 Rich 闭合标签
    bs_diff = build_permission_diff_preview(
        "edit_file",
        {"path": "win.py", "old_string": "p = C:\\foo\\", "new_string": "p = C:\\bar\\"},
        workspace_root=tmp_path,
    )
    bs_block = PermissionBlock("tu-bs", "edit_file", "path='win.py'", diff_preview=bs_diff)
    bs_rendered = str(bs_block.render())
    assert "[/red]" not in bs_rendered
    assert "[/green]" not in bs_rendered
    assert "C:\\foo\\" in bs_rendered
    assert "C:\\bar\\" in bs_rendered

    # 7. PermissionBlock 待审批态包含 diff 且 Rich 渲染无 MarkupError，_resolve 后收缩为单行
    block = PermissionBlock("tu-1", "edit_file", "path='demo.py'", diff_preview=edit_diff)
    assert "[green]+" in str(block.content)
    assert "[red]old[/red]" in str(block.render())
    block._resolve("allow_once")
    resolved_text = str(block.content)
    assert "allowed (once)" in resolved_text
    assert "\n" not in resolved_text


# 功能：验证底部状态栏实时跟踪主模型、路由策略、上下文占用、缓存命中率与含子代理的累计费用，且 /resume 重置会话统计
# 设计：依次发送 llm.model_selected、主代理与子代理 llm.usage（含 nan 异常费用防护），检查 _render_status_bar 与 _reset_session_metrics
def test_tui_status_bar_tracks_model_cache_and_total_cost() -> None:
    app = KamaTuiApp("127.0.0.1", 9999)
    appended: list[Widget] = []
    app._append = lambda w: appended.append(w)  # type: ignore[method-assign]

    app._handle_event({
        "type": "llm.model_selected",
        "run_id": "main-1",
        "model": "claude-sonnet-4-6",
        "strategy": "rule_based",
        "ts": "t",
    })
    # 子代理注册与模型事件不应覆盖主模型展示，但其费用应计入总费用
    app._handle_event({
        "type": "subagent.started",
        "run_id": "sub-1",
        "parent_run_id": "main-1",
        "description": "scout",
        "ts": "t",
    })
    app._handle_event({
        "type": "llm.model_selected",
        "run_id": "sub-1",
        "model": "claude-haiku-4-5-20251001",
        "strategy": "profile",
        "ts": "t",
    })
    app._handle_event({
        "type": "llm.usage",
        "run_id": "main-1",
        "input_tokens": 200,
        "output_tokens": 50,
        "cache_read_input_tokens": 800,
        "cache_creation_input_tokens": 0,
        "context_pct": 0.25,
        "cost_usd": 0.0125,
        "ts": "t",
    })
    app._handle_event({
        "type": "llm.usage",
        "run_id": "sub-1",
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "context_pct": 0.01,
        "cost_usd": 0.0025,
        "ts": "t",
    })
    # 恶意 nan 费用应被安全忽略不污染状态栏
    app._handle_event({
        "type": "llm.usage",
        "run_id": "sub-1",
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "context_pct": 0.0,
        "cost_usd": float("nan"),
        "ts": "t",
    })

    bar = app._render_status_bar()
    assert "claude-sonnet-4-6" in bar
    assert "(rule_based)" in bar
    assert "ctx:25.0%" in bar
    assert "cache:80%" in bar
    assert "cost:$0.0150" in bar

    app._reset_session_metrics()
    reset_bar = app._render_status_bar()
    assert "cache:—" in reset_bar
    assert "cost:$0.0000" in reset_bar

    # 验证 nan/inf/负数 context_pct 与 format_cost_usd 绝不抛异常也不毒化状态栏
    from kama_claude.tui._helpers import format_cost_usd

    assert format_cost_usd(float("nan")) == "$0.0000"
    assert format_cost_usd(float("inf")) == "$0.0000"
    assert format_cost_usd(-5.0) == "$0.0000"
    for bad_pct in (float("nan"), float("inf"), float("-inf"), -0.5):
        bar_bad = app._render_ctx_bar(bad_pct)
        assert "ctx:0.0%" in bar_bad
        app._handle_event({
            "type": "llm.usage",
            "run_id": "main-1",
            "input_tokens": -5,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "context_pct": bad_pct,
            "cost_usd": bad_pct,
            "ts": "t",
        })
        assert app._last_context_pct == 0.0
        assert "ctx:0.0%" in app._render_status_bar()


# 功能：验证子代理发布 context.compacted 事件时，绝不重置主会话 TUI 状态栏的 context_pct
# 设计：先将主会话 context_pct 推至 0.65，再注册子代理并发送该子代理的 context.compacted，断言主会话进度仍为 65.0% 且输出子代理压缩提示
def test_tui_subagent_compaction_does_not_reset_parent_context_pct() -> None:
    app = KamaTuiApp("127.0.0.1", 9999)
    appended: list[Widget] = []
    app._append = lambda w: appended.append(w)  # type: ignore[method-assign]

    app._handle_event({
        "type": "llm.usage",
        "run_id": "main-1",
        "input_tokens": 130_000,
        "output_tokens": 100,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "context_pct": 0.65,
        "cost_usd": 0.01,
        "ts": "t",
    })
    app._handle_event({
        "type": "subagent.started",
        "run_id": "sub-c1",
        "parent_run_id": "main-1",
        "description": "deep research",
        "ts": "t",
    })
    app._handle_event({
        "type": "context.compacted",
        "session_id": "s1",
        "run_id": "sub-c1",
        "original_tokens": 50_000,
        "summary_tokens": 1_200,
        "ts": "t",
    })

    assert app._last_context_pct == pytest.approx(0.65)
    assert "ctx:65.0%" in app._render_status_bar()
    assert "Subagent compacted" in str(appended[-1].content)


# 功能：验证 @file 辅助函数正确提取查询（忽略邮箱）、跳过忽略目录并按相关性模糊排序，且特殊字符路径安全转义
# 设计：测试 extract_at_file_query、scan_workspace_files、fuzzy_match_files 及 FileCompleteWidget 对含方括号路径的渲染
def test_at_file_helpers_and_widget_escaping(tmp_path: Path) -> None:
    from kama_claude.tui._helpers import (
        extract_at_file_query,
        fuzzy_match_files,
        location_to_offset,
        offset_to_location,
        scan_workspace_files,
    )
    from kama_claude.tui.app import FileCompleteWidget

    # location_to_offset 与 offset_to_location 在末尾换行与空行场景下严格互逆
    for sample in ("hello\n", "a\n\nb\n", "single", ""):
        for off in range(len(sample) + 1):
            row, col = offset_to_location(sample, off)
            assert location_to_offset(sample, row, col) == off

    assert extract_at_file_query("@app") == (0, 4, "app")
    assert extract_at_file_query("open @src/app.py now", 16) == (5, 16, "src/app.py")
    # 邮箱地址中间的 @ 不应触发文件补全
    assert extract_at_file_query("mail alice@example.com") is None
    assert extract_at_file_query("check @") == (6, 7, "")

    (tmp_path / "src" / "tui").mkdir(parents=True)
    (tmp_path / "src" / "tui" / "app.py").write_text("pass", encoding="utf-8")
    (tmp_path / "src" / "router.py").write_text("pass", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("x", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("x", encoding="utf-8")

    files = scan_workspace_files(tmp_path)
    assert files == ["src/router.py", "src/tui/app.py"]
    assert fuzzy_match_files(files, "tuiapp")[0] == "src/tui/app.py"
    assert fuzzy_match_files(files, "router")[0] == "src/router.py"

    # 含 Next.js 风格动态路由方括号的路径渲染不抛 MarkupError
    widget = FileCompleteWidget(["app/[id]/page.tsx"])
    widget._redraw()
    rendered = str(widget.render())
    assert "[id]" in rendered


# 功能：在真实 Textual 无头事件循环中验证 ChatTextArea 的 ↑↓ 输入历史（含草稿保留、多行保护）与 @file 补全交互
# 设计：启动 KamaTuiApp.run_test() 禁用后台 socket worker，驱动真实按键验证历史翻页不误弹斜杠框以及 Tab 完成 @file 替换
async def test_tui_pilot_history_navigation_and_at_file_autocomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kama_claude.tui.app import ChatTextArea, FileCompleteWidget, SlashCompleteWidget

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "alpha_service.py").write_text("pass", encoding="utf-8")
    (tmp_path / "src" / "beta.py").write_text("pass", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    app = KamaTuiApp("127.0.0.1", 9999)
    # 屏蔽真实网络连接，仅测试 TUI 控件交互
    async def _noop_socket() -> None:
        return None

    app._socket_loop = _noop_socket  # type: ignore[method-assign]

    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", ChatTextArea)
        prompt.disabled = False
        prompt.focus()
        await pilot.pause()

        # 1. 验证输入历史 ↑↓ 与草稿恢复（且回忆 /compact 不弹出 SlashCompleteWidget）
        prompt.record_history("first message")
        prompt.record_history("/compact")
        prompt.record_history("/compact")  # 相邻重复应去重
        prompt.text = "unsent draft"
        prompt.move_cursor((0, 0))
        await pilot.pause()

        await pilot.press("up")
        await pilot.pause()
        assert prompt.text == "/compact"
        assert len(app.query(SlashCompleteWidget)) == 0

        await pilot.press("up")
        await pilot.pause()
        assert prompt.text == "first message"

        await pilot.press("down")
        await pilot.pause()
        assert prompt.text == "/compact"

        await pilot.press("down")
        await pilot.pause()
        assert prompt.text == "unsent draft"

        # 2. 验证多行文本第 2 行按 ↑ 只移动光标不劫持到历史
        prompt.text = "line0\nline1"
        prompt.move_cursor((1, 2))
        await pilot.pause()
        await pilot.press("up")
        await pilot.pause()
        assert prompt.text == "line0\nline1"
        assert prompt.cursor_location[0] == 0

        # 3. 验证输入 @alpha 弹出 FileCompleteWidget，按 Tab 替换为 @src/alpha_service.py 并关闭弹窗
        prompt.text = "check @alpha"
        prompt.move_cursor(prompt.document.end)
        await pilot.pause()
        assert len(app.query(FileCompleteWidget)) == 1

        await pilot.press("tab")
        await pilot.pause()
        assert prompt.text == "check @src/alpha_service.py "
        assert len(app.query(FileCompleteWidget)) == 0

        # 4. 验证在 @token 中间位置补全不会残留原后缀
        prompt.text = "fix @al_old.py now"
        prompt.move_cursor((0, 7))
        await pilot.pause()
        assert len(app.query(FileCompleteWidget)) == 1
        await pilot.press("tab")
        await pilot.pause()
        assert prompt.text == "fix @src/alpha_service.py now"
        assert len(app.query(FileCompleteWidget)) == 0

        # 5. 验证按 Esc 关闭 @file 补全弹窗
        prompt.text = "look @be"
        prompt.move_cursor(prompt.document.end)
        await pilot.pause()
        assert len(app.query(FileCompleteWidget)) == 1
        await pilot.press("escape")
        await pilot.pause()
        assert len(app.query(FileCompleteWidget)) == 0
