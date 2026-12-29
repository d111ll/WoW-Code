from __future__ import annotations

from pathlib import Path

import pytest

from kama_claude.core.bus.envelope import HandlerError
from kama_claude.core.checkpoint import CheckpointStore
from kama_claude.core.config import KamaConfig
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.types import LlmResponse, ToolCallBlock
from kama_claude.core.runner import AgentRunner
from kama_claude.core.session.manager import SessionManager
from kama_claude.core.session.store import SessionStore
from kama_claude.core.tools.builtin.edit_file import EditFileTool
from kama_claude.core.tools.builtin.write_file import WriteFileTool


# 功能：验证多轮检查点按倒序合并回滚：恢复多次修改的旧文件、删除新建文件并精准还原跨压缩的对话历史
# 设计：模拟 3 轮修改（修改同一文件两次 + 新建文件 + 中途 write_compacted 压缩 thread），回滚到 cp-0002 验证文件字节与对话完整还原
def test_checkpoint_multiturn_rewind_restores_files_deletes_created_and_survives_compaction(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    sess_dir = tmp_path / "sessions" / "s1"
    ws.mkdir()
    sess_dir.mkdir(parents=True)

    app_py = ws / "app.py"
    app_py.write_bytes(b"v1\nline2\n")
    store = SessionStore(tmp_path / "sessions")
    store.append_message("s1", "user", "turn 1")
    store.append_message("s1", "assistant", "reply 1")

    cp_store = CheckpointStore(sess_dir, "s1", workspace_root=ws)

    # Turn 2: 编辑 app.py（v1 -> v2 -> v2b）并新建 created2.py
    cp2 = cp_store.create_checkpoint("r2", "edit app and add file", message_count=2)
    store.append_message("s1", "user", "turn 2")
    cp_store.record_file_before_mutation(cp2.id, app_py)
    app_py.write_bytes(b"v2\n")
    # 同一 checkpoint 内第二次编辑不应覆盖最初快照
    cp_store.record_file_before_mutation(cp2.id, app_py)
    app_py.write_bytes(b"v2b\n")
    created2 = ws / "created2.py"
    cp_store.record_file_before_mutation(cp2.id, created2)
    created2.write_bytes(b"new2\n")
    store.append_message("s1", "assistant", "reply 2")

    # 模拟中途发生压缩，覆写 thread.jsonl
    store.write_compacted("s1", [{"role": "user", "content": "compacted summary"}])

    # Turn 3: 再次修改 app.py（v2b -> v3）并新建 created3.py
    cp3 = cp_store.create_checkpoint("r3", "turn 3 change", message_count=1)
    cp_store.record_file_before_mutation(cp3.id, app_py)
    app_py.write_bytes(b"v3\n")
    created3 = ws / "created3.py"
    cp_store.record_file_before_mutation(cp3.id, created3)
    created3.write_bytes(b"new3\n")

    res = cp_store.rewind(cp2.id, mode="both")
    assert res.checkpoint_id == cp2.id
    assert res.conversation_restored is True
    assert app_py.read_bytes() == b"v1\nline2\n"
    assert not created2.exists()
    assert not created3.exists()
    assert res.restored_files == ["app.py"]
    assert sorted(res.deleted_files) == ["created2.py", "created3.py"]
    # 即使中途经历过 write_compacted，thread.jsonl 仍精准还原回 Turn 2 之前的原始对话
    assert store.read_messages("s1") == [
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "reply 1"},
    ]
    assert cp_store.list_checkpoints() == []


# 功能：验证 code-only 与 conversation-only 两种局部回滚模式互不干扰
# 设计：先测试 mode="code" 仅恢复文件不改对话，再测试 mode="conversation" 仅还原对话不改文件
def test_checkpoint_code_only_and_conversation_only_modes(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    sess_dir = tmp_path / "sessions" / "s2"
    ws.mkdir()
    sess_dir.mkdir(parents=True)

    f = ws / "data.txt"
    f.write_bytes(b"before")
    store = SessionStore(tmp_path / "sessions")
    store.append_message("s2", "user", "m1")

    cp_store = CheckpointStore(sess_dir, "s2", workspace_root=ws)
    cp1 = cp_store.create_checkpoint("r1", "step1", message_count=1)
    store.append_message("s2", "user", "m2")
    cp_store.record_file_before_mutation(cp1.id, f)
    f.write_bytes(b"after")

    res_code = cp_store.rewind("last", mode="code")
    assert res_code.conversation_restored is False
    assert f.read_bytes() == b"before"
    assert len(store.read_messages("s2")) == 2

    # 再次修改文件后执行 conversation-only 回滚，文件保持修改态而对话回退至 m1
    f.write_bytes(b"modified-again")
    res_conv = cp_store.rewind("last", mode="conversation")
    assert res_conv.conversation_restored is True
    assert res_conv.restored_files == []
    assert f.read_bytes() == b"modified-again"
    assert store.read_messages("s2") == [{"role": "user", "content": "m1"}]


# 功能：验证两阶段预校验在路径篡改、blob 缺失或目标文件被替换为目录/只读时拒绝执行，不留下半回滚脏状态
# 设计：分别制造越界路径、缺失 blob、目标被目录占用和目标只读四种异常，断言前序正常文件 ok.txt 均保持未改写
def test_checkpoint_rewind_validates_all_before_mutating(tmp_path: Path) -> None:
    import stat

    ws = tmp_path / "ws"
    sess_dir = tmp_path / "sessions" / "s3"
    ws.mkdir()
    sess_dir.mkdir(parents=True)
    ok_file = ws / "a_ok.txt"
    b_file = ws / "b_target.txt"
    ok_file.write_bytes(b"v1")
    b_file.write_bytes(b"b1")

    cp_store = CheckpointStore(sess_dir, "s3", workspace_root=ws)
    cp = cp_store.create_checkpoint("r1", "step", message_count=0)
    cp_store.record_file_before_mutation(cp.id, ok_file)
    cp_store.record_file_before_mutation(cp.id, b_file)
    ok_file.write_bytes(b"v2")
    b_file.write_bytes(b"b2")

    # 场景 1：篡改 index.json 注入越界路径
    items = cp_store._load_index()
    items[0].files["../escape.txt"] = items[0].files["a_ok.txt"]
    cp_store._save_index(items)
    with pytest.raises(PermissionError):
        cp_store.rewind(cp.id, mode="code")
    assert ok_file.read_bytes() == b"v2"

    # 场景 2：缺失 blob 摘要
    items[0].files.pop("../escape.txt")
    orig_hash = items[0].files["b_target.txt"].blob_hash
    items[0].files["b_target.txt"].blob_hash = "0" * 64
    cp_store._save_index(items)
    with pytest.raises(ValueError):
        cp_store.rewind(cp.id, mode="code")
    assert ok_file.read_bytes() == b"v2"

    # 恢复合法索引后测试场景 3：目标文件被外部改为同名目录
    items[0].files["b_target.txt"].blob_hash = orig_hash
    cp_store._save_index(items)
    b_file.unlink()
    b_file.mkdir()
    with pytest.raises(PermissionError):
        cp_store.rewind(cp.id, mode="code")
    assert ok_file.read_bytes() == b"v2"

    # 场景 4：目标文件被外部设为只读
    b_file.rmdir()
    b_file.write_bytes(b"b2")
    b_file.chmod(stat.S_IREAD)
    try:
        with pytest.raises(PermissionError):
            cp_store.rewind(cp.id, mode="code")
        assert ok_file.read_bytes() == b"v2"
    finally:
        b_file.chmod(stat.S_IREAD | stat.S_IWRITE)


# 功能：验证 SessionManager 端到端自动为 write_file / edit_file 生成检查点并支持 rewind 发布事件
# 设计：在临时工作区运行真实 AgentRunner（执行 write_file + edit_file），再调 SessionManager.rewind("last") 验证文件与事件
async def test_session_manager_auto_checkpoints_and_rewinds_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    target = ws / "hello.py"
    target.write_bytes(b"x = 1\n")
    monkeypatch.chdir(ws)

    class _EditProvider:
        # 初始化步骤计数
        def __init__(self) -> None:
            self._step = 0

        # step1 用 edit_file 改 hello.py 并用 write_file 建 extra.py，step2 结束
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
                            id="e1",
                            name="edit_file",
                            input={"path": "hello.py", "old_string": "x = 1", "new_string": "x = 99"},
                        ),
                        ToolCallBlock(
                            id="w1",
                            name="write_file",
                            input={"path": "extra.py", "content": "extra = True\n"},
                        ),
                    ],
                )
            return LlmResponse(stop_reason="end_turn", text="updated")

    events: list[object] = []
    bus = EventBus()

    # 收集事件用于断言 checkpoint.rewound
    async def collect(e: object) -> None:
        events.append(e)

    bus.subscribe(collect)
    store = SessionStore(tmp_path / "sessions")
    cfg = KamaConfig()
    mgr = SessionManager(
        store,
        lambda: AgentRunner(cfg, bus=bus, provider=_EditProvider(), runs_dir=tmp_path / "runs"),
        bus,
        workspace_root=ws,
    )
    sess = await mgr.create("chat", "cp test")
    await mgr.send_message(sess.id, "update hello.py and create extra.py")

    assert target.read_bytes() == b"x = 99\n"
    assert (ws / "extra.py").exists()

    cps = await mgr.list_checkpoints(sess.id)
    assert len(cps) == 1
    assert sorted(cps[0]["files"]) == ["extra.py", "hello.py"]

    rewound = await mgr.rewind(sess.id, "last", mode="both")
    assert rewound.restored_files == ["hello.py"]
    assert rewound.deleted_files == ["extra.py"]
    assert target.read_bytes() == b"x = 1\n"
    assert not (ws / "extra.py").exists()
    assert await mgr.get_history(sess.id) == []
    assert any(getattr(e, "type", None) == "checkpoint.rewound" for e in events)

    # 再次回滚无检查点时应返回结构化 HandlerError
    with pytest.raises(HandlerError) as exc:
        await mgr.rewind(sess.id, "last")
    assert exc.value.code == -32030


# 功能：验证 WriteFileTool 与 EditFileTool 的 on_before_write 回调仅在参数校验通过后、真正落盘前触发
# 设计：分别传入非法参数（越界/未命中）与合法修改，断言回调仅对合法写入触发一次
async def test_before_write_hook_fires_only_on_valid_mutation(tmp_path: Path) -> None:
    recorded: list[Path] = []
    f = tmp_path / "f.txt"
    f.write_text("abc\n", encoding="utf-8")

    edit_tool = EditFileTool(workspace_root=tmp_path, on_before_write=recorded.append)
    miss = await edit_tool.invoke({"path": "f.txt", "old_string": "zzz", "new_string": "yyy"})
    assert miss.is_error
    assert recorded == []

    ok = await edit_tool.invoke({"path": "f.txt", "old_string": "abc", "new_string": "xyz"})
    assert not ok.is_error
    assert recorded == [f.resolve()]

    write_tool = WriteFileTool(workspace_root=tmp_path, on_before_write=recorded.append)
    big = await write_tool.invoke({"path": "big.txt", "content": "a" * (1 * 1024 * 1024 + 5)})
    assert big.is_error
    assert len(recorded) == 1
