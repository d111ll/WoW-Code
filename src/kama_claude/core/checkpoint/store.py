from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from kama_claude.core.tools.builtin._paths import resolve_workspace_path

logger = logging.getLogger(__name__)

RewindMode = Literal["both", "code", "conversation"]


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class FileSnapshot:
    path: str
    existed: bool
    blob_hash: str | None = None

    # 序列化单文件快照为字典
    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "existed": self.existed,
            "blob_hash": self.blob_hash,
        }

    # 从字典反序列化单文件快照
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FileSnapshot:
        return cls(
            path=str(data["path"]),
            existed=bool(data["existed"]),
            blob_hash=data.get("blob_hash"),
        )


@dataclass
class Checkpoint:
    id: str
    session_id: str
    run_id: str
    label: str
    created_at: str
    message_count: int
    thread_blob_hash: str | None = None
    files: dict[str, FileSnapshot] = field(default_factory=dict)

    # 序列化检查点为字典
    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "run_id": self.run_id,
            "label": self.label,
            "created_at": self.created_at,
            "message_count": self.message_count,
            "thread_blob_hash": self.thread_blob_hash,
            "files": {k: v.to_dict() for k, v in self.files.items()},
        }

    # 从字典反序列化检查点
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Checkpoint:
        raw_files = data.get("files") or {}
        files = {
            str(k): FileSnapshot.from_dict(v)
            for k, v in raw_files.items()
            if isinstance(v, dict)
        }
        return cls(
            id=str(data["id"]),
            session_id=str(data["session_id"]),
            run_id=str(data["run_id"]),
            label=str(data.get("label", "")),
            created_at=str(data.get("created_at", "")),
            message_count=int(data.get("message_count", 0)),
            thread_blob_hash=data.get("thread_blob_hash"),
            files=files,
        )


@dataclass
class RewindResult:
    checkpoint_id: str
    mode: RewindMode
    restored_files: list[str]
    deleted_files: list[str]
    conversation_restored: bool


class CheckpointStore:
    # 初始化单个会话的检查点存储（内容寻址 blobs + 原子 index.json）
    def __init__(
        self,
        session_dir: Path,
        session_id: str,
        workspace_root: Path | None = None,
    ) -> None:
        self._session_dir = session_dir
        self._session_id = session_id
        self._workspace_root = workspace_root
        self._cp_dir = session_dir / "checkpoints"
        self._blobs_dir = self._cp_dir / "blobs"
        self._index_path = self._cp_dir / "index.json"

    # 解析当前生效的工作区根目录
    def _root(self) -> Path:
        return (
            self._workspace_root if self._workspace_root is not None else Path.cwd()
        ).resolve()

    # 将原始字节写入内容寻址 blob 存储，返回 SHA-256 十六进制摘要
    def _store_blob(self, data: bytes) -> str:
        self._blobs_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(data).hexdigest()
        blob_path = self._blobs_dir / digest
        if not blob_path.exists():
            tmp = self._blobs_dir / f".{digest}_{uuid.uuid4().hex[:8]}.tmp"
            tmp.write_bytes(data)
            tmp.replace(blob_path)
        return digest

    # 按 SHA-256 摘要读取 blob 原始字节；摘要非法或缺失时抛出 ValueError
    def _read_blob(self, digest: str) -> bytes:
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"invalid blob hash: {digest!r}")
        blob_path = self._blobs_dir / digest
        if not blob_path.exists():
            raise ValueError(f"missing checkpoint blob: {digest}")
        return blob_path.read_bytes()

    # 从 index.json 读取检查点列表（按创建时间正序）
    def _load_index(self) -> list[Checkpoint]:
        if not self._index_path.exists():
            return []
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("checkpoint: failed to read index %s: %s", self._index_path, exc)
            return []
        if not isinstance(raw, list):
            return []
        items: list[Checkpoint] = []
        for row in raw:
            if isinstance(row, dict):
                try:
                    items.append(Checkpoint.from_dict(row))
                except (KeyError, ValueError) as exc:
                    logger.warning("checkpoint: skip broken entry: %s", exc)
        return items

    # 将检查点列表以 UTF-8 原子写入 index.json
    def _save_index(self, items: list[Checkpoint]) -> None:
        self._cp_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([cp.to_dict() for cp in items], ensure_ascii=False, indent=2) + "\n"
        tmp = self._cp_dir / f".index_{uuid.uuid4().hex[:8]}.tmp"
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(self._index_path)

    # 在每轮 run 开始前创建检查点，同时对当前 thread.jsonl 做内容寻址快照（兼容跨压缩回滚）
    def create_checkpoint(
        self,
        run_id: str,
        label: str,
        *,
        message_count: int = 0,
    ) -> Checkpoint:
        items = self._load_index()
        next_num = 1
        for cp in items:
            if cp.id.startswith("cp-") and cp.id[3:].isdigit():
                next_num = max(next_num, int(cp.id[3:]) + 1)
        cp_id = f"cp-{next_num:04d}"

        thread_path = self._session_dir / "thread.jsonl"
        thread_hash: str | None = None
        if thread_path.exists():
            thread_hash = self._store_blob(thread_path.read_bytes())

        cp = Checkpoint(
            id=cp_id,
            session_id=self._session_id,
            run_id=run_id,
            label=label[:60],
            created_at=_now(),
            message_count=message_count,
            thread_blob_hash=thread_hash,
        )
        items.append(cp)
        self._save_index(items)
        return cp

    # 在文件被写/改之前记录其首次原始状态（同一 checkpoint 内多次编辑同一文件只保留最初快照）
    def record_file_before_mutation(self, checkpoint_id: str, target_path: Path) -> None:
        root = self._root()
        resolved = target_path.resolve()
        if not resolved.is_relative_to(root):
            return
        rel = resolved.relative_to(root).as_posix()

        items = self._load_index()
        target_cp = next((cp for cp in items if cp.id == checkpoint_id), None)
        if target_cp is None or rel in target_cp.files:
            return

        if resolved.exists() and resolved.is_file():
            digest = self._store_blob(resolved.read_bytes())
            target_cp.files[rel] = FileSnapshot(path=rel, existed=True, blob_hash=digest)
        else:
            target_cp.files[rel] = FileSnapshot(path=rel, existed=False, blob_hash=None)
        self._save_index(items)

    # 列出所有检查点摘要（按时间倒序，最新在前）
    def list_checkpoints(self) -> list[dict[str, Any]]:
        items = self._load_index()
        return [
            {
                "checkpoint_id": cp.id,
                "run_id": cp.run_id,
                "label": cp.label,
                "created_at": cp.created_at,
                "message_count": cp.message_count,
                "file_count": len(cp.files),
                "files": sorted(cp.files.keys()),
            }
            for cp in reversed(items)
        ]

    # 回滚到指定检查点（支持 "last" 快捷别名及 both/code/conversation 三种模式）
    def rewind(
        self,
        checkpoint_id: str,
        *,
        mode: RewindMode = "both",
    ) -> RewindResult:
        items = self._load_index()
        if not items:
            raise ValueError("no checkpoints available")

        if checkpoint_id == "last":
            target_idx = len(items) - 1
            resolved_id = items[target_idx].id
        else:
            target_idx = next(
                (idx for idx, cp in enumerate(items) if cp.id == checkpoint_id),
                -1,
            )
            if target_idx < 0:
                raise ValueError(f"checkpoint not found: {checkpoint_id}")
            resolved_id = checkpoint_id

        affected = items[target_idx:]
        target_cp = items[target_idx]
        restored_files: list[str] = []
        deleted_files: list[str] = []
        conversation_restored = False

        # 两阶段预校验：先验证所有目标路径与所需 blob（含 thread 快照），避免半回滚脏状态
        thread_bytes: bytes | None = None
        if mode in ("both", "conversation") and target_cp.thread_blob_hash is not None:
            thread_bytes = self._read_blob(target_cp.thread_blob_hash)

        if mode in ("both", "code"):
            # 倒序合并从最新到目标检查点的文件快照，得到目标检查点前的最终还原状态
            final_snaps: dict[str, FileSnapshot] = {}
            for cp in reversed(affected):
                for rel, snap in cp.files.items():
                    final_snaps[rel] = snap

            root = self._root()
            planned: list[tuple[str, Path, FileSnapshot, bytes | None]] = []
            for rel, snap in sorted(final_snaps.items()):
                dest = resolve_workspace_path(rel, root)
                if dest.exists() and dest.is_dir():
                    raise PermissionError(f"cannot rewind file occupied by directory: {rel}")
                if dest.exists() and not os.access(dest, os.W_OK):
                    raise PermissionError(f"cannot rewind read-only file: {rel}")
                if snap.existed:
                    for ancestor in dest.parents:
                        if ancestor == root or not ancestor.is_relative_to(root):
                            break
                        if ancestor.exists() and not ancestor.is_dir():
                            raise PermissionError(
                                f"cannot restore {rel}: parent path is a file"
                            )
                content = (
                    self._read_blob(snap.blob_hash)
                    if snap.existed and snap.blob_hash is not None
                    else None
                )
                if snap.existed and content is None:
                    raise ValueError(f"missing blob hash for existing file snapshot: {rel}")
                planned.append((rel, dest, snap, content))

            for rel, dest, snap, content in planned:
                if snap.existed:
                    assert content is not None
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(content)
                    restored_files.append(rel)
                else:
                    if dest.exists() and dest.is_file():
                        dest.unlink(missing_ok=True)
                        deleted_files.append(rel)

        if mode in ("both", "conversation"):
            self._restore_thread_snapshot(thread_bytes)
            conversation_restored = True

        # 回滚后裁掉已撤销的检查点（纯 code 回滚时仅清空其文件快照，保留对话锚点）
        if mode in ("both", "conversation"):
            self._save_index(items[:target_idx])
        else:
            for cp in affected:
                cp.files.clear()
            self._save_index(items)

        return RewindResult(
            checkpoint_id=resolved_id,
            mode=mode,
            restored_files=restored_files,
            deleted_files=deleted_files,
            conversation_restored=conversation_restored,
        )

    # 原子还原目标检查点创建前的 thread.jsonl（先备份当前文件以防误操作）
    def _restore_thread_snapshot(self, raw: bytes | None) -> None:
        thread_path = self._session_dir / "thread.jsonl"
        ts_str = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        bak_path = self._session_dir / f"thread_rewind_{ts_str}.jsonl.bak"
        if raw is None:
            if thread_path.exists():
                thread_path.replace(bak_path)
            return
        tmp = self._session_dir / f".thread_rewind_{ts_str}.tmp"
        tmp.write_bytes(raw)
        if thread_path.exists():
            thread_path.replace(bak_path)
        tmp.replace(thread_path)
