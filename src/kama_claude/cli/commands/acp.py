from __future__ import annotations

import asyncio
import logging
import sys
import threading
from typing import BinaryIO

from kama_claude.core.acp.bridge import _MAX_LINE_BYTES, AcpBridge
from kama_claude.core.config import KamaConfig
from kama_claude.core.transport.socket_client import SocketClient

logger = logging.getLogger(__name__)

_OVERSIZED_LINE = object()
_STDIN_QUEUE_BOUND = 256


# 将日志输出强制重定向到 stderr，避免任何非 JSON-RPC 文本污染 ACP stdio 的 stdout 通道
def _configure_stderr_only_logging() -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        stream = getattr(handler, "stream", None)
        if stream is sys.stdout:
            root.removeHandler(handler)
    if not any(getattr(h, "stream", None) is sys.stderr for h in root.handlers):
        err_handler = logging.StreamHandler(sys.stderr)
        err_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        root.addHandler(err_handler)


# 在独立守护线程中带单行字节上限与信号量背压读取二进制流，避免进程退出挂死与 OOM
def _start_bounded_stdin_reader(
    stream: BinaryIO,
    loop: asyncio.AbstractEventLoop,
    queue: asyncio.Queue[str | object | None],
    sem: threading.Semaphore,
    *,
    max_bytes: int = _MAX_LINE_BYTES,
) -> threading.Thread:
    # 持续按字节上限读取行帧；超长行丢弃至下一个换行符并投递超限哨兵，EOF 投递 None
    def _reader() -> None:
        try:
            while True:
                chunk = stream.readline(max_bytes + 1)
                if not chunk:
                    loop.call_soon_threadsafe(queue.put_nowait, None)
                    return
                if len(chunk) > max_bytes and not chunk.endswith(b"\n"):
                    while True:
                        discard = stream.readline(65536)
                        if not discard or discard.endswith(b"\n"):
                            break
                    sem.acquire()
                    loop.call_soon_threadsafe(queue.put_nowait, _OVERSIZED_LINE)
                    continue
                if len(chunk) > max_bytes:
                    sem.acquire()
                    loop.call_soon_threadsafe(queue.put_nowait, _OVERSIZED_LINE)
                    continue
                text = chunk.decode("utf-8", errors="replace")
                sem.acquire()
                loop.call_soon_threadsafe(queue.put_nowait, text)
        except Exception:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, None)
            except RuntimeError:
                pass

    thread = threading.Thread(target=_reader, name="kama-acp-stdin", daemon=True)
    thread.start()
    return thread


# 异步主循环：连接 kama-core，通过 daemon 线程限长读 stdin，守护进程断连或 stdout 破裂即刻退出
async def _run_acp_stdio(config: KamaConfig) -> None:
    client = SocketClient(config.host, config.port)
    try:
        await client.connect()
    except OSError as exc:
        print(
            f"kama acp: cannot connect to kama-core at {config.host}:{config.port} ({exc}). "
            "Start daemon first with 'kama core start'.",
            file=sys.stderr,
        )
        sys.exit(1)

    event_loop_task = asyncio.create_task(client.run_event_loop())
    stdout_broken = asyncio.Event()

    # 以 UTF-8 字节直接向 stdout 写入单行 JSON-RPC 帧；BrokenPipe 时标记退出信号
    async def _write_stdout(line: str) -> None:
        data = (line + "\n").encode("utf-8")
        try:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
        except (BrokenPipeError, OSError):
            stdout_broken.set()

    bridge = AcpBridge(client, _write_stdout)
    loop = asyncio.get_running_loop()
    in_queue: asyncio.Queue[str | object | None] = asyncio.Queue()
    in_sem = threading.Semaphore(_STDIN_QUEUE_BOUND)
    _start_bounded_stdin_reader(sys.stdin.buffer, loop, in_queue, in_sem)
    broken_task = asyncio.create_task(stdout_broken.wait())

    try:
        await bridge.start()
        while not event_loop_task.done() and not stdout_broken.is_set():
            get_task: asyncio.Task[str | object | None] = asyncio.create_task(in_queue.get())
            done, _ = await asyncio.wait(
                {get_task, event_loop_task, broken_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if get_task not in done:
                get_task.cancel()
                await asyncio.gather(get_task, return_exceptions=True)
                break
            item = get_task.result()
            if item is None:
                break
            in_sem.release()
            if item is _OVERSIZED_LINE:
                await bridge.handle_oversized_frame()
                continue
            if isinstance(item, str):
                await bridge.handle_line(item)
    finally:
        broken_task.cancel()
        await asyncio.gather(broken_task, return_exceptions=True)
        await bridge.close()
        await client.close()
        if not event_loop_task.done():
            event_loop_task.cancel()
        await asyncio.gather(event_loop_task, return_exceptions=True)


# kama acp 子命令入口：以标准 ACP JSON-RPC 2.0 over stdio 桥接 Zed/JetBrains/Neovim 到 kama-core
def cmd_acp(config: KamaConfig) -> None:
    _configure_stderr_only_logging()
    try:
        asyncio.run(_run_acp_stdio(config))
    except KeyboardInterrupt:
        pass
