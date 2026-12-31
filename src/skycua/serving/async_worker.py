"""One spawned V1 event loop per replica, multiplexed over a private socket pair."""
from __future__ import annotations

import asyncio
import itertools
import logging
import multiprocessing
import os
import pickle
import socket
from concurrent.futures.process import BrokenProcessPool

from .types import ActRequest, ObservationFrame

log = logging.getLogger(__name__)


def _send(writer, key, payload):
    # Only the spawned child and its parent have these descriptors. Never
    # unpickle HTTP input. A frame is enqueued without yielding to other writers.
    data = pickle.dumps((key, payload), protocol=pickle.HIGHEST_PROTOCOL)
    writer.write(len(data).to_bytes(8, "big"))
    writer.write(data)


async def _receive(reader):
    size = int.from_bytes(await reader.readexactly(8), "big")
    return pickle.loads(await reader.readexactly(size))


def _boot(sock, device, model, options):
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    asyncio.run(_replica(sock, model, options))


async def _replica(sock, model, options):
    from .vllm_native import VllmNativePolicy

    reader, writer = await asyncio.open_connection(sock=sock)
    policy = VllmNativePolicy(model, **options)
    tasks = {}

    def finish(key, task):
        del tasks[key]
        try:
            output = task.result()
        except asyncio.CancelledError:
            output = None  # Acknowledge only after the engine abort has completed.
        except ValueError as exc:
            output = ValueError(str(exc))
        except Exception:
            log.exception("Native generation failed")
            output = BrokenProcessPool("Native generation failed")
        if getattr(policy.backend.llm, "errored", False):
            writer.close()
        elif not writer.is_closing():
            _send(writer, key, output)

    try:
        frame = ObservationFrame(256, 256, "rgb", bytes(256 * 256 * 3))
        await policy.act_async(ActRequest("Click the target", "grounding", frame, "native_no_think",
                                          max_new_tokens=32))
        _send(writer, 0, policy.capabilities())
        while True:
            key, request = await _receive(reader)
            if request is None:
                if key in tasks:
                    tasks[key].cancel()
            else:
                task = tasks[key] = asyncio.create_task(policy.act_async(request))
                task.add_done_callback(lambda done, key=key: finish(key, done))
    except asyncio.IncompleteReadError:
        pass
    finally:
        writer.close()
        for task in tasks.values():
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        policy.backend.llm.shutdown()


class AsyncDeviceWorker:
    def __init__(self, device, model, **options):
        self.args = device, model, options
        self.ready = self.failed = False
        self.pending = {}
        self.keys = itertools.count(1)
        self.writer = self.process = self.listener = None

    async def start(self, **prompt_options):
        try:
            parent, child = socket.socketpair()
            try:
                with child:
                    device, model, options = self.args
                    self.process = multiprocessing.get_context("spawn").Process(
                        target=_boot, args=(child, device, model, {**options, **prompt_options}))
                    self.process.start()
                reader, self.writer = await asyncio.open_connection(sock=parent)
            except BaseException:
                parent.close()
                raise
            _, self.metadata = await _receive(reader)
            self.ready = True
            self.listener = asyncio.create_task(self._listen(reader))
        except Exception:
            log.exception("Device %s startup failed", self.args[0])
            self.failed = True

    def capabilities(self):
        return self.metadata

    async def _listen(self, reader):
        try:
            while True:
                key, result = await _receive(reader)
                pending = self.pending.get(key)
                if pending is not None and not pending.done():
                    pending.set_result(result)
        except (EOFError, ConnectionError):
            pass
        finally:
            self.ready, self.failed = False, True
            for pending in self.pending.values():
                if not pending.done():
                    pending.set_result(BrokenProcessPool("Native worker unavailable"))

    async def act_async(self, request):
        if not self.ready:
            raise BrokenProcessPool("Native worker unavailable")
        key = next(self.keys)
        pending = self.pending[key] = asyncio.get_running_loop().create_future()
        try:
            _send(self.writer, key, request)
            await self.writer.drain()
            result = await asyncio.shield(pending)
            if isinstance(result, Exception):
                raise result
            return result
        except asyncio.CancelledError:
            if not pending.done():
                _send(self.writer, key, None)
                await asyncio.shield(pending)
            raise
        except ConnectionError as exc:
            raise BrokenProcessPool("Native worker unavailable") from exc
        finally:
            del self.pending[key]

    async def close(self):
        self.ready = False
        if self.writer:
            self.writer.close()
        if self.process and self.process.pid:
            await asyncio.to_thread(self.process.join, 30)
            if self.process.is_alive():
                self.process.terminate()
                await asyncio.to_thread(self.process.join, 5)
            if self.process.is_alive():
                self.process.kill()
                await asyncio.to_thread(self.process.join)
            self.process.close()
        if self.listener:
            await self.listener
