"""Bounded admission, disconnect propagation and runtime telemetry."""
import collections
import contextlib
import selectors
import socket
import subprocess
import threading
import time

from . import gpu


class Busy(Exception):
    pass


class Admission:
    def __init__(self, slots=1, limit=16, budget=64 << 20, timeout=80):
        self.slots, self.limit, self.budget, self.timeout = slots, limit, budget, timeout
        self.cond = threading.Condition()
        self.waiters = collections.deque()
        self.active = self.pending_bytes = self.readers = self.reading_bytes = 0

    def read(self, stream, size):
        """Bound concurrent uploads before allocating request buffers."""
        with self.cond:
            if self.readers >= self.limit or self.reading_bytes + size > self.budget:
                raise Busy
            self.readers += 1
            self.reading_bytes += size
        try:
            return stream.read(size)
        finally:
            with self.cond:
                self.readers -= 1
                self.reading_bytes -= size

    def status(self):
        with self.cond:
            return dict(active=self.active, queued=len(self.waiters), queued_bytes=self.pending_bytes)

    @contextlib.contextmanager
    def enter(self, size, watch):
        ticket = object()
        deadline = time.monotonic() + self.timeout
        with self.cond:
            if len(self.waiters) >= self.limit or self.pending_bytes + size > self.budget:
                raise Busy
            self.waiters.append(ticket)
            self.pending_bytes += size
            try:
                while True:
                    watch.check()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise Busy
                    if self.waiters[0] is ticket and self.active < self.slots:
                        self.active += 1
                        break
                    self.cond.wait(min(.2, remaining))
            finally:
                self.waiters.remove(ticket)
                self.pending_bytes -= size
                self.cond.notify_all()
        try:
            yield
        finally:
            with self.cond:
                self.active -= 1
                self.cond.notify_all()


class ClientWatch:
    """One HTTP request per connection. Interrupt blocking upstream reads on EOF."""
    def __init__(self, client):
        self.client = client
        self.done = threading.Event()
        self.cancelled = threading.Event()
        self.abort = None

    def check(self):
        if self.cancelled.is_set():
            raise ConnectionAbortedError

    def bind(self, abort):
        self.abort = abort
        self.check()

    def run(self):
        try:
            sel = selectors.DefaultSelector()
            sel.register(self.client, selectors.EVENT_READ)
        except (ValueError, OSError):
            self.cancelled.set()
            if self.abort:
                with contextlib.suppress(Exception):
                    self.abort()
            return
        try:
            while not self.done.wait(.1):
                try:
                    if not sel.select(0) or self.client.recv(1, socket.MSG_PEEK):
                        continue
                except (ValueError, OSError):
                    pass
                self.cancelled.set()
                if self.abort:
                    with contextlib.suppress(Exception):
                        self.abort()
                return
        finally:
            sel.close()

    def __enter__(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self.done.set()
        self.thread.join()

    def __exit__(self, *exc):
        self.stop()
        return exc[0] is not None and issubclass(exc[0], OSError) and self.cancelled.is_set()


def sample(store):
    ram_info = gpu.ram()
    ram = ram_info.get("available_kb") if ram_info.get("total_kb", 0) > 0 else None
    result = dict(ram_free_mib=ram // 1024 if ram is not None else None,
                  disk_free_gb=round(store.free_gb(), 2), gpu_free_mib=None, gpu_util_pct=None)
    try:
        line = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free,utilization.gpu",
                                        "--format=csv,noheader,nounits"], timeout=4,
                                       stderr=subprocess.DEVNULL, text=True).splitlines()[0]
        parts = line.split(",")
        if len(parts) >= 1:
            with contextlib.suppress(ValueError):
                result["gpu_free_mib"] = int(float(parts[0].strip()))
        if len(parts) >= 2:
            with contextlib.suppress(ValueError):
                result["gpu_util_pct"] = int(float(parts[1].strip()))
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return result


FLOORS = {"ram_free_mib": 384, "disk_free_gb": .5, "gpu_free_mib": 64}
