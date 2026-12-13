"""Helpers shared by the Colab benchmark queues. Importing starts no work."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import threading

from notebook_code import idle_guard


@contextmanager
def active_queue(every=60):
    """Keep the idle guard informed only for the lifetime of this queue."""
    done = threading.Event()

    def heartbeat():
        while not done.wait(every):
            idle_guard.touch_activity()

    idle_guard.touch_activity()
    thread = threading.Thread(target=heartbeat, daemon=True, name="benchmark-activity")
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def stop_hub(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=90)


def discard_weights(root, name):
    """Only remove a single cache entry under a known local Colab model directory."""
    root = Path(root)
    if root not in LOCAL_CACHES or root.resolve() != root:
        return
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("Invalid cache entry")
    target = root / name
    if not target.is_symlink() and target.is_dir():
        shutil.rmtree(target)


LOCAL_CACHES = {Path(base) / suffix
                for base in ("/content", "/mnt/local-scratch")
                for suffix in ("models", "colab_model_server/models")}
