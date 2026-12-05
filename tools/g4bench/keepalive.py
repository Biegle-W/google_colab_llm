"""Keep notebook_code.idle_guard from releasing the runtime while a queue runs detached.

The guard counts the hub's heartbeat file as activity. Between hubs (staging weights, slow
downloads) nothing else touches it, so a detached queue can look idle. Importing this module
starts a daemon thread that touches the heartbeat every 60 s for as long as the process lives.
"""
import os, threading, time

HEARTBEAT = "/tmp/colab-llm-hub.activity"


def _loop(path, every):
    while True:
        try:
            with open(path, "a"):
                os.utime(path, None)
        except OSError:
            pass
        time.sleep(every)


def start(path=HEARTBEAT, every=60):
    t = threading.Thread(target=_loop, args=(path, every), daemon=True, name="g4bench-keepalive")
    t.start()
    return t


start()
