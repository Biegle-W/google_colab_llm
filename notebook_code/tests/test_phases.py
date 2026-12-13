import http.client
import json
import threading
import time
import unittest
from unittest.mock import Mock, patch

from notebook_code import privacy, reliability, validation
from tools import colab_gateway as gateway
from tools.check_privacy import inspect_file
from .helpers import HubCase, KEY


def until(predicate):
    deadline = time.monotonic() + 4
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition timed out")
        time.sleep(.02)


class AdmissionTest(unittest.TestCase):
    def test_fair_timeout_count_bytes_and_cancel(self):
        q = reliability.Admission(limit=2, budget=8, timeout=2)
        watch = Mock()
        order = []

        def work(i):
            with q.enter(4, watch):
                order.append(i)

        with q.enter(1, watch):
            threads = [threading.Thread(target=work, args=(i,)) for i in range(2)]
            threads[0].start()
            until(lambda: q.status()["queued"] == 1)
            with self.assertRaises(reliability.Busy), q.enter(5, watch):
                pass
            threads[1].start()
            until(lambda: q.status()["queued"] == 2)
            with self.assertRaises(reliability.Busy), q.enter(0, watch):
                pass
        for t in threads:
            t.join()
        self.assertEqual(order, [0, 1])
        with q.enter(1, watch):
            q.timeout = .02
            with self.assertRaises(reliability.Busy), q.enter(2, watch):
                pass
            watch.check.side_effect = ConnectionAbortedError
            with self.assertRaises(ConnectionAbortedError), q.enter(3, watch):
                pass
        self.assertEqual(q.status(), dict(active=0, queued=0, queued_bytes=0))

    def test_gateway_cancels_silent_kernel_and_reuses_slot(self):
        started, aborted = threading.Event(), threading.Event()

        class Kernel:
            def request(self, code):
                if not started.is_set():
                    started.set()
                    aborted.wait(5)
                    self.watch.check()
                yield [200, False, None]
                yield b'{}'

            def abort(self):
                aborted.set()

            def close(self):
                pass

        with patch.object(gateway, "Kernel", return_value=Kernel()), gateway.dsh_gateway(None, 0, 1) as (port, key):
            headers = {"Authorization": "Bearer " + key}
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request("GET", "/health", headers=headers)
            self.assertTrue(started.wait(2))
            conn.close()
            self.assertTrue(aborted.wait(2))
            conn.request("GET", "/health", headers=headers)
            self.assertEqual(conn.getresponse().read(), b"{}")
            conn.close()


class HubTest(HubCase):
    def test_cancel_before_first_output_and_busy_header(self):
        self.chunk_delay = 6
        self.chat("a")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)
        conn.request("POST", "/v1/chat/completions", json.dumps(dict(model="a", stream=True)),
                     {"Authorization": "Bearer " + KEY})
        resp = conn.getresponse()
        until(lambda: self.hub.inflight == 1)
        self.hub.admission.timeout = .05
        status, _, headers = self.chat("b")
        self.assertEqual(status, 429)
        self.assertEqual(headers["Retry-After"], "5")
        resp.close()
        conn.close()
        until(lambda: self.hub.cancelled == 1)
        self.assertEqual(self.hub.inflight, 0)
        self.assertEqual(self.chat("a")[0], 200)

    def test_cancel_during_start_stops_owned_worker(self):
        self.load_delay = 10
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)
        conn.request("POST", "/v1/chat/completions", json.dumps(dict(model="a", stream=True)),
                     {"Authorization": "Bearer " + KEY})
        resp = conn.getresponse()
        until(lambda: self.launches)
        resp.close()
        conn.close()
        until(lambda: self.hub.loading is None)
        self.assertFalse(self.launches[0].alive)
        self.assertFalse(self.hub.errors)
        self.assertFalse(self.hub.blocked)

    def test_guard_and_explicit_reset(self):
        self.chat("a")
        low = dict(gpu_free_mib=30, gpu_util_pct=99)
        self.hub.observe(low)
        self.hub.observe({})
        for _ in range(2):
            self.hub.observe(low)
        self.assertTrue(self.hub.engine.alive)
        self.hub.observe(low)
        self.assertIsNone(self.hub.active)
        self.assertEqual(self.chat("a")[1]["error"]["code"], "guard_tripped")
        self.assertEqual(self.request("POST", "/v1/hub/reset", {})[0], 200)
        self.assertFalse(self.hub.blocked)
        for _ in range(3):
            self.hub._failure("b")
        self.assertEqual(self.chat("b")[0], 503)

    def test_full_validation_and_owned_unload(self):
        self.chunk_delay = .15
        with patch.object(validation, "harness") as harness:
            report = validation.validate(self.port, KEY, ["dsh"])
            harness.assert_called_once()
        self.assertEqual(report["start"], "cold")
        self.assertTrue(report["cancelled"])
        self.assertIsNone(self.hub.active)
        self.chat("a")
        self.assertEqual(self.request("POST", "/v1/hub/unload", {"instance": "stale"})[0], 409)
        with patch.object(validation, "harness", side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                validation.validate(self.port, KEY, ["dsh"])
        self.assertEqual(self.hub.active, "a")


class PrivacyAndMetrics(unittest.TestCase):
    def test_private_data(self):
        for value in ("sk-" + "a" * 25, "ya29." + "a" * 25, "/Users/" + "private/path",
                      "https://" + "runtime.colab.dev", "?token=" + "a" * 32,
                      "GOOGLE_CLOUD_PROJECT=" + "test-example", "client_secret=" + "x" * 30,
                      "username=" + '"personal"'):
            self.assertNotEqual(privacy.clean(value), value)
            self.assertTrue(list(inspect_file("file", value.encode(), set())))
        saved = dict(cells=[dict(source=[], outputs=[{}])])
        self.assertIn("saved notebook output", list(inspect_file("a.ipynb", json.dumps(saved).encode(), set())))

    def test_metrics_do_not_count_chunks_as_tokens(self):
        data = validation.metrics({}, {}, 1, 3)
        self.assertIsNone(data["decode_tps"])
        self.assertIsNone(data["cached_tokens"])
        data = validation.metrics(dict(prompt_tokens=25, completion_tokens=11,
                                      prompt_tokens_details=dict(cached_tokens=0)), {}, 1, 3)
        self.assertEqual(data["decode_tps"], 5)
        self.assertEqual(data["cached_tokens"], 0)

    def test_require_real_read_and_exact_answer(self):
        events = [dict(type="tool_call", tool="read", callId="one"),
                  dict(type="tool_result", status="completed", callId="one", result="random"),
                  dict(type="final", text="random")]
        validation.check_events(events, "random")
        for bad in (events[1:], events[::-1], events[:-1], events + events):
            with self.assertRaises(RuntimeError):
                validation.check_events(bad, "random")
