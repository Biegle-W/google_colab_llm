"""Cross-project checks that need neither Colab credentials nor a GPU."""
import ast
import contextlib
import csv
import io
import json
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from notebook_code import catalog, make_engine_notebooks as notebooks
from tools.g4bench import bench, queue_support, saver
from .helpers import HubCase

ROOT = Path(__file__).resolve().parents[2]


class Lifecycle(HubCase):
    def test_idle_after_finished_and_failed_transfers(self):
        started, finish = threading.Event(), threading.Event()

        def prefetch(*args, **kwargs):
            started.set()
            finish.wait(3)
            raise OSError("failed")

        with patch.object(self.store, "prefetch", side_effect=prefetch) as download:
            self.store.progress["a"] = {"phase": "on local disk"}
            self.assertFalse(self.hub._busy())
            self.hub.prefetch("b")
            self.assertTrue(started.wait(2))
            self.assertTrue(self.hub._busy())
            self.hub.prefetch("b")
            finish.set()
            with self.hub.cond:
                self.assertTrue(self.hub.cond.wait_for(lambda: not self.hub.prefetching, 3))
            download.assert_called_once()
            self.assertFalse(self.hub._busy())
        self.store._copying.add("a")
        self.assertTrue(self.hub._busy())

    def test_shutdown_stops_starting_worker_once(self):
        engine = Mock(alive=True, settled=False, detaching=False)
        with patch.object(self.hub, "_launch", return_value=engine):
            with self.hub.cond:
                self.hub.target = "a"
                self.hub.cond.notify_all()
                self.assertTrue(self.hub.cond.wait_for(lambda: self.hub.starting is engine, 2))
            self.hub.shutdown()
            self.hub.worker.join(3)
            self.assertFalse(self.hub.worker.is_alive())
            engine.stop.assert_called_once()


class GeneratedFiles(unittest.TestCase):
    def test_local_files_stay_out_of_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp)
            for rel in notebooks.package_files():
                target = pkg / Path(rel).relative_to("notebook_code")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / rel, target)
            for name in ("notes.py", ".env", "credentials.json", ".DS_Store", "workflows/test.api.json"):
                (pkg / name).write_text("private")
            self.assertEqual(notebooks.package_files(pkg), notebooks.package_files())

    def test_current_cells_and_index_without_deleting_unknown_files(self):
        # Compression varies between Python builds. Payload bytes are checked after
        # decompression in SelfContainedNotebooks, so compare all other cells here.
        def cells(path):
            nb = json.loads(path.read_text())
            for cell in nb["cells"]:
                if notebooks.PAYLOAD_TAG in cell.get("metadata", {}).get("tags", []):
                    cell["source"] = []
            return nb

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            other = root / "notebooks/t4/local/notes.ipynb"
            other.parent.mkdir(parents=True)
            other.write_text("personal")
            for generated in notebooks.write_all(root):
                actual = ROOT / generated.relative_to(root)
                self.assertTrue(cells(actual) == cells(generated), f"Regenerate {actual.name}")
            self.assertEqual(other.read_text(), "personal")
            self.assertEqual((root / "notebooks/README.md").read_text(), (ROOT / "notebooks/README.md").read_text())

    def test_queues_reference_the_shipped_catalog(self):
        entries = catalog.by_id(catalog.load())
        for filename in ("g4queue.py", "g4rest.py", "a100queue.py"):
            tree = ast.parse((ROOT / "tools/g4bench" / filename).read_text())
            found = 0
            for node in ast.walk(tree):
                if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.List):
                    continue
                if not any(isinstance(t, ast.Name) and t.id in ("Q", "QUEUE") for t in node.targets):
                    continue
                for engine, model, *_ in ast.literal_eval(node.value):
                    self.assertEqual(entries[model]["backend"], engine, model)
                    found += 1
            self.assertGreater(found, 0)

    def test_run_schemas_and_sample_links(self):
        with (ROOT / "results/results.csv").open() as f:
            rows = csv.DictReader(f)
            fields = rows.fieldnames
            for row in rows:
                if row["sample"]:
                    self.assertTrue((ROOT / "results" / row["sample"]).is_file())
        for path in (ROOT / "results/runs").rglob("*.csv"):
            with path.open() as f:
                reader = csv.reader(f)
                self.assertEqual(next(reader), fields + ["notes"], path.name)
                for row in reader:
                    self.assertEqual(len(row), len(fields) + 1, path.name)


class Benchmark(unittest.TestCase):
    def test_cache_cleanup_respects_drive_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            local, remote = base / "local", base / "drive"
            for root in (local, remote):
                (root / "entry").mkdir(parents=True)
            (local / "linked").symlink_to(remote / "entry")
            with patch.object(queue_support, "LOCAL_CACHES", {local}):
                queue_support.discard_weights(local, "entry")
                queue_support.discard_weights(remote, "entry")
                queue_support.discard_weights(local, "linked")
                with self.assertRaises(ValueError):
                    queue_support.discard_weights(local, "../drive")
            self.assertTrue((remote / "entry").is_dir())
            self.assertFalse((local / "entry").exists())

    def test_stage_checks_paths_and_publishes_marker_last(self):
        import sys
        with patch.object(sys, "path", sys.path.copy()):
            from tools.g4bench import drivestage
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp).resolve()
            source = root / "drive" / "entry"
            source.mkdir(parents=True)
            model = {"id": "entry"}
            marker = source / drivestage.marker_for(model)
            destination = root / "local" / "entry"
            with patch.multiple(drivestage, DRIVE=root / "drive", LOCAL=root / "local", free_gb=lambda: 100):
                marker.write_text(json.dumps({"files": {"../other": 1}}))
                with self.assertRaises(ValueError):
                    drivestage.stage(model)
                marker.write_text(json.dumps({"files": {"weight": 3}}))
                (source / "weight").write_bytes(b"x")
                with self.assertRaises(RuntimeError):
                    drivestage.stage(model)
                self.assertEqual(list(destination.iterdir()), [])
                (source / "weight").write_bytes(b"abc")
                drivestage.stage(model)
                self.assertEqual((destination / "weight").read_bytes(), b"abc")
                self.assertEqual((destination / marker.name).read_text(), marker.read_text())

    def test_queue_heartbeat_ends_on_error(self):
        with patch.object(queue_support.idle_guard, "touch_activity") as touch:
            with self.assertRaises(RuntimeError), queue_support.active_queue():
                touch.assert_called_once()
                raise RuntimeError
        self.assertFalse(any(t.name == "benchmark-activity" for t in threading.enumerate()))

    def test_stream_measurement(self):
        chunk = b'data: {"choices":[{"delta":{"content":"text"}}]}'
        usage = b'data: {"usage":{"completion_tokens":7,"prompt_tokens":40}}'
        done = b"data: [DONE]"

        def run(lines):
            response = Mock()
            response.iter_lines.return_value = lines
            requests = Mock()
            requests.post.return_value = contextlib.nullcontext(response)
            with patch.dict("sys.modules", requests=requests), patch.object(bench.time, "monotonic",
                    side_effect=[0, 1, 3]), contextlib.redirect_stdout(io.StringIO()):
                return bench._bench("test", target_tokens=5)

        self.assertIsNone(run([chunk, chunk, done])["decode_tok_s"])
        self.assertIsNone(run([chunk, usage, done])["decode_tok_s"])
        self.assertEqual(run([chunk, chunk, usage, done])["decode_tok_s"], 3)
        for stream in ([chunk], [done], [chunk, b'data: {"error":{}}', done]):
            with self.assertRaises(RuntimeError):
                run(stream)

    def test_saved_diagnostics_are_scrubbed(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as log:
            path = Path(tmp) / "out.jsonl"
            secret = "hf_" + "x" * 30
            with patch.object(saver, "DRIVE_RESULTS", str(Path(tmp) / "missing" / "results")):
                saver.save({"engine_log_tail": [secret]}, str(path))
            self.assertNotIn(secret, path.read_text() + log.getvalue())
