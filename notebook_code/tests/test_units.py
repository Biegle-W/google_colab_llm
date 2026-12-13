import base64
import glob
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

from notebook_code import backends, catalog, gpu, install, keyfile, provider, tunnel
from notebook_code.store import MARKER, ModelStore, StoreError, is_complete, write_marker
from .helpers import entry, fake_downloader



def roomy_disk(test, free=500e9):
    """Pretend the machine has `free` bytes of disk for the test (the store picks its download path by free disk,
    so tests must not depend on how full the machine running them is)."""
    import collections
    from notebook_code import store as store_mod
    orig = store_mod.shutil.disk_usage
    usage = collections.namedtuple("usage", "total used free")
    store_mod.shutil.disk_usage = lambda path: usage(free * 2, free, free)
    test.addCleanup(setattr, store_mod.shutil, "disk_usage", orig)

class Catalog(unittest.TestCase):
    def test_shipped_catalog_is_valid(self):
        entries = catalog.load()
        self.assertGreater(len(entries), 10)
        for e in entries:
            self.assertTrue(e["files"], e["id"])
            self.assertGreater(e["size_gb"], 1, e["id"])
            # GPU-resident weights: min VRAM should cover size. Offload / experimental
            # entries (Flash-Next n-gram CPU, MiniMax-H3, NF4) may download more than fits in VRAM.
            if e.get("offload") or e.get("experimental"):
                continue
            self.assertGreaterEqual(catalog.min_vram_gb(e), e["size_gb"], e["id"])

    def test_fit_and_context_by_gpu(self):
        by = catalog.by_id(catalog.load())
        e = by["qwen3.8-27b-q8"]
        self.assertFalse(catalog.fits(e, 24.2))                               # L4
        self.assertEqual(catalog.context_for(e, 42.9), 32768)                 # A100 40 GB
        self.assertEqual(catalog.context_for(e, 102.6), 65536)                # G4
        self.assertEqual(catalog.context_for(e, 42.9, override=8192), 8192)
        with self.assertRaises(catalog.CatalogError):
            catalog.context_for(e, 24.2)
        t4 = catalog.visible(catalog.load(), 16.1)                            # T4: image models fit; hub LLMs mostly do not
        self.assertEqual([e["id"] for e in catalog.chat_entries(t4)], ["qwen2.5-3b-instruct-fp16"])
        self.assertIn("sd15", {e["id"] for e in t4})
        self.assertFalse(any(e["backend"] in ("llama", "vllm") for e in t4))
        self.assertTrue(any(e["id"] == "ornith-1.5-122b-q4" for e in catalog.visible(catalog.load(), 102.6)))
        self.assertFalse(any(e["id"] == "ornith-1.5-122b-q4" for e in catalog.visible(catalog.load(), 42.9)))

    def test_engine_filter(self):
        entries = catalog.load()
        llama = catalog.for_engines(entries, ["llama"])
        self.assertTrue(llama and all(e["backend"] == "llama" for e in llama))
        self.assertEqual(
            len(catalog.for_engines(entries, list(catalog.BACKENDS))),
            len(entries))
        self.assertTrue(catalog.image_entries(entries))
        self.assertTrue(all(e["backend"] in catalog.IMAGE_BACKENDS for e in catalog.image_entries(entries)))
        self.assertIn("qwen3.8-27b-w4a16-sglang", catalog.by_id(entries))
        self.assertTrue(catalog.for_engines(entries, ["strata"]))
        self.assertTrue(catalog.for_engines(entries, ["maya"]))
        self.assertTrue(catalog.for_engines(entries, ["tensorfold"]))
        self.assertTrue(catalog.for_engines(entries, ["comfyui"]))
        self.assertTrue(catalog.for_engines(entries, ["sparsa"]))
        self.assertEqual(catalog.for_engines(entries, []), [])

    def test_validation_rejects_bad_entries(self):
        good = entry("a")
        for bad in ({**good, "backend": "tgi"}, {**good, "contexts": [[30, 8192], [20, 16384]]},
                    {k: v for k, v in good.items() if k != "repo"}):
            with self.assertRaises(catalog.CatalogError):
                catalog.validate([bad])
        with self.assertRaises(catalog.CatalogError):
            catalog.validate([good, good])
        with self.assertRaises(catalog.CatalogError):
            catalog.validate([entry("d", backend="diffusers", dtype="float64")])

    def test_diffusers_context_is_max_edge(self):
        by = catalog.by_id(catalog.load())
        e = by["sdxl-base"]
        self.assertEqual(catalog.kind_for(e), "image")
        self.assertEqual(catalog.context_for(e, 24.2), 1024)
        self.assertFalse(catalog.fits(by["flux-schnell"], 24.2))
        self.assertTrue(catalog.fits(by["flux-schnell"], 42.9))
        self.assertEqual(catalog.kind_for(by["minimax-h3-comfy"]), "video")
        self.assertTrue(catalog.fits(by["flash-next-q3"], 102.6))
        self.assertFalse(catalog.fits(by["flash-next-q3"], 42.9))
        self.assertIn("glm-5.3-flash-iq1s", by)
        self.assertIn("deepseek-v4.1-flash-1017-iq1s", by)
        self.assertTrue(catalog.fits(by["glm-5.3-flash-iq1s"], 102.6))
        self.assertTrue(by["deepseek-v4.1-flash-1017-iq1s"].get("offload"))

    def test_recommend_for_gpu_bands(self):
        from notebook_code import recommend
        l4 = recommend.for_gpu(24.2)
        self.assertEqual(l4["band"], "l4")
        self.assertIn("vllm", l4["engines"])
        self.assertTrue(any(x.startswith("qwen3.8-27b") for x in l4["prefetch"]))
        self.assertNotIn("deepseek-v4.1-flash-1017-iq1s", l4["prefetch"])
        g4 = recommend.for_gpu(102.6)
        self.assertIn("basalt-flash-next-nvfp4-dq6k", g4["prefetch"])   # Flash-Next: the fastest G4 engine
        self.assertIn("flash-next-strata-iq3-s", g4["prefetch"])  # re-test against Basalt on Strata v0.2.19
        self.assertIn("glm-maya-s", g4["prefetch"])
        self.assertNotIn("deepseek-maya-xs", g4["prefetch"])      # 282 GB; the G4 disk is 225 GB
        self.assertIn("inkling-2-mini-q8", g4["prefetch"])
        self.assertNotIn("nemotron-3.5-bolt-74b-iq2", g4["prefetch"])   # retired 2026-11-22
        self.assertNotIn("sage-a1.5-q4", g4["prefetch"])
        self.assertNotIn("qwen3.8-27b-exl3-2bpw", g4["prefetch"])        # Qwen3.8-27B: HyperQwen is faster
        self.assertIn("hyperqwen-qwen3.8-27b-dflash2", g4["prefetch"])
        self.assertNotIn("minimax-m3.1-flash-iq2-kt", g4["prefetch"])   # removed from the plan
        self.assertIn("strata", g4["engines"])
        self.assertIn("maya", g4["engines"])
        self.assertIn("comfyui", g4["engines"])
        self.assertIn("sparsa", g4["engines"])

    def test_recommend_for_engine(self):
        from notebook_code import recommend
        llama = recommend.for_engine("llama", 102.6)
        self.assertEqual(llama["engines"], ["llama"])
        self.assertTrue(all(not x.startswith("qwen-image") for x in llama["prefetch"]))
        self.assertIn("inkling-2-mini-q8", llama["prefetch"])
        self.assertEqual(recommend.for_engine("llama", 24.2)["prefetch"], ["inkling-2-mini-iq4", "qwen4-35b-a3b-q4"])
        self.assertNotIn("ornith-1.5-122b-q4", llama["prefetch"])        # removed from the plan
        vllm = recommend.for_engine("vllm", 24.2)
        self.assertEqual(vllm["engines"], ["vllm"])
        self.assertEqual(vllm["prefetch"], [])   # Qwen3-14B is from 2025; Qwen3.8-27B runs faster on TensorFold / SGLang
        sgl = recommend.for_engine("sglang", 42.9)
        self.assertEqual(sgl["prefetch"], ["qwen3.8-27b-w4a16-sglang"])
        img = recommend.for_engine("diffusers", 16.1)
        self.assertIn("qwen-image-2.1-nf4", img["prefetch"])
        strata = recommend.for_engine("strata", 42.9)
        self.assertEqual(strata["engines"], ["strata"])
        self.assertIn("flash-next-strata-iq3-xxs", strata["prefetch"])
        self.assertIn("flash-next-gyro-m", strata["prefetch"])
        self.assertEqual(recommend.for_engine("maya", 24.2)["prefetch"], [])   # GLM Maya needs 81+ GB VRAM+RAM
        maya = recommend.for_engine("maya", 42.9)
        self.assertIn("glm-maya-s24", maya["prefetch"])
        tf = recommend.for_engine("tensorfold", 24.2)
        self.assertEqual(tf["prefetch"], ["qwen3.8-27b-exl3-2bpw"])
        comfy = recommend.for_engine("comfyui", 24.2)
        self.assertIn("qwen-image-2.1-turbo-comfy", comfy["prefetch"])
        sparsa = recommend.for_engine("sparsa", 102.6)
        self.assertEqual(sparsa["prefetch"], [])
        with self.assertRaises(ValueError):
            recommend.for_engine("tgi", 24.2)

    def test_strata_maya_catalog_and_commands(self):
        from notebook_code import backends
        by = catalog.by_id(catalog.load())
        self.assertEqual(by["flash-next-strata-iq3-xxs"]["backend"], "strata")
        self.assertEqual(by["glm-maya-s24"]["maya_model"], "glm-maya-s24")
        cmd = backends.strata_command(by["flash-next-strata-q2"], "/tmp/missing", 32768, "strata", port=30050)
        self.assertIn("launch", cmd)
        self.assertIn("--no-tui", cmd)
        self.assertIn("q2_0", cmd)
        mcmd = backends.maya_command(by["glm-maya-s24"], "/tmp/missing", 32768, "/tmp/maya", port=30060)
        self.assertEqual(mcmd[0], "bash")
        self.assertIn("--model", mcmd)
        self.assertIn("glm-maya-s24", mcmd)
        self.assertIn("--download-model", mcmd)

    def test_copying_engines_get_more_start_time(self):
        from notebook_code import backends
        by = catalog.by_id(catalog.load())
        self.assertGreater(backends.start_copy_seconds(by["glm-maya-s"]), 1200)
        self.assertGreater(backends.start_copy_seconds(by["flash-next-strata-iq3-s"]), 0)
        self.assertEqual(backends.start_copy_seconds(by["qwen3.8-27b-w4a16-sglang"]), 0)

    def test_a_damaged_engine_tarball_is_rebuilt(self):
        from notebook_code import install
        with tempfile.TemporaryDirectory() as d:
            Path(d, "eng-x.tar").write_bytes(b"cut off")
            built, ran = [], []
            def run(cmd):                                  # no shell: the test never touches /content
                ran.append(cmd)
                if "tar -xf" in cmd:
                    raise RuntimeError("tar: Unexpected EOF")
            got = install.local_tree("eng-x-test", d, lambda r: r if built else None,
                                     built.append, run=run, log=lambda *a: None)
        self.assertIn("rm -rf /content/eng-x-test && mkdir -p /content/eng-x-test", ran)
        self.assertEqual(built, ["/content/eng-x-test"])
        self.assertEqual(got, "/content/eng-x-test")

    def test_deepseek_maya_uses_mayas_model_name(self):
        from notebook_code import backends
        by = catalog.by_id(catalog.load())
        for mid, quant in (("deepseek-maya-xs", "maya-xs"), ("deepseek-maya-s", "maya-s")):
            cmd = backends.maya_command(by[mid], "/tmp/missing", 8192, "/tmp/maya", port=30060)
            self.assertEqual(cmd[cmd.index("--model") + 1], "DeepSeek-V4.1-Flash-1017")   # maya.py: a.model == DS4
            self.assertEqual(cmd[cmd.index("--ds4-quant") + 1], quant)

    def test_maya_imports_drive_files_then_starts(self):
        from notebook_code import backends
        by = catalog.by_id(catalog.load())
        with tempfile.TemporaryDirectory() as t:
            d = Path(t, "real"); d.mkdir()
            Path(d, "m-00001-of-00002.gguf").write_text("x")
            link = Path(t, "drive_link"); link.symlink_to(d)       # a folder reached through a link: copy
            cmd = backends.maya_command(by["glm-maya-s"], str(link), 32768, "/tmp/maya", port=30060,
                                        models_dir="/content/maya_models")
            same = backends.maya_command(by["glm-maya-s"], str(d), 32768, "/tmp/maya", port=30060,
                                         models_dir=str(Path(t, "maya_models")))
        self.assertNotIn("--copy", same[2].split(" && exec ")[0])   # same disk: Maya moves, no second copy
        self.assertEqual(cmd[:2], ["bash", "-c"])
        imp, start = cmd[2].split(" && exec ")
        self.assertIn("--import-model", imp)
        self.assertIn("--copy", imp)
        self.assertIn("--models-dir /content/maya_models", imp)
        self.assertNotIn("--import-model", start)
        self.assertNotIn("--download-model", start)
        self.assertIn("--model glm-maya-s", start)

    def test_tensorfold_comfy_sparsa_commands(self):
        from notebook_code import backends
        by = catalog.by_id(catalog.load())
        self.assertEqual(by["qwen3.8-27b-exl3-2bpw"]["backend"], "tensorfold")
        self.assertEqual(by["qwen-image-2.1-turbo-comfy"]["backend"], "comfyui")
        self.assertEqual(by["minimax-m3.1-flash-iq2-xs-d3"]["backend"], "sparsa")
        self.assertIn("nemotron-3.5-bolt-74b-iq2", by)
        tf = backends.tensorfold_command(by["qwen3.8-27b-exl3-2bpw"], "/tmp/tf-model", 12288,
                                         "/bin/tensorfold-native", port=30070)
        self.assertEqual(tf[0], "/bin/tensorfold-native")
        self.assertIn("serve", tf)
        self.assertIn("--no-thinking", tf)
        self.assertEqual(tf[tf.index("--name") + 1], "qwen3.8-27b-exl3-2bpw")
        comfy = backends.comfyui_command(by["qwen-image-2.1-turbo-comfy"], "/tmp/comfy-model", 1024,
                                         "/content/ComfyUI", python="/usr/bin/python3", port=30095)
        self.assertEqual(comfy[:3], ["/usr/bin/python3", "-m", "notebook_code.comfyui_server"])
        self.assertIn("qwen-image-2.1-turbo.api.json", comfy)
        sparsa = backends.sparsa_command(by["minimax-m3.1-flash-iq2-xs-d3"], "/tmp/mm", 8192,
                                         "/tmp/Sparsa", python="/usr/bin/python3", port=30065)
        self.assertEqual(sparsa[0], "/usr/bin/python3")
        self.assertTrue(sparsa[1].endswith("sparsa.py"))
        self.assertIn("serve", sparsa)
        self.assertIn("--no-api-key", sparsa)
        gyro = backends.strata_command(by["flash-next-gyro-s"], "/tmp/missing", 32768, "strata")
        self.assertIn("gyro", gyro)
        self.assertIn("Gyro-S", gyro)


class Gpu(unittest.TestCase):
    def test_parse_smi(self):
        out = "NVIDIA L4, 23034, 8.9\nNVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 12.0\n"
        g = gpu.parse_smi(out)
        self.assertEqual((g[0]["arch"], g[0]["vram_gb"]), ("89", 24.2))
        self.assertEqual((g[1]["arch"], g[1]["vram_gb"]), ("120", 102.6))

    def test_parse_cpuinfo_and_meminfo(self):
        cpuinfo = (
            "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.20GHz\n"
            "physical id\t: 0\ncore id\t\t: 0\n\n"
            "processor\t: 1\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.20GHz\n"
            "physical id\t: 0\ncore id\t\t: 0\n\n"
            "processor\t: 2\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.20GHz\n"
            "physical id\t: 0\ncore id\t\t: 1\n\n"
            "processor\t: 3\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.20GHz\n"
            "physical id\t: 0\ncore id\t\t: 1\n\n"
        )
        c = gpu.parse_cpuinfo(cpuinfo, logical=4)
        self.assertEqual(c["model"], "Intel(R) Xeon(R) CPU @ 2.20GHz")
        self.assertEqual((c["cores"], c["threads"], c["sockets"]), (2, 4, 1))
        mem = gpu.parse_meminfo("MemTotal:       32899012 kB\nMemAvailable:   20000000 kB\nMemFree: 1000 kB\n")
        self.assertEqual((mem["total_gb"], mem["available_gb"], mem["used_gb"]), (32.9, 20.0, 12.9))
        lines = gpu.format_host({"cpu": c, "ram": mem})
        self.assertIn("2 cores / 4 threads", lines[0])
        self.assertIn("32.9 GB total", lines[1])

    def test_cmake_arch(self):
        self.assertEqual(gpu.cmake_arch("89", (12, 4)), "89")
        self.assertEqual(gpu.cmake_arch("120", (12, 4)), "90-virtual")
        self.assertEqual(gpu.cmake_arch("120", (12, 8)), "120")
        self.assertEqual(gpu.nvcc_version("Cuda compilation tools, release 12.5, V12.5.82"), (12, 5))
        self.assertIsNone(gpu.nvcc_version(""))


class Commands(unittest.TestCase):
    def test_llama_command(self):
        e = entry("m", backend="llama")
        args = backends.llama_command(e, "/models/m.gguf", 32768, "/bin/llama-server", port=1234)
        val = lambda flag: args[args.index(flag) + 1]          # boolean flags such as --jinja take no value
        self.assertEqual(args[0], "/bin/llama-server")
        self.assertEqual((val("-m"), val("--alias"), val("-c"), val("--port"), val("-ngl")),
                         ("/models/m.gguf", "m", "32768", "1234", "99"))
        self.assertEqual(val("--host"), "127.0.0.1")
        self.assertEqual((val("--flash-attn"), val("--cache-type-k"), val("--reasoning")), ("on", "q8_0", "off"))
        for needed in ("--jinja", "--flash-attn", "--cache-type-k", "--cache-ram", "--ctx-checkpoints", "--reasoning"):
            self.assertIn(needed, args)
        self.assertEqual(json.loads(val("--chat-template-kwargs")), {"enable_thinking": False})
        thinking = backends.llama_command({**e, "thinking": True, "extra_args": ["--x", "1"]}, "p", 1, "b")
        self.assertNotIn("--reasoning", thinking)
        self.assertEqual(thinking[-2:], ["--x", "1"])
        self.assertNotIn("-md", args)

    def test_llama_command_mtp_sidecar(self):
        e = entry("m", backend="llama", draft_file="mtp-m.gguf", extra_args=["--x", "1"])
        args = backends.llama_command(e, "/models/m/m.gguf", 1024, "llama-server")
        val = lambda flag: args[args.index(flag) + 1]
        self.assertEqual(val("-md"), "/models/m/mtp-m.gguf")
        self.assertEqual(val("--spec-draft-n-max"), "3")
        self.assertEqual(args[-2:], ["--x", "1"])

    def test_qwen4_catalog_entries(self):
        from notebook_code import recommend
        by = catalog.by_id(catalog.load())
        q8, q4 = by["qwen4-35b-a3b-q8"], by["qwen4-35b-a3b-q4"]
        self.assertIn(q8["draft_file"], q8["files"])
        for e in (q8, q4):
            self.assertIn("per_layer_token_embd.weight=CPU", e["extra_args"])
            self.assertFalse(e.get("thinking", False))
        plan = set(recommend.notebook_plan())
        self.assertTrue({("g4", "llama", q8["id"]), ("a100", "llama", q8["id"]), ("l4", "llama", q4["id"])} <= plan)

    def test_vllm_command(self):
        e = entry("v", backend="vllm", tool_parser="qwen3_coder", reasoning_parser="qwen3", language_model_only=True)
        args = backends.vllm_command(e, "/models/v", 16384, "vllm", port=999, gpu_util=0.92)
        self.assertEqual(args[:3], ["vllm", "serve", "/models/v"])
        val = lambda flag: args[args.index(flag) + 1]
        self.assertEqual((val("--served-model-name"), val("--max-model-len"), val("--gpu-memory-utilization")),
                         ("v", "16384", "0.92"))
        self.assertEqual((val("--tool-call-parser"), val("--reasoning-parser")), ("qwen3_coder", "qwen3"))
        for needed in ("--enable-auto-tool-choice", "--language-model-only", "--default-chat-template-kwargs"):
            self.assertIn(needed, args)
        plain = backends.vllm_command(entry("p", backend="vllm"), "/m", 8192, "vllm")
        self.assertNotIn("--tool-call-parser", plain)
        self.assertNotIn("--language-model-only", plain)

    def test_diffusion_command(self):
        e = entry("img", backend="diffusers", pipeline="FluxPipeline", dtype="bfloat16",
                  default_steps=4, default_guidance=0.0)
        args = backends.diffusion_command(e, "/models/img", 1024, python="/usr/bin/python3", port=30090)
        self.assertEqual(args[:3], ["/usr/bin/python3", "-m", "notebook_code.diffusers_server"])
        val = lambda flag: args[args.index(flag) + 1]
        self.assertEqual((val("--model-path"), val("--model-id"), val("--max-edge"), val("--dtype")),
                         ("/models/img", "img", "1024", "bfloat16"))
        self.assertEqual((val("--pipeline"), val("--steps"), val("--guidance")),
                         ("FluxPipeline", "4", "0.0"))
        self.assertEqual(backends.kind_for(e), "image")

    def test_sglang_command(self):
        e = entry("s", backend="sglang", tool_parser="qwen3_coder", reasoning_parser="qwen3")
        args = backends.sglang_command(e, "/models/s", 32768, port=30020)
        self.assertEqual(args[1:3], ["-m", "sglang.launch_server"])
        val = lambda flag: args[args.index(flag) + 1]
        self.assertEqual((val("--model-path"), val("--served-model-name"), val("--context-length")),
                         ("/models/s", "s", "32768"))
        self.assertEqual(val("--tool-call-parser"), "qwen3_coder")
        # SGLang only accepts --default-chat-template-kwargs; --chat-template-kwargs makes launch_server exit.
        self.assertEqual(json.loads(val("--default-chat-template-kwargs")), {"enable_thinking": False})
        self.assertNotIn("--chat-template-kwargs", args)

    def test_env(self):
        self.assertEqual(backends.env_for(entry("v", backend="vllm"))["HF_HUB_OFFLINE"], "1")
        self.assertEqual(backends.env_for(entry("d", backend="diffusers"))["HF_HUB_OFFLINE"], "1")
        self.assertNotIn("HF_HUB_OFFLINE", {k: v for k, v in backends.env_for(entry("l")).items()
                                            if os.environ.get(k) != v})


class Store(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="storetest-")
        self.calls = []
        self.store = ModelStore(self.tmp + "/drive", self.tmp + "/local", downloader=fake_downloader(self.calls),
                                min_free_gb=0, log=lambda *_: None)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_download_saves_to_drive_then_later_session_copies_back(self):
        e = entry("a")
        path = self.store.ensure_local(e)
        self.assertTrue(path.is_file())
        self.store.wait_for_drive_copies()
        self.assertTrue(is_complete(self.store.drive_path(e)))
        # A new Colab session: empty local disk, same Drive.
        shutil.rmtree(self.tmp + "/local")
        again = ModelStore(self.tmp + "/drive", self.tmp + "/local", downloader=fake_downloader(self.calls),
                           min_free_gb=0, log=lambda *_: None)
        self.assertTrue(again.ensure_local(e).is_file())
        self.assertEqual(self.calls, ["org/a"])                      # downloaded exactly once

    def test_interrupted_copy_is_not_trusted(self):
        e = entry("a")
        self.store.ensure_local(e)
        self.store.wait_for_drive_copies()
        drive = self.store.drive_path(e)
        (drive / "a.gguf").write_bytes(b"short")                    # truncated file, marker still present
        self.assertFalse(is_complete(drive))
        shutil.rmtree(self.tmp + "/local")
        self.store.ensure_local(e)
        self.assertEqual(self.calls, ["org/a", "org/a"])             # fell back to a fresh download
        (drive / MARKER).unlink(missing_ok=True)
        self.assertFalse(is_complete(drive))

    def test_maya_imports_from_drive_without_a_hub_copy(self):
        e = entry("m", backend="maya")
        self.store.ensure_local(e)
        self.store.wait_for_drive_copies()
        shutil.rmtree(self.tmp + "/local")
        os.makedirs(self.tmp + "/local")
        path = self.store.ensure_local(e)
        self.assertEqual(path, self.store.drive_path(e))
        self.assertFalse(self.store.local_path(e).exists())          # no second copy on local disk

    def test_part_files_are_ignored(self):
        e = entry("a")
        d = self.store.local_path(e)
        d.mkdir(parents=True)
        (d / "a.gguf").write_bytes(b"x")
        (d / "b.gguf.part").write_bytes(b"x")
        write_marker(d, "org/a")
        self.assertEqual(list(json.loads((d / MARKER).read_text())["files"]), ["a.gguf"])

    def test_missing_model_file_is_an_error(self):
        e = entry("a", model_file="nothere.gguf")
        with self.assertRaises(StoreError):
            self.store.ensure_local(e)

    def test_lru_eviction_keeps_active_and_drive_copies(self):
        small = lambda i: entry(i, size=1.0)
        a, b, c = small("a"), small("b"), small("c")
        self.store.min_free_gb = 0
        for e in (a, b, c):
            self.store.ensure_local(e)
            time.sleep(0.05)
        self.store.wait_for_drive_copies()
        # Pretend the disk only has room for one more model beyond what is there.
        self.store.free_gb = lambda: 0.5 if len(self.store.local_models()) > 1 else 100
        d = small("d")
        self.store.ensure_local(d, protect=[c])
        remaining = {p.name for p in self.store.local_models()}
        self.assertIn("c", remaining)                                # protected (currently serving)
        self.assertIn("d", remaining)
        self.assertNotIn("a", remaining)                             # least recently used went first
        self.assertTrue(is_complete(self.store.drive_path(a)))       # still safe on Drive

    def test_no_space_and_nothing_to_evict(self):
        self.store.free_gb = lambda: 0.1
        with self.assertRaises(StoreError):
            self.store.ensure_local(entry("a", size=5.0))

    def test_state_and_progress(self):
        e = entry("a")
        self.assertEqual(self.store.state(e)["on_drive"], False)
        self.store.ensure_local(e)
        self.store.wait_for_drive_copies()
        st = self.store.state(e)
        self.assertEqual((st["on_drive"], st["local"], st["phase"]), (True, True, "ready"))


class WorkspaceDrive(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ws-")
        from notebook_code.workspace import Workspace
        self.ws = Workspace(self.tmp, os.path.join(self.tmp, "local")).ensure().apply_env()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_layout_settings_and_outputs(self):
        self.assertTrue(self.ws.models.is_dir())
        self.assertTrue(self.ws.builds.is_dir())
        self.assertEqual(os.environ.get("HF_HOME"), str(self.ws.hf_cache))
        self.ws.save_settings({"prefetch": ["a"], "engines": ["llama"], "port": 9000})
        loaded = self.ws.load_settings()
        self.assertEqual(loaded["prefetch"], ["a"])
        self.assertEqual(loaded["port"], 9000)
        path = self.ws.save_chat("m", [{"role": "user", "content": "hi"}], "hello")
        self.assertTrue(path.is_file())
        self.assertTrue(str(path).startswith(str(self.ws.chat)))
        img = self.ws.save_image_b64(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
            "sdxl", prompt="x")
        self.assertTrue(img.is_file())
        self.assertTrue(img.with_suffix(img.suffix + ".json").is_file())

    def test_per_engine_settings_file(self):
        from notebook_code.workspace import open_workspace
        llama = open_workspace(self.tmp, os.path.join(self.tmp, "local-l"), engine="llama")
        vllm = open_workspace(self.tmp, os.path.join(self.tmp, "local-v"), engine="vllm")
        self.assertTrue(str(llama.settings_path).endswith("settings_llama.json"))
        self.assertTrue(str(vllm.settings_path).endswith("settings_vllm.json"))
        llama.save_settings({"prefetch": ["qwen3.8-27b-q4"], "engines": ["llama"]})
        vllm.save_settings({"prefetch": ["qwen3.8-27b-w4a16"], "engines": ["vllm"]})
        self.assertEqual(llama.load_settings()["prefetch"], ["qwen3.8-27b-q4"])
        self.assertEqual(vllm.load_settings()["prefetch"], ["qwen3.8-27b-w4a16"])



class Misc(unittest.TestCase):
    def test_provider_yaml_matches_reference_shape(self):
        models = [{"id": "m1", "name": 'Model "One"', "context_length": 32768},
                  {"id": "m2", "name": "M2", "context_length": 4096},
                  {"id": "img", "name": "SDXL", "context_length": 1024, "kind": "image", "backend": "diffusers"}]
        text = provider.dsh_provider_yaml("https://x.tailnet.ts.net/", models)
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")
        doc = yaml.safe_load(text)
        p = doc["llm-pi-ai"]["providers"]["colab-hub"]
        self.assertEqual(p["baseURL"], "https://x.tailnet.ts.net/v1")
        self.assertEqual((p["api"], p["apiKeyEnv"]), ("openai-completions", "COLAB_LLM_API_KEY"))
        self.assertEqual(p["compat"], {"supportsDeveloperRole": False, "maxTokensField": "max_tokens"})
        self.assertEqual([m["contextWindow"] for m in p["models"]], [32768, 4096])
        self.assertEqual([m["maxTokens"] for m in p["models"]], [4096, 2048])
        self.assertEqual(p["models"][0]["name"], 'Model "One"')
        self.assertNotIn("img", [m["id"] for m in p["models"]])

    def test_drive_cached_binaries_run_from_a_local_copy(self):
        # Colab mounts Drive noexec: tailscaled started from Drive failed with "Permission denied".
        root = tempfile.mkdtemp()
        bin_dir = os.path.join(root, "bin")
        tools = os.path.join(root, "drive", "engines", "tools", "tailscale")
        os.makedirs(tools)
        for name in ("tailscale", "tailscaled"):
            with open(os.path.join(tools, name), "w") as f:
                f.write("#!/bin/sh\necho " + name + "\n")
            os.chmod(os.path.join(tools, name), 0o644)  # what Drive's noexec mount amounts to
        old = tunnel.LOCAL_BIN_DIR
        tunnel.LOCAL_BIN_DIR = bin_dir
        try:
            ts, tsd = tunnel.ensure_tailscale(drive_dir=os.path.join(root, "drive"),
                                              fetch=lambda *a: self.fail("no download"))
        finally:
            tunnel.LOCAL_BIN_DIR = old
        self.assertEqual((ts, tsd), (os.path.join(bin_dir, "tailscale"), os.path.join(bin_dir, "tailscaled")))
        self.assertTrue(os.access(tsd, os.X_OK))
        self.assertEqual(subprocess.run([tsd], capture_output=True, text=True).stdout.strip(), "tailscaled")
        # A changed cache on Drive refreshes the local copy; an unchanged one is reused.
        with open(os.path.join(tools, "tailscaled"), "w") as f:
            f.write("#!/bin/sh\necho newer build\n")
        self.assertEqual(tunnel.local_exec(os.path.join(tools, "tailscaled"), bin_dir=bin_dir), tsd)
        self.assertEqual(subprocess.run([tsd], capture_output=True, text=True).stdout.strip(), "newer build")
        self.assertEqual(tunnel.local_exec(tsd, bin_dir=bin_dir), tsd)

    def test_tailscale_url_parse_and_authkey_prompt(self):
        self.assertEqual(
            tunnel.parse_tailscale_url("Available on the tailnet:\nhttps://colab-vllm.tailnet.ts.net/\n"),
            "https://colab-vllm.tailnet.ts.net")
        self.assertIsNone(tunnel.parse_tailscale_url("no url yet"))
        calls = []

        def fake_getpass(prompt=""):
            calls.append(prompt)
            return "tskey-auth-TESTKEY"

        import getpass as getpass_mod
        real = getpass_mod.getpass
        getpass_mod.getpass = fake_getpass
        try:
            key = tunnel.ask_tailscale_authkey()
        finally:
            getpass_mod.getpass = real
        self.assertEqual(key, "tskey-auth-TESTKEY")
        self.assertTrue(calls)
        with self.assertRaises(ValueError):
            tunnel.start_tailscale(8000, authkey="not-a-key")

    def test_tailscale_authkey_saved_on_drive_not_settings(self):
        root = tempfile.mkdtemp()
        path = os.path.join(root, "hub", "tailscale_authkey")
        import getpass as getpass_mod
        real = getpass_mod.getpass
        getpass_mod.getpass = lambda prompt="": "tskey-auth-DRIVEKEY123456"
        try:
            k1 = tunnel.load_or_ask_tailscale_authkey(path, log=lambda *_: None)
            k2 = tunnel.load_or_ask_tailscale_authkey(path, log=lambda *_: None)  # no second prompt
        finally:
            getpass_mod.getpass = real
        self.assertEqual(k1, "tskey-auth-DRIVEKEY123456")
        self.assertEqual(k2, k1)
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(open(path).read().strip(), k1)
        getpass_mod.getpass = lambda prompt="": "tskey-auth-REFRESHED999999"
        try:
            k3 = tunnel.load_or_ask_tailscale_authkey(path, refresh=True, log=lambda *_: None)
        finally:
            getpass_mod.getpass = real
        self.assertEqual(k3, "tskey-auth-REFRESHED999999")
        shutil.rmtree(root, ignore_errors=True)

    def test_llama_fetch_commands(self):
        pinned = install.llama_fetch_commands(install.LLAMA_PIN, "/s")
        self.assertTrue(any(f"fetch -q --depth 1 {install.LLAMA_URL} {install.LLAMA_PIN}" in c for c in pinned))
        self.assertTrue(any("checkout -q FETCH_HEAD" in c for c in pinned))
        self.assertEqual(len(install.llama_fetch_commands("latest", "/s")), 1)
        self.assertIn("sm89", install.llama_tarball("/b", install.LLAMA_PIN, "89"))
        self.assertIn(install.LLAMA_PIN[:10], install.llama_tarball("/b", install.LLAMA_PIN, "89"))

    def test_keyfile_is_stable(self):
        path = os.path.join(tempfile.mkdtemp(), "hub", "api_key")
        k1 = keyfile.load_or_create(path)
        self.assertGreaterEqual(len(k1), 32)
        self.assertEqual(keyfile.load_or_create(path), k1)


if __name__ == "__main__":
    unittest.main()


class Resume(unittest.TestCase):
    def test_partial_download_is_kept_for_resume(self):
        tmp = tempfile.mkdtemp(prefix="resume-")
        seen = {}

        def downloader(repo, patterns, dest, token=None):
            seen["had_partial"] = (dest / "model.gguf.incomplete").exists()
            (dest / "m.gguf").write_bytes(b"x" * 10)
        store = ModelStore(tmp + "/drive", tmp + "/local", downloader=downloader, min_free_gb=0, log=lambda *_: None)
        e = entry("m")
        d = store.local_path(e)
        d.mkdir(parents=True)
        (d / "model.gguf.incomplete").write_bytes(b"half")             # no marker: an interrupted download
        store.ensure_local(e)
        self.assertTrue(seen["had_partial"])
        shutil.rmtree(tmp, ignore_errors=True)


class DownloadScope(unittest.TestCase):
    """Patterns must fetch one copy of a model, not every variant a repo carries."""

    def test_diffusers_entries_fetch_only_the_diffusers_layout(self):
        for e in catalog.load():
            if e["backend"] != "diffusers" or e.get("pipeline", "").startswith("unsupported"):
                continue
            self.assertNotIn("*", e["files"], e["id"])               # "*" pulled .ckpt/.bin/fp16/non-EMA copies
            # Repo-root single-file checkpoints (v1-5-pruned.safetensors, flux1-schnell.safetensors...) need a "/".
            weights = [p for p in e["files"] if p.endswith(".safetensors")]
            self.assertTrue(weights and all("/" in p for p in weights), e["id"])
            self.assertIn("*.fp16.safetensors", e.get("exclude", []), e["id"])

    def test_unsloth_deepseek_skips_swap_in_engram_tables(self):
        e = catalog.by_id(catalog.load())["deepseek-v4.1-flash-1017-iq1s"]
        # Each Unsloth quant already holds its Engram table as its last shard; engram/ is 610 GB of alternatives.
        self.assertFalse(any(p.startswith("engram") for p in e["files"]))

    def test_exclude_is_passed_to_the_downloader(self):
        tmp = tempfile.mkdtemp(prefix="exclude-")
        seen = {}

        def downloader(repo, patterns, dest, token=None, **kw):
            seen.update(kw, patterns=patterns)
            (dest / "unet").mkdir(parents=True, exist_ok=True)
            (dest / "unet" / "w.safetensors").write_bytes(b"x")
            (dest / (repo.split("/")[1] + ".gguf")).write_bytes(b"x")     # what a llama entry loads
        store = ModelStore(tmp + "/drive", tmp + "/local", downloader=downloader, min_free_gb=0, log=lambda *_: None)
        store.ensure_local(entry("d", backend="diffusers", files=["*/*.safetensors"], exclude=["*.fp16.safetensors"]))
        self.assertEqual(seen["exclude"], ["*.fp16.safetensors"])
        seen.clear()
        store.ensure_local(entry("l", backend="llama"))
        self.assertNotIn("exclude", seen)                             # entries without it keep the old call
        shutil.rmtree(tmp, ignore_errors=True)


class ComfyPaths(unittest.TestCase):
    def test_split_files_layout_is_registered(self):
        from notebook_code.comfyui_server import write_extra_model_paths
        root = tempfile.mkdtemp(prefix="comfy-")
        out = os.path.join(root, "extra.yaml")
        write_extra_model_paths(root, out)
        self.assertNotIn("split_files", open(out).read())
        os.makedirs(os.path.join(root, "split_files", "diffusion_models"))
        write_extra_model_paths(root, out)
        text = open(out).read()
        self.assertIn(f"base_path: {os.path.realpath(root)}/split_files", text)
        self.assertEqual(text.count("diffusion_models: diffusion_models"), 2)
        try:
            import yaml
        except ImportError:
            return
        self.assertEqual(set(yaml.safe_load(text)), {"colab_hub", "colab_hub_split_files"})
        shutil.rmtree(root, ignore_errors=True)


class SelfContainedNotebooks(unittest.TestCase):
    def test_notebooks_carry_the_current_hub_code_and_download_none(self):
        """Every notebook is self-contained: its packed hub code matches this package, and no cell clones it."""
        import base64, io, re, zipfile
        from notebook_code import make_engine_notebooks as m
        root = os.path.join(os.path.dirname(__file__), "..", "..")
        want = m.package_files()
        paths = [os.path.join(root, m.model_notebook(rt, e, mid)) for rt, e, mid in m.notebook_plan()]
        from notebook_code import h3_bench
        paths += [os.path.join(root, m.bench_notebook(rt)) for rt in h3_bench.PLANS]
        paths += [os.path.join(root, m.PREPARE_NOTEBOOK)]
        for path in paths:
            nb = json.load(open(path))
            payload = [c for c in nb["cells"] if m.PAYLOAD_TAG in c.get("metadata", {}).get("tags", [])]
            self.assertEqual(len(payload), 1, path)
            src = "".join(payload[0]["source"])
            b64 = re.search(r'HUB_ZIP = """\n(.*?)\n"""', src, re.S).group(1).replace("\n", "")
            z = zipfile.ZipFile(io.BytesIO(base64.b64decode(b64)))
            got = {n: z.read(n) for n in z.namelist()}
            self.assertEqual(got, want, f"{path} is stale: run python -m notebook_code.make_engine_notebooks")
            rest = "".join("".join(c["source"]) for c in nb["cells"] if c is not payload[0])
            self.assertNotIn("github.com/Biegle-W/google_colab_llm ", rest, path)
            self.assertNotIn("git clone -q --depth 1 https://github.com/Biegle-W", rest, path)
            self.assertNotIn("{HUB_REPO}", rest, path)

    def test_payload_cell_unpacks_a_working_package(self):
        from notebook_code import make_engine_notebooks as m
        tmp = tempfile.mkdtemp()
        try:
            src = "".join(m.payload_cell(hub_dir=tmp)["source"])
            import subprocess, sys as _sys
            code = src + "\nimport notebook_code.catalog as c; print(len(c.load()) > 10)"
            script = os.path.join(tmp, "cell.py")
            open(script, "w").write(code)
            r = subprocess.run([_sys.executable, script], cwd=tmp, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.assertIn("True", r.stdout)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "notebook_code", "catalog.json")))
            self.assertFalse(os.path.isdir(os.path.join(tmp, "notebook_code", "tests")))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class HfTokenFromDrive(unittest.TestCase):
    def test_env_first_then_drive_file(self):
        from notebook_code import keyfile
        d = tempfile.mkdtemp()
        old = os.environ.pop("HF_TEST_TOKEN", None)
        try:
            self.assertIsNone(keyfile.hf_token(d, "HF_TEST_TOKEN"))
            os.makedirs(os.path.join(d, "settings"))
            open(os.path.join(d, "settings", "hf_token.txt"), "w").write("hf_fromdrive\n")
            self.assertEqual(keyfile.hf_token(d, "HF_TEST_TOKEN"), "hf_fromdrive")
            self.assertEqual(os.environ["HF_TEST_TOKEN"], "hf_fromdrive")       # engines inherit it
            del os.environ["HF_TEST_TOKEN"]
            os.makedirs(os.path.join(d, "access"))
            open(os.path.join(d, "access", "hf_token.txt"), "w").write("hf_access\n")
            self.assertEqual(keyfile.hf_token(d, "HF_TEST_TOKEN"), "hf_access")  # access/ (with the other keys) first
            os.environ["HF_TEST_TOKEN"] = "hf_secret"
            self.assertEqual(keyfile.hf_token(d, "HF_TEST_TOKEN"), "hf_secret")  # a Colab secret wins
        finally:
            os.environ.pop("HF_TEST_TOKEN", None)
            if old is not None:
                os.environ["HF_TEST_TOKEN"] = old
            shutil.rmtree(d)


class DetachingEngines(unittest.TestCase):
    class Proc:
        def __init__(self, code, args=("strata", "launch")):
            self.code, self.args, self.pid = code, list(args), 0

        def poll(self):
            return self.code

    def test_strata_launcher_exiting_cleanly_is_not_a_failure(self):
        e = backends.Engine({"backend": "strata"}, 1024, self.Proc(0), 1, "/tmp/x")
        self.assertTrue(e.alive)                                   # server runs on after `strata launch` exits
        self.assertFalse(backends.Engine({"backend": "strata"}, 1024, self.Proc(1), 1, "/tmp/x").alive)
        self.assertFalse(backends.Engine({"backend": "llama"}, 1024, self.Proc(0), 1, "/tmp/x").alive)

    def test_strata_qwen36_uses_the_mtp_gguf(self):
        by = catalog.by_id(catalog.load())
        for mid in ("qwen36-strata-q4", "qwen36-strata-q6"):       # strata-q36 needs qwen35moe.nextn_predict_layers
            self.assertEqual(by[mid]["repo"], "unsloth/Qwen3.6-35B-A3B-MTP-GGUF")

    def test_strata_stop_runs_launch_stop(self):
        calls = []
        orig = backends.subprocess.run
        backends.subprocess.run = lambda args, **kw: calls.append(args)
        try:
            backends.Engine({"backend": "strata"}, 1024, self.Proc(0, ("/bin/strata", "launch")), 1, "/tmp/x").stop()
        finally:
            backends.subprocess.run = orig
        self.assertEqual(calls, [["/bin/strata", "launch", "--stop"]])


class OnlyRecentModels(unittest.TestCase):
    def test_recent_chat_models_except_approved_t4_pick(self):
        from notebook_code import recommend
        by = catalog.by_id(catalog.load())
        for rt, eng, mid in recommend.notebook_plan():
            e = by[mid]
            if (rt, eng, mid) == ("t4", "transformers", "qwen2.5-3b-instruct-fp16"):
                continue
            if catalog.kind_for(e) == "chat":
                self.assertGreaterEqual(e.get("released", ""), "2026-06-01", f"{rt}/{eng}/{mid}")


class DeepSeekOnA100(unittest.TestCase):
    def test_deepseek_runs_on_the_a100_scratch_disk(self):
        from notebook_code import recommend
        plan = recommend.notebook_plan()
        self.assertIn(("a100", "maya", "deepseek-maya-xs"), plan)               # DeepSeek on the A100 runs on Maya
        self.assertIn(("g4", "strata", "deepseek-strata-ist-1.75"), plan)       # and on the G4 on Strata v0.2.13
        self.assertFalse([x for x in plan if "deepseek" in x[2] and x[1] not in ("maya", "strata")])  # llama.cpp dropped
        self.assertNotIn(("a100", "strata", "deepseek-strata-ist-1.75"), plan)  # strata-dsv41 has no sm_80 build
        e = catalog.by_id(catalog.load())["deepseek-strata-ist-2.00"]
        self.assertGreaterEqual(e["released"], "2026-06-01")
        g4, a100 = recommend.RUNTIMES["g4"], recommend.RUNTIMES["a100"]
        self.assertIn("local disk", catalog.why_not(e, g4["vram_gb"], g4["ram_gb"], g4["disk_gb"], g4["arch"]))
        small = catalog.by_id(catalog.load())["deepseek-strata-ist-1.75"]      # the G4's DeepSeek: IQ1_M, 239 GB
        self.assertIsNone(catalog.why_not(small, g4["vram_gb"], g4["ram_gb"], g4["disk_gb"], g4["arch"]))
        self.assertIsNotNone(catalog.why_not(small, a100["vram_gb"], a100["ram_gb"], a100["disk_gb"], a100["arch"]))
        self.assertEqual(small["weights_dir"], "deepseek-strata-ist-2.00")      # shares the Engram file on Drive
        self.assertEqual(small["strata_version"], "v0.2.13")                    # the last release that runs DeepSeek
        self.assertEqual(small["weights_first"], "huggingface")

    def test_deepseek_strata_uses_its_own_release_and_feed(self):
        from notebook_code import backends, install
        e = catalog.by_id(catalog.load())["deepseek-strata-ist-1.75"]
        env = backends.env_for(e, {})
        self.assertEqual(env["STRATA_UPDATE_FEED"],
                         "https://github.com/Niko1221/Strata/releases/download/v0.2.13/strata-feed.json")
        self.assertEqual(env["STRATA_UPDATE_CHECK"], "0")
        other = catalog.by_id(catalog.load())["inkling-2-mini-sq-20"]
        self.assertNotIn("STRATA_UPDATE_FEED", backends.env_for(other, {}))
        cmds = []
        with tempfile.TemporaryDirectory() as d:
            def run(cmd):
                cmds.append(cmd)
                return ""
            with mock.patch.object(install, "local_tree", side_effect=lambda name, *a, **k: (name, k.get("cache"))):
                got = install.ensure_strata(d, run=run, version="v0.2.13")
                self.assertEqual(got, ("strata_terminal-v0.2.13", "strata_terminal-v0.2.13"))
                got = install.ensure_strata(d, run=run)
                self.assertEqual(got[0], "strata_terminal")
        cmd = backends.strata_command(e, "/x/deepseek-strata-ist-2.00", 131072, "/b/strata")
        self.assertEqual(cmd[cmd.index("--family") + 1], "deepseek41")
        self.assertEqual(cmd[cmd.index("--model") + 1], "ist-das-1.75bpw")
        self.assertEqual(cmd[-2:], ["--dspark", "none"])
        self.assertEqual(backends.start_copy_seconds(e), 2400)       # setup hashes 240 GB before the engine loads
        self.assertEqual(backends.start_copy_seconds(other), 0)


class NoSecretsInNotebooks(unittest.TestCase):
    def test_committed_notebooks_carry_no_outputs(self):
        import importlib.util
        root = os.path.join(os.path.dirname(__file__), "..", "..")
        spec = importlib.util.spec_from_file_location("check_notebooks", os.path.join(root, "tools", "check_notebooks.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(mod.main([]), 0)
        tmp = os.path.join(tempfile.mkdtemp(), "x.ipynb")
        json.dump({"cells": [{"cell_type": "code", "source": [], "outputs": [{"text": "API key"}],
                              "execution_count": 3}]}, open(tmp, "w"))
        self.assertEqual(mod.main([tmp]), 1)

    def test_api_key_prints_masked_by_default(self):
        from notebook_code import keyfile, make_engine_notebooks as m
        self.assertEqual(keyfile.mask("abcd" + "x" * 30 + "wxyz"), "abcd…wxyz")
        text = "".join("".join(c["source"]) for c in m.build_notebook("sglang", "a100", "qwen3.8-27b-w4a16-sglang")["cells"])
        self.assertIn('SHOW_API_KEY = False  # @param {type:"boolean"}', text)
        self.assertNotIn('print("API key  :", API_KEY)', text)
        self.assertNotIn("export COLAB_LLM_API_KEY='{API_KEY}'", text)
        self.assertNotIn("openai_env(BASE, API_KEY)", text)


class ResultsRecord(unittest.TestCase):
    def test_readme_tables_match_results_csv(self):
        from notebook_code import results_table as rt
        text = open(rt.README).read()
        a, b = text.index(rt.START), text.index(rt.END) + len(rt.END)
        self.assertEqual(text[a:b], rt.render(rt.load()), "run python -m notebook_code.results_table")
        code = open(rt.CODE_README).read()
        a, b = code.index(rt.U_START), code.index(rt.U_END) + len(rt.U_END)
        self.assertEqual(code[a:b], rt.render_untested(rt.load()), "run python -m notebook_code.results_table")
        self.assertNotIn("Nothing here has run on a Colab GPU", code)

    def test_every_listed_sample_is_in_the_repo(self):
        from notebook_code import results_table as rt
        for r in rt.load():
            if r["sample"]:
                self.assertTrue(os.path.isfile(os.path.join(rt.ROOT, "results", r["sample"])), r["sample"])


class NoDriveFallback(unittest.TestCase):
    def test_notebooks_can_run_without_drive(self):
        from notebook_code import make_engine_notebooks as m
        text = "".join("".join(c["source"]) for c in m.build_notebook("vllm", "a100", "qwen3.8-27b-fp8")["cells"])
        self.assertIn('USE_DRIVE = True  # @param {type:"boolean"}', text)
        self.assertIn("DRIVE_DIR = str(local_drive_dir())", text)

    def test_local_folder_is_read_in_place(self):
        from notebook_code import store as st, workspace
        self.assertEqual(workspace.local_drive_dir().name, "colab_model_server")
        tmp = Path(tempfile.mkdtemp())
        s = st.ModelStore(tmp / "drive", tmp / "local", downloader=lambda *a, **k: None, log=lambda *_: None)
        e = {"id": "m", "repo": "o/m", "files": ["*"], "size_gb": 0.0, "backend": "strata", "disk_stream": True,
             "contexts": [[1, 1024]]}
        d = s.drive_path(e)
        d.mkdir(parents=True)
        (d / "w.gguf").write_bytes(b"x")
        st.write_marker(d, "o/m")
        os.environ["COLAB_LLM_NO_DRIVE"] = "1"
        try:
            self.assertEqual(Path(s.resolve(e)), d)                # no staging copy, no warm read
        finally:
            os.environ.pop("COLAB_LLM_NO_DRIVE", None)
        self.assertFalse((tmp / "local" / "m").exists())


class SglangNinja(unittest.TestCase):
    def test_venv_bin_is_on_path_for_start_up_kernel_builds(self):
        env = backends.env_for({"backend": "sglang"}, {"sglang": "/content/sglang/venv/bin/python"})
        self.assertTrue(env["PATH"].startswith("/content/sglang/venv/bin" + os.pathsep))

    def test_restored_venv_gets_ninja(self):
        from notebook_code import install
        root = tempfile.mkdtemp()
        os.makedirs(os.path.join(root, "venv", "bin"))
        open(os.path.join(root, "venv", "bin", "python"), "w").close()
        cmds = []
        install.ensure_sglang(root, run=lambda c: cmds.append(c) or "", log=lambda *a: None, root=root)
        self.assertTrue(any("pip install" in c and c.rstrip().endswith("ninja") for c in cmds), cmds)


class SharedWeights(unittest.TestCase):
    KEYS = ("repo", "exclude", "revision")   # files may differ (each model has its own marker); extra_downloads a subfolder

    def test_entries_sharing_a_folder_come_from_one_repo(self):
        by = catalog.by_id(catalog.load())
        groups = {}
        for e in by.values():
            if e.get("weights_dir"):
                groups.setdefault(e["weights_dir"], []).append(e)
        self.assertEqual(sorted(groups), ["comfy-minimax-h3", "comfy-qwen-image-2.1", "deepseek-strata-ist-2.00",
                                          "qwen-image-2.1-nf4", "qwen3.8-27b-w4a16", "tela-minimax-h3-int4"])
        self.assertIn("hyperqwen-qwen3.8-27b-dflash2", {e["id"] for e in groups["qwen3.8-27b-w4a16"]})
        for es in groups.values():
            for e in es:
                for x in e.get("extra_downloads") or []:
                    if x.get("subdir"):
                        continue                         # its own subfolder, never over shared files
                    # In the folder root (ComfyUI's model folders): only named files, none of which another repo
                    # in the group also places there (the same file from the same repo is simply shared).
                    files = x.get("files") or ["*"]
                    self.assertFalse(any(ch in f for f in files for ch in "*?["), e["id"])
                    others = {f for o in es for f in o["files"]} | {
                        f for o in es for y in o.get("extra_downloads") or []
                        if not y.get("subdir") and y["repo"] != x["repo"] for f in y.get("files") or []}
                    self.assertFalse(set(files) & others, e["id"])
        for folder, es in groups.items():
            if folder in by:                           # another model's folder: the very same files
                owner = by[folder]
                self.assertFalse(owner.get("weights_dir"), owner["id"])
                for e in es:
                    for k in self.KEYS:
                        self.assertEqual(e.get(k), owner.get(k), f"{e['id']} {k}")
            self.assertEqual(len({e["repo"] for e in es}), 1, folder)

    def test_store_uses_the_shared_folder(self):
        from notebook_code.store import ModelStore
        tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, tmp, True)
        s = ModelStore(tmp / "d", tmp / "l", downloader=lambda *a, **k: None, log=lambda *_: None)
        by = catalog.by_id(catalog.load())
        self.assertEqual(s.drive_path(by["qwen3.8-27b-w4a16-sglang"]), s.drive_path(by["qwen3.8-27b-w4a16"]))
        self.assertEqual(Path(s.local_path(by["qwen-image-2.1"])), tmp / "l" / "qwen-image-2.1-nf4")
        self.assertEqual(Path(s.drive_path(by["minimax-h3-l4-comfy"])), tmp / "d" / "models" / "comfy-minimax-h3")

    def test_each_model_in_a_shared_folder_is_complete_on_its_own(self):
        from notebook_code import store as st
        root = Path(tempfile.mkdtemp())
        a = {"id": "a", "weights_dir": "grp", "repo": "o/r", "files": ["x", "shared"], "size_gb": 0}
        b = {"id": "b", "weights_dir": "grp", "repo": "o/r", "files": ["y", "shared"], "size_gb": 0}
        (root / "x").write_bytes(b"1"); (root / "shared").write_bytes(b"22")
        st.write_marker(root, "o/r", st.marker_for(a), only={"x", "shared"})
        self.assertTrue(st.is_complete(root, st.marker_for(a)))
        self.assertFalse(st.is_complete(root, st.marker_for(b)))     # b's own file is not there yet
        self.assertTrue(st.any_complete(root))
        self.assertEqual(st.marker_for({"id": "solo", "repo": "o/r"}), st.MARKER)

    def test_copy_saved_before_the_catalog_changed_files_is_stale(self):
        from notebook_code import store as st
        root = Path(tempfile.mkdtemp())
        (root / "m.gguf").write_bytes(b"1")
        st.write_marker(root, "o/r")                                 # saved when the repo had one file
        old = {"id": "q", "repo": "o/r", "files": ["m.gguf"], "model_file": "m.gguf"}
        new = {"id": "q", "repo": "o/r", "files": ["m-1.gguf", "m-2.gguf"], "model_file": "m-1.gguf"}
        self.assertTrue(st.entry_complete(root, old))
        self.assertFalse(st.entry_complete(root, new))               # re-uploaded as shards: fetch them again

    def test_failed_download_without_drive_points_to_drive(self):
        from notebook_code import store as st
        tmp = Path(tempfile.mkdtemp())
        s = st.ModelStore(tmp / "drive", tmp / "local", log=lambda *_: None)
        s.download_to_drive = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("429 Too Many Requests"))
        e = {"id": "q", "repo": "o/r", "files": ["m.gguf"], "size_gb": 1, "backend": "llama"}
        with mock.patch.dict(os.environ, {"COLAB_LLM_NO_DRIVE": "1"}):
            with self.assertRaisesRegex(st.StoreError, "USE_DRIVE"):
                s.resolve(e)
        with mock.patch.dict(os.environ, {"COLAB_LLM_NO_DRIVE": ""}):
            with self.assertRaises(RuntimeError):
                s.resolve(e)


    def test_saving_one_model_keeps_the_others_in_the_shared_folder(self):
        from notebook_code import store as st
        tmp = Path(tempfile.mkdtemp())
        s = st.ModelStore(tmp / "drive", tmp / "local", downloader=lambda *a, **k: None, log=lambda *_: None)
        a = {"id": "a", "weights_dir": "grp", "repo": "o/r", "files": ["x"], "size_gb": 0, "backend": "comfyui"}
        b = {"id": "b", "weights_dir": "grp", "repo": "o/r", "files": ["y"], "size_gb": 0, "backend": "comfyui"}
        drive, local = s.drive_path(a), s.local_path(b)
        drive.mkdir(parents=True); local.mkdir(parents=True)
        (drive / "x").write_bytes(b"1")
        st.write_marker(drive, "o/r", st.marker_for(a), only={"x"})
        (local / "y").write_bytes(b"2")
        st.write_marker(local, "o/r", st.marker_for(b), only={"y"})
        s.save_to_drive(b)
        self.assertTrue(st.is_complete(drive, st.marker_for(a)))
        self.assertTrue(st.is_complete(drive, st.marker_for(b)))


class Flux3Workflow(unittest.TestCase):
    def test_api_workflow_matches_the_workstation_ui_workflow(self):
        # ComfyUI 0.43 has no CLIPLoader type "flux" for Flux3's Qwen3-VL encoder; Flux3 uses Flux2's latent.
        d = os.path.join(os.path.dirname(__file__), "..", "workflows")
        api = json.load(open(os.path.join(d, "flux3-klein.api.json")))
        kinds = {n["class_type"]: n["inputs"] for n in api.values()}
        self.assertEqual(kinds["CLIPLoader"]["type"], "flux3")
        self.assertIn("EmptyFlux2LatentImage", kinds)
        self.assertEqual(kinds["KSampler"]["sampler_name"], "er_sde")


class Wan22Workflow(unittest.TestCase):
    def test_wan_uses_its_own_video_workflow(self):
        from notebook_code import comfyui_server as cs
        e = catalog.by_id(catalog.load())["wan22-5b-comfy"]
        self.assertEqual(e["workflow"], "wan22-5b.api.json")
        graph, _ = cs.apply_prompt(cs.load_workflow(e["workflow"]), "a fox", width=832, height=480, seconds=5)
        latent = next(n["inputs"] for n in graph.values() if n["class_type"] == "Wan22ImageToVideoLatent")
        self.assertEqual((latent["width"], latent["height"], latent["length"]), (832, 480, 121))
        kinds = {n["class_type"] for n in graph.values()}
        self.assertTrue({"CreateVideo", "SaveVideo", "ModelSamplingSD3"} <= kinds)
        clip = next(n["inputs"] for n in graph.values() if n["class_type"] == "CLIPLoader")
        self.assertEqual(clip["type"], "wan")


class MiniMaxH3Image(unittest.TestCase):
    """MiniMax-H3-Image: one 6-step workflow, a quant per runtime, every file shared through comfy-minimax-h3."""
    IDS = {"l4": "minimax-h3-image-l4-comfy", "a100": "minimax-h3-image-comfy", "g4": "minimax-h3-image-g4-comfy"}

    def setUp(self):
        self.by = catalog.by_id(catalog.load())

    def test_workflow_is_the_distilled_6_step_schedule(self):
        from notebook_code import comfyui_server as cs
        graph, seed = cs.apply_prompt(cs.load_workflow("minimax-h3-image.api.json"), "a lighthouse", width=3000,
                                      height=2010, steps=6, seed=7)
        cond = next(n["inputs"] for n in graph.values() if n["class_type"] == "MiniMaxH3ImageConditioning")
        self.assertEqual((cond["prompt"], cond["width"], cond["height"]), ("a lighthouse", 2976, 1984))  # 32 px grid
        ks = next(n["inputs"] for n in graph.values() if n["class_type"] == "KSampler")
        self.assertEqual((ks["steps"], ks["cfg"], ks["sampler_name"], ks["scheduler"], ks["seed"]),
                         (6, 1.0, "euler", "simple", 7))
        self.assertEqual(ks["latent_image"], [next(k for k, n in graph.items()
                                                   if n["class_type"] == "MiniMaxH3ImageConditioning"), 1])
        clip = next(n["inputs"] for n in graph.values() if n["class_type"] == "CLIPLoader")
        self.assertEqual(clip["type"], "minimax")

    def test_one_quant_per_runtime_and_where_each_fits(self):
        from notebook_code import recommend
        plan = recommend._ENGINE_PREFETCH["comfyui"]
        self.assertIn(self.IDS["l4"], plan["l4"])
        self.assertIn(self.IDS["a100"], plan["a100_80"])
        self.assertIn(self.IDS["g4"], plan["g4"])
        dit = lambda e: next(f for x in e["extra_downloads"] for f in x["files"] if "diffusion_models/" in f)
        self.assertIn("w4a8", dit(self.by[self.IDS["l4"]]))            # 12.6 GB: the one that fits 24 GB
        self.assertIn("int8", dit(self.by[self.IDS["a100"]]))
        self.assertEqual(dit(self.by[self.IDS["a100"]]), dit(self.by[self.IDS["g4"]]))   # one copy on Drive
        self.assertIn("nvfp4", self.by[self.IDS["g4"]]["files"][0])     # the G4 video build's encoder
        self.assertIsNone(catalog.why_not(self.by[self.IDS["l4"]], 22.5, 53, 200, "89"))
        self.assertIsNone(catalog.why_not(self.by[self.IDS["a100"]], 80, 167, 351, "80"))
        self.assertIsNone(catalog.why_not(self.by[self.IDS["g4"]], 95.6, 167, 253, "120"))
        self.assertTrue(catalog.why_not(self.by[self.IDS["g4"]], 80, 167, 351, "80"))   # NVFP4 needs Blackwell
        for e in (self.by[i] for i in self.IDS.values()):
            self.assertEqual((e["workflow"], e["default_steps"], e["weights_dir"]),
                             ("minimax-h3-image.api.json", 6, "comfy-minimax-h3"))
            self.assertEqual(e["comfyui_pin"], "v0.45.4")              # MiniMaxH3ImageConditioning arrived in 0.45

    def test_loaders_take_this_models_files_in_the_shared_folder(self):
        from notebook_code import comfyui_server as cs
        root = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, root, True)
        for rel in ("diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
                    "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors",
                    "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors",
                    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                    "vae/minimax_h3_image_vae_fp16.safetensors", "vae/minimax_h3_video_vae_fp16.safetensors"):
            (root / rel).parent.mkdir(parents=True, exist_ok=True); (root / rel).write_bytes(b"x")
        pick = lambda wf, mid: {n["class_type"]: n["inputs"] for n in cs.bind_files(
            cs.load_workflow(wf), root, cs.own_files(self.by[mid])).values()}
        l4, g4 = (pick("minimax-h3-image.api.json", self.IDS[r]) for r in ("l4", "g4"))
        self.assertEqual(l4["UNETLoader"]["unet_name"], "minimax_h3_image_pruned_w4a8.safetensors")
        self.assertEqual(g4["UNETLoader"]["unet_name"], "minimax_h3_image_pruned_int8_convrot.safetensors")
        self.assertEqual(g4["CLIPLoader"]["clip_name"], "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
        self.assertEqual(l4["VAELoader"]["vae_name"], "minimax_h3_image_vae_fp16.safetensors")
        # the L4 video model no longer picks up the A100's full-size DiT that now sits in the same folder
        video = pick("minimax-h3-t2v.api.json", "minimax-h3-l4-comfy")
        self.assertEqual(video["UNETLoader"]["unet_name"], "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
        self.assertIsNone(cs.own_files({"files": ["*"]}))            # glob entries keep the whole folder

    def test_a_models_comfyui_release_gets_its_own_folder_and_wheels(self):
        # the notebook takes the newer of the default and a model's own release, whichever moves ahead
        self.assertEqual(max(["v0.45.4", "v0.46.0"], key=install.version_key), "v0.46.0")
        self.assertEqual(max(["v0.45.4", "v0.45.10"], key=install.version_key), "v0.45.10")
        self.assertIn("v0.45.4", install.comfyui_wheelhouse("/b", "v0.45.4"))
        self.assertIn(install.COMFYUI_PIN, install.comfyui_wheelhouse("/b"))
        names, orig = [], install.local_tree
        install.local_tree = lambda name, *a, **k: names.append(name) or "/content/" + name
        try:
            with tempfile.TemporaryDirectory() as d:
                install.ensure_comfyui(d, run=lambda cmd: None, log=lambda *a: None, pin="v99.0.0")
                install.ensure_comfyui(d, run=lambda cmd: None, log=lambda *a: None, pin="v0.0.1")
        finally:
            install.local_tree = orig
        self.assertEqual(names, ["ComfyUI-v99.0.0", f"ComfyUI-{install.COMFYUI_PIN}"])   # never an older release


class MayaBuildCache(unittest.TestCase):
    """Maya compiles its engine at the first start (over an hour on the A100); the build is kept on Drive per GPU."""

    def make_build(self, root, archs):
        b = Path(root, "build"); b.mkdir(parents=True, exist_ok=True)
        (b / "maya").write_bytes(b"\x7fELF")
        (b / "MAYA-BUILD.json").write_text(json.dumps({"archs": archs, "src": "abc"}))
        Path(root, ".venv", "bin").mkdir(parents=True, exist_ok=True)
        Path(root, ".venv", "bin", "python").write_text("py")

    def test_save_then_restore_per_architecture(self):
        with tempfile.TemporaryDirectory() as d:
            root, builds, fresh = Path(d, "maya"), Path(d, "engines"), Path(d, "fresh")
            self.make_build(root, [80])
            self.assertTrue(install.save_maya_build(root, builds, "80", log=lambda *a: None))
            self.assertTrue(Path(install.maya_build_tar(builds, "80")).is_file())
            self.assertFalse(install.save_maya_build(root, builds, "80", log=lambda *a: None))   # same stamp: kept
            self.assertFalse(Path(install.maya_build_tar(builds, "120")).exists())             # G4's is its own
            fresh.mkdir()
            self.assertFalse(install.maya_build_ready(fresh))
            self.assertTrue(install.restore_maya_build(fresh, builds, "80", log=lambda *a: None))
            self.assertTrue(Path(fresh, ".venv", "bin", "python").is_file())
            self.assertFalse(install.restore_maya_build(Path(d, "g4"), builds, "120", log=lambda *a: None))

    def test_a_cut_off_tarball_means_a_compile_not_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            Path(install.maya_build_tar(d, "80")).write_bytes(b"cut off")
            def run(cmd):
                raise RuntimeError("tar: Unexpected EOF")
            self.assertFalse(install.restore_maya_build(Path(d, "maya"), d, "80", run=run, log=lambda *a: None))

    def test_first_start_gets_an_extra_hour_only_without_a_build(self):
        e = catalog.by_id(catalog.load())["glm-maya-s"]
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(backends.start_build_seconds(e, {"maya": d}), backends.MAYA_BUILD_SECONDS)
            self.make_build(d, [80])
            self.assertEqual(backends.start_build_seconds(e, {"maya": d}), 0)
        self.assertEqual(backends.start_build_seconds({"backend": "llama"}, {}), 0)

    def test_the_notebook_restores_this_gpus_build(self):
        from notebook_code import make_engine_notebooks as m
        src = Path(m.__file__).read_text()
        self.assertIn('install.ensure_maya(BUILDS, refresh=REFRESH_WHEELS, arch=G[\\"arch\\"])', src)


class StrataStartChecks(unittest.TestCase):
    """`strata launch` checks the loaded model before it exits; its server can answer before that check is done."""
    class Proc:
        def __init__(self, codes):
            self.codes, self.args, self.pid = list(codes), ["strata", "launch"], 0

        def poll(self):
            return self.codes.pop(0) if len(self.codes) > 1 else self.codes[0]

    class Store:
        progress = {}

        def resolve(self, entry, protect=()):
            return "/models/x"

    def test_not_ready_until_the_launcher_exits_and_one_retry_on_a_failed_check(self):
        from notebook_code import hub as hubmod
        e = {"id": "s", "name": "S", "backend": "strata", "repo": "o/s", "files": ["*"], "size_gb": 1,
             "contexts": [[10, 4096]]}
        procs = [self.Proc([None, None, 1]), self.Proc([None, None, 0])]   # first launch's check fails
        launched, logs = [], []

        def launch(entry, path, ctx, bins, log_dir):
            launched.append(backends.Engine(entry, ctx, procs[len(launched)], 1, "/nonexistent.log"))
            return launched[-1]
        orig = backends.subprocess.run
        backends.subprocess.run = lambda *a, **k: None
        try:
            h = hubmod.Hub([e], 24, self.Store(), {}, "/tmp", launch=launch, serving=lambda *a, **k: True,
                           gpu_used=lambda: None, sleep=lambda s: None, log=logs.append, ready_timeout=600)
            h._load("s")
            self.assertEqual(len(launched), 2)
            self.assertIs(h.engine, launched[1])
        finally:
            backends.subprocess.run = orig
            h.shutdown()
        self.assertIsNone(h.engine)
        self.assertTrue(any("starting it again" in m for m in logs))

    def test_flash_next_strata_builds_copy_to_local_disk(self):
        # Their per-layer embedding table is read in random 4 KB pieces, too slow over the Drive mount.
        for e in catalog.load():
            if e.get("backend") == "strata" and "Flash-Next" in e["repo"]:
                self.assertTrue(e.get("disk_stream"), e["id"])


class RuntimeEngineModelLayout(unittest.TestCase):
    def test_every_planned_model_fits_its_runtime(self):
        from notebook_code import recommend
        by = catalog.by_id(catalog.load())
        for rt, eng, mid in recommend.notebook_plan():
            r = recommend.RUNTIMES[rt]
            why = catalog.why_not(by[mid], r["vram_gb"], r["ram_gb"], r["disk_gb"], r["arch"])
            self.assertIsNone(why, f"{rt}/{eng}/{mid}: {why}")

    def test_one_notebook_per_runtime_engine_model(self):
        from notebook_code import make_engine_notebooks as m, recommend
        root = os.path.join(os.path.dirname(__file__), "..", "..")
        plan = recommend.notebook_plan()
        self.assertIn(("g4", "basalt", "basalt-flash-next-nvfp4-dq6k"), plan)
        self.assertIn(("g4", "hyperqwen", "hyperqwen-qwen3.8-27b-dflash2"), plan)   # Qwen3.8-27B: 315 tok/s
        self.assertEqual([x for x in plan if x[1] in ("ninfer", "strata_nvfp4")],      # Qwen4 with DFlash2, and
                         [("g4", "ninfer", "ninfer-qwen4-35b-a3b"),                 # Flash-Next (175 tok/s, ahead
                          ("g4", "ninfer", "ninfer-qwen3.8-flash-next")])           # of Basalt's 145)
        self.assertIn(("l4", "comfyui", "minimax-h3-l4-comfy"), plan)
        self.assertEqual({rt for rt, _, _ in plan}, {"t4", "l4", "a100", "g4"})
        self.assertIn(("a100", "maya", "deepseek-maya-xs"), plan)             # 282 GB: on the A100's 351 GB NVMe scratch
        self.assertNotIn(("g4", "maya", "deepseek-maya-xs"), plan)            # G4 disk ~240 GB
        on_disk = {os.path.relpath(p, root) for rt in recommend.RUNTIMES
                   for p in glob.glob(os.path.join(root, "notebooks", recommend.RUNTIMES[rt]["folder"], "*", "*.ipynb"))}
        # Every notebook is one runtime+engine+model of the plan, plus the Tela vs ComfyUI H3 benchmark.
        from notebook_code import h3_bench
        self.assertEqual(on_disk, {recommend.model_notebook(*x) for x in plan}
                         | {m.bench_notebook(rt) for rt in h3_bench.PLANS})
        self.assertEqual(sorted(h3_bench.PLANS), ["g4", "l4"])      # Tela has no A100 (sm_80) kernels
        bench = "".join("".join(c["source"]) for c in m.build_bench_notebook("g4")["cells"])
        for mid in (mid for _e, mid in h3_bench.PLANS["g4"]):
            self.assertIn(mid, bench)
        nb = m.build_notebook("comfyui", "a100", "minimax-h3-comfy")
        text = "".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn('MODEL = "minimax-h3-comfy"', text)
        self.assertIn("A100 80 GB", text)
        self.assertIn("notebooks/a100/comfyui/minimax-h3-comfy.ipynb", text)     # its Colab badge


class SingleModelSelection(unittest.TestCase):
    """Each notebook downloads and serves exactly the one model picked in its MODEL dropdown."""

    def selection(self, engine, vram, model, arch=None):
        from notebook_code import make_engine_notebooks, recommend
        nb = make_engine_notebooks.build_notebook(engine)
        cfg = next("".join(c["source"]) for c in nb["cells"] if 'MODEL = "recommended"' in "".join(c["source"]))
        block = cfg[cfg.index("# The ONE model"):cfg.index("PREFETCH = [MODEL]") + len("PREFETCH = [MODEL]")]
        block = block.replace('MODEL = "recommended"', f"MODEL = {model!r}", 1)
        all_ = catalog.load()
        ns = {"catalog": catalog, "ENGINE": engine, "VRAM": vram, "G": {"name": "fake"}, "RAM_GB": None, "DISK_GB": None, "ARCH": arch,
              "ENTRIES": catalog.for_engines(all_, [engine]),
              "PLAN": recommend.for_engine(engine, vram, all_, arch=arch)}
        exec(block, ns)
        return ns

    def test_dropdown_lists_only_this_engines_models(self):
        from notebook_code import make_engine_notebooks
        choices = make_engine_notebooks._model_choices("vllm")
        self.assertEqual(choices[0], "recommended")
        by = catalog.by_id(catalog.load())
        self.assertTrue(all(by[m]["backend"] == "vllm" for m in choices[1:]))

    def test_recommended_resolves_to_one_fitting_model(self):
        for engine, vram in (("llama", 24.2), ("llama", 102.6), ("vllm", 42.9), ("strata", 102.6), ("maya", 102.6)):
            ns = self.selection(engine, vram, "recommended")
            self.assertEqual(len(ns["PREFETCH"]), 1, engine)           # never a list of several large models
            self.assertTrue(catalog.fits(catalog.by_id(catalog.load())[ns["MODEL"]], vram))

    def test_explicit_pick_is_used_and_checked(self):
        self.assertEqual(self.selection("llama", 102.6, "qwen3.8-27b-q8")["PREFETCH"], ["qwen3.8-27b-q8"])
        with self.assertRaises(AssertionError):                          # does not fit an L4
            self.selection("llama", 24.2, "ornith-1.5-122b-q4")
        with self.assertRaises(AssertionError):                          # another engine's model
            self.selection("llama", 102.6, "qwen3.8-27b-fp8")

    def test_hub_serves_only_the_selected_model(self):
        from notebook_code import make_engine_notebooks
        nb = make_engine_notebooks.build_notebook("llama")
        text = "".join("".join(c["source"]) for c in nb["cells"]
                       if make_engine_notebooks.PAYLOAD_TAG not in c.get("metadata", {}).get("tags", []))
        self.assertIn('args += ["--models", MODEL]', text)
        self.assertIn('CONNECTION = "google"', text)
        self.assertIn("tunnel.choose_connection(", text)                          # picked in a prompt, not code
        self.assertNotIn("npx", text)                                    # dsh runs only when asked (cell 6b)

    def test_only_filter(self):
        entries = catalog.load()
        self.assertEqual([e["id"] for e in catalog.only(entries, ["qwen3.8-27b-q8"])], ["qwen3.8-27b-q8"])
        with self.assertRaises(catalog.CatalogError):
            catalog.only(entries, ["no-such-model"])


class RuntimeFit(unittest.TestCase):
    """Fit checks use VRAM, system RAM and local disk. Numbers are the user's real Colab runtimes."""
    L4 = dict(vram_gb=24.2, ram_gb=55.5, disk_gb=253.0)
    A100 = dict(vram_gb=85.9, ram_gb=175.2, disk_gb=350.0)    # /mnt/local-scratch
    G4 = dict(vram_gb=102.6, ram_gb=185.5, disk_gb=253.0)     # no scratch disk

    def why(self, mid, rt):
        return catalog.why_not(catalog.by_id(catalog.load())[mid], **rt)

    def test_offload_models_must_fit_vram_plus_ram(self):
        self.assertIn("VRAM+RAM", self.why("glm-maya-s24", self.L4))      # 96 GB pack, 80 GB of memory
        self.assertIsNone(self.why("glm-maya-s24", self.A100))
        self.assertIsNone(self.why("flash-next-strata-q2", self.L4))        # 66 GB fits 24 + 55

    def test_downloads_must_fit_the_local_disk(self):
        self.assertIn("disk", self.why("deepseek-maya-xs", self.G4))      # 282 GB on a 253 GB disk
        self.assertIsNone(self.why("deepseek-maya-xs", self.A100))         # fits the 350 GB scratch SSD
        self.assertIsNone(self.why("deepseek-v4.1-flash-1017-iq1s", self.G4))   # 233 GB + headroom < 253

    def test_streamed_engram_does_not_count_as_resident(self):
        e = catalog.by_id(catalog.load())["deepseek-v4.1-flash-1017-iq1s"]
        self.assertLess(catalog.resident_gb(e), e["size_gb"])
        self.assertTrue(catalog.fits(e, 85.9, ram_gb=60, disk_gb=300))     # 122 GB resident < 86 + 60

    def test_vram_only_check_is_unchanged_without_ram_and_disk(self):
        e = catalog.by_id(catalog.load())["glm-maya-s24"]
        self.assertTrue(catalog.fits(e, 24.2))

    def test_recommendations_respect_ram_and_disk(self):
        from notebook_code import recommend
        plan = recommend.for_engine("maya", **self.L4)
        by = catalog.by_id(catalog.load())
        self.assertTrue(all(catalog.fits(by[m], **self.L4) for m in plan["prefetch"]))
        self.assertNotIn("deepseek-maya-xs", recommend.for_engine("maya", **self.G4)["prefetch"])

    def test_local_models_dir_prefers_the_larger_disk(self):
        from notebook_code import workspace
        a, b = tempfile.mkdtemp(), tempfile.mkdtemp()
        free = {a: 350e9, b: 250e9}
        old = os.environ.pop("COLAB_LLM_LOCAL_MODELS", None)
        try:
            self.assertEqual(str(workspace.pick_local_models((a, b), free_bytes=free.get)), os.path.join(a, "models"))
            self.assertEqual(str(workspace.pick_local_models(("/nonexistent-disk", b), free_bytes=free.get)),
                             os.path.join(b, "models"))
            os.environ["COLAB_LLM_LOCAL_MODELS"] = "/x/models"
            self.assertEqual(str(workspace.pick_local_models((a, b), free_bytes=free.get)), "/x/models")
        finally:
            os.environ.pop("COLAB_LLM_LOCAL_MODELS", None)
            if old is not None:
                os.environ["COLAB_LLM_LOCAL_MODELS"] = old

    def test_model_disk_counts_cached_models_as_available(self):
        from notebook_code.store import model_disk_gb
        root = tempfile.mkdtemp()
        d = os.path.join(root, "m")
        os.makedirs(d)
        open(os.path.join(d, "w.gguf"), "wb").write(b"x" * 10**6)
        write_marker(d, "org/m")
        free = shutil.disk_usage(root).free / 1e9
        self.assertGreaterEqual(model_disk_gb(root), round(free, 1))


class HyperQwenAndNInfer(unittest.TestCase):
    L4, A100, G4 = (24.2, "89"), (85.9, "80"), (102.6, "120")

    def ids(self, engine, gpu):
        return [e["id"] for e in catalog.visible(catalog.for_engines(catalog.load(), [engine]), gpu[0], arch=gpu[1])]

    def test_catalog_fit_by_runtime(self):
        self.assertEqual(self.ids("hyperqwen", self.L4), [])                 # 22.5 GiB is under the 24 GB target
        self.assertEqual(self.ids("hyperqwen", self.A100), ["hyperqwen-qwen3.8-27b-batch"])   # sm80 spec fault
        self.assertEqual(len(self.ids("hyperqwen", self.G4)), 3)
        self.assertEqual(self.ids("ninfer", self.A100), [])
        self.assertEqual(self.ids("ninfer", self.L4), [])
        self.assertEqual(len(self.ids("ninfer", self.G4)), 5)
        e = catalog.by_id(catalog.load())["ninfer-qwen3.8-27b"]
        self.assertIn("sm_120", catalog.why_not(e, 85.9, arch="80"))
        self.assertIsNone(catalog.why_not(e, 85.9))                          # arch unknown -> not checked

    def test_recommended_picks(self):
        from notebook_code import recommend

        def rec(eng, gpu):
            return recommend.for_engine(eng, gpu[0], arch=gpu[1])["prefetch"]
        self.assertEqual(rec("hyperqwen", self.A100), [])        # TensorFold is faster on the A100
        self.assertEqual(rec("hyperqwen", self.G4), ["hyperqwen-qwen3.8-27b-dflash2", "hyperqwen-qwen3.8-27b-mtp"])
        self.assertEqual(rec("ninfer", self.G4), ["ninfer-qwen4-35b-a3b", "ninfer-qwen3.8-flash-next"])   # Qwen3.8-27B: HyperQwen is faster
        self.assertEqual(rec("ninfer", self.A100), [])

    def test_hyperqwen_disk_counts_the_prepared_copy(self):
        e = catalog.by_id(catalog.load())["hyperqwen-qwen3.8-27b-mtp"]
        self.assertIsNone(catalog.why_not(e, 102.6, disk_gb=50))             # 19.5 Drive cache + 19.5 copy + 8
        self.assertIn("disk", catalog.why_not(e, 102.6, disk_gb=40))

    def test_ninfer_command_and_env(self):
        e = catalog.by_id(catalog.load())["ninfer-qwen3.8-27b-nvfp4"]
        cmd = backends.command(e, "/m/ninfer-qwen3.8-27b-nvfp4/qwen3_8_27b_nvfp4.ninfer", 240000,
                               {"ninfer": "/opt/nf/apps/ninfer-serve"})
        self.assertEqual(cmd[:2], ["/opt/nf/apps/ninfer-serve", "/m/ninfer-qwen3.8-27b-nvfp4/qwen3_8_27b_nvfp4.ninfer"])
        flags = {a: b for a, b in zip(cmd[2:], cmd[3:]) if a.startswith("--") and not b.startswith("--")}
        self.assertEqual((flags["--host"], flags["--port"], flags["--model-id"], flags["--max-context"]),
                         ("127.0.0.1", "30040", "ninfer-qwen3.8-27b-nvfp4", "240000"))
        self.assertEqual((flags["--spec"], flags["--draft-tokens"], flags["--proposal-head"]), ("mtp", "3", "optimized"))
        self.assertIn("--no-thinking", cmd)
        env = backends.env_for(e, {"ninfer": "/opt/nf/apps/ninfer-serve"})
        self.assertTrue(env["LD_LIBRARY_PATH"].startswith("/opt/nf/lib"))
        from notebook_code.store import ModelStore
        tmp = tempfile.mkdtemp()
        store = ModelStore(os.path.join(tmp, "d"), os.path.join(tmp, "l"), log=lambda *_: None)
        self.assertEqual(store.model_path(e).name, "qwen3_8_27b_nvfp4.ninfer")
        shutil.rmtree(tmp, ignore_errors=True)

    def test_hyperqwen_command_and_env(self):
        e = catalog.by_id(catalog.load())["hyperqwen-qwen3.8-27b-dflash2"]
        cmd = backends.command(e, "/m/hq", 131072, {"hyperqwen": "/content/HyperQwen", "python": "py"})
        self.assertEqual(cmd[:3], ["py", "-m", "notebook_code.hyperqwen_launch"])
        flags = dict(zip(cmd[3::2], cmd[4::2]))
        self.assertEqual((flags["--mode"], flags["--spec"], flags["--port"], flags["--ctx"]),
                         ("single", "dflash2", "30030", "131072"))
        os.environ["VLLM_API_KEY"] = "x"
        try:
            self.assertNotIn("VLLM_API_KEY", backends.env_for(e))           # no key -> binds 127.0.0.1
        finally:
            del os.environ["VLLM_API_KEY"]

    def test_hyperqwen_launch_env(self):
        from notebook_code import hyperqwen_launch as hl
        tmp = tempfile.mkdtemp()
        drafter = os.path.join(tmp, "dflash2")
        os.makedirs(drafter)
        open(os.path.join(drafter, "model.safetensors"), "w").close()
        env = hl.launch_env("/p", 30030, 131072, "single", "dflash2", drafter=drafter, base={"VLLM_API_KEY": "k"})
        self.assertEqual((env["MODEL"], env["PORT"], env["MAX_LEN"], env["SPEC"], env["CTX"], env["DRAFT"]),
                         ("/p", "30030", "131072", "dflash2", "long", drafter))
        self.assertNotIn("VLLM_API_KEY", env)
        self.assertEqual(env["HOST"], "127.0.0.1")                          # loopback only; the hub does auth
        self.assertIn('{"enable_thinking":false}', env["EXTRA_ARGS"])           # reasoning off, as in the reference
        self.assertNotIn(" ", env["EXTRA_ARGS"].split("=", 1)[1])               # survives HyperQwen's word split
        self.assertNotIn("EXTRA_ARGS", hl.launch_env("/p", 1, 1, "batch", "off", base={}, thinking=True))
        self.assertEqual(hl.launch_env("/p", 1, 65536, "single", "mtp", base={})["CTX"], "fast")
        batch = hl.launch_env("/p", 1, 150000, "batch", "off", base={})
        self.assertNotIn("SPEC", batch)
        self.assertTrue(hl.script_for("/r", "batch").endswith("batch/start_qwen.sh"))
        with self.assertRaises(SystemExit):
            hl.launch_env("/p", 1, 1, "single", "dflash2", drafter=os.path.join(tmp, "none"), base={})
        shutil.rmtree(tmp, ignore_errors=True)

    def test_hyperqwen_prepare_runs_once_on_a_copy(self):
        from notebook_code import hyperqwen_launch as hl
        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, "models", "hq")
        os.makedirs(os.path.join(src, "dflash2"))
        open(os.path.join(src, "config.json"), "w").write("{}")
        open(os.path.join(src, ".complete.json"), "w").write('{"repo": "x"}')
        calls = []

        class R:
            returncode = 0

        def run(cmd, cwd=None):
            calls.append(cmd)
            open(os.path.join(cmd[2], "touched"), "a").write("x")          # scripts rewrite files in place
            return R()
        dest = hl.prepare("/root", src, "py", run=run, log=lambda *_: None)
        self.assertEqual(len(calls), 4)
        self.assertFalse(os.path.exists(os.path.join(src, "touched")))     # the download is never modified
        self.assertFalse(os.path.exists(os.path.join(dest, "dflash2")))
        hl.prepare("/root", src, "py", run=run, log=lambda *_: None)
        self.assertEqual(len(calls), 4)                                      # reused while the source is unchanged
        open(os.path.join(src, ".complete.json"), "w").write('{"repo": "y"}')
        hl.prepare("/root", src, "py", run=run, log=lambda *_: None)
        self.assertEqual(len(calls), 8)
        shutil.rmtree(tmp, ignore_errors=True)

    def test_ninfer_install_refuses_other_gpus(self):
        with self.assertRaises(install.InstallError):
            install.ensure_ninfer("/tmp/x", "80", run=lambda c: "")

    def test_ninfer_dep_builds_only_when_too_old(self):
        self.assertEqual(install.ninfer_dep_commands((2, 9), (8, 5)), [])
        self.assertEqual(len(install.ninfer_dep_commands((2, 1), (8, 5))), 2)   # Ubuntu 22.04 liburing 2.1
        self.assertEqual(len(install.ninfer_dep_commands((2, 9), (7, 81))), 2)  # Ubuntu 22.04 libcurl 7.81

    def test_hyperqwen_build_applies_patches_to_the_venv(self):
        cmds = install.hyperqwen_build_commands("/content/HyperQwen", install.HYPERQWEN_PIN, python="python3")
        text = "\n".join(cmds)
        self.assertIn("-r docker/requirements.txt", text)        # HyperQwen's own vLLM pin, whatever version
        self.assertIn("flashinfer-cubin==$FIV", text)
        deps = next(c for c in cmds if "-r docker/requirements.txt" in c)
        self.assertEqual(deps.count("-r docker/requirements.txt"), 2)          # FlashInfer index, else PyPI alone
        self.assertIn(" || ", deps)
        self.assertIn("WARNING: flashinfer-cubin", next(c for c in cmds if "flashinfer-cubin" in c))
        self.assertLess(text.index("-r docker/requirements.txt"), text.index("bash patches/apply.sh"))
        self.assertIn(install.HYPERQWEN_PIN, text)

    def test_notebooks_exist_and_install_their_engine(self):
        from notebook_code import make_engine_notebooks
        for engine, call in (("hyperqwen", "install.ensure_hyperqwen("), ("ninfer", "install.ensure_ninfer(")):
            nb = make_engine_notebooks.build_notebook(engine)
            text = "".join("".join(c["source"]) for c in nb["cells"])
            self.assertIn(call, text)
            self.assertIn(f'ENGINE   = "{engine}"', text)


class PrepareOnCpu(unittest.TestCase):
    """A CPU runtime downloads models straight to Drive and builds engines for a GPU it does not have."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.repo_files = {"org/m": [("config.json", 2), ("model-1.safetensors", 5), ("model-2.safetensors", 7),
                                     ("onnx/model.onnx", 9), ("README.md", 3)],
                           "org/draft": [("config.json", 4), ("model.safetensors", 6)]}
        self.fetched = []

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def lister(self, repo, token=None):
        return self.repo_files[repo]

    def fetch(self, repo, path, dest, token=None):
        self.fetched.append((repo, path))
        size = dict(self.repo_files[repo])[path]
        out = os.path.join(dest, path)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        open(out, "wb").write(b"x" * size)
        return out

    def store(self):
        return ModelStore(os.path.join(self.tmp, "drive"), os.path.join(self.tmp, "local"), log=lambda *_: None)

    def entry(self, **kw):
        e = {"id": "m", "backend": "vllm", "repo": "org/m", "files": ["*.json", "*.safetensors"],
             "exclude": ["onnx/*"], "size_gb": 0.0, "contexts": [[1, 1024]],
             "extra_downloads": [{"repo": "org/draft", "files": ["*"], "subdir": "drafter"}]}
        e.update(kw)
        return e

    def test_select_files_matches_snapshot_semantics(self):
        from notebook_code.store import select_files
        files = self.repo_files["org/m"]
        self.assertEqual([p for p, _ in select_files(files, ["*.safetensors"])],
                         ["model-1.safetensors", "model-2.safetensors"])
        self.assertEqual([p for p, _ in select_files(files, ["onnx/"])], ["onnx/model.onnx"])
        self.assertEqual(len(select_files(files, None, ["*.md"])), 4)

    def test_download_to_drive_one_file_at_a_time_then_resume(self):
        st = self.store()
        drive = st.download_to_drive(self.entry(), lister=self.lister, fetch=self.fetch)
        self.assertTrue(is_complete(drive))
        listed = json.load(open(os.path.join(drive, MARKER)))["files"]
        self.assertEqual(sorted(listed), ["config.json", "drafter/config.json", "drafter/model.safetensors",
                                          "model-1.safetensors", "model-2.safetensors"])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "local", ".staging", "m")))  # staging cleaned
        os.remove(os.path.join(drive, "model-2.safetensors"))
        os.remove(os.path.join(drive, MARKER))
        self.fetched.clear()
        st.download_to_drive(self.entry(), lister=self.lister, fetch=self.fetch)
        self.assertEqual(self.fetched, [("org/m", "model-2.safetensors")])           # only the missing file
        self.fetched.clear()
        st.download_to_drive(self.entry(), lister=self.lister, fetch=self.fetch)
        self.assertEqual(self.fetched, [])                                           # complete: nothing to do
        self.assertTrue(st.state(self.entry())["on_drive"])

    def test_failed_copy_leaves_drive_incomplete(self):
        roomy_disk(self)
        def bad_copy(src, dst, on_bytes=None):
            raise OSError("Drive upload limit")
        with self.assertRaises(OSError):
            self.store().download_to_drive(self.entry(), lister=self.lister, fetch=self.fetch, copier=bad_copy)
        self.assertFalse(is_complete(os.path.join(self.tmp, "drive", "models", "m")))

    def test_download_to_drive_refuses_engine_managed_and_checks_model_file(self):
        with self.assertRaises(StoreError):
            self.store().download_to_drive(self.entry(engine_download=True), lister=self.lister, fetch=self.fetch)
        with self.assertRaises(StoreError):
            self.store().download_to_drive(self.entry(id="m2", model_file="missing.gguf"),
                                           lister=self.lister, fetch=self.fetch)

    def test_pick_uses_the_target_not_this_runtime(self):
        from notebook_code import prepare
        self.assertEqual(prepare.pick("ninfer", "g4")["backend"], "ninfer")    # no notebook, still preparable
        self.assertEqual(prepare.pick("hyperqwen", "a100")["id"], "hyperqwen-qwen3.8-27b-batch")
        with self.assertRaises(ValueError):
            prepare.pick("ninfer", "a100")                                           # no NInfer model on sm_80
        with self.assertRaises(ValueError):
            prepare.pick("llama", "l4", "ornith-1.5-122b-q4")                        # does not fit an L4
        with self.assertRaises(ValueError):
            prepare.pick("llama", "g4", "qwen3.8-27b-fp8")                           # another engine's model
        with self.assertRaises(ValueError):
            prepare.pick("llama", "h100")

    def test_prepare_runs_download_and_build_together(self):
        from notebook_code import prepare
        started = []
        both = threading.Barrier(2, timeout=10)                  # deadlocks unless the two run concurrently

        class FakeStore:
            def download_to_drive(self, entry):
                started.append("download")
                both.wait()
                return "/drive/models/" + entry["id"]

        def builder(engine, target, builds, refresh=False, log=None):
            started.append("build")
            both.wait()
            return builds + "/cache"
        r = prepare.prepare("g4", "vllm", "recommended", drive_dir="/d", store=FakeStore(), engine_builder=builder,
                            log=lambda *_: None)
        self.assertEqual(r["errors"], {})
        self.assertEqual((r["engine_cache"], r["drive_path"]), ("/d/engines/cache", "/drive/models/" + r["model"]))

        def broken(*a, **k):
            raise install.InstallError("nvcc not found")
        r = prepare.prepare("g4", "vllm", do_download=False, engine_builder=broken, log=lambda *_: None)
        self.assertIn("nvcc not found", r["errors"]["engine"])

    def test_compiled_engines_are_left_to_the_gpu_on_small_runtimes(self):
        from notebook_code import prepare
        with self.assertRaises(prepare.Skipped):
            prepare.build_engine("ninfer", "g4", self.tmp, threads=2)
        r = prepare.prepare("g4", "llama", do_download=False, log=lambda *_: None,
                            engine_builder=None, force_compile=False) if os.cpu_count() < 8 else None
        if r is not None:
            self.assertEqual(r["errors"], {})
            self.assertIn("llama", r["skipped"]["engine"])

    def test_engine_caches_skip_the_local_install(self):
        builds = os.path.join(self.tmp, "builds")
        os.makedirs(builds)
        for tar in (install.ninfer_tarball(builds), install.hyperqwen_tarball(builds)):
            open(tar, "w").close()
        never = lambda cmd: self.fail(f"ran {cmd}")                                   # noqa: E731
        self.assertEqual(install.ensure_ninfer(builds, "120", run=never, install_now=False, log=lambda *a: None),
                         install.ninfer_tarball(builds))
        self.assertEqual(install.ensure_hyperqwen(builds, run=never, install_now=False, log=lambda *a: None),
                         install.hyperqwen_tarball(builds))
        ran = []
        wheels = install.ensure_vllm(builds, run=ran.append, install_now=False, log=lambda *a: None)
        self.assertEqual(len(ran), 1)
        self.assertIn("pip wheel", ran[0])                                          # cached, never installed here
        install.ensure_vllm(builds, run=ran.append, install_now=False, log=lambda *a: None)
        self.assertEqual(len(ran), 1)                                                # COMPLETE marker: no re-download
        self.assertTrue(os.path.isfile(os.path.join(wheels, "COMPLETE")))

    def test_runtime_targets(self):
        from notebook_code import runtimes
        self.assertEqual(runtimes.specs("G4")[3], "120")
        self.assertEqual(runtimes.specs("a100")[3], "80")

    def test_prepare_notebook(self):
        from notebook_code import make_engine_notebooks
        nb = make_engine_notebooks.build_prepare_notebook()
        self.assertNotIn("accelerator", nb["metadata"])                            # opens on a CPU runtime
        text = "".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("prepare.prepare(", text)
        self.assertIn('ENGINE   = "prepare"', text)
        self.assertNotIn("gpu.detect", text)                                         # no GPU required
        gpu_boot = "".join(make_engine_notebooks.build_notebook("vllm")["cells"][3]["source"])
        self.assertIn(gpu_boot.split("DRIVE_DIR = ")[1][:400], text)                 # same bootstrap code

    def test_cli(self):
        from notebook_code import __main__ as cli
        a = cli.parse(["prepare", "--target", "g4", "--engine", "ninfer", "--no-engine"])
        self.assertEqual((a.cmd, a.target, a.engine, a.model, a.no_engine), ("prepare", "g4", "ninfer",
                                                                             "recommended", True))


class CloudflareTunnel(unittest.TestCase):
    """Quick tunnel: URL only once it has registered with Cloudflare and the hub answers through it."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.clock = [0.0]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def fake_popen(self, lines_by_attempt):
        attempts = []

        class Proc:
            def __init__(p, cmd, stdout=None, **kw):
                attempts.append(cmd)
                p.out = stdout.name
                p.lines = list(lines_by_attempt[len(attempts) - 1])
                p.done = False

            def poll(p):
                if p.lines:
                    with open(p.out, "a") as f:
                        f.write(p.lines.pop(0) + "\n")
                return 1 if (p.done or (not p.lines and p.exits)) else None
            exits = False

            def terminate(p):
                p.done = True
        return Proc, attempts

    def sleep(self, s):
        self.clock[0] += s

    def run_quick(self, attempts_lines, probe=lambda url, key: True, **kw):
        Proc, attempts = self.fake_popen(attempts_lines)
        orig = tunnel.time.monotonic
        tunnel.time.monotonic = lambda: self.clock[0]
        try:
            proc, url = tunnel.start_cloudflare_quick(
                8000, drive_dir=self.tmp, api_key="k", binary="/bin/cloudflared", popen=Proc, sleep=self.sleep,
                dns_check=lambda host: True, probe=probe, log=lambda *a: None, **kw)
        finally:
            tunnel.time.monotonic = orig
        return proc, url, attempts

    def test_waits_for_registration_and_returns_the_url(self):
        lines = ["INF Requesting new quick Tunnel on trycloudflare.com...",
                 "INF |  https://brave-mint-otter.trycloudflare.com  |",
                 "INF Registered tunnel connection connIndex=0 location=fra"]
        _, url, attempts = self.run_quick([lines])
        self.assertEqual(url, "https://brave-mint-otter.trycloudflare.com")
        self.assertEqual(attempts[0][1:4], ["tunnel", "--url", "http://127.0.0.1:8000"])
        self.assertNotIn("--protocol", attempts[0])

    def test_retries_over_http2_when_quic_never_registers(self):
        no_url = ["ERR failed to request quick Tunnel: Post https://api.trycloudflare.com/tunnel"] + [""] * 40
        ok = ["INF |  https://calm-sea.trycloudflare.com  |", "INF Registered tunnel connection"]
        _, url, attempts = self.run_quick([no_url, ok])
        self.assertEqual(url, "https://calm-sea.trycloudflare.com")              # not api.trycloudflare.com
        self.assertEqual(attempts[1][-2:], ["--protocol", "http2"])

    def test_gives_up_with_the_log_tail(self):
        stuck = ["ERR 429 Too Many Requests"] + [""] * 40
        with self.assertRaises(RuntimeError) as cm:
            self.run_quick([stuck, stuck])
        self.assertIn("429", str(cm.exception))

    def test_returns_even_if_this_network_cannot_reach_it_yet(self):
        lines = ["INF |  https://slow-dns.trycloudflare.com  |", "INF Registered tunnel connection"]
        _, url, _ = self.run_quick([lines], probe=lambda url, key: False)
        self.assertEqual(url, "https://slow-dns.trycloudflare.com")

    def test_probe_tells_the_server_from_cloudflare_errors(self):
        import io
        import urllib.error

        def opener_for(code):
            def opener(req, timeout=None):
                if code == 200:
                    class R(io.BytesIO):
                        status = 200
                        def __enter__(s): return s
                        def __exit__(s, *a): pass
                    return R(b'{"status":"ok"}')
                raise urllib.error.HTTPError(req.full_url, code, "x", {}, io.BytesIO(b"{}"))
            return opener
        self.assertTrue(tunnel.probe_hub("https://x", "k", opener=opener_for(200)))
        self.assertFalse(tunnel.probe_hub("https://x", "k", opener=opener_for(530)))   # error 1033: not registered
        self.assertFalse(tunnel.probe_hub("https://x", "k", opener=opener_for(502)))
        self.assertTrue(tunnel.probe_hub("https://x", None, opener=opener_for(401)))   # the hub refusing: reached

    def test_named_tunnel_needs_token_and_hostname(self):
        with self.assertRaises(ValueError):
            tunnel.start_cloudflare_named(8000, "", "llm.example.com", binary="/bin/true")
        with self.assertRaises(ValueError):
            tunnel.start_cloudflare_named(8000, "tok", "", binary="/bin/true")

    def test_secret_saved_privately(self):
        path = os.path.join(self.tmp, "hub", "cloudflare_tunnel_token")
        import getpass
        orig = getpass.getpass
        getpass.getpass = lambda prompt="": "  secret-token  "
        try:
            self.assertEqual(tunnel.load_or_ask_secret(path, "?", log=lambda *a: None), "secret-token")
        finally:
            getpass.getpass = orig
        self.assertEqual(oct(os.stat(path).st_mode & 0o777), "0o600")
        self.assertEqual(tunnel.load_or_ask_secret(path, "?"), "secret-token")      # reused, not re-asked

    def test_notebooks_offer_both(self):
        from notebook_code import make_engine_notebooks
        text = "".join("".join(c["source"]) for c in make_engine_notebooks.build_notebook("vllm")["cells"])
        for needle in ("tunnel.start_tailscale(", "tunnel.start_cloudflare_quick(", "tunnel.start_cloudflare_named(",
                       "tunnel.stop_cloudflare()"):
            self.assertIn(needle, text)


class TailscaleKeyFile(unittest.TestCase):
    def test_key_read_from_file_or_txt_upload(self):
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "tailscale_authkey")
        key = "tskey-auth-" + "A" * 32
        open(path, "w").close()                                                     # empty placeholder
        open(path + ".txt", "w", encoding="utf-8-sig").write(key + "\r\n")          # Windows upload with BOM
        self.assertEqual(tunnel.load_or_ask_tailscale_authkey(path, log=lambda *a: None), key)
        open(path, "w").write(key)
        os.remove(path + ".txt")
        self.assertEqual(tunnel.load_or_ask_tailscale_authkey(path, log=lambda *a: None), key)
        shutil.rmtree(tmp, ignore_errors=True)


class ReadFromDrive(unittest.TestCase):
    """VRAM + RAM models are read from Drive; SSD-streamed files are copied to local disk every run."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.fetched = []
        files = {"org/m": [("config.json", 2), ("model.gguf", 50), ("engram/table-1.bin", 30),
                           ("engram/table-1.map", 3)]}

        def lister(repo, token=None):
            return files[repo]

        def fetch(repo, path, dest, token=None):
            self.fetched.append(path)
            out = os.path.join(dest, path)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            open(out, "wb").write(b"x" * dict(files[repo])[path])
            return out
        self.lister, self.fetch = lister, fetch

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def store(self):
        st = ModelStore(os.path.join(self.tmp, "drive"), os.path.join(self.tmp, "local"), min_free_gb=0,
                        log=lambda *_: None)
        orig = st.download_to_drive
        st.download_to_drive = lambda e, **kw: orig(e, lister=self.lister, fetch=self.fetch, **kw)
        return st

    def entry(self, **kw):
        e = {"id": "m", "name": "M", "backend": "llama", "repo": "org/m", "files": ["*"], "size_gb": 85e-9,
             "model_file": "model.gguf", "contexts": [[1, 1024]]}
        e.update(kw)
        return e

    def test_ram_model_is_copied_to_local_disk_before_loading(self):
        st = self.store()
        path = st.resolve(self.entry())                                           # nothing anywhere: Hugging Face
        self.assertEqual(path, st.local_path(self.entry()) / "model.gguf")
        self.assertTrue(path.is_file() and not path.is_symlink())
        st.wait_for_drive_copies()
        self.assertTrue(is_complete(st.drive_path(self.entry())))                 # kept on Drive for next time
        shutil.rmtree(st.local_path(self.entry()))                                # a new runtime
        self.fetched.clear()
        path = st.resolve(self.entry())
        self.assertEqual(self.fetched, [])                                        # copied from Drive, not HF
        self.assertTrue(path.is_file() and not path.is_symlink())                 # never read off the mount

    def test_hugging_face_first_when_asked_and_drive_as_its_fallback(self):
        st = self.store()
        st.resolve(self.entry())
        st.wait_for_drive_copies()
        shutil.rmtree(st.local_path(self.entry()))
        self.fetched.clear()
        with mock.patch.dict(os.environ, {"COLAB_LLM_WEIGHTS_FIRST": "huggingface"}):
            st.resolve(self.entry())
            self.assertTrue(self.fetched)                                         # Hugging Face went first
            shutil.rmtree(st.local_path(self.entry()))
            self.fetched.clear()

            def fail(*a, **k):
                raise RuntimeError("429 Too Many Requests")
            orig = st.download_to_drive
            st.download_to_drive = lambda e, **kw: orig(e, lister=self.lister, fetch=fail, **kw)
            path = st.resolve(self.entry())                                       # Drive, at once
        self.assertTrue(path.is_file())

    def test_hugging_face_failure_without_a_drive_copy_says_so(self):
        st = self.store()

        def fail(*a, **k):
            raise RuntimeError("429 Too Many Requests")
        orig = ModelStore.download_to_drive
        st.download_to_drive = lambda e, **kw: orig(st, e, lister=self.lister, fetch=fail, **kw)
        with self.assertRaisesRegex(StoreError, "no saved copy"):
            st.resolve(self.entry())

    def test_streamed_files_copied_rest_linked_every_run(self):
        e = self.entry(resident_gb=50e-9, stream_files=["engram/*"])           # 85 bytes, 50 resident
        self.assertTrue(catalog.streams_from_disk(e))
        st = self.store()
        st.resolve(e)                                                             # first: all of it from HF
        st.wait_for_drive_copies()
        local = st.local_path(e)
        shutil.rmtree(local)                                                      # a new runtime: local disk is empty
        path = st.resolve(e)
        self.assertEqual(path, local / "model.gguf")
        self.assertTrue((local / "model.gguf").is_symlink())                      # not streamed: from Drive
        for rel in ("engram/table-1.bin", "engram/table-1.map"):                 # streamed weights + their map
            self.assertTrue((local / rel).is_file() and not (local / rel).is_symlink())
        self.assertTrue(is_complete(local))

    def test_streamed_without_patterns_copies_everything(self):
        e = self.entry(disk_stream=True)
        st = self.store()
        st.resolve(e)
        self.assertFalse(any(p.is_symlink() for p in st.local_path(e).rglob("*")))

    def test_disk_fit_counts_only_local_files(self):
        big = {"id": "x", "backend": "vllm", "size_gb": 200, "contexts": [[10, 1024]]}
        self.assertIn("local disk", catalog.why_not(big, 24, disk_gb=150))       # Drive cache lands locally
        self.assertIsNone(catalog.why_not(big, 24, disk_gb=250))
        self.assertEqual(catalog.local_disk_gb(dict(big, work_gb=20)), 220)

    def test_network_fs_detection_and_engine_flags(self):
        mounts = os.path.join(self.tmp, "mounts")
        open(mounts, "w").write("overlay / overlay rw 0 0\ndrive /content/drive fuse.drive rw 0 0\n")
        self.assertTrue(backends.on_network_fs("/content/drive/MyDrive/llm_models/models/x", mounts))
        self.assertFalse(backends.on_network_fs("/content/models/x", mounts))
        orig = backends.on_network_fs
        backends.on_network_fs = lambda p, mounts=None: str(p).startswith("/content/drive")
        try:
            e = self.entry()
            args = backends.llama_command(e, "/content/drive/m/model.gguf", 1024, "llama")
            self.assertEqual(args[args.index("--load-mode") + 1], "none")
            self.assertNotIn("--no-mmap", args)
            self.assertNotIn("--load-mode", backends.llama_command(e, "/content/models/m/model.gguf", 1024, "llama"))
            v = backends.vllm_command(dict(e, backend="vllm"), "/content/drive/m", 1024)
            self.assertEqual(v[v.index("--safetensors-load-strategy") + 1], "eager")
        finally:
            backends.on_network_fs = orig

    def test_hyperqwen_prepared_copy_stays_off_drive(self):
        from notebook_code import hyperqwen_launch as hl
        self.assertEqual(str(hl.prepared_dir("/content/drive/MyDrive/llm_models/models/hq", "/content/models")),
                         "/content/models/.hyperqwen/hq")
        cmd = backends.command(catalog.by_id(catalog.load())["hyperqwen-qwen3.8-27b-mtp"], "/d/hq", 65536,
                               {"work_dir": "/content/models"})
        self.assertEqual(cmd[cmd.index("--work-dir") + 1], "/content/models")


class IdleGuard(unittest.TestCase):
    """The runtime is released after N idle minutes, never while anything is happening."""

    def make(self, **signals):
        from notebook_code import idle_guard
        self.t = [1000.0]
        self.cpu_total, self.cpu_idle, self.netb = [0], [0], [0]
        self.released = []
        s = {"busy": False, "last": None, "gpu": 0, "cpu_busy": 0.0, "net_rate": 0}
        s.update(signals)
        self.s = s
        self.hb = os.path.join(tempfile.mkdtemp(), "hb")

        def cpu():
            return self.cpu_total[0], self.cpu_idle[0]

        def advance(seconds):
            self.t[0] += seconds
            self.cpu_total[0] += int(100 * seconds)
            self.cpu_idle[0] += int(100 * seconds * (1 - self.s["cpu_busy"] / 2))  # 2 cores
            self.netb[0] += int(self.s["net_rate"] * seconds)
        self.advance = advance
        return idle_guard.Guard(10, interval=30, now=lambda: self.t[0], log=lambda *a: None,
                                kernels=lambda: (self.s["busy"], self.s["last"]), cpu=cpu,
                                net=lambda: self.netb[0], gpu=lambda: self.s["gpu"], heartbeat=self.hb,
                                release=lambda log: self.released.append(self.t[0]) or True, ncpu=2)

    def run_for(self, g, minutes):
        for _ in range(int(minutes * 2)):
            self.advance(30)
            if g.step():
                return True
        return False

    def test_released_after_ten_idle_minutes_not_before(self):
        g = self.make()
        self.assertFalse(self.run_for(g, 9.5))
        self.assertTrue(self.run_for(g, 1))

    def test_each_kind_of_activity_keeps_it_alive(self):
        for signal in ({"busy": True}, {"gpu": 60}, {"cpu_busy": 1.5}, {"net_rate": 5_000_000}):
            g = self.make(**signal)
            self.assertFalse(self.run_for(g, 30), signal)

    def test_recent_cell_or_api_request_restarts_the_clock(self):
        g = self.make()
        self.run_for(g, 8)
        self.s["last"] = self.t[0]                       # a cell (or a CLI exec) just ran
        self.assertFalse(self.run_for(g, 9))
        open(self.hb, "w").close()
        os.utime(self.hb, (self.t[0], self.t[0]))        # the hub answered a request
        self.assertFalse(self.run_for(g, 9))
        self.assertTrue(self.run_for(g, 2))

    def test_release_flushes_drive_first_and_waits_if_it_cannot(self):
        from notebook_code import idle_guard
        posted = []

        class R:
            status = 200
            def __enter__(s): return s
            def __exit__(s, *a): pass
        os.environ["TBE_RUNTIME_ADDR"] = "10.0.0.1:8011"
        try:
            self.assertFalse(idle_guard.release_runtime(lambda *a: None, flush=lambda log: False,
                                                        opener=lambda req, timeout=None: posted.append(req)))
            self.assertEqual(posted, [])                  # pending Drive uploads: do not release yet
            self.assertTrue(idle_guard.release_runtime(lambda *a: None, flush=lambda log: True,
                                                       opener=lambda req, timeout=None: posted.append(req) or R()))
        finally:
            del os.environ["TBE_RUNTIME_ADDR"]
        self.assertEqual((posted[0].full_url, posted[0].get_method()), ("http://10.0.0.1:8011/unassign", "POST"))

    def test_kernel_activity_parses_jupyter(self):
        from notebook_code import idle_guard
        import io

        class R(io.BytesIO):
            def __enter__(s): return s
            def __exit__(s, *a): pass
        body = json.dumps([{"execution_state": "idle", "last_activity": "2026-11-08T01:08:28.463592Z"},
                           {"execution_state": "busy", "last_activity": "2026-11-07T22:39:55Z"}]).encode()
        busy, last = idle_guard.kernel_activity(opener=lambda url, timeout=None: R(body))
        self.assertTrue(busy)
        self.assertEqual(int(last), 1794100108)
        self.assertEqual(idle_guard.kernel_activity(opener=lambda *a, **k: (_ for _ in ()).throw(OSError())),
                         (False, None))

    def test_only_serving_notebooks_start_it(self):
        from notebook_code import make_engine_notebooks
        cells = make_engine_notebooks.build_notebook("vllm")["cells"]
        serving = next(i for i, c in enumerate(cells) if "hub_proc = subprocess.Popen" in "".join(c["source"]))
        starts = [i for i, c in enumerate(cells) if "idle_guard.start(IDLE_TIMEOUT_MIN)" in "".join(c["source"])]
        self.assertEqual(starts, [serving])                  # not during bootstrap / install / download
        prep = "".join("".join(c["source"]) for c in make_engine_notebooks.build_prepare_notebook()["cells"])
        self.assertNotIn("idle_guard", prep)                 # CPU setup runtime: never timed out

    def test_not_started_on_cpu_runtimes(self):
        from notebook_code import idle_guard
        self.assertIsNone(idle_guard.start(10, accelerator=False, log=lambda *a: None))
        import glob
        orig = glob.glob
        glob.glob = lambda pattern: []
        try:
            self.assertFalse(idle_guard.has_accelerator(which=lambda n: None, env={}, exists=lambda p: False))
            self.assertTrue(idle_guard.has_accelerator(which=lambda n: None, env={"COLAB_GPU": "1"},
                                                       exists=lambda p: False))
        finally:
            glob.glob = orig
        self.assertTrue(idle_guard.has_accelerator(which=lambda n: "/usr/bin/nvidia-smi", env={}))


class TailscaleServeNotEnabled(unittest.TestCase):
    def test_enable_link_is_reported_instead_of_hanging(self):
        out = ("Serve is not enabled on your tailnet.\nTo enable, visit:\n\n"
               "         https://login.tailscale.com/f/serve?node=noYD7JjLFD21CNTRL\n")

        def run(cmd, **kw):
            raise tunnel.subprocess.TimeoutExpired(cmd, kw.get("timeout"), output=out.encode(), stderr=None)
        code, text = tunnel._serve("/ts", "/sock", ["serve", "--bg", "--yes", "http://127.0.0.1:8000"], run=run)
        self.assertIsNone(code)
        msg = tunnel.serve_error("serve", text)
        self.assertIn("https://login.tailscale.com/f/serve?node=noYD7JjLFD21CNTRL", msg)
        self.assertIn("one-time admin setting", msg)


class ApiKeyMirror(unittest.TestCase):
    def test_key_gets_a_txt_copy_phones_can_open(self):
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "hub", "api_key")
        key = keyfile.load_or_create(path)
        self.assertEqual(open(path + ".txt").read().strip(), key)
        self.assertEqual(oct(os.stat(path + ".txt").st_mode & 0o777), "0o600")
        os.remove(path + ".txt")
        self.assertEqual(keyfile.load_or_create(path), key)                    # same key, mirror restored
        self.assertTrue(os.path.exists(path + ".txt"))
        os.remove(path)
        self.assertEqual(keyfile.load_or_create(path), key)                    # only the .txt left: reused
        shutil.rmtree(tmp, ignore_errors=True)


class PrepareMany(unittest.TestCase):
    """Batch saves: daily budget, already-saved skips, and never filling local disk."""

    def entries(self):
        mk = lambda i, gb, **kw: dict({"id": i, "name": i, "backend": "vllm", "repo": "o/" + i, "files": ["*"],
                                       "size_gb": gb, "contexts": [[1, 1024]]}, **kw)
        return [mk("a", 300), mk("b", 300), mk("c", 300), mk("done", 10), mk("eng", 5, engine_download=True)]

    class Store:
        def __init__(self):
            self.saved, self.on_drive = [], {"done"}

        def state(self, e):
            return {"on_drive": e["id"] in self.on_drive}

        def download_to_drive(self, e, staging=None):
            self.saved.append(e["id"])

    def test_budget_skips_and_defers(self):
        from notebook_code import prepare
        st = self.Store()
        r = prepare.prepare_many(["a", "b", "c", "done", "eng"], store=st, budget_gb=700, workers=1,
                                 free=lambda p: 500, log=lambda *a: None, entries=self.entries())
        self.assertEqual(st.saved, ["a", "b"])                          # 600 GB fits the 700 GB budget
        self.assertEqual((r["skipped"], r["deferred"]), (["done"], ["c"]))
        self.assertIn("eng", r["errors"])

    def test_waits_for_drive_cache_then_stops_cleanly(self):
        from notebook_code import prepare
        frees = iter([10, 10, 500, 10] + [10] * 200)                     # full, frees up, then stays full
        st = self.Store()
        r = prepare.prepare_many(["a", "b"], store=st, budget_gb=1000, workers=1, free=lambda p: next(frees),
                                 sleep=lambda s: None, wait_free_s=300, log=lambda *a: None, entries=self.entries())
        self.assertEqual(st.saved, ["a"])
        self.assertEqual(r["deferred"], ["b"])
        self.assertIn("Drive cache", r["errors"]["b"])

    def test_recommended_lists(self):
        from notebook_code import prepare
        g4 = prepare.recommended_models("g4", "chat")
        by = catalog.by_id(catalog.load())
        self.assertTrue(all(catalog.kind_for(by[m]) == "chat" for m in g4))
        self.assertTrue(all(catalog.kind_for(by[m]) != "chat" for m in prepare.recommended_models("g4", "image")))
        self.assertIn("deepseek-maya-xs", prepare.recommended_models("a100", "all"))   # Drive-prepared now


class PrepareManyResume(unittest.TestCase):
    def test_files_left_in_staging_count_as_room(self):
        from notebook_code import prepare
        tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(tmp, "a"))
        with open(os.path.join(tmp, "a", "shard.gguf"), "wb") as f:
            f.truncate(int(90e9 / 1e3))                       # sparse stand-in, sized below
        orig = prepare.os.path.getsize
        prepare.os.path.getsize = lambda p: 90e9 if p.endswith("shard.gguf") else orig(p)

        class Store:
            saved = []
            def state(self, e): return {"on_drive": False}
            def download_to_drive(self, e, staging=None): self.saved.append(e["id"])
        entries = [{"id": "a", "name": "a", "backend": "vllm", "repo": "o/a", "files": ["*"], "size_gb": 100,
                    "contexts": [[1, 1024]]}]
        try:
            st = Store()
            r = prepare.prepare_many(["a"], store=st, staging=tmp, workers=1, free=lambda p: 60, wait_free_s=0,
                                     log=lambda *a: None, entries=entries)
        finally:
            prepare.os.path.getsize = orig
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(st.saved, ["a"])                     # 60 GB free + 90 GB already staged is enough
        self.assertEqual(r["errors"], {})


class DownloadToDriveRoom(unittest.TestCase):
    def test_single_file_model_needs_room_for_one_file_less_what_is_staged(self):
        tmp = tempfile.mkdtemp()
        st = ModelStore(os.path.join(tmp, "d"), os.path.join(tmp, "l"), log=lambda *_: None)
        e = {"id": "one", "name": "one", "backend": "llama", "repo": "o/one", "files": ["*"], "size_gb": 63.4,
             "model_file": "m.gguf", "contexts": [[1, 1024]]}
        staging = os.path.join(tmp, "stage")
        os.makedirs(staging)
        open(os.path.join(staging, "m.gguf"), "wb").close()
        fetched = []

        def fetch(repo, path, dest, token=None):
            fetched.append(path)
            p = os.path.join(dest, path)
            with open(p, "wb") as f:
                f.truncate(int(63.4e9))                     # full size (sparse), as a finished download is
            return p
        orig = shutil.disk_usage
        # 150 GB free: the file plus the Drive client's cached copy of it fit, so it is staged locally
        shutil.disk_usage = lambda p: type("U", (), {"free": int(150e9), "total": 0, "used": 0})()
        try:
            def sparse_copy(s, d, cb=None):                    # a full-size (sparse) file, as a real copy leaves
                os.makedirs(os.path.dirname(d), exist_ok=True)
                with open(d, "wb") as f:
                    f.truncate(int(63.4e9))
            st.download_to_drive(e, staging=staging, lister=lambda r, t=None: [("m.gguf", int(63.4e9))], fetch=fetch,
                                 copier=sparse_copy)
        except StoreError as ex:
            self.fail(f"150 GB free should be enough for one 63.4 GB file: {ex}")
        finally:
            shutil.disk_usage = orig
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(fetched, ["m.gguf"])


class UploadPacing(unittest.TestCase):
    """Copies into the Drive mount wait for the upload, so the Drive client never builds a backlog."""

    def test_waits_until_bytes_have_gone_out(self):
        from notebook_code import drive_upload
        sent = iter([0, 0, 40, 80, 100])
        logs = []
        drive_upload.wait_uploaded(100, 0, tx=lambda: next(sent) * 1_000_000, sleep=lambda s: None,
                                   now=lambda: 0, log=logs.append, label="f")
        self.assertTrue(logs)

    def test_stall_raises(self):
        from notebook_code import drive_upload
        t = [0]

        def now():
            t[0] += 60
            return t[0]
        with self.assertRaises(drive_upload.UploadStalled):
            drive_upload.wait_uploaded(10**10, 0, tx=lambda: 5, sleep=lambda s: None, now=now,
                                       stall_s=600, log=lambda *a: None)

    def test_paced_copier_copies_then_waits(self):
        from notebook_code import drive_upload
        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, "big")
        with open(src, "wb") as f:
            f.truncate(60_000_000)
        counter = iter([0, 0, 70_000_000])
        events = []
        copier = drive_upload.upload_paced_copier(tx=lambda: next(counter), sleep=lambda s: None,
                                                  log=lambda *a: None,
                                                  copy=lambda s, d, cb=None: events.append("copied"))
        copier(src, os.path.join(tmp, "dst"))
        self.assertEqual(events, ["copied"])
        shutil.rmtree(tmp, ignore_errors=True)

    def test_stall_stops_the_batch(self):
        from notebook_code import prepare, drive_upload

        class Store:
            calls = []
            def state(self, e): return {"on_drive": False}
            def download_to_drive(self, e, staging=None, copier=None):
                self.calls.append(e["id"])
                raise drive_upload.UploadStalled("stuck")
        mk = lambda i: {"id": i, "name": i, "backend": "vllm", "repo": "o/" + i, "files": ["*"], "size_gb": 10,
                        "contexts": [[1, 1024]]}
        st = Store()
        r = prepare.prepare_many(["a", "b"], store=st, free=lambda p: 500, log=lambda *a: None,
                                 entries=[mk("a"), mk("b")], copier=object())
        self.assertEqual(st.calls, ["a"])                       # b never started behind a stuck upload
        self.assertEqual(r["deferred"], ["b"])


class TruncatedCopyNeverMarkedComplete(unittest.TestCase):
    def setUp(self):
        roomy_disk(self)
        self.tmp = tempfile.mkdtemp()
        self.st = ModelStore(os.path.join(self.tmp, "d"), os.path.join(self.tmp, "l"), log=lambda *_: None)
        self.e = {"id": "m", "name": "m", "backend": "vllm", "repo": "o/m", "files": ["*"], "size_gb": 0,
                  "contexts": [[1, 1024]]}
        self.listing = [("a.bin", 100), ("b.bin", 50)]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def fetch(self, repo, path, dest, token=None):
        p = os.path.join(dest, path)
        open(p, "wb").write(b"x" * dict(self.listing)[path])
        return p

    def test_cut_off_copy_is_not_marked_complete(self):
        def short_copy(src, dst, cb=None):                 # what a killed process leaves behind
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "wb").write(b"x" * (10 if dst.name == "a.bin" else 50))
        with self.assertRaises(StoreError):
            self.st.download_to_drive(self.e, lister=lambda r, t=None: self.listing, fetch=self.fetch, copier=short_copy)
        self.assertFalse(self.st.state(self.e)["on_drive"])

    def test_existing_truncated_model_is_detected_and_redone(self):
        from notebook_code import prepare
        drive = self.st.drive_path(self.e)
        drive.mkdir(parents=True)
        (drive / "a.bin").write_bytes(b"x" * 10)            # truncated, but recorded as complete
        (drive / "b.bin").write_bytes(b"x" * 50)
        (drive / MARKER).write_text(json.dumps({"repo": "o/m", "files": {"a.bin": 10, "b.bin": 50}}))
        self.assertTrue(self.st.state(self.e)["on_drive"])
        orig_verify = self.st.verify_against_source
        self.st.verify_against_source = lambda e: orig_verify(e, lister=lambda r, t=None: self.listing)
        orig_dl = self.st.download_to_drive
        self.st.download_to_drive = lambda e, staging=None, **kw: orig_dl(
            e, staging=staging, lister=lambda r, t=None: self.listing, fetch=self.fetch, **kw)
        r = prepare.prepare_many(["m"], store=self.st, free=lambda p: 500, log=lambda *a: None, entries=[self.e],
                                 staging=os.path.join(self.tmp, "staging"))
        self.assertEqual(r["saved"], ["m"])
        self.assertEqual((drive / "a.bin").stat().st_size, 100)
        self.assertEqual(self.st.verify_against_source(self.e), [])


class BasaltAndStrataNvfp4(unittest.TestCase):
    G4, A100 = (102.6, "120"), (85.9, "80")

    def setUp(self):
        self.by = catalog.by_id(catalog.load())

    def test_g4_only(self):
        for mid in ("basalt-flash-next-nvfp4-dq6k", "strata-nvfp4-flash-next-gptq"):
            e = self.by[mid]
            self.assertIsNone(catalog.why_not(e, 102.6, ram_gb=176, disk_gb=253, arch="120"), mid)
            self.assertIn("sm_120", catalog.why_not(e, 85.9, ram_gb=167, disk_gb=350, arch="80"))
        from notebook_code import recommend
        self.assertEqual(recommend.for_engine("basalt", 102.6, arch="120")["prefetch"],
                         ["basalt-flash-next-nvfp4-dq6k", "basalt-qwen4-35b-a3b"])
        self.assertEqual(recommend.for_engine("strata_nvfp4", 102.6, arch="120")["prefetch"], [])   # Basalt faster

    def test_basalt_command_and_env(self):
        e = self.by["basalt-flash-next-nvfp4-dq6k"]
        tmp = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, tmp, True)
        st = ModelStore(os.path.join(tmp, "d"), os.path.join(tmp, "l"), log=lambda *_: None)
        path = st.model_path(e, "/d/models/basalt-flash-next-nvfp4-dq6k")
        self.assertTrue(str(path).endswith("Qwen3.8-FN-NVFP4-DQ6_K.basalt"))
        cmd = backends.command(e, path, 131072, {"basalt": "/opt/basalt"})
        self.assertEqual(cmd[:3], ["/opt/basalt/bin/basalt", "serve", str(path)])
        flags = dict(zip(cmd[3::2], cmd[4::2]))
        self.assertEqual((flags["--python"], flags["--port"], flags["--max-context"], flags["--kv"], flags["--alias"]),
                         ("/opt/basalt/venv/bin/python", "30045", "131072", "int8", e["id"]))
        self.assertNotIn("--host", cmd)                     # Basalt binds 127.0.0.1 by itself; the hub does auth
        env = backends.env_for(e, {"basalt": "/opt/basalt"})
        self.assertTrue(env["LD_LIBRARY_PATH"].startswith("/opt/basalt/lib"))

    def test_strata_nvfp4_command(self):
        e = self.by["strata-nvfp4-flash-next-gptq"]
        cmd = backends.command(e, "/d/models/strata-nvfp4-flash-next-gptq", 131072,
                               {"strata_nvfp4": "/opt/snv", "python": "/py", "builds": "/d/builds"})
        self.assertEqual(cmd[:3], ["/py", "-m", "notebook_code.strata_nvfp4_launch"])
        flags = dict(zip(cmd[3::2], cmd[4::2]))
        self.assertEqual((flags["--root"], flags["--model"], flags["--family"], flags["--port"], flags["--ctx"]),
                         ("/opt/snv", "/d/models/strata-nvfp4-flash-next-gptq", "qwen-nvfp4-gptq", "30055", "131072"))
        self.assertTrue(flags["--tarball"].startswith("/d/builds/strata_nvfp4_"))
        self.assertIn("strata_nvfp4", backends.ALIAS_READY_BACKENDS)

    def test_launcher_links_and_marks(self):
        from notebook_code import strata_nvfp4_launch as L
        tmp = tempfile.mkdtemp()
        try:
            src = os.path.join(tmp, "drive", "m")
            os.makedirs(os.path.join(src, "pack"))
            open(os.path.join(src, "pack", "experts.bin"), "wb").write(b"x" * 10)
            open(os.path.join(src, "ple-fp8.gguf"), "wb").write(b"y" * 4)
            pins = {"pack/experts.bin": (10, "aa"), "ple-fp8.gguf": (4, "bb")}
            with self.assertRaises(SystemExit):              # not recorded complete by the hub yet
                L.write_marks(src, pins, log=lambda *_: None)
            open(os.path.join(src, MARKER), "w").write("{}")
            L.write_marks(src, pins, log=lambda *_: None)
            self.assertIn("sha256 aa", open(os.path.join(src, "pack", "experts.bin.done")).read())
            self.assertIn("sha256 bb", open(os.path.join(src, "ple-fp8.gguf.done")).read())
            with self.assertRaises(SystemExit):              # a size that is not the pinned revision's
                L.write_marks(src, {"ple-fp8.gguf": (5, "bb")}, log=lambda *_: None)
            link = L.link_model(os.path.join(tmp, "models"), "Owner/Repo", src)
            self.assertEqual(os.path.basename(link), "Owner--Repo")
            self.assertTrue(os.path.isfile(os.path.join(link, "pack", "experts.bin.done")))
            self.assertEqual(L.link_model(os.path.join(tmp, "models"), "Owner/Repo", src), link)    # idempotent
            args = L.setup_args("qwen-nvfp4-gptq", "/m", "/d", 30055, 131072)
            for flag in ("--yes", "--no-start", "--no-browser"):
                self.assertIn(flag, args)
            self.assertEqual(args[args.index("--context") + 1], "131072")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_cuda13_upgrade_rules(self):
        def run_with(out):
            calls = []

            def run(cmd):
                calls.append(cmd)
                if "nvidia-smi" in cmd:
                    return "580.82.07"
                if "nvcc --version" in cmd:
                    return out
                return ""
            return run, calls
        for out, upgrade in (("Cuda compilation tools, release 13.0, V13.0.88", False),
                             ("Cuda compilation tools, release 13.2, V13.2.51", True),     # miscompiles sm_120
                             ("Cuda compilation tools, release 13.2, V13.2.86", False),
                             ("Cuda compilation tools, release 12.5, V12.5.82", True)):
            run, calls = run_with(out)
            install.ensure_cuda13("x", run=run, log=lambda *_: None)
            self.assertEqual(any("cuda-toolkit-13" in c for c in calls), upgrade, out)


class DirectToDriveForHugeFiles(unittest.TestCase):
    """A file larger than half the free local disk is downloaded straight into the Drive folder."""

    def test_huge_file_goes_direct_and_small_ones_are_staged(self):
        tmp = tempfile.mkdtemp()
        st = ModelStore(os.path.join(tmp, "d"), os.path.join(tmp, "l"), log=lambda *_: None)
        e = {"id": "big", "name": "big", "backend": "basalt", "repo": "o/big", "files": ["*"], "size_gb": 131.7,
             "model_file": "m.basalt", "contexts": [[1, 1024]]}
        listing = [("m.basalt", 120), ("README.md", 5)]
        where, waited = {}, []

        def fetch(repo, path, dest, token=None):
            where[path] = str(dest)
            p = os.path.join(dest, path)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(b"x" * dict(listing)[path])
            return p

        def copier(s, d, cb=None):
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copyfile(s, d)
        copier.tx = lambda: 0
        copier.wait_uploaded = lambda size, start, label="": waited.append((size, label))
        orig = shutil.disk_usage
        shutil.disk_usage = lambda p: type("U", (), {"free": int(20e9 + 200), "total": 0, "used": 0})()
        try:
            st.download_to_drive(e, staging=os.path.join(tmp, "stage"), lister=lambda r, t=None: listing,
                                 fetch=fetch, copier=copier)
        finally:
            shutil.disk_usage = orig
        drive = str(st.drive_path(e))
        self.assertEqual(where["m.basalt"], drive)                       # 120 > (200) / 2: straight to Drive
        self.assertEqual(where["README.md"], os.path.join(tmp, "stage"))  # 5: staged as usual
        self.assertEqual(waited, [(120, "m.basalt")])
        self.assertTrue(is_complete(st.drive_path(e)))
        shutil.rmtree(tmp, ignore_errors=True)


class DirectToDriveWithOverlap(unittest.TestCase):
    def test_files_over_a_third_of_the_disk_skip_staging_when_several_are_pending(self):
        tmp = tempfile.mkdtemp()
        st = ModelStore(os.path.join(tmp, "d"), os.path.join(tmp, "l"), log=lambda *_: None)
        e = {"id": "ds", "name": "ds", "backend": "maya", "repo": "o/ds", "files": ["*"], "size_gb": 0,
             "contexts": [[1, 1024]]}
        listing = [("a.gguf", 80), ("b.gguf", 80), ("c.json", 1)]       # 80 > (220 - 20) / 3, 80 < 200 / 2
        where = {}

        def fetch(repo, path, dest, token=None):
            where[path] = str(dest)
            p = os.path.join(dest, path)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(b"x" * dict(listing)[path])
            return p

        def copier(s, d, cb=None):
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copyfile(s, d)
        copier.tx = lambda: 0
        copier.wait_uploaded = lambda size, start, label="": None
        orig = shutil.disk_usage
        shutil.disk_usage = lambda p: type("U", (), {"free": int(20e9 + 200), "total": 0, "used": 0})()
        try:
            st.download_to_drive(e, staging=os.path.join(tmp, "stage"), lister=lambda r, t=None: listing,
                                 fetch=fetch, copier=copier)
        finally:
            shutil.disk_usage = orig
        drive = str(st.drive_path(e))
        self.assertEqual(where["a.gguf"], drive)
        self.assertEqual(where["b.gguf"], drive)
        self.assertEqual(where["c.json"], os.path.join(tmp, "stage"))
        shutil.rmtree(tmp, ignore_errors=True)


class ComfyImageAndVideo(unittest.TestCase):
    """Qwen-Image 2.1 and MiniMax H3 per runtime: one workflow per family, the files bound per entry."""

    def folder(self, files):
        d = tempfile.mkdtemp()
        for f in files:
            Path(d, f).parent.mkdir(parents=True, exist_ok=True)
            Path(d, f).write_text("x")
        return d

    def test_workflows_are_wired_and_every_entry_has_its_files_bound(self):
        from notebook_code import comfyui_server as cs
        by = catalog.by_id(catalog.load())
        for mid in ("qwen-image-2.1-turbo-comfy", "qwen-image-2.1-turbo-bf16-comfy", "qwen-image-2.1-bf16-comfy",
                    "minimax-h3-l4-comfy", "minimax-h3-comfy", "minimax-h3-g4-comfy"):
            e = by[mid]
            g = cs.bind_files(cs.load_workflow(e["workflow"]), self.folder(e["files"]))
            for nid, node in g.items():                       # every link points at a node that exists
                for v in node["inputs"].values():
                    if isinstance(v, list):
                        self.assertIn(v[0], g, f"{mid}: node {nid} links to missing {v[0]}")
            used = {n["inputs"][k] for n in g.values() for k in ("unet_name", "clip_name", "vae_name", "lora_name")
                    if k in n["inputs"]}
            self.assertEqual(used, {os.path.basename(f) for f in e["files"]}, mid)

    def test_audio_and_video_vaes_go_to_their_own_loaders(self):
        from notebook_code import comfyui_server as cs
        e = catalog.by_id(catalog.load())["minimax-h3-l4-comfy"]
        g = cs.bind_files(cs.load_workflow(e["workflow"]), self.folder(e["files"]))
        self.assertEqual(g["3"]["inputs"]["vae_name"], "minimax_h3_video_vae_int8_convrot.safetensors")
        self.assertEqual(g["4"]["inputs"]["vae_name"], "minimax_h3_audio_vae_fp32.safetensors")

    def test_a_missing_lora_is_bypassed(self):
        from notebook_code import comfyui_server as cs
        g = cs.bind_files(cs.load_workflow("minimax-h3-t2v.api.json"),
                          self.folder(["diffusion_models/a.safetensors", "text_encoders/b.safetensors",
                                       "vae/v.safetensors", "vae/audio.safetensors"]))
        self.assertNotIn("5", g)
        self.assertEqual(g["9"]["inputs"]["model"], ["1", 0])
        self.assertEqual(g["10"]["inputs"]["model"], ["1", 0])

    def test_video_prompt_size_and_length(self):
        from notebook_code import comfyui_server as cs
        g, seed = cs.apply_prompt(cs.load_workflow("minimax-h3-t2v.api.json"), "a cat", seed=7, width=832,
                                  height=480, steps=8, seconds=5)
        node = g["6"]["inputs"]
        self.assertEqual((node["prompt"], node["width"], node["height"]), ("a cat", 832, 480))
        self.assertEqual(node["length"], 124)                   # the template's 5 s on the 17k+5 grid
        self.assertEqual(cs.video_length(10), 243)
        self.assertEqual(g["9"]["inputs"]["steps"], 8)
        self.assertEqual(g["7"]["inputs"]["noise_seed"], 7)
        self.assertEqual(cs.clamp_size(840, 470, 1344, multiple=32), (832, 480))

    def test_qwen_prompt_goes_to_the_qwen_encoder(self):
        from notebook_code import comfyui_server as cs
        g, _ = cs.apply_prompt(cs.load_workflow("qwen-image-2.1-turbo.api.json"), "a fox", width=768, height=768)
        self.assertEqual(g["5"]["inputs"]["prompt"], "a fox")
        self.assertEqual((g["6"]["inputs"]["width"], g["6"]["inputs"]["height"]), (768, 768))

    def test_comfyui_keeps_colabs_torch(self):
        d = tempfile.mkdtemp()
        Path(d, "requirements.txt").write_text("torch\ntorchvision\ntorchaudio>=2\ncomfy-kitchen==0.2.40\nav>=17.0.0\n")
        got = Path(install.comfyui_requirements(d, os.path.join(d, "r.txt"))).read_text().split()
        self.assertEqual(got, ["comfy-kitchen==0.2.40", "av>=17.0.0"])
        self.assertIn(install.COMFYUI_PIN, install.comfyui_wheelhouse("/b"))

    def test_hub_sends_each_kind_to_its_endpoint(self):
        from notebook_code import hub as hubmod
        self.assertEqual(hubmod.KIND_PATHS["video"], "/v1/videos/generations")


class RateLimitRetry(unittest.TestCase):
    def test_a_429_is_waited_out_and_other_errors_are_not(self):
        try:
            import huggingface_hub
        except ImportError:                                # CI: a stand-in module the test patches below
            import types
            huggingface_hub = types.ModuleType("huggingface_hub")
            huggingface_hub.hf_hub_download = None
            sys.modules["huggingface_hub"] = huggingface_hub
            self.addCleanup(sys.modules.pop, "huggingface_hub", None)
        from notebook_code import store
        calls, waits = [], []

        def fake(**kw):
            calls.append(1)
            if len(calls) < 3:
                raise RuntimeError("CAS Client Error: HTTP status client error (429 Too Many Requests)")
            return "/x/f"
        orig = huggingface_hub.hf_hub_download
        huggingface_hub.hf_hub_download = fake
        try:
            got = store.hf_fetch_file("o/r", "f", "/x", sleep=waits.append, log=lambda *a: None)
            self.assertEqual((got, waits), ("/x/f", [60, 120]))
            huggingface_hub.hf_hub_download = lambda **kw: (_ for _ in ()).throw(OSError("disk full"))
            with self.assertRaises(OSError):
                store.hf_fetch_file("o/r", "f", "/x", sleep=waits.append, log=lambda *a: None)
            self.assertEqual(waits, [60, 120])
        finally:
            huggingface_hub.hf_hub_download = orig


class ShortDownloadsAreRefetched(unittest.TestCase):
    def test_a_cut_off_file_is_downloaded_again(self):
        from notebook_code import store
        d = tempfile.mkdtemp()
        meta = Path(d, ".cache/huggingface/download/m.safetensors.metadata")
        meta.parent.mkdir(parents=True)
        meta.write_text("x")
        sizes = iter([3, 10])

        def fetch(repo, path, dest, token=None):
            p = Path(dest, path)
            p.write_bytes(b"x" * next(sizes))
            return str(p)
        got = store.fetch_checked(fetch, "o/r", "m.safetensors", d, 10, log=lambda *a: None)
        self.assertEqual(got.stat().st_size, 10)
        self.assertFalse(meta.exists())
        with self.assertRaises(StoreError):
            store.fetch_checked(lambda r, p, dest, t=None: str(Path(dest, p)), "o/r", "m.safetensors", d, 99,
                                log=lambda *a: None)
        shutil.rmtree(d)


class ComfyProcessLifetime(unittest.TestCase):
    def test_comfyui_shares_the_wrappers_process_group_and_stale_ones_are_stopped(self):
        import inspect
        from notebook_code import comfyui_server as cs
        self.assertNotIn("start_new_session", inspect.getsource(cs.start_comfy))
        self.assertIn("stop_stale_comfy(comfy_port)", inspect.getsource(cs.start_comfy))
        calls = []
        orig_wait, orig_run = cs.wait_comfy, cs.subprocess.run
        answers = iter([True, True, False])
        cs.wait_comfy = lambda port, timeout=1: next(answers)
        cs.subprocess.run = lambda args, **kw: calls.append(args)
        try:
            self.assertTrue(cs.stop_stale_comfy(8188, sleep=lambda s: None))
        finally:
            cs.wait_comfy, cs.subprocess.run = orig_wait, orig_run
        self.assertEqual(calls, [["pkill", "-TERM", "-f", "main.py --listen 127.0.0.1 --port 8188"]])


class TunnelPrompt(unittest.TestCase):
    """The tunnel is picked from a prompt in the cell output; nothing in the notebook code is edited."""

    def pick(self, answers, **kw):
        it = iter(answers)
        return tunnel.choose_tunnel(ask=lambda prompt: next(it), log=lambda *a: None, **kw)

    def test_enter_keeps_the_last_choice_and_numbers_or_names_pick(self):
        self.assertEqual(self.pick([""]), ("tailscale", False))
        self.assertEqual(self.pick([""], last="cloudflare"), ("cloudflare", False))
        self.assertEqual(self.pick(["2"]), ("cloudflare", False))
        self.assertEqual(self.pick(["cloudflare-named"]), ("cloudflare-named", False))
        self.assertEqual(self.pick(["9", "x", "3"]), ("cloudflare-named", False))       # asks again
        self.assertEqual(self.pick(["1 new"]), ("tailscale", True))
        self.assertEqual(self.pick(["new"], last="cloudflare-named"), ("cloudflare-named", True))

    def test_limited_choices_and_remembered_file(self):
        tmp = tempfile.mkdtemp()
        try:
            f = os.path.join(tmp, "hub", "tunnel_t4")
            self.assertEqual(self.pick(["3", "2"], choices=("tailscale", "cloudflare"), remember=f),
                             ("cloudflare", False))
            self.assertEqual(open(f).read(), "cloudflare")
            self.assertEqual(self.pick([""], choices=("tailscale", "cloudflare"), remember=f), ("cloudflare", False))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_hostname_prompt(self):
        it = iter(["", "https://llm.example.com/"])
        self.assertEqual(tunnel.ask_hostname(ask=lambda p: next(it), log=lambda *a: None), "llm.example.com")
        self.assertEqual(tunnel.ask_hostname("a.b.com", ask=lambda p: "", log=lambda *a: None), "a.b.com")

    def test_engine_notebooks_have_no_tunnel_form_field(self):
        import glob as _glob
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        for nb in _glob.glob(os.path.join(root, "notebooks", "**", "*.ipynb"), recursive=True):
            text = open(nb, encoding="utf-8").read()
            self.assertNotIn('TUNNEL = \\"tailscale\\"  # @param', text, nb)
            self.assertNotIn('TUNNEL      = \\"tailscale\\"  # @param', text, nb)
            if "start_tailscale" in text:
                self.assertIn("choose_connection", text, nb)


class SecretsOpenOnAPhone(unittest.TestCase):
    """Tailscale key and Cloudflare token are kept as .txt files too (Drive's phone apps open those)."""

    def test_tailscale_key_txt_preferred_and_mirrored(self):
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "hub", "tailscale_authkey")
            os.makedirs(os.path.dirname(p))
            open(p, "w").write("tskey-auth-old-0123456789\n")
            self.assertEqual(tunnel.load_or_ask_tailscale_authkey(p, log=lambda *a: None), "tskey-auth-old-0123456789")
            self.assertEqual(open(p + ".txt").read().strip(), "tskey-auth-old-0123456789")     # mirrored
            open(p + ".txt", "w").write("tskey-auth-new-9876543210\n")                        # edited on a phone
            self.assertEqual(tunnel.load_or_ask_tailscale_authkey(p, log=lambda *a: None), "tskey-auth-new-9876543210")
            self.assertEqual(open(p).read().strip(), "tskey-auth-new-9876543210")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_cloudflare_token_written_as_txt_too(self):
        import getpass as gp
        tmp = tempfile.mkdtemp()
        orig = gp.getpass
        gp.getpass = lambda prompt="": "cf-token-abcdef"
        try:
            p = os.path.join(tmp, "hub", "cloudflare_tunnel_token")
            self.assertEqual(tunnel.load_or_ask_secret(p, "token: ", log=lambda *a: None), "cf-token-abcdef")
            self.assertEqual(open(p + ".txt").read().strip(), "cf-token-abcdef")
            gp.getpass = lambda prompt="": self.fail("should not ask again")
            self.assertEqual(tunnel.load_or_ask_secret(p, "token: ", log=lambda *a: None), "cf-token-abcdef")
        finally:
            gp.getpass = orig
            shutil.rmtree(tmp, ignore_errors=True)


class ColabSecretsFirst(unittest.TestCase):
    def test_tailscale_secret_wins_and_is_backed_up_on_drive(self):
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "hub", "tailscale_authkey")
            os.makedirs(os.path.dirname(p))
            open(p + ".txt", "w").write("tskey-auth-drive-0123456789\n")
            secrets = {"TAILSCALE_AUTHKEY": "tskey-auth-secret-9876543210"}
            self.assertEqual(tunnel.load_or_ask_tailscale_authkey(p, log=lambda *a: None, secret=secrets.get),
                             "tskey-auth-secret-9876543210")
            self.assertEqual(open(p + ".txt").read().strip(), "tskey-auth-secret-9876543210")
            # no secret (or not a tskey): Drive is used, nothing is asked
            self.assertEqual(tunnel.load_or_ask_tailscale_authkey(p, log=lambda *a: None, secret={}.get),
                             "tskey-auth-secret-9876543210")

            def refused(name):
                raise RuntimeError("notebook access not granted")
            self.assertEqual(tunnel.load_or_ask_tailscale_authkey(p, log=lambda *a: None, secret=refused),
                             "tskey-auth-secret-9876543210")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_cloudflare_token_secret(self):
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "hub", "cloudflare_tunnel_token")
            v = tunnel.load_or_ask_secret(p, "token: ", env_name="CLOUDFLARE_TUNNEL_TOKEN", log=lambda *a: None,
                                          secret={"CLOUDFLARE_TUNNEL_TOKEN": "cf-secret"}.get)
            self.assertEqual(v, "cf-secret")
            self.assertEqual(open(p + ".txt").read().strip(), "cf-secret")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class DriveLayoutMigration(unittest.TestCase):
    def tree(self, root):
        return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs)

    def make_old(self, base):
        old = os.path.join(base, "llm_models")
        for rel in ("models/m1/a.bin", "models/hf_hub/x", "builds/tools/tailscale", "config/settings_llama.json",
                    "hub/api_key.txt", "hf_cache/token", "logs/hub_logs/e.log", "outputs/chat/c.json"):
            os.makedirs(os.path.dirname(os.path.join(old, rel)), exist_ok=True)
            open(os.path.join(old, rel), "w").write(rel)
        return old

    def test_old_layout_is_renamed(self):
        from notebook_code import workspace as w
        base = tempfile.mkdtemp()
        try:
            self.make_old(base)
            new = os.path.join(base, "colab_model_server")
            w.migrate_drive_layout(new, log=lambda *a: None)
            self.assertFalse(os.path.exists(os.path.join(base, "llm_models")))
            self.assertEqual(self.tree(new), sorted([
                "models/m1/a.bin", "models/unsloth_studio/x", "engines/tools/tailscale",
                "settings/settings_llama.json", "access/api_key.txt", "huggingface/token",
                "logs/engines/e.log", "outputs/chat/c.json"]))
            w.migrate_drive_layout(new, log=lambda *a: None)          # idempotent
            ws = w.Workspace(new, local_models=os.path.join(base, "local"), engine="llama")
            self.assertEqual(str(ws.settings_path), os.path.join(new, "settings", "settings_llama.json"))
            self.assertEqual(str(ws.hub), os.path.join(new, "access"))
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_merges_into_a_new_root_another_notebook_made(self):
        from notebook_code import workspace as w
        base = tempfile.mkdtemp()
        try:
            self.make_old(base)
            new = os.path.join(base, "colab_model_server")
            os.makedirs(os.path.join(new, "huggingface"))              # e.g. the Unsloth notebook ran first
            open(os.path.join(new, "huggingface", "new"), "w").write("n")
            w.migrate_drive_layout(new, log=lambda *a: None)
            t = self.tree(new)
            for rel in ("models/m1/a.bin", "engines/tools/tailscale", "access/api_key.txt", "huggingface/token",
                        "huggingface/new"):
                self.assertIn(rel, t)
            self.assertFalse(os.path.exists(os.path.join(base, "llm_models")))
        finally:
            shutil.rmtree(base, ignore_errors=True)


class EnginesRunFromLocalDisk(unittest.TestCase):
    """Drive is mounted noexec and refuses symlinks: engines live in /content, cached on Drive as a tarball."""

    def test_local_tree_builds_once_then_restores_from_the_drive_tarball(self):
        tmp = tempfile.mkdtemp()
        calls = []

        def run(cmd):
            calls.append(cmd)
            return ""
        made = {"ok": False}

        def ready(root):
            return root if made["ok"] else None

        def build(root):
            made["ok"] = True
        try:
            got = install.local_tree("eng", tmp, ready, build, run=run, log=lambda *a: None)
            self.assertEqual(got, "/content/eng")
            self.assertTrue(any(c.startswith("tar -cf " + os.path.join(tmp, "eng.tar")) for c in calls))
            # next session: nothing local yet, the tarball is on Drive -> restored, not rebuilt
            open(os.path.join(tmp, "eng.tar"), "w").close()
            made["ok"] = False
            calls.clear()

            def run2(cmd):
                calls.append(cmd)
                if "tar -xf" in cmd:
                    made["ok"] = True
                return ""
            built = []
            install.local_tree("eng", tmp, ready, lambda r: built.append(r), run=run2, log=lambda *a: None)
            self.assertEqual(built, [])
            self.assertTrue(any("tar -xf " + os.path.join(tmp, "eng.tar") in c for c in calls))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_engine_roots_are_local(self):
        from notebook_code import __main__ as cli
        src = open(cli.__file__).read()
        for name in ("project-maya", "ComfyUI", "Sparsa", "strata_data"):
            self.assertIn(f'"/content/{name}"', src)
        # Maya's models folder follows the local weights disk (never Drive), so imports move, not copy
        a = cli.parse(["serve", "--local-dir", "/mnt/local-scratch/colab_model_server/models"])
        self.assertIsNone(a.maya_models)
        self.assertIn('os.path.dirname(os.path.abspath(a.local_dir)), "maya_models"', src)


class DshInNotebook(unittest.TestCase):
    def test_patch_points_dsh_at_the_local_hub(self):
        from notebook_code import dsh_web
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "p.yml")
            models = [{"id": "img", "name": "img", "context_length": 1024, "kind": "image"},
                      {"id": "m1", "name": "M1", "context_length": 65536, "kind": "chat"}]
            self.assertEqual(dsh_web.write_patch(p, models, 8000, default_model="nope"), "m1")
            patch = json.load(open(p))
            prov = patch[0]["config"]["providers"]["colab"]
            self.assertEqual(prov["baseURL"], "http://127.0.0.1:8000/v1")
            self.assertEqual(prov["apiKeyEnv"], "COLAB_LLM_API_KEY")
            self.assertEqual([m["id"] for m in prov["models"]], ["m1"])            # no image models
            self.assertEqual(patch[1]["config"], {"provider": "colab", "model": "m1"})
            self.assertEqual(set(prov) & {"apiKey", "key", "token"}, set())        # only the env var's name
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_web_args_token_and_prompt(self):
        from notebook_code import dsh_web
        a = dsh_web.web_args("/r", "/p.yml", public_url="https://x-3080.colab.dev/", trusted_hosts=["x-3080.colab.dev"])
        self.assertEqual(a[:2], ["/r/node/bin/node", "/r/node_modules/@deepseek-ai/dsh/lib/bin.js"])
        self.assertEqual(a[a.index("--host") + 1], "127.0.0.1")                  # never a public interface
        self.assertIn("--no-open", a)
        self.assertEqual(a[a.index("--trusted-host") + 1], "x-3080.colab.dev")
        self.assertEqual(dsh_web.parse_token("dsh web: http://127.0.0.1:3080/?token=Ab_c-1\n"), "Ab_c-1")
        self.assertIsNone(dsh_web.parse_token("starting"))
        it = iter(["maybe", "y"])
        self.assertTrue(dsh_web.ask_open(False, ask=lambda p: next(it), log=lambda *a: None))
        self.assertTrue(dsh_web.ask_open(True, ask=lambda p: "", log=lambda *a: None))
        self.assertFalse(dsh_web.ask_open(None, ask=lambda p: "", log=lambda *a: None))
        self.assertEqual(dsh_web.host_of("https://abc-3080.colab.dev/x"), "abc-3080.colab.dev")

    def test_chat_notebooks_offer_it_image_ones_do_not(self):
        from notebook_code import make_engine_notebooks as m
        chat = "".join("".join(c["source"]) for c in m.build_notebook("hyperqwen")["cells"])
        self.assertIn("if OPEN_DSH:", chat)                     # cell 6's connection choice decides
        img = "".join("".join(c["source"]) for c in m.build_notebook("diffusers")["cells"])
        self.assertNotIn("dsh_web.ask_open(", img)


class WarmReadBeforeMmapEngines(unittest.TestCase):
    def test_basalt_and_strata_nvfp4_files_are_read_once_before_the_engine(self):
        tmp = tempfile.mkdtemp()
        try:
            st = ModelStore(os.path.join(tmp, "d"), os.path.join(tmp, "l"), log=lambda *_: None)
            e = {"id": "b", "name": "b", "backend": "basalt", "repo": "o/b", "files": ["*"], "size_gb": 0.001,
                 "model_file": "m.basalt", "contexts": [[1, 1024]], "warm_read": True}
            d = st.drive_path(e)
            os.makedirs(d / "sub")
            open(d / "m.basalt", "wb").write(b"x" * 300_000)
            open(d / "sub" / "t.bin", "wb").write(b"y" * 1000)
            write_marker(d, {"files": {}})
            calls = []
            orig = st.warm_read
            st.warm_read = lambda entry, drive: calls.append(drive) or orig(entry, drive)
            path = st.resolve(e)
            self.assertEqual(str(path), str(st.local_path(e) / "m.basalt"))   # copied to local disk first
            self.assertEqual(calls, [])
            orig(e, d, chunk=4096, workers=3)
            self.assertEqual(st.progress["b"]["done_bytes"], 301_000)   # slices cover every byte exactly once
            by = catalog.by_id(catalog.load())
            self.assertTrue(by["basalt-flash-next-nvfp4-dq6k"].get("warm_read"))
            snv = by["strata-nvfp4-flash-next-gptq"]                   # its PLE table is read every token: local copy
            self.assertTrue(catalog.streams_from_disk(snv))
            self.assertIn("ple-fp8.gguf", snv["stream_files"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class DshSandboxShim(unittest.TestCase):
    def test_proc_mount_becomes_a_bind_and_the_command_is_untouched(self):
        import subprocess as sp
        from notebook_code import dsh_web
        tmp = tempfile.mkdtemp()
        try:
            shim = os.path.join(tmp, "bwrap")
            open(shim, "w").write(dsh_web.BWRAP_SHIM.replace("exec /usr/bin/bwrap", "printf '%s|'"))
            os.chmod(shim, 0o755)
            out = sp.run([shim, "--ro-bind", "/", "/", "--dev", "/dev", "--unshare-pid", "--proc", "/proc",
                          "--die-with-parent", "--", "sh", "-c", "ls --proc 'a b'"], capture_output=True, text=True).stdout
            self.assertEqual(out.split("|")[:-1], ["--ro-bind", "/", "/", "--dev", "/dev", "--unshare-pid", "--bind",
                                                   "/proc", "/proc", "--die-with-parent", "--", "sh", "-c",
                                                   "ls --proc 'a b'"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class EngineVersions(unittest.TestCase):
    """Every engine version comes from engine_versions.json; caches are named after it, so a new pin is used."""

    def test_pins_come_from_the_versions_file(self):
        v = install.VERSIONS
        self.assertEqual(install.LLAMA_PIN, v["llama"]["version"])
        self.assertEqual(install.COMFYUI_PIN, v["comfyui"]["version"])
        self.assertEqual(install.BASALT_PIN, v["basalt"]["version"])
        for name, e in v.items():
            self.assertIn("track", e, name)
            self.assertTrue(e.get("repo") or e.get("package"), name)

    def test_cache_names_follow_the_version(self):
        self.assertEqual(install._versioned("strata_terminal", None), "strata_terminal")   # the copy cached before pins
        self.assertEqual(install._versioned("strata_terminal", "v0.2.13"), "strata_terminal-v0.2.13")
        self.assertIn(install._versioned("maya_build", install.MAYA_VERSION), install.maya_build_tar("/b", "80"))
        self.assertIn(install._versioned("sglang", install.SGLANG_VERSION), install.sglang_tarball("/b"))

    def test_notebooks_use_the_pin_not_a_saved_llama_ref(self):
        from notebook_code import make_engine_notebooks as m, workspace
        src = Path(m.__file__).read_text()
        self.assertIn("LLAMA_CPP_REF = install.LLAMA_PIN", src)
        self.assertNotIn('"llama_cpp_ref": LLAMA_CPP_REF', src)
        self.assertNotIn("llama_cpp_ref", workspace.DEFAULT_SETTINGS)

    def test_updater_helpers(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        import engine_updates as u
        self.assertGreater(u.vkey("b12464"), u.vkey("b9999"))
        self.assertGreater(u.vkey("v0.45.10"), u.vkey("v0.45.9"))
        whl = lambda n: [{"filename": n}]
        self.assertTrue(u.wheel_fits(whl("vllm-0.33.0-cp38-abi3-manylinux_2_31_x86_64.whl"), "3.13"))
        self.assertTrue(u.wheel_fits(whl("sglang-0.5.23-py3-none-any.whl"), "3.12"))
        self.assertFalse(u.wheel_fits(whl("x-1.0-cp312-cp312-manylinux_2_28_aarch64.whl"), "3.12"))
        self.assertIn("--flash-attn", u.used_flags("llama"))
        nodes, clips = u.workflow_needs()
        self.assertIn("MiniMaxH3ImageConditioning", nodes)
        self.assertIn("minimax", clips)
        with tempfile.TemporaryDirectory() as d:
            Path(d, "arg.cpp").write_text('add_opt({"-c", "--ctx-size"})')
            self.assertEqual(u.missing_strings(d, ["--ctx-size", "--gone"]), ["--gone"])
        for name in u.ENGINES:
            self.assertIn(name, install.VERSIONS)

    def test_readme_lists_each_engines_version_and_test_state(self):
        from notebook_code import results_table
        out = results_table.render_engines({
            "a": {"track": "head", "version": "x", "label": "x", "tested": "x"},
            "b": {"track": "head", "version": "y", "label": "y", "tested": "x"},
            "c": {"track": "pypi", "version": None, "tested": None},
            "d": {"track": "none", "version": "z"}})
        self.assertIn("| a | x |  | this version |", out)
        self.assertIn("retest on GPU", out)
        self.assertIn("unpinned", out)
        self.assertNotIn("| d |", out)


class Inkling2Mini(unittest.TestCase):
    """Inkling 2 Mini replaced Nemotron 3.5 Bolt and Sage A1.5: Q8_0 on the A100 and G4 (one file), IQ4_NL on the L4."""

    def test_plan_and_fit(self):
        from notebook_code import recommend
        by = catalog.by_id(catalog.load())
        plan = recommend._ENGINE_PREFETCH["llama"]
        self.assertEqual((plan["g4"], plan["a100_80"], plan["l4"]),
                         (["inkling-2-mini-q8", "qwen4-35b-a3b-q8"],
                          ["inkling-2-mini-q8", "qwen4-35b-a3b-q8"],
                          ["inkling-2-mini-iq4", "qwen4-35b-a3b-q4"]))
        for runtime, rows in plan.items():
            self.assertFalse({"nemotron-3.5-bolt-74b-iq2", "sage-a1.5-q4"} & set(rows), runtime)
        self.assertIsNone(catalog.why_not(by["inkling-2-mini-q8"], 95.6, 167, 253, "120"))
        self.assertIsNone(catalog.why_not(by["inkling-2-mini-q8"], 80, 167, 351, "80"))
        self.assertIsNone(catalog.why_not(by["inkling-2-mini-iq4"], 22.5, 53, 200, "89"))
        self.assertGreaterEqual(by["inkling-2-mini-q8"]["released"], "2026-06-01")

    def test_llama_cpp_has_the_inkling_fixes(self):
        # Inkling 2 Mini arrived in b12600; b12627 adds the NVFP4 expert-scale fix (llama.cpp #32704)
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        import engine_updates as u
        self.assertGreaterEqual(u.vkey(install.VERSIONS["llama"]["label"]), u.vkey("b12627"))
        self.assertTrue(u.is_older({"version": "x", "label": "b12627", "track": "tag:^b\\d+$"}, "b12600"))
        self.assertFalse(u.is_older({"version": "x", "label": "b12627", "track": "tag:^b\\d+$"}, "b12700"))
        self.assertFalse(u.is_older({"version": "abc", "label": "abc12345", "track": "head"}, "def67890"))


class Hy4FlashStrata(unittest.TestCase):
    """Tencent Hy4-Flash (220B-A12B) on Strata v0.2.18+: build SQ-128 on the G4 and the A100 80 GB (one set of
    files), plus the Engram shard every build shares and the Vision shard, all copied to local disk each start."""

    def test_plan_and_fit(self):
        from notebook_code import recommend
        by = catalog.by_id(catalog.load())
        e = by["hy4-flash-sq-128"]
        plan = recommend._ENGINE_PREFETCH["strata"]
        self.assertIn("hy4-flash-sq-128", plan["g4"])
        self.assertIn("hy4-flash-sq-128", plan["a100_80"])
        self.assertNotIn("hy4-flash-sq-128", plan["l4"])
        self.assertIsNone(catalog.why_not(e, 95.6, 167, 253, "120"))
        self.assertIsNone(catalog.why_not(e, 80, 167, 351, "80"))
        self.assertIsNotNone(catalog.why_not(e, 22.5, 53, 200, "89"))
        self.assertEqual(catalog.context_for(e, 95.6), 131072)
        self.assertEqual(catalog.context_for(e, 79.2), 131072)
        self.assertTrue(catalog.streams_from_disk(e))
        self.assertIn("Hy4-Flash-Engram-Q8.strata", e["files"])

    def test_strata_version_runs_hy4(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        import engine_updates as u
        self.assertGreaterEqual(u.vkey(install.VERSIONS["strata"]["label"]), u.vkey("v0.2.18"))

    def test_launch_uses_the_drive_files(self):
        e = catalog.by_id(catalog.load())["hy4-flash-sq-128"]
        with tempfile.TemporaryDirectory() as d:
            Path(d, "m").mkdir()
            for name in e["files"]:
                Path(d, "m", name).write_bytes(b"")
            data = Path(d, "strata_data")
            args = backends.strata_command(e, Path(d, "m"), 131072, port=30050, data_dir=data)
            linked = sorted(x.name for x in (data / "models" / "hy4-flash").iterdir())
        self.assertEqual(linked, sorted(e["files"]))  # where Strata looks; --model-path takes only .gguf
        self.assertEqual(args[args.index("--family") + 1], "hy4-flash")
        self.assertEqual(args[args.index("--model") + 1], "SQ-128")
        self.assertEqual(args[args.index("--data-dir") + 1], str(data))
        self.assertNotIn("--model-path", args)
        self.assertEqual(args[args.index("--vision") + 1], "on")


class InklingReasoningEffort(unittest.TestCase):
    """Inkling's template defaults to 'Thinking effort level: 0.9'; llama.cpp gets reasoning_effort none as the
    server default (from Unsloth's Inkling notebook), and the model's own temperature 1.0."""

    def test_llama_flags(self):
        for mid in ("inkling-2-mini-q8", "inkling-2-mini-iq4"):
            e = catalog.by_id(catalog.load())[mid]
            args = backends.llama_command(e, "/content/models/x.gguf", 131072, "llama-server")
            self.assertEqual(json.loads(args[args.index("--chat-template-kwargs") + 1]), {"reasoning_effort": "none"})
            self.assertEqual(args[args.index("--temp") + 1], "1.0")
            self.assertNotIn("--reasoning", args)

    def test_qwen_keeps_thinking_off(self):
        e = catalog.by_id(catalog.load())["qwen3.8-27b-q4"]
        args = backends.llama_command(e, "/content/models/x.gguf", 32768, "llama-server")
        self.assertEqual(json.loads(args[args.index("--chat-template-kwargs") + 1]), {"enable_thinking": False})
        self.assertNotIn("--temp", args)


class XetHighPerformance(unittest.TestCase):
    """hf_xet's high-performance downloads only where the RAM is there (from Unsloth Studio's download setup)."""

    def test_by_ram(self):
        from notebook_code import store
        self.assertEqual(store.tune_xet({}, ram_bytes=167 * 2**30), "1")      # G4 / A100 80 GB
        self.assertIsNone(store.tune_xet({}, ram_bytes=53 * 2**30))          # L4
        self.assertIsNone(store.tune_xet({}, ram_bytes=12 * 2**30))          # CPU runtime
        self.assertEqual(store.tune_xet({"HF_XET_HIGH_PERFORMANCE": "0"}, ram_bytes=167 * 2**30), "0")


class InklingStrata(unittest.TestCase):
    """Inkling 2 Mini SQ-20 on Strata v0.2.19+ (engine strata-inkling, DSpark drafter built in) on all three runtimes,
    plus Flash-Next IQ3_S back on the G4 for a re-test against Basalt on v0.2.19's Blackwell kernels."""

    def test_plan_and_fit(self):
        from notebook_code import recommend
        e = catalog.by_id(catalog.load())["inkling-2-mini-sq-20"]
        plan = recommend._ENGINE_PREFETCH["strata"]
        for rt in ("l4", "a100_80", "g4"):
            self.assertIn("inkling-2-mini-sq-20", plan[rt])
        self.assertIn("flash-next-strata-iq3-s", plan["g4"])
        self.assertIsNone(catalog.why_not(e, 95.6, 167, 253, "120"))
        self.assertIsNone(catalog.why_not(e, 80, 167, 351, "80"))
        self.assertIsNone(catalog.why_not(e, 22.5, 53, 200, "89"))
        self.assertEqual(catalog.context_for(e, 22.5), 131072)
        self.assertEqual(catalog.context_for(e, 95.6), 262144)

    def test_strata_version_runs_inkling(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        import engine_updates as u
        self.assertGreaterEqual(u.vkey(install.VERSIONS["strata"]["label"]), u.vkey("v0.2.19"))

    def test_launch_uses_the_drive_files(self):
        e = catalog.by_id(catalog.load())["inkling-2-mini-sq-20"]
        with tempfile.TemporaryDirectory() as d:
            Path(d, "m").mkdir()
            for name in e["files"]:
                Path(d, "m", name).write_bytes(b"")
            data = Path(d, "strata_data")
            args = backends.strata_command(e, Path(d, "m"), 131072, port=30050, data_dir=data)
            linked = sorted(x.name for x in (data / "models" / "inkling-2-mini").iterdir())
        self.assertEqual(linked, sorted(e["files"]))  # where Strata looks; --model-path takes only .gguf
        self.assertEqual(args[args.index("--family") + 1], "inkling-2-mini")
        self.assertEqual(args[args.index("--model") + 1], "SQ-20")
        self.assertEqual(args[args.index("--data-dir") + 1], str(data))
        self.assertNotIn("--model-path", args)
        self.assertNotIn("--drafting", args)  # Strata's Auto: DSpark for Inkling, DFlash2 for Flash-Next IQ3_S on CUDA


class Hy4FlashMaya(unittest.TestCase):
    """Hy4-Flash Maya-L beside Strata SQ-128 on the G4 and the A100 80 GB, for a head-to-head test."""

    def test_plan_and_fit(self):
        from notebook_code import recommend
        by = catalog.by_id(catalog.load())
        e = by["hy4-flash-maya-l"]
        plan = recommend._ENGINE_PREFETCH["maya"]
        self.assertIn("hy4-flash-maya-l", plan["g4"])
        self.assertIn("hy4-flash-maya-l", plan["a100_80"])
        self.assertIsNone(catalog.why_not(e, 95.6, 167, 253, "120"))
        self.assertIsNone(catalog.why_not(e, 80, 167, 351, "80"))
        self.assertIn("mtp/*", e["files"])

    def test_maya_runs_hy4_on_blackwell(self):
        # v1.1.70 fixed Hy4-Flash on sm_120 cards (the G4's RTX PRO 6000) built with CUDA 12.9 / 13.0
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        import engine_updates as u
        self.assertGreaterEqual(u.vkey(install.VERSIONS["maya"]["label"]), u.vkey("v1.1.70"))

    def test_launch(self):
        e = catalog.by_id(catalog.load())["hy4-flash-maya-l"]
        args = backends.maya_command(e, "/tmp/missing", 131072, "/tmp/maya", port=30060)
        self.assertEqual(args[args.index("--model") + 1], "hy4-flash-maya-l")
        # Maya v1.1.74 takes measure/on/off/mtp/dfly2 ("auto" was refused); on = MTP where it fits, else DFly2
        self.assertEqual(args[args.index("--drafting") + 1], "on")


class ConnectionChoice(unittest.TestCase):
    """Each notebook asks how to connect: the OpenAI API over Tailscale, the dsh web page over a Cloudflare quick
    tunnel, both, or the API over Cloudflare. Image and video notebooks offer only the API choices."""

    def ask(self, *answers):
        it = iter(answers)
        return lambda prompt: next(it)

    def test_menu(self):
        pick = lambda last, chat, *a: tunnel.choose_connection(last, chat=chat, ask=self.ask(*a), log=lambda *x: None)
        self.assertEqual(pick(None, True, ""), ("google", "google", False, False))
        self.assertEqual(pick("tailscale", True, ""), ("both", "tailscale", True, False))  # older notebooks
        self.assertEqual(pick("both", True, "3"), ("dsh", None, True, False))
        self.assertEqual(pick("both", True, "api new"), ("api", "tailscale", False, True))
        self.assertEqual(pick(None, False, ""), ("api", "tailscale", False, False))      # image notebooks
        self.assertEqual(pick("dsh", False, "9", "2"), ("cloudflare", "cloudflare", False, False))

    def test_quick_tunnels_per_port(self):
        calls = []
        orig = subprocess.run
        subprocess.run = lambda cmd, **k: calls.append(cmd)
        try:
            tunnel.stop_cloudflare(3080)
            tunnel.stop_cloudflare()
        finally:
            subprocess.run = orig
        import re
        one, every = calls[0][-1], calls[1][-1]
        self.assertTrue(re.search(one, "/c/cloudflared tunnel --url http://127.0.0.1:3080 --no-autoupdate"))
        self.assertFalse(re.search(one, "/c/cloudflared tunnel --url http://127.0.0.1:8000 --no-autoupdate"))
        self.assertTrue(re.search(every, "/c/cloudflared tunnel --url http://127.0.0.1:8000 --no-autoupdate"))

    def test_dsh_tunnel_starts_unverified_with_its_own_log(self):
        d = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, d, True)
        seen = {}

        class Proc:
            def poll(self):
                return None

        def popen(cmd, stdout=None, **k):
            seen["cmd"] = cmd
            stdout.write("https://abc-def.trycloudflare.com\nRegistered tunnel connection\n"); stdout.flush()
            return Proc()
        orig = tunnel.stop_cloudflare
        tunnel.stop_cloudflare = lambda port=None: seen.setdefault("stopped", port)
        try:
            proc, url = tunnel.start_cloudflare_quick(3080, drive_dir=d, binary="/bin/cf", popen=popen,
                                                      sleep=lambda s: None, verify=False,
                                                      probe=lambda *a: self.fail("verify=False probes nothing"))
        finally:
            tunnel.stop_cloudflare = orig
        self.assertEqual(url, "https://abc-def.trycloudflare.com")
        self.assertEqual(seen["stopped"], 3080)                       # the API's tunnel keeps running
        self.assertIn("http://127.0.0.1:3080", seen["cmd"])
        self.assertTrue(os.path.isfile(os.path.join(d, "logs", "cloudflared-3080.log")))

    def test_notebooks_ask_and_open_dsh_over_cloudflare(self):
        from notebook_code import make_engine_notebooks as m
        text = lambda nb: "".join("".join(c["source"]) for c in nb["cells"])
        chat = text(m.build_notebook("llama", runtime="g4", model="inkling-2-mini-q8"))
        image = text(m.build_notebook("comfyui", runtime="g4", model="flux3-klein-comfy"))
        self.assertIn("tunnel.choose_connection(", chat)
        self.assertIn("chat=True)", chat)
        self.assertIn("chat=False)", image)
        self.assertIn("tunnel.start_cloudflare_quick(dsh_web.PORT", chat)
        self.assertIn("public_url=DSH_URL", chat)
        self.assertNotIn("dsh_web.ask_open(", chat)
        self.assertNotIn("dsh_web.start(", image)


class OutputsKeptOnDrive(unittest.TestCase):
    """Every image / video the servers return is also saved to Drive (outputs/images), and what ComfyUI's own
    editor makes is copied to outputs/comfyui; nothing is kept when Drive is not there."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.d, True)

    def test_api_outputs_with_their_prompt(self):
        from notebook_code import outputs
        paths = outputs.save([b"png1", b"png2"], "flux/schnell", "a fox", extra={"steps": 4},
                             drive_dir=str(self.d), background=False)
        self.assertEqual(len(paths), 2)
        self.assertTrue(all(p.startswith(str(self.d / "outputs" / "images")) for p in paths))
        self.assertEqual(Path(paths[1]).read_bytes(), b"png2")
        meta = json.loads(Path(paths[0] + ".json").read_text())
        self.assertEqual((meta["prompt"], meta["steps"], meta["source"]), ("a fox", 4, "api"))
        self.assertNotIn("/", Path(paths[0]).name.replace(".png", ""))     # model id made file-safe
        os.environ["COLAB_LLM_NO_DRIVE"] = "1"
        self.addCleanup(os.environ.pop, "COLAB_LLM_NO_DRIVE", None)
        self.assertEqual(outputs.save([b"x"], "m", "p", drive_dir=str(self.d), background=False), [])

    def test_editor_outputs_copied_once_api_ones_skipped(self):
        from notebook_code import outputs
        out = self.d / "ComfyUI" / "output"
        (out / "video").mkdir(parents=True)
        (out / "ComfyUI_00001_.png").write_bytes(b"editor")
        (out / "colab-42_00001_.png").write_bytes(b"api")          # the API's own: already in outputs/images
        (out / "video" / "colab-7_00001_.mp4").write_bytes(b"apivid")
        done = set()
        self.assertEqual(outputs.sync_comfy(out, drive_dir=str(self.d), done=done), 1)
        self.assertEqual((self.d / "outputs" / "comfyui" / "ComfyUI_00001_.png").read_bytes(), b"editor")
        self.assertEqual(outputs.sync_comfy(out, drive_dir=str(self.d), done=done), 0)   # nothing new

    def test_servers_save_and_report_where(self):
        for mod in ("comfyui_server", "diffusers_server"):
            src = Path(__file__).resolve().parents[1].joinpath(f"{mod}.py").read_text()
            self.assertIn("outputs.save(", src, mod)
            self.assertIn('"saved_to": saved', src, mod)
        self.assertIn("outputs.watch_comfy(", Path(__file__).resolve().parents[1].joinpath("comfyui_server.py").read_text())


class ComfyEditor(unittest.TestCase):
    def test_menu_defaults_off_and_tailnet_needs_tailscale(self):
        ask = lambda *a: (lambda it: (lambda p: next(it)))(iter(a))
        q = lambda last, tailnet, *a: tunnel.choose_comfy_editor(last, tailnet=tailnet, ask=ask(*a), log=lambda *x: None)
        self.assertEqual(q(None, True, ""), "off")
        self.assertEqual(q(None, True, "2"), "tailnet")
        self.assertEqual(q("tailnet", False, ""), "off")              # no Tailscale: the tailnet choice is gone
        self.assertEqual(q(None, False, "2"), "cloudflare")
        self.assertIn("no login", dict(tunnel.COMFY_EDITOR)["cloudflare"])

    def test_only_comfyui_notebooks_offer_it(self):
        from notebook_code import make_engine_notebooks as m
        text = lambda e, mdl: "".join("".join(c["source"]) for c in m.build_notebook(e, runtime="g4", model=mdl)["cells"])
        self.assertIn("tunnel.choose_comfy_editor(", text("comfyui", "flux3-klein-comfy"))
        self.assertNotIn("tunnel.choose_comfy_editor(", text("diffusers", "flux-schnell"))
        self.assertNotIn("tunnel.choose_comfy_editor(", text("llama", "inkling-2-mini-q8"))


class Qwen4FromForumRoundup(unittest.TestCase):
    """Qwen4-35B-A3B on the engines a forum roundup of community results found fastest per card class: NInfer and
    Basalt (both with the DFlash 2 drafter) on the G4, Strata's own builds on the L4 and the A100 80 GB."""

    def test_plan(self):
        from notebook_code import recommend
        plan = recommend.notebook_plan()
        for x in (("g4", "ninfer", "ninfer-qwen4-35b-a3b"), ("g4", "basalt", "basalt-qwen4-35b-a3b"),
                  ("l4", "strata", "qwen4-35b-a3b-strata-balanced"), ("a100", "strata", "qwen4-35b-a3b-strata-ultra")):
            self.assertIn(x, plan)
        self.assertNotIn(("g4", "strata", "qwen4-35b-a3b-strata-ultra"), plan)   # NInfer and Basalt beat it there

    def test_fit(self):
        by = catalog.by_id(catalog.load())
        self.assertIsNone(catalog.why_not(by["qwen4-35b-a3b-strata-balanced"], 22.5, 53, 200, "89"))
        self.assertIsNone(catalog.why_not(by["qwen4-35b-a3b-strata-ultra"], 80, 167, 351, "80"))
        for mid in ("ninfer-qwen4-35b-a3b", "basalt-qwen4-35b-a3b"):
            self.assertIsNone(catalog.why_not(by[mid], 95.6, 167, 253, "120"))
            self.assertIsNotNone(catalog.why_not(by[mid], 80, 167, 351, "80"))

    def test_strata_links_the_files_and_skips_model_path(self):
        e = catalog.by_id(catalog.load())["qwen4-35b-a3b-strata-balanced"]
        with tempfile.TemporaryDirectory() as d:
            Path(d, "m").mkdir()
            for name in e["files"]:
                Path(d, "m", name).write_bytes(b"")
            data = Path(d, "strata_data")
            args = backends.strata_command(e, Path(d, "m"), 131072, port=30050, data_dir=data)
            linked = sorted(x.name for x in (data / "models" / "qwen4-35b-a3b").iterdir())
        self.assertEqual(linked, sorted(e["files"]))       # the PLE table is a .gguf but must not go to --model-path
        self.assertNotIn("--model-path", args)
        self.assertEqual(args[args.index("--family") + 1], "qwen4-35b-a3b")
        self.assertEqual(args[args.index("--model") + 1], "Balanced")
        for flag, value in (("--mtp", "on"), ("--ple", "q4"), ("--effort", "off")):
            self.assertEqual(args[args.index(flag) + 1], value)

    def test_strata_version_has_qwen4(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        import engine_updates as u
        self.assertGreaterEqual(u.vkey(install.VERSIONS["strata"]["label"]), u.vkey("v0.2.26"))

    def test_ninfer_runs_dflash2(self):
        e = catalog.by_id(catalog.load())["ninfer-qwen4-35b-a3b"]
        args = backends.ninfer_command(e, "/content/models/m/qwen4_35b_a3b.ninfer", 262144, "ninfer-serve")
        for flag, value in (("--spec", "dflash2"), ("--draft-tokens", "7"), ("--proposal-head", "full"),
                            ("--kv-dtype", "fp8")):
            self.assertEqual(args[args.index(flag) + 1], value)

    def test_basalt_pack_and_build(self):
        e = catalog.by_id(catalog.load())["basalt-qwen4-35b-a3b"]
        args = backends.basalt_command(e, "/content/models/m/Qwen4-35B-A3B-NVFP4.basalt", 262144, "/content/basalt")
        self.assertEqual(args[args.index("--kv") + 1], "int8")
        self.assertEqual(args[args.index("--ple-io") + 1], "ram")
        self.assertNotIn("--spec", args)                   # DFlash 2 drafts by default on one card
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        import engine_updates as u
        self.assertGreaterEqual(u.vkey(install.VERSIONS["basalt"]["label"]), u.vkey("v0.7.1"))
        cmds = []
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(install, "ensure_cuda13", return_value="/usr/local/cuda"):
                install.ensure_basalt(d, "120", run=cmds.append, log=lambda *a: None, root=os.path.join(d, "b"))
        self.assertTrue(any("-DBASALT_MODELS=qwen4exp" in c for c in cmds))   # required since 0.7
class TelaEngine(unittest.TestCase):
    """The Tela wrapper: `tela serve` on one checkpoint, the hub's image / video contract in front of it."""

    def entry(self, mid):
        return catalog.by_id(catalog.load())[mid]

    def test_catalog_entries_are_h3_blackwell_or_ada_and_share_comfyui_files(self):
        tela = [e for e in catalog.load() if e["backend"] == "tela"]
        self.assertTrue(tela)
        for e in tela:
            self.assertIn(e["kind"], ("image", "video"), e["id"])
            self.assertTrue(e["model_file"], e["id"])
            self.assertNotIn("80", e["gpu_arch"], e["id"])          # Tela has no A100 kernels
            self.assertTrue(set(e["gpu_arch"]) <= {"86", "89", "120"}, e["id"])
            named = list(e["files"]) + [f for x in e.get("extra_downloads") or [] for f in x["files"]]
            self.assertEqual(e["model_file"] in named, True, e["id"])
        # The G4 head-to-head entries run exactly the files of their ComfyUI counterparts.
        comfy, mine = self.entry("minimax-h3-g4-comfy"), self.entry("tela-minimax-h3-g4")
        self.assertEqual(comfy["weights_dir"], mine["weights_dir"])
        shared = {os.path.basename(f) for f in comfy["files"]} & {os.path.basename(f) for f in mine["files"]}
        self.assertIn("minimax_h3_fl2va_int8_convrot.safetensors", shared)
        self.assertIn("qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", shared)

    def test_command_passes_the_checkpoint_models_root_and_render_flags(self):
        e = self.entry("tela-minimax-h3-g4")
        cmd = backends.tela_command(e, "/weights/h3", 1344, "/content/tela/bin/tela",
                                    python="/usr/bin/python3", port=30097)
        self.assertEqual(cmd[:3], ["/usr/bin/python3", "-m", "notebook_code.tela_server"])
        self.assertEqual(cmd[cmd.index("--kind") + 1], "video")
        self.assertEqual(cmd[cmd.index("--checkpoint") + 1], e["model_file"])
        self.assertIn("dit=int8", cmd)                            # the entry's own render flags follow
        self.assertEqual(backends.PORTS["tela"], 30097)
        self.assertEqual(backends.kind_for(e), "image")           # an image backend, kind from the entry
        self.assertEqual(catalog.kind_for(e), "video")

    def test_serve_command_isolates_the_model_root(self):
        from notebook_code import tela_server as ts
        cmd = ts.serve_command("/bin/tela", "/weights/h3", "dit/x.safetensors", 8765,
                               ["--quant", "dit=nvfp4", "--spark", "on"])
        self.assertEqual(cmd[:2], ["/bin/tela", "serve"])
        self.assertEqual(cmd[cmd.index("--models") + 1], "/weights/h3")
        self.assertEqual(cmd[cmd.index("--checkpoint") + 1], "/weights/h3/dit/x.safetensors")
        self.assertEqual(cmd[cmd.index("--listen") + 1], "127.0.0.1:8765")
        self.assertEqual(cmd[-4:], ["--quant", "dit=nvfp4", "--spark", "on"])
        # An absolute checkpoint is passed through unchanged.
        self.assertIn("/abs/y.safetensors", ts.serve_command("/bin/tela", "/w", "/abs/y.safetensors", 1))

    def test_frames_and_size_follow_the_h3_grid(self):
        from notebook_code import tela_server as ts
        self.assertEqual(ts.video_frames(5), 124)                 # same as the ComfyUI workflow's 5 s
        self.assertEqual(ts.video_frames(10), 243)
        self.assertEqual(ts.clamp_size(840, 470, 1344), (832, 480))
        self.assertEqual(ts.clamp_size(4096, 4096, 2048), (2048, 2048))

    def test_video_waits_for_the_async_job_then_fetches_the_mp4(self):
        from notebook_code import tela_server as ts
        calls = []

        def fake(port, method, path, body=None, timeout=60, raw=False):
            calls.append((method, path))
            if path == "/v1/videos":
                return {"id": "vid_1", "status": "queued"}
            if path == "/v1/videos/vid_1":
                return {"status": "in_progress" if len(calls) < 4 else "completed", "progress": 50}
            if path == "/v1/videos/vid_1/content":
                return b"MP4BYTES"
            return {}
        with mock.patch.object(ts, "_request", fake):
            out = ts.render_video(8765, "a fox", 832, 480, 124, 42, sleep=lambda _s: None)
        self.assertEqual(out, b"MP4BYTES")
        self.assertIn(("GET", "/v1/videos/vid_1/content"), calls)
        self.assertIn(("DELETE", "/v1/videos/vid_1"), calls)      # the job's temp MP4 is not left behind

    def test_a_failed_job_raises_with_telas_message(self):
        from notebook_code import tela_server as ts
        with mock.patch.object(ts, "_request", lambda *a, **k: (
                {"id": "v", "status": "queued"} if a[2] == "/v1/videos" else {"status": "failed", "error": "OOM"})):
            with self.assertRaisesRegex(RuntimeError, "OOM"):
                ts.render_video(1, "p", 832, 480, 124, 1, sleep=lambda _s: None)

    def test_installer_pins_the_release_and_the_notebooks_pass_the_binary(self):
        from notebook_code import install, make_engine_notebooks as m
        self.assertTrue(install.TELA_URL.endswith("tela-linux-x86_64.tar.gz"))
        self.assertIn(install.TELA_VERSION, install.TELA_URL)
        self.assertIn(install.TELA_VERSION, install.TELA_BIN)
        text = "".join("".join(c["source"]) for c in
                       m.build_notebook("tela", "g4", "tela-minimax-h3-g4")["cells"])
        self.assertIn("install.ensure_tela(", text)
        self.assertIn("--tela-bin", text)
        self.assertIn("/v1/videos/generations", text)


class H3Bench(unittest.TestCase):
    """The Tela vs ComfyUI benchmark: plan, real-time saving, samples and the results rows."""

    def setUp(self):
        from notebook_code import h3_bench
        self.b = h3_bench
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_every_planned_model_exists_and_each_tela_run_has_a_comfyui_baseline(self):
        by = catalog.by_id(catalog.load())
        for rows in self.b.PLANS.values():
            for eng, mid in rows:
                self.assertIn(mid, by, mid)
                self.assertEqual(by[mid]["backend"], eng, mid)
                if eng == "tela":
                    base = self.b.BASELINE[mid]
                    self.assertEqual(by[base]["backend"], "comfyui")
                    self.assertIn(("comfyui", base), rows, mid)          # measured in the same run
                    self.assertEqual(by[base]["kind"], by[mid]["kind"], mid)
        self.assertEqual(self.b.runtime_for("120"), "g4")
        self.assertEqual(self.b.runtime_for(89), "l4")
        with self.assertRaisesRegex(RuntimeError, "sm_80"):
            self.b.runtime_for("80")

    def test_plan_can_be_narrowed_and_images_run_before_video(self):
        rows = self.b.plan("g4", skip=["tela-minimax-h3-nvfp4-g4"])
        self.assertNotIn(("tela", "tela-minimax-h3-nvfp4-g4"), rows)
        self.assertEqual(self.b.plan("g4", only=["tela-minimax-h3-g4"]), [("tela", "tela-minimax-h3-g4")])
        by = catalog.by_id(catalog.load())
        kinds = [by[m]["kind"] for _e, m in self.b.PLANS["g4"]]
        self.assertEqual(kinds, sorted(kinds, key=lambda k: k != "image"))

    def test_each_record_is_written_to_disk_and_drive_at_once(self):
        drive = self.tmp / "drive" / "MyDrive" / "colab_model_server" / "bench_results"
        drive.parent.mkdir(parents=True)
        out = self.tmp / "r.jsonl"
        where = self.b.save_record({"model": "m", "cold_s": 1}, out, str(drive), log=lambda *_: None)
        self.assertEqual(len(where), 2)
        self.assertEqual(json.loads(out.read_text())["model"], "m")
        self.assertTrue(any(p.read_text().strip() for p in drive.glob("*-r.jsonl")))
        # No Drive: the local copy is still written, and nothing raises.
        self.assertEqual(self.b.save_record({"model": "n"}, out, str(self.tmp / "none" / "x"),
                                            log=lambda *_: None), [str(out)])

    def test_samples_are_kept_for_images_and_videos(self):
        mp4 = self.b.save_sample({"data": [{"b64_mp4": base64.b64encode(b"vid").decode()}]}, "g4", "m",
                                 local_dir=str(self.tmp / "s"), drive_results=None, log=lambda *_: None)
        self.assertTrue(mp4.endswith("g4_m.mp4"))
        self.assertEqual(Path(mp4).read_bytes(), b"vid")
        png = self.b.save_sample({"data": [{"b64_json": base64.b64encode(b"notanimage").decode()}]}, "l4", "i",
                                 local_dir=str(self.tmp / "s"), drive_results=None, log=lambda *_: None)
        self.assertTrue(png.endswith((".png", ".jpg")))
        self.assertIsNone(self.b.save_sample({"data": [{}]}, "g4", "m", local_dir=str(self.tmp / "s"),
                                             drive_results=None, log=lambda *_: None))

    def test_results_rows_match_the_csv_columns_and_skip_failures(self):
        import csv as _csv
        header = next(_csv.reader(open(Path(__file__).resolve().parents[2] / "results" / "results.csv")))
        self.assertEqual(list(self.b.CSV_COLUMNS), header)
        recs = [{"runtime": "g4", "engine": "comfyui", "model": "a", "kind": "video", "cold_s": 100,
                 "warm1_s": 40, "sample_file": "/content/bench_samples/g4_a.mp4"},
                {"runtime": "g4", "engine": "tela", "model": "b", "kind": "video", "cold_s": 60, "warm1_s": 20},
                {"runtime": "g4", "engine": "tela", "model": "c", "kind": "video", "error": "boom"}]
        rows = list(_csv.reader(io.StringIO(self.b.csv_text(recs, date="2026-12-08"))))
        self.assertEqual(len(rows), 2)                               # the failed run is not a result
        self.assertEqual(rows[0][:4], ["g4", "ComfyUI", "a", "video"])
        self.assertEqual(rows[0][-4:], ["100", "40.0", "samples/g4_a.mp4", "2026-12-08"])
        self.assertEqual(rows[1][1], "Tela")

    def test_summary_shows_the_speedup_against_the_paired_comfyui_run(self):
        recs = [{"runtime": "g4", "engine": "comfyui", "model": "minimax-h3-g4-comfy", "kind": "video",
                 "cold_s": 200, "warm1_s": 40, "peak_vram_mib": 63120},
                {"runtime": "g4", "engine": "tela", "model": "tela-minimax-h3-g4", "kind": "video",
                 "cold_s": 60, "warm1_s": 20},
                {"runtime": "g4", "engine": "tela", "model": "tela-minimax-h3-nvfp4-g4", "kind": "video",
                 "error": "RuntimeError('no weights')"}]
        text = self.b.summary(recs)
        self.assertIn("2.00x", text)
        self.assertIn("61.6 GiB", text)
        self.assertIn("failed", text)

    def test_weights_come_from_hugging_face_with_drive_as_the_fallback(self):
        e = {"id": "m", "repo": "o/r", "files": ["a.bin"], "size_gb": 0.001, "contexts": [[1, 1]]}

        class FakeStore:
            def __init__(self, root, fail=False):
                self.root, self.fail, self.calls = Path(root), fail, 0
                self.local_root = Path(root) / "local"

            def drive_path(self, entry):
                return self.root / entry["id"]

            def download_to_drive(self, entry, staging=None, fast=False):
                self.calls += 1
                if self.fail:
                    raise RuntimeError("429 rate limited")
                (self.root / entry["id"]).mkdir(parents=True, exist_ok=True)
                self._mark(self.root / entry["id"])

            def _copy_tree(self, entry, src, dst, phase):
                self.calls += 1
                Path(dst).mkdir(parents=True, exist_ok=True)
                self._mark(Path(dst))

            @staticmethod
            def _mark(d):
                (d / "a.bin").write_bytes(b"x")
                (d / ".complete.json").write_text(json.dumps({"repo": "o/r", "files": {"a.bin": 1}}))
        hf = FakeStore(self.tmp / "hf")
        self.assertEqual(self.b.fetch_weights(e, hf, None, log=lambda *_: None)[0], "HF")
        self.assertEqual(self.b.fetch_weights(e, hf, None, log=lambda *_: None)[0], "already on disk")
        self.assertEqual(hf.calls, 1)                              # downloaded once, then reused
        # Hugging Face throttled: the complete Drive copy is used instead.
        hf2, drv = FakeStore(self.tmp / "hf2", fail=True), FakeStore(self.tmp / "drv")
        drv.download_to_drive(e)
        self.assertEqual(self.b.fetch_weights(e, hf2, drv, log=lambda *_: None)[0], "Drive")
        # Neither route: one error naming both, so the queue records it and goes on.
        with self.assertRaisesRegex(RuntimeError, "429 rate limited"):
            self.b.fetch_weights(e, FakeStore(self.tmp / "hf3", fail=True), None, log=lambda *_: None)

    def test_a_dead_engine_is_noticed_from_the_logs(self):
        log = self.tmp / "engine.log"
        log.write_text("[tela] starting\ndit=w4a4 is unsupported on compute capability 89\n")
        self.assertIn("unsupported", self.b.fatal_in_logs(str(self.tmp)))
        self.assertIsNone(self.b.fatal_in_logs(str(self.tmp / "nothing")))

    def test_vram_peak_takes_the_highest_reading(self):
        readings = iter([1000, 63120, 500])
        with self.b.VramPeak(every=0.01, query=lambda: next(readings)) as v:
            time.sleep(0.1)
        self.assertEqual(v.peak, 63120)


class PullResultsOffTheRuntime(unittest.TestCase):
    """tools/pull_results.py copies results off a GPU runtime over the Colab CLI, with no Drive mount."""

    def test_parse_and_store_only_newer_copies(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        import pull_results as pr
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        payload = {"/content/g4_results.jsonl": base64.b64encode(b'{"a": 1}\n{"b": 2}\n').decode(),
                   "/content/bench_samples/g4_m.jpg": base64.b64encode(b"jpg").decode()}
        out = "noise\n" + pr.BEGIN + json.dumps(payload) + pr.END + "\n"
        files = pr.parse(out)
        self.assertIsNone(pr.parse("Traceback: runtime gone"))
        got = pr.store(files, tmp / "raw", tmp / "samples", log=lambda *_: None)
        self.assertEqual(sorted(os.path.basename(p) for p in got), ["g4_m.jpg", "g4_results.jsonl"])
        (tmp / "raw" / "g4_results.jsonl").write_bytes(b'{"a": 1}\n{"b": 2}\n{"c": 3}\n')   # longer locally
        self.assertEqual(pr.store(files, tmp / "raw", tmp / "samples", log=lambda *_: None), [])
        compile(pr.remote_script(), "remote", "exec")                                       # valid Python

    def test_pull_once_runs_the_cli_and_reads_its_output(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        import pull_results as pr
        seen = []

        def run(cmd, **kw):
            seen.append(cmd)
            return mock.Mock(stdout=pr.BEGIN + "{}" + pr.END, stderr="")
        self.assertEqual(pr.pull_once("g4", "colab", run=run), {})
        self.assertEqual(seen[0][:4], ["colab", "exec", "-s", "g4"])

    def test_pull_once_mcp_downloads_new_files_and_skips_unchanged(self):
        import urllib.error
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        import pull_results as pr
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        raw_dir, samples_dir = tmp / "raw", tmp / "samples"
        samples_dir.mkdir(parents=True)
        (samples_dir / "g4_keep.jpg").write_bytes(b"12345")

        def call(tool, args):
            self.assertEqual(tool, "list_runtimes")
            return {"runtimes": [{"name": "runtimes/r1", "connectionInfo": {
                "url": "https://r1.colab.dev/", "token": "tok123"}}]}

        fetched = []

        def fetch(url, headers):
            self.assertEqual(headers, {"X-Colab-Runtime-Proxy-Token": "tok123"})
            fetched.append(url)
            if url == "https://r1.colab.dev/api/contents/content?content=1":
                return json.dumps({"content": [
                    {"name": "g4_results.jsonl", "path": "content/g4_results.jsonl", "type": "file", "size": 10},
                    {"name": "ignore.txt", "path": "content/ignore.txt", "type": "file", "size": 5},
                ]}).encode()
            if url == "https://r1.colab.dev/api/contents/content/bench_samples?content=1":
                return json.dumps({"content": [
                    {"name": "g4_keep.jpg", "path": "content/bench_samples/g4_keep.jpg", "type": "file", "size": 5},
                    {"name": "g4_new.jpg", "path": "content/bench_samples/g4_new.jpg", "type": "file", "size": 4},
                ]}).encode()
            if url == "https://r1.colab.dev/files/content/g4_results.jsonl":
                return b'{"ok":1}\n\n'
            if url == "https://r1.colab.dev/files/content/bench_samples/g4_new.jpg":
                return b"jpeg"
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

        files = pr.pull_once_mcp(results_dir=str(raw_dir), samples_dir=str(samples_dir), call=call, fetch=fetch)
        self.assertEqual(files, {"/content/g4_results.jsonl": b'{"ok":1}\n\n',
                                 "/content/bench_samples/g4_new.jpg": b"jpeg"})
        self.assertNotIn("https://r1.colab.dev/files/content/bench_samples/g4_keep.jpg", fetched)

    def test_pull_once_mcp_handles_missing_runtime_and_missing_samples_dir(self):
        import urllib.error
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        import pull_results as pr

        self.assertIsNone(pr.pull_once_mcp(call=lambda t, a: {"runtimes": []}))

        def call(tool, args):
            self.assertEqual(tool, "get_runtime")
            self.assertEqual(args, {"name": "runtimes/r2"})
            return {"name": "runtimes/r2", "connectionInfo": {
                "url": "https://r2.googleusercontent.com", "token": "t"}}

        def fetch(url, headers):
            if url.endswith("/api/contents/content?content=1"):
                return json.dumps({"content": []}).encode()
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

        self.assertEqual(pr.pull_once_mcp(runtime="runtimes/r2", call=call, fetch=fetch), {})
        with self.assertRaises(RuntimeError):
            pr.mcp_connection(call=lambda t, a: {"runtimes": [{"name": "runtimes/bad", "connectionInfo": {
                "url": "https://evil.example.com", "token": "t"}}]})
