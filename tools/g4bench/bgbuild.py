# Runs in the Colab terminal while the notebook downloads Basalt: builds every engine the G4 queue needs.
import sys, time, traceback
sys.path.insert(0, "/content/repo_main")
from notebook_code import install
B = "/content/colab_model_server/engines"
def _qwen4_cmake(cmd):
    # Basalt's Qwen4 support is only on main and needs this model set (issue 1408); no release has it yet.
    return install.sh(cmd.replace("-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp"))
for eng, fn in [   # llama.cpp is built by the notebook itself (the run starts from the G4 Qwen4 llama.cpp notebook)
                ("ninfer", lambda: install.ensure_ninfer(B, "120", ref="master")),   # Qwen4 fixes are after the pin
                ("basalt_main", lambda: install.ensure_basalt(B, "120", ref="main", root="/content/basalt-main",
                                                              run=_qwen4_cmake)),
                ("basalt", lambda: install.ensure_basalt(B, "120")),
                ("sglang", lambda: install.ensure_sglang(B)), ("hyperqwen", lambda: install.ensure_hyperqwen(B)),
                ("strata_nvfp4", lambda: install.ensure_strata_nvfp4(B, "120")), ("strata", lambda: install.ensure_strata(B)),
                ("maya", lambda: install.ensure_maya(B, arch="120"))]:
    t0 = time.time()
    try:
        r = fn(); msg = f"ok {time.time() - t0:.0f}s {r}"
    except Exception:
        msg = "FAIL " + traceback.format_exc()[-800:]
    print(eng, msg, flush=True); open(f"/content/built_{eng}", "w").write(msg)
print("BGBUILD DONE", flush=True)
