# Runs in the Colab terminal while the notebook downloads Basalt: builds every engine the G4 queue needs.
import sys, time, traceback
sys.path.insert(0, "/content/repo_main")
from notebook_code import install
B = "/content/colab_model_server/engines"
for eng, fn in [("llama", lambda: install.ensure_llama(B, "120")), ("ninfer", lambda: install.ensure_ninfer(B, "120")),
                ("strata_nvfp4", lambda: install.ensure_strata_nvfp4(B, "120")), ("strata", lambda: install.ensure_strata(B)),
                ("maya", lambda: install.ensure_maya(B, arch="120"))]:
    t0 = time.time()
    try:
        r = fn(); msg = f"ok {time.time() - t0:.0f}s {r}"
    except Exception:
        msg = "FAIL " + traceback.format_exc()[-800:]
    print(eng, msg, flush=True); open(f"/content/built_{eng}", "w").write(msg)
print("BGBUILD DONE", flush=True)
