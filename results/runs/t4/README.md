# Tesla T4 tests

Five standard Colab T4 sessions on 2026-12-12 used the Google gateway and Mac DeepSeek Harness (dsh).
Each session has a CSV in the [per-run format](../README.md). Blank fields indicate unmeasured values.

| Session | Model | Outcome | Evidence |
|---|---|---|---|
| [01 Headless](2026-12-12-t4-01-headless.csv) | Qwen2.5-0.5B-Instruct | Streaming passed with a shutdown warning | [Project log](../../../README.md#log) |
| [02 Web launcher](2026-12-12-t4-02-web.csv) | Qwen2.5-0.5B-Instruct | Browser and CUDA answers matched | [Project log](../../../README.md#log) |
| [03 Download](2026-12-12-t4-03-download.csv) | Qwen3-4B-Instruct-2507 | Controller timed out before inference | [Log](raw/2026-12-12-t4-03-download.log) |
| [04 Chat](2026-12-12-t4-04-chat.csv) | Qwen3-4B-Instruct-2507 | Chat passed. No structured read detected | [Log](raw/2026-12-12-t4-04-chat.log) |
| [05 Tools](2026-12-12-t4-05-tools.csv) | Qwen2.5-3B-Instruct | Direct tool call, dsh read, exact follow-up, cancellation and unload passed | [Log](raw/2026-12-12-t4-05-tools.log) · [Tool checks](raw/2026-12-12-t4-05-probe.log) · [Metrics](raw/2026-12-12-t4-05-validation.json) |

The first two rows were reconstructed from the project log. The remaining sessions have original controller logs.
All five ended with zero active runtimes.

## Interpreting the tool test

The temporary adapter served the model as `t4-validation`. With 23 tools offered, dsh selected `read`
once and returned the exact contents of a random fixture. The dsh round trip took 7.6 seconds. The
9.181 seconds in the validation JSON includes a separate direct function check. Free VRAM returned
to 14,913 MiB after unload.

The cold first-token time of 40.24 seconds includes model loading. The streaming probe used 37 prompt
tokens and 112 output tokens. These smoke tests predate the packaged worker and use a different workload
from the [benchmark table](../../results.csv), so they remain separate.

## Repeat with the packaged worker

Open the [T4 notebook](../../../notebooks/t4/transformers/qwen2.5-3b-instruct-fp16.ipynb) on a T4
and run through cell 6. With the hub idle, run `uv run tools/colab_dsh.py --validate` from the repository
root on the Mac. This checks the dsh round trip, streaming, cancellation and cold-load cleanup.
The separate direct function check was specific to session 05. Disconnect and delete the runtime afterward.
