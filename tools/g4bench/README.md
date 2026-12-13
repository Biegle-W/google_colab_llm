# G4 benchmark queue (run inside a Colab notebook)

Use a fresh notebook runtime with Drive disabled for the multi-model queues. These helpers run
inside the selected notebook and use its hub settings. Start the G4 chat queue from the
[llama.cpp Q8 notebook](../../notebooks/g4-rtx-pro6000/llama/qwen4-35b-a3b-q8.ipynb).
After unpacking the hub, copy the queue tools into the runtime.

```python
import shutil, subprocess
subprocess.run(["git", "clone", "--depth", "1", "-b", "main",
                "https://github.com/Biegle-W/google_colab_llm.git", "/content/repo_main"], check=True)
shutil.copytree("/content/repo_main/tools/g4bench", "/content/g4bench")
```

Once the notebook's own hub is up, run `exec(open('/content/g4bench/g4queue.py').read())` in a new cell.
The queue installs the remaining engines in a background thread and measures cold start, prefill and decode, switches engines and saves results to
`/content/g4_results.jsonl`. It uses the notebook catalog and pinned builds. Keep the notebook and
queue tools on the same revision. Only known local model caches are eligible for removal.

A100 80 GB: start from `notebooks/a100/diffusers/flux-schnell.ipynb` with the tool-copy block above, then
`exec(open('/content/g4bench/a100queue.py').read())`. Image and video models are timed cold plus warm runs;
results go to `/content/a100_results.jsonl`.

G4 image/video set: start from `notebooks/g4-rtx-pro6000/diffusers/flux-schnell.ipynb` the same way, with
`os.environ["BENCH_RT"] = "g4"` before the exec. It runs Flux Schnell, FLUX.3 Klein, MiniMax H3 image + video,
Qwen-Image 2.1 turbo + full and Wan 2.2 5B. Results go to `/content/g4_results.jsonl`.
The runner never deletes anything under `/content/drive`, and it stops waiting on a model the moment the hub or
engine log shows a fatal load error. The G4 chat queue includes a 230+ GB download. Check available disk space and runtime budget before starting it.

## Results are saved as they are measured

- `saver.py` writes each record to the runtime's jsonl and to Drive
  (`MyDrive/colab_model_server/bench_results/`, when mounted) with an fsync, the moment it is measured. Drive is
  optional: run `python3 tools/pull_results.py` on the Mac for the whole session instead (Colab MCP default, or
  `--session <name>` for CLI fallback), which copies the jsonl and samples off the runtime every minute with no
  consent click.
- After each new record, copy it into `results/runs/<date>-<runtime>.csv` and commit and push it.
  Don't wait for the queue to finish.
- `queue_support.py` touches the hub heartbeat while the queue runs so `notebook_code.idle_guard` doesn't release the VM while
  weights stage or download between hubs. Keep a notebook cell running too.

## Samples

Every image/video run keeps its cold-request output as the results-table sample
(`saver.save_sample`): `/content/bench_samples/<rt>_<model>.jpg|mp4`, plus Drive
`colab_model_server/bench_results/samples/` when Drive is mounted. The record's `sample_file`
field names it. Copy it to `results/samples/` and fill the `sample` column when committing the row.
(Before 2026-12-07 the queue discarded the output, so the 2026-12-06 A100 rows have no new samples.)
