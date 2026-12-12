# G4 benchmark queue (run inside a Colab notebook)

Helpers a Claude session uses to test many engines back to back on one Colab GPU runtime, downloading weights
straight from Hugging Face (no Drive). Started from a G4 notebook's code cell 1 (after the hub-code cell):

    import subprocess; subprocess.run("cd /content && git clone -q --depth 1 -b <branch> https://github.com/Biegle-W/google_colab_llm.git g4bench_repo && cp -r g4bench_repo/tools/g4bench /content/", shell=True)
    subprocess.Popen("cd /content && git clone -q --depth 1 -b main https://github.com/Biegle-W/google_colab_llm.git repo_main && nohup python3 -u g4bench/bgbuild.py > bgbuild.log 2>&1 &", shell=True)

`fixcat.py` is no longer needed: main's catalog names the Qwen4 shards. `g4queue.py` is the 2026-12-05 queue (it still adds
Basalt's first Qwen4 pack); for the next G4 run, use the planned test block in the main README. Clone `-b main`.

then, once the notebook's own hub is up, `exec(open('/content/g4bench/g4queue.py').read())` in a new cell.

- `bgbuild.py`: builds every engine of the queue in the background (writes `/content/built_<engine>` markers).
- `g4queue.py`: measures the notebook's model, then switches the hub to each queued engine + model, measures cold
  start, prefill and decode (`bench.py`), deletes the model and moves on. Results go to `/content/g4_results.jsonl`.

A100 80 GB: start from `notebooks/a100/diffusers/flux-schnell.ipynb` with only the clone line in cell 1 (no
`bgbuild.py`: `a100queue.py` installs ComfyUI, Maya and Strata itself in the background), then
`exec(open('/content/g4bench/a100queue.py').read())`. Image and video models are timed cold plus warm runs;
results go to `/content/a100_results.jsonl`.

G4 image/video set: start from `notebooks/g4-rtx-pro6000/diffusers/flux-schnell.ipynb` the same way, with
`os.environ["BENCH_RT"] = "g4"` before the exec. It runs Flux Schnell, FLUX.3 Klein, MiniMax H3 image + video,
Qwen-Image 2.1 turbo + full and Wan 2.2 5B. Results go to `/content/g4_results.jsonl`.
The runner never deletes anything under `/content/drive`, and it stops waiting on a model the moment the hub or
engine log shows a fatal load error. DeepSeek is not in either queue: stage its 230+ GB on a CPU runtime first.

## Results are saved as they are measured

- `saver.py` writes each record to the runtime's jsonl and to Drive
  (`MyDrive/colab_model_server/bench_results/`, when mounted) with an fsync, the moment it is measured. Drive is
  optional: run `python3 tools/pull_results.py` on the Mac for the whole session instead (Colab MCP default, or
  `--session <name>` for CLI fallback), which copies the jsonl and samples off the runtime every minute with no
  consent click.
- After each new record, copy it into `results/runs/<date>-<runtime>.csv` and commit and push it.
  Don't wait for the queue to finish.
- `keepalive.py` touches the hub heartbeat so `notebook_code.idle_guard` doesn't release the VM while
  weights stage or download between hubs. Keep a notebook cell running too.

## Samples

Every image/video run keeps its cold-request output as the results-table sample
(`saver.save_sample`): `/content/bench_samples/<rt>_<model>.jpg|mp4`, plus Drive
`colab_model_server/bench_results/samples/` when Drive is mounted. The record's `sample_file`
field names it. Copy it to `results/samples/` and fill the `sample` column when committing the row.
(Before 2026-12-07 the queue discarded the output, so the 2026-12-06 A100 rows have no new samples.)
