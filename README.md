# Google Colab LLM + diffusion notebooks

Notebooks for running **LLM and text-to-image** tooling on Colab GPUs (including T4 and **Google AI Pro / Colab Pro** L4 (RTX 4070 Ti class), A100, and G4 (RTX PRO 6000) runtimes). Models download once to **Google Drive**, then restore into later sessions. Set Runtime → Change runtime type to the hardware named for the notebook, then Run all.

Notebooks are sorted **runtime → engine → model**: `notebooks/<runtime>/<engine>/<model>.ipynb` (`t4/`, `l4-rtx4070ti/`, `a100/`, `g4-rtx-pro6000/`), for the
four GPU runtimes **T4**, **L4** (RTX 4070 Ti class), **A100 80 GB** and **G4** (RTX PRO 6000 Blackwell). Open the one for your runtime and model and Run all: it
installs only that engine and serves only that model through one authenticated OpenAI-compatible API.

| Folder | What's in it |
|---|---|
| [T4 tool-calling notebook](notebooks/t4/transformers/qwen2.5-3b-instruct-fp16.ipynb) | Qwen2.5-3B-Instruct FP16 via Transformers, 16K context, Google gateway and Mac dsh |
| [`notebooks/l4-rtx4070ti/`](notebooks/l4-rtx4070ti/) | L4 (RTX 4070 Ti class, 24 GB): one folder per engine, one notebook per model |
| [`notebooks/a100/`](notebooks/a100/) | A100 80 GB (High-RAM) |
| [`notebooks/g4-rtx-pro6000/`](notebooks/g4-rtx-pro6000/) | G4 (RTX PRO 6000 Blackwell, 96 GB), including the G4-only engines (NInfer, Basalt, Strata NVFP4) |
| [`notebooks/*/tela/`](notebooks/g4-rtx-pro6000/tela/) | MiniMax H3 on [Tela](https://github.com/sfumato-ai/tela) (L4 and G4 only: its kernels are sm_86 / sm_89 / sm_120, so no A100), plus the `tela-vs-comfyui-h3-bench` notebook |
| [`notebooks/cpu/prepare_cpu.ipynb`](notebooks/cpu/prepare_cpu.ipynb) | **Save GPU time:** on a cheap CPU runtime, download a model to Drive and build its engine for the GPU you will use |
| [`notebooks/other/unsloth/`](notebooks/other/unsloth/) | Official Unsloth Studio |

The full list of notebooks is in [`notebooks/README.md`](notebooks/README.md) (and the
[`llm_hub_colab.ipynb`](notebooks/llm_hub_colab.ipynb) index). Engine picks and workstation notes:
[`notebook_code/ENGINE_MATRIX.md`](notebook_code/ENGINE_MATRIX.md). Settings are
`settings/settings_<engine>.json`; weights and builds share Drive.

## Read first: rules for anyone working on this repo

This README is the one document for this repo: the user's standing rules, how to develop and test, the results, and
the Log. It replaces the old `HANDOFF.md`; `CLAUDE.md` only loads this file. Several Claude sessions work here (cloud
sessions and one on the user's computer), so **read this whole section before touching code or Colab, and add to the
[Log](#log) when you finish something.** When the user disagrees with this file, the user wins: then update it.

### The user's rules (standing, do not relax)

1. **Runtimes:** G4 (RTX PRO 6000 Blackwell, 96 GB) first, then **A100 80 GB only** (never the 40 GB A100), L4 last.
   Never H100. Use T4 only when the user explicitly requests it. On an L4, run the L4 notebooks (`notebooks/l4-rtx4070ti/`), never the G4 test plan. After
   connecting, check `!nvidia-smi --query-gpu=name,memory.total --format=csv`: an A100 under ~80 GB must be
   disconnected and deleted at once (Runtime → Disconnect and delete runtime).
2. **No retry loops.** One request per GPU type when the user says go. If refused, stop and tell the user. Repeated
   requests got the account blocked before. Never send two GPU requests at once from different sessions.
3. **Ask before starting an expensive GPU runtime** unless the user just told you to. Billing starts at assignment.
4. **Never let a GPU runtime sit idle, and stop it when done** (Colab MCP `delete_runtime`, `colab stop`, or
   Runtime → Disconnect and delete runtime), then confirm nothing is left running (`list_runtimes` is empty / Manage
   sessions). Tell the user the moment a runtime is up.
   Prestage files and build engines before connecting a GPU (or on a CPU runtime), and never let a GPU wait on a
   consent click.
5. **Secrets** (HF token, Tailscale key, hub API key, Cloudflare token) live in Colab Secrets or the user's private
   Drive (`MyDrive/colab_model_server/access/`). Never put them in git, notebooks, chat or logs.
6. Ask before adding new models or engines.
7. **Commits:** run the tests first and commit only if they pass (see [Developing](#developing)). No model IDs in
   commits or code comments. No pull requests unless asked.
8. **Weights for test runs come straight from Hugging Face** onto the runtime (no approval needed). Drive copies
   (`MyDrive/colab_model_server/models/`) are for the user's own manual runs. Ask the user for the Drive mount consent
   only when Hugging Face is rate-limited or unavailable, or when Drive would be faster. Each route is the other's
   fallback.
9. **One download per set of weights:** engines that use the same weights are tested in the same runtime off one
   download (a combined notebook is fine). Never download the same weights again for another engine.
10. **Manage runtimes with Google's Colab MCP server by default** (`list_runtimes`, `create_runtime`, `execute_code`,
    `delete_runtime`); fall back to the Colab CLI when MCP is unavailable, and use the Colab website only when neither
    works (see [Testing on Colab GPUs](#testing-on-colab-gpus)).
11. **Save every result the moment it lands.** A GPU runtime can end at any time (idle guard, Colab reclaim), and
    its disk goes with it. After each model finishes, get its row off the runtime: run `python3 tools/pull_results.py`
    on the Mac for the whole run (it pulls results and samples over Colab MCP / Jupyter HTTP every minute without
    starting a kernel, or `--session <name>` over the Colab CLI, no Drive click), and Drive
    (`MyDrive/colab_model_server/bench_results/`) too when it is mounted. Then add the row to `results/results.csv`,
    run the tests, commit and push. Never keep results only on the runtime's `/content`.

### Developing

- Run the full local suite before any commit. With PyYAML and requests installed, run
  `python3 -m unittest discover -s notebook_code/tests -t .`. For an isolated environment, run
  `uv run --no-project --with pyyaml --with requests python -m unittest discover -s notebook_code/tests -t .`.
  Tests use loopback servers and simulated engines. They do not allocate Colab runtimes.
- Notebooks are generated: edit `notebook_code/`, then `python3 -m notebook_code.make_engine_notebooks`. Never edit
  a notebook by hand. Add new runtime modules and workflow files to the generator’s package lists.
  Review any unplanned notebooks the generator reports before retiring them.
- Engine versions are pinned in `notebook_code/engine_versions.json`; check and apply updates with
  `python3 tools/engine_updates.py` (`--apply` also regenerates the notebooks and README and runs the tests).
- **Website trigger (user, 2026-12-14).** `.github/workflows/notify-website.yml` starts the biegle.ca benchmark
  sync whenever `results/results.csv` is pushed on any branch, so new rows reach the website within minutes. It needs
  the Actions secret `WEBSITE_DISPATCH_TOKEN` (fine-grained token, `Biegle-W/biegle.ca` only, Actions read and write);
  without it the job only warns and the website syncs on its own schedule. Do not remove the workflow.
- The results tables below are generated from `results/results.csv` by `python3 -m notebook_code.results_table`:
  edit the CSV, not the tables between the `RESULTS` markers.
- `python tools/check_notebooks.py` (also the `notebooks` GitHub Actions check) rejects notebooks with outputs.

- Enable the local privacy check once per checkout with `git config --local core.hooksPath .githooks`.
  Run `python3 tools/check_privacy.py` to check the Git index, including embedded notebook code. CI runs
  the same check. Patterns can miss private data, so review staged content before publishing.

<!-- RESULTS:START -->

## Tested on Colab

Measured with the notebooks' hub on real Colab runtimes, one request at a time; the numbers live in
[`results/results.csv`](results/results.csv) and the images and videos in
[`results/samples/`](results/samples/). Sorted by runtime, then engine.

- **Prefill:** prompt tokens per second for a ~3.5K-token prompt (fresh, no prefix-cache reuse).
- **Time to first token:** for that prompt, on a loaded model.
- **Decode:** a 512-token reply at temperature 0.
- **Cold start:** the hub starting the engine, loading the model from Drive and answering a short prompt.
- *next run*: measured from the next test run on (earlier runs used a prompt too short for prefill).

### L4 (RTX 4070 Ti class, 24 GB)

| Engine | Model notebook | Prefill | Time to first token | Decode | Cold start |
|---|---|---|---|---|---|
| llama.cpp | `inkling-2-mini-iq4` | 567 tok/s | 6.36 s | 34 tok/s | 72 s |
| llama.cpp | `qwen4-35b-a3b-q4` | 2,330 tok/s | next run | 46 tok/s | 1.6 min |
| SGLang | `qwen3.8-27b-w4a16-sglang` | next run | next run | 16 tok/s | 4.5 min |
| SGLang | `qwen3.8-27b-w4a16-sglang` | 297 tok/s | 10.88 s | 16 tok/s | 14.8 min |
| Strata | `flash-next-gyro-s` | next run | next run | 68 tok/s | 24.3 min |
| Strata | `flash-next-gyro-s` | 324 tok/s | 10.02 s | 38 tok/s | 14.8 min |
| Strata | `inkling-2-mini-sq-20` | 1,103 tok/s | 3.27 s | 36 tok/s | 3 min |
| TensorFold | `qwen3.8-27b-exl3-2bpw` | next run | next run | 83 tok/s | 7.5 min |
| TensorFold | `qwen3.8-27b-exl3-2bpw` | 366 tok/s | 9.18 s | 43 tok/s | 1.7 min |

| Engine | Model notebook | Per image / 5 s clip (after the first) | Cold start | Sample |
|---|---|---|---|---|
| ComfyUI | `flux3-klein-comfy` | 8 s per image | 3.5 min | not saved |
| ComfyUI | `minimax-h3-image-l4-comfy` | 9 s per image | 2.9 min | not saved |
| ComfyUI | `minimax-h3-l4-comfy` | 124 s per clip | not recorded | [l4_minimax-h3-l4-comfy.mp4](results/samples/l4_minimax-h3-l4-comfy.mp4) |
| ComfyUI | `minimax-h3-l4-comfy` | 118 s per clip | 8.7 min | [l4_minimax-h3-l4-comfy.mp4](results/samples/l4_minimax-h3-l4-comfy.mp4) |
| ComfyUI | `qwen-image-2.1-turbo-comfy` | 8 s per image | not recorded | <a href="results/samples/l4_qwen-image-2.1-turbo-comfy.jpg"><img src="results/samples/l4_qwen-image-2.1-turbo-comfy.jpg" width="160"></a> |
| ComfyUI | `qwen-image-2.1-turbo-comfy` | 9 s per image | 1.7 min | <a href="results/samples/l4_qwen-image-2.1-turbo-comfy.jpg"><img src="results/samples/l4_qwen-image-2.1-turbo-comfy.jpg" width="160"></a> |
| Diffusers | `qwen-image-2.1-nf4` | 37 s per image | 12.7 min | not saved |
| Diffusers | `qwen-image-2.1-nf4` | 35 s per image | 6.7 min | not saved |
| Diffusers | `sdxl-base` | 17 s per image | 6.1 min | not saved |
| Diffusers | `sdxl-base` | 18 s per image | 2.4 min | not saved |
| Diffusers | `sdxl-turbo` | 3 s per image | 7.4 min | not saved |
| Diffusers | `sdxl-turbo` | 3 s per image | 2.2 min | not saved |

### A100 80 GB (High-RAM)

| Engine | Model notebook | Prefill | Time to first token | Decode | Cold start |
|---|---|---|---|---|---|
| llama.cpp | `inkling-2-mini-q8` | 1,899 tok/s | 1.85 s | 61 tok/s | 16 s |
| llama.cpp | `inkling-2-mini-q8` | 1,028 tok/s | 3.54 s | 40 tok/s | 5.2 min |
| llama.cpp | `qwen4-35b-a3b-q8` | 3,413 tok/s | 4.74 s | 69 tok/s | 17 s |
| Maya | `hy4-flash-maya-l` | 51 tok/s | 63.42 s | 16 tok/s | 27 min |
| SGLang | `qwen3.8-27b-w4a16-sglang` | 2,018 tok/s | 1.76 s | 74 tok/s | 17.6 min |
| Strata | `flash-next-strata-iq3-s` | next run | next run | 167 tok/s | 29.6 min |
| Strata | `flash-next-strata-iq3-s` | 2,611 tok/s | 1.26 s | 156 tok/s | 3.4 min |
| Strata | `hy4-flash-sq-128` | 94 tok/s | 31.18 s | 2 tok/s | 17.4 min |
| Strata | `inkling-2-mini-sq-20` | 3,430 tok/s | 1.03 s | 81 tok/s | 1.6 min |
| Strata | `inkling-2-mini-sq-20` | 3,094 tok/s | 1.13 s | 77 tok/s | 7.1 min |
| TensorFold | `qwen3.8-27b-exl3-2bpw` | next run | next run | 144 tok/s | 5.9 min |
| TensorFold | `qwen3.8-27b-exl3-2bpw` | 592 tok/s | 5.53 s | 71 tok/s | 3.7 min |

| Engine | Model notebook | Per image / 5 s clip (after the first) | Cold start | Sample |
|---|---|---|---|---|
| ComfyUI | `flux3-klein-comfy` | 3 s per image | 3.7 min | not saved |
| ComfyUI | `minimax-h3-comfy` | 42 s per clip | 2.2 min | [a100_minimax-h3-comfy.mp4](results/samples/a100_minimax-h3-comfy.mp4) |
| ComfyUI | `minimax-h3-image-comfy` | 4 s per image | 2.1 min | not saved |
| ComfyUI | `qwen-image-2.1-bf16-comfy` | 9 s per image | 52 s | <a href="results/samples/a100_qwen-image-2.1-bf16-comfy.jpg"><img src="results/samples/a100_qwen-image-2.1-bf16-comfy.jpg" width="160"></a> |
| ComfyUI | `qwen-image-2.1-turbo-bf16-comfy` | 4 s per image | 30 s | <a href="results/samples/a100_qwen-image-2.1-turbo-bf16-comfy.jpg"><img src="results/samples/a100_qwen-image-2.1-turbo-bf16-comfy.jpg" width="160"></a> |
| ComfyUI | `wan22-5b-comfy` | 60 s per clip | 84 s | [a100_wan22-5b-comfy.mp4](results/samples/a100_wan22-5b-comfy.mp4) |

### G4 (RTX PRO 6000 Blackwell, 96 GB)

| Engine | Model notebook | Prefill | Time to first token | Decode | Cold start |
|---|---|---|---|---|---|
| Basalt | `basalt-flash-next-nvfp4-dq6k` | 955 tok/s | 3.34 s | 145 tok/s | 4.1 min |
| HyperQwen | `hyperqwen-qwen3.8-27b-dflash2` | 4,807 tok/s | 0.68 s | 147 tok/s | 87 s |
| HyperQwen | `hyperqwen-qwen3.8-27b-mtp` | 25,014 tok/s | 0.13 s | 149 tok/s | 1.5 min |
| llama.cpp | `inkling-2-mini-q8` | 4,452 tok/s | 0.78 s | 112 tok/s | 65 s |
| llama.cpp | `qwen4-35b-a3b-q8` | 7,358 tok/s | 0.43 s | 134 tok/s | 6 s |
| Maya | `glm-maya-s` | next run | next run | 77 tok/s | 25 min |
| Maya | `hy4-flash-maya-l` | 66 tok/s | 65.70 s | 16 tok/s | not recorded |
| NInfer | `ninfer-qwen3.8-flash-next` | next run | next run | 66 tok/s | not recorded |
| NInfer | `ninfer-qwen3.8-flash-next` | 13,126 tok/s | 0.25 s | 175 tok/s | 2.4 min |
| NInfer | `ninfer-qwen4-35b-a3b` | 34,670 tok/s | 0.09 s | 360 tok/s | 38 s |
| SGLang | `qwen3.8-27b-w4a16-sglang` | 4,684 tok/s | 0.73 s | 78 tok/s | 3.8 min |
| Strata | `flash-next-strata-iq3-s` | 187 tok/s | 22.12 s | 110 tok/s | 3.5 min |
| Strata | `hy4-flash-sq-128` | 92 tok/s | 38.90 s | 8 tok/s | 15.3 min |
| Strata | `inkling-2-mini-sq-20` | 12,776 tok/s | 0.28 s | 164 tok/s | 2.2 min |

Tested, but no notebook in `notebooks/` runs them: either dropped (another engine or quant ran the same model faster on that GPU, or the model predates June 2026) or not made yet. All runs stay in the CSV; the latest run is shown: L4 llama.cpp `nemotron-3.5-bolt-74b-iq2` (38 tok/s, 2026-11-10), L4 llama.cpp `qwen3.8-27b-q4` (15 tok/s, 2026-11-10), L4 Strata `flash-next-strata-q2` (46 tok/s, 2026-11-10), L4 Strata `flash-next-swift-iq2-xs` (55 tok/s, 2026-11-10), L4 Strata `qwen36-strata-q4` (55 tok/s, 2026-11-10), L4 vLLM `qwen3-14b-fp8` (17 tok/s, 2026-11-10), L4 vLLM `qwen3.8-27b-w4a16` (16 tok/s, 2026-11-10), A100 HyperQwen `hyperqwen-qwen3.8-27b-batch` (66 tok/s, 2026-11-11), A100 llama.cpp `nemotron-3.5-bolt-74b-iq2` (79 tok/s, 2026-11-10), G4 NInfer `ninfer-qwen3.8-27b-nvfp4` (187 tok/s, 2026-11-07), G4 Strata NVFP4 `strata-nvfp4-flash-next-gptq` (97 tok/s, 2026-12-05), A100 Diffusers `qwen-image-2.1` (next run, 2026-11-11), A100 llama.cpp `sage-a1.5-q4` (134 tok/s, 2026-11-11), A100 llama.cpp `qwen3.8-27b-q8` (39 tok/s, 2026-11-11), A100 vLLM `qwen3.8-27b-fp8` (48 tok/s, 2026-11-11), G4 Basalt `basalt-qwen4-35b-a3b-nvfp4` (313 tok/s, 2026-12-05).

<!-- RESULTS:END -->

## Prepare on a CPU runtime, serve on a GPU runtime

Downloading a model and building an engine need no GPU, so do them on a **CPU** runtime with
[`notebooks/cpu/prepare_cpu.ipynb`](notebooks/cpu/prepare_cpu.ipynb): pick the GPU you will use
(L4 = RTX 4070 Ti class, A100 or G4 = RTX PRO 6000), the engine and the model. It downloads the model straight to Drive one file at a time
(resumable; Drive accepts about 750 GB of uploads per day) while it builds or caches the engine for that GPU:
wheels, HyperQwen's venv, llama.cpp / NInfer compiled for the GPU's architecture. The GPU notebook then only
copies them from Drive and loads the model. If Drive is not available (the mount fails, or you untick
`USE_DRIVE` in the first cell), a GPU notebook downloads the model straight to its own disk instead; nothing is
kept after the runtime stops. Without a browser:
`python -m notebook_code prepare --target g4 --engine ninfer --model recommended`.

## Google AI Pro / Colab Pro

Use a Pro runtime with an **L4** (RTX 4070 Ti class), **A100 80 GB**, or **G4** (RTX PRO 6000 Blackwell) GPU. The L4 uses the same Ada chip as an RTX 4070 Ti with 24 GB, at about 300 GB/s and 72 W, so it is much slower than a 4090. For the A100, pick **High-RAM** in Change runtime type: that gives the 80 GB GPU these notebooks are sized for.

## Code
`notebook_code/` is the Python package behind the hub notebooks (hub server, Drive model store, catalog, backends, tests). Each notebook carries it packed in a cell, so nothing is fetched from GitHub. How to regenerate and test: [Developing](#developing).

Notebooks are published without outputs: the serve cell prints the API key masked (tick `SHOW_API_KEY` to
see it; the full key is in your private Drive at `colab_model_server/hub/api_key.txt`), and the notebook check
rejects any notebook that still carries outputs. Clear outputs before sharing a notebook you have run.

## Credit and license
The Studio notebook is from [unslothai/unsloth](https://github.com/unslothai/unsloth); Unsloth Studio is licensed under AGPL-3.0.
llama.cpp is from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
TensorFold is from [ashhart/TensorFold](https://github.com/ashhart/TensorFold); Sparsa from [LyJonathan/Sparsa](https://github.com/LyJonathan/Sparsa); HyperQwen from [syv-ai/HyperQwen](https://github.com/syv-ai/HyperQwen); NInfer from [Neroued/ninfer](https://github.com/Neroued/ninfer); Basalt from [jesdga95/basalt](https://github.com/jesdga95/basalt); the Strata NVFP4 fork from [sergqwer/strata-nvfp4](https://github.com/sergqwer/strata-nvfp4); ComfyUI from [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI).
Diffusers / Comfy models keep their upstream licenses (Stability AI, Black Forest Labs, etc.); accept gated licenses on Hugging Face and set Colab secret `HF_TOKEN` when needed. Runtimes driven from the command line cannot read Colab Secrets; for those, put the token in a one-line file on your private Drive, `MyDrive/colab_model_server/access/hf_token.txt`, next to the other keys (a Colab secret still wins when present).

## Model and build storage
Notebooks mount Google Drive and keep **all durable state** under `MyDrive/colab_model_server` so later sessions restore instead of re-downloading:

| Path | Contents |
|---|---|
| `models/<id>/` | Weights (GGUF, safetensors, Diffusers / Comfy trees), marked complete only after a full copy |
| `engines/` | llama.cpp tarballs; wheels; TensorFold / Sparsa / ComfyUI / Strata / Maya trees; HyperQwen venv and NInfer build tarballs; `tools/tailscale`, `tools/cloudflared` |
| `settings/settings_<engine>.json` | Per-engine selected model, ctx overrides, Tailscale hostname/port |
| `huggingface/` | Small Hugging Face files only (`HF_HOME`: login token, tokenizer / config lookups); model weights go to `models/` |
| `access/api_key.txt`, `access/tailscale_authkey.txt`, `access/cloudflare_tunnel_token.txt`, `access/endpoint.json` | Private Drive secrets + last public URL (not in git) |
| `logs/` | `install.log`, `hub.log`, `tailscaled.log`, engine logs in `logs/engines/` |
| `outputs/images/`, `outputs/chat/`, `outputs/status/` | Generation results and status snapshots |

Every session copies the model to the runtime's local disk before the engine loads it (reading weights off the Drive mount was too slow for some engines' startup timeouts). The copy comes from Drive when the model is saved there, otherwise from Hugging Face; when one route fails the other is tried at once, and a Hugging Face rate limit gets one 30 s retry, never a long wait (set `COLAB_LLM_WEIGHTS_FIRST=huggingface` to try Hugging Face first). A model fetched from Hugging Face is saved to Drive in the background when the local disk has room for it. A model that streams weights from SSD during inference (the DeepSeek Engram packs, a GGUF larger than memory) and is saved on Drive gets only its streamed files copied, with the rest linked from Drive. Fill Drive ahead of time on a CPU runtime (`notebooks/cpu/prepare_cpu.ipynb`), which waits out rate limits instead. The first run asks you to authorize Drive access. Set `REFRESH_WHEELS` / `REBUILD_LLAMA` in Drive settings to force updates.

## Remote access
**LLM notebooks select Google automatically in cell 6.** This also applies when
Drive holds an older tunnel setting. To use a different route, set `CONNECTION` to `ask` and run cell 6.
Media notebooks keep their existing connection menu.

### Start dsh on your Mac

After the notebook says the hub is up, double-click [Colab dsh.command](<Colab dsh.command>) in Finder
or run the following from the repository root.

```sh
uv run tools/colab_dsh.py
```

The launcher starts a private loopback gateway, discovers the notebook model and opens the local dsh web UI
in your default browser. It supplies a fresh local key to dsh. The authenticated Colab kernel reads the hub key on the
runtime. No hub key needs to be copied to your Mac. Your saved dsh settings stay unchanged.
Press Ctrl+C in the launcher terminal to close dsh, its listener and its dedicated sessions. Closing the browser tab
alone leaves dsh running. **Stop the hub and release the Colab runtime separately** when finished to stop compute usage.

The launcher needs uv, DeepSeek Harness, the Colab CLI sign-in for the notebook account, and a Google Cloud
project with the Colab API enabled. Pass `--project YOUR_PROJECT_ID`, set `GOOGLE_CLOUD_PROJECT` or
`COLAB_QUOTA_PROJECT`, or save the project ID on one line in `~/.config/colab-gateway/project`.
Use `--runtime runtimes/...` if multiple runtimes are active. For a single request, run
`uv run tools/colab_dsh.py --profile headless -- "Reply with the word orchid."`
Use `--dsh /path/to/dsh` if needed. The launcher picks an available port and allows two concurrent requests
by default. Use `--workers 1` to reduce kernel memory use.

### T4 tool calling

[Open Qwen2.5-3B-Instruct in Colab](https://colab.research.google.com/github/Biegle-W/google_colab_llm/blob/main/notebooks/t4/transformers/qwen2.5-3b-instruct-fp16.ipynb).
Select T4 and run through cell 6. The notebook downloads about 6.2 GB of weights and uses the installed
Transformers package when compatible. It caches a pinned fallback if needed. On your Mac, run
`uv run tools/colab_dsh.py --validate` or open `Colab dsh.command` for normal use.
The worker serves text chat with automatic tool selection. It streams plain chat and buffers turns with
tools until it can parse the calls. The client controls tool execution and permissions.

### Optional validation and recovery

With the hub running and idle, run `uv run tools/colab_dsh.py --validate` on the Mac. Use
`--model MODEL_ID` to select a chat model. This exercises the Google gateway with at least two workers.
For a direct test inside Colab, enable cell 7b instead. Both paths use an existing runtime and consume
inference time. They check model discovery, incremental streaming, chat, a real read-only dsh call on a
random temporary file, the exact follow-up answer, and cancellation. The temporary profile is discarded.
Skip cell 7 for a cold test. Validation unloads only its own engine and checks free GPU memory against the
starting value within 256 MiB when telemetry is available. A warm test leaves the existing engine loaded.
Neither command releases the Colab runtime. Disconnect and delete it when done.

The Mac prints JSON. Cell 7b also saves it under the workspace status directory. Time to first content
includes loading on a cold start. Prefill and cached token counts rely on engine reports. Decode speed
uses engine timings when available, otherwise completion token counts and elapsed time from first to
last content. Missing metrics are null. The tool round trip has a separate wall time.

Each gateway and hub queue admits up to 16 waiters and 64 MiB of waiting bodies for up to 80 seconds.
A full queue or expired wait returns HTTP 429 with Retry-After. The hub runs one generation at a time in
arrival order. Disconnecting interrupts the dedicated relay and the engine HTTP request. A background
model download may still finish. Cell 8 shows queue depth, active requests, GPU utilization and headroom.
Three consecutive samples below 64 MiB free VRAM, 384 MiB available RAM or 0.5 GB free disk pause the
model. Three engine failures within five minutes also pause it. Resolve the cause, then use the authenticated
reset shown in cell 8. The idle shutdown guard remains separate.

### Other connections

| Choice | What you get | URL | Who can reach it |
|---|---|---|---|
| 1. Both | The OpenAI API over Tailscale for your client harnesses, **and** the dsh web page over a Cloudflare quick tunnel | API: stable `https://colab-<engine>.<tailnet>.ts.net`; dsh: new `https://<words>.trycloudflare.com` link every session | API: only your tailnet. dsh: anyone with the link, which carries dsh's token |
| 2. API over Tailscale | The OpenAI API only (default for image / video notebooks) | Stable tailnet URL | Only your tailnet |
| 3. dsh web page only (LLMs) | A chat / agent page in any browser, like the Unsloth Studio notebook's link | New trycloudflare link | Anyone with the link + token |
| 4. API over a Cloudflare quick tunnel | No account or key needed | New trycloudflare URL | Anyone with the URL; the API key protects the hub |
| 5. API over a Cloudflare named tunnel | A tunnel in your Cloudflare dashboard + its token | Your stable hostname | Public; the API key protects the hub |
| 6. Google runtime gateway (LLM default) | Chat and completion API through Colab's authenticated Jupyter WebSocket | `http://127.0.0.1:8080/v1` on your computer | Local clients with the hub key |

**Standalone gateway for other OpenAI-compatible clients**

1. Run cell 6 with the default Google connection. Leave the hub running.
2. On your computer, use the same Google account as the notebook. You need [uv](https://docs.astral.sh/uv/),
   the Colab CLI sign-in and a Google Cloud quota project with the [Colab API](https://developers.google.com/colab/api/reference/mcp)
   enabled. From the repository root, run the following command with your project ID.

   ```sh
   uv run tools/colab_gateway.py --project YOUR_PROJECT_ID
   ```

3. At the hidden prompt, enter the full key from private Drive at `MyDrive/colab_model_server/access/api_key.txt`.
   You can also supply it through `COLAB_LLM_API_KEY` or `--key-file` outside this repository.
   Use the same key in your client with base URL `http://127.0.0.1:8080/v1` and a model ID from cell 6.
4. Stop the gateway with Ctrl+C. This closes its own sessions. Stop the hub in cell 9 and disconnect and
   delete the runtime in Colab when finished. The gateway never provisions or releases a runtime.

To attach dsh to a separately started gateway, use `uv run tools/colab_dsh.py --existing` and the hub key.

The first request opens a dedicated kernel and can take a minute. With multiple runtimes, add `--list` to see
names, then replace it with `--runtime runtimes/...`. The gateway checks for a single runtime on demand,
caches discovery for up to a minute and refreshes credentials before expiry. Use `--port` to change the local
port. The default is one in-flight request. Use `--workers 2` for two concurrent requests if memory permits.
Each worker uses its own kernel. Excess requests return HTTP 429. Failed requests are never replayed automatically.

Only loopback HTTP is exposed. The connection to Google uses TLS. The gateway runs a fixed Python relay in a
separate kernel, so use only trusted runtimes. The notebook shares the hub port and key file path with the relay.
Prompts and responses travel through Jupyter. The gateway supports `/health`, `/v1/hub/status`, model discovery,
chat and text completions including SSE, with an 8 MiB request limit. Large outputs are subject to Jupyter limits.
Use the existing tunnel options for browser access, media generation and clients on other devices.
The image and video menus number Tailscale, quick tunnel and named tunnel 1, 2 and 3 respectively.


Keys: add `TAILSCALE_AUTHKEY` (and `HF_TOKEN`, `CLOUDFLARE_TUNNEL_TOKEN`) once in Colab's Secrets panel (key icon, left sidebar) and no notebook asks for them. Otherwise cell 6 asks in a hidden input box and keeps the key on **your private Google Drive** (`MyDrive/colab_model_server/access/tailscale_authkey.txt`, which the Drive app on a phone opens); type e.g. `1 new` at the prompt to replace it. The hub API key is also Drive-only (`access/api_key.txt`). Nothing secret is ever written into a notebook or this repository.

The Cloudflare link is printed only after the tunnel has registered and the hub answers through it. Your harness (dsh or any OpenAI client) normally runs on your own machine. With choices 1 and 3, cell 6b runs dsh inside the notebook, already pointed at the runtime's model, and prints its link: over the Cloudflare quick tunnel (any browser), plus Colab's own proxy as a fallback (only you). dsh admits a browser only with the token in its link, and its agent can run commands on the runtime, so keep the link private. Its conversations are kept on Drive in `dsh/`, and the agent works in `workspace/`.

**Generated images and videos are kept on Drive**, whoever asked for them: every one the ComfyUI or Diffusers server returns (to a notebook cell or to your harness over the API) is also written to `outputs/images/`, with a `.json` beside it holding the prompt and settings; the API reply names the file (`saved_to`). ComfyUI notebooks can also open **ComfyUI's own node-graph editor** (cell 7c; off by default) on your tailnet, or over a Cloudflare quick tunnel. ComfyUI has no login, so anyone with that Cloudflare link can use the GPU: keep it private and short-lived. What you make in the editor is copied to `outputs/comfyui/` within a minute. The T4 / TPU notebooks offer `tailscale` and `cloudflare` too.

Fit checks use the GPU's VRAM, system RAM (for models that spill into it) and the local disk (streamed files, plus the Drive client's cache of everything read from Drive); the model table says why a model is excluded. Streamed files go to the larger of `/content` and `/mnt/local-scratch` (the A100 80 GB's extra ~350 GB NVMe disk).

Each notebook downloads and serves **one model**, picked in its `MODEL` dropdown (`recommended` = the first recommended model that fits the GPU). With `SERVE_ONLY_SELECTED` (on by default) the hub serves only that model, so a harness request for another model cannot start a large download.

Builds are cached too: the first run builds/downloads and saves them; later runs restore them. Set `REBUILD_LLAMA` or `REFRESH_WHEELS` in the notebook to update. A cache is tied to the Python version (and, for llama.cpp, the GPU arch), so if Colab changes its image the notebook rebuilds automatically.

## Testing on Colab GPUs

### Getting a GPU runtime

Use **Google's Colab MCP server** first (`list_runtimes`, `list_runtime_specs`, `create_runtime`, `execute_code`,
`delete_runtime`; one request per GPU type, see the rules and [Colab MCP server](#colab-mcp-server-set-up-2026-12-12)
below). When MCP is unavailable, fall back to the Colab CLI (`colab new --gpu G4`, `colab new --gpu A100 --high-mem`).
Since about 2026-11-23 the CLI has often refused GPUs with `503 Service Unavailable` (open reports:
googlecolab/google-colab-cli#273, #282, #236 and googlecolab/colabtools#6289; the A100 worked again through the CLI
on 2026-12-04). When neither MCP nor the CLI can assign one, the **Colab website** can still assign one: open the
notebook on colab.research.google.com, set Runtime → Change runtime type **before** clicking Connect, and cancel after
about 15 minutes of "Allocating". Afterwards check `list_runtimes` / Manage sessions: Colab can silently substitute
another GPU and leave it running detached from the tab. A Drive mount (browser or `colab drivemount`) always needs the
user's own click.

### Colab MCP server (set up 2026-12-12)

Google's hosted Colab MCP server (`https://colaboratory.googleapis.com/mcp`,
[reference](https://developers.google.com/colab/api/reference/mcp)) is the default management path on the user's Mac,
registered in both **Claude Code** (user-scope server `colab`) and **T3 Code** (local bridge using the same Colab CLI
sign-in), exposing: `list_runtime_specs`, `list_runtimes`, `create_runtime`, `get_runtime`, `create_session`,
`list_sessions`, `execute_code`, `delete_session`, `delete_runtime`, `get_subscription`. It talks to the same runtimes
as the CLI and browser without needing a browser tab.

- Auth: `tools/colab_mcp_headers.py` (installed on the Mac as `~/.local/bin/colab-mcp-headers`, run with the Colab
  CLI's Python) is the server's `headersHelper`. It reuses the Colab CLI's sign-in from the macOS keychain, so there is
  nothing else to sign in to. If the CLI is signed out, run `colab sessions` once. Replace `YOUR_PROJECT_ID`
  with the ID of a quota project that has the Colab API enabled. Replace `YOUR_USERNAME` with your macOS
  account name or use the full path to your installed helper. The helper, gateway and results tool accept
  either `COLAB_QUOTA_PROJECT` or `GOOGLE_CLOUD_PROJECT`.
  Register the server in Claude Code with `claude mcp add-json colab --scope user '{"type":"http","url":"https://colaboratory.googleapis.com/mcp","headersHelper":"COLAB_QUOTA_PROJECT=YOUR_PROJECT_ID /Users/YOUR_USERNAME/.local/bin/colab-mcp-headers","timeout":700000}'`.
  Claude Code's own OAuth does not work here (Google's server has no dynamic client registration).
- `create_runtime` takes `runtime: {"runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "G4", "shape":
  "SHAPE_STANDARD"}}` (A100 80 GB: `"A100"` + `"SHAPE_HIGHMEM"`; CPU: `"VARIANT_CPU"`, `"NONE"`), a `runtimeId` and a
  fresh UUID `requestId`. A CPU runtime was ready in 4 s. On `FAILED_PRECONDITION` (no capacity) **stop and tell the
  user**: the tool's own advice to try another spec or retry does not override rules 1-3. `DEADLINE_EXCEEDED` means
  creation is still running: repeat the identical call (same `requestId`) to wait for it, which is not a new request.
- `execute_code` (pass `runtime` for a new session or `session` to reuse one, plus a fresh UUID `executionId` so a
  `DEADLINE_EXCEEDED` call can reattach without running twice) returns text only and cuts off after 600 s: start long
  jobs (downloads, the hub, benchmarks) in the background and poll their log, and keep a cell or job running so the
  idle guard and Colab do not reclaim the runtime (rule 4).
- File transfer & results: `get_runtime` returns `connectionInfo.url` and `X-Colab-Runtime-Proxy-Token` for direct
  Jupyter HTTP downloads (`GET {url}/files/{path}`) and uploads (`PUT {url}/api/contents/{path}`) without spending
  tool-output tokens. `python3 tools/pull_results.py` uses this path by default (rule 11).
- `delete_runtime` releases the runtime (rule 4), then check `list_runtimes` is empty.
- The cloud threads cannot call it directly yet (no claude.ai connector: that would need an OAuth client in the
  user's Google Cloud project); reach it through Remote Control on the Mac.

### Planned test block

The notebooks are self-contained (the hub code is packed into the collapsed cell 2): open one, pick the runtime it
names, Run all. Use `notebooks/g4-rtx-pro6000/...` on a G4 and `notebooks/a100/...` on an A100 80 GB. Run them one
at a time on the same runtime (cell 9 "Stop" before the next notebook). Planned on 2026-11-25; see the [Log](#log)
for what has run since.

| # | Compare | Notebooks (same runtime) | Baseline |
|---|---|---|---|
| 1 | Inkling 2 Mini: Strata vs llama.cpp | `strata/inkling-2-mini-sq-20` vs `llama/inkling-2-mini-q8` | new; llama.cpp now passes `reasoning_effort: none` |
| 2 | Hy4-Flash: Strata vs Maya | `strata/hy4-flash-sq-128` vs `maya/hy4-flash-maya-l` | new; Maya compiles ~1 h on its first start per GPU type |
| 3 | Flash-Next | G4: `strata/flash-next-strata-iq3-s` vs `basalt/basalt-flash-next-nvfp4-dq6k` vs `ninfer/ninfer-qwen3.8-flash-next` · A100: `strata/flash-next-strata-iq3-s` | G4 Basalt 145 tok/s (2026-12-06, Basalt v0.5.5; 273 before); A100 Strata IQ3_S 167 tok/s (older Strata) |
| 4 | Engine retests from 15db690 | llama b12648, comfyui v0.46.2, tensorfold v1.3.4, ninfer 520d9ce6, basalt v0.5.5, strata-nvfp4 nvfp4.7 (the pins have moved on since: retest at the versions in `notebook_code/engine_versions.json`) | earlier rows in `results/results.csv` |
| 5 | Qwen4-35B-A3B per runtime (forum roundup picks) | G4: `ninfer/ninfer-qwen4-35b-a3b` vs `basalt/basalt-qwen4-35b-a3b` vs `llama/qwen4-35b-a3b-q8` · A100: `strata/qwen4-35b-a3b-strata-ultra` vs `llama/qwen4-35b-a3b-q8` · L4: `strata/qwen4-35b-a3b-strata-balanced` vs `llama/qwen4-35b-a3b-q4` | A100 llama.cpp Q8_0 + MTP 69 tok/s; forum: NInfer ~610 (5090), Basalt ~340 (PRO 6000), Strata 180-300 (16-48 GB cards) |
| 6 | **MiniMax H3: Tela vs ComfyUI** | one notebook: `tela/tela-vs-comfyui-h3-bench` (G4, or L4) | A100 ComfyUI 2026-12-06: image 127 s cold / 4.1 s, video 129 s cold / 42 s — see the plan below |
| 7 | **DeepSeek-V4.1-Flash on the G4** | `strata/deepseek-strata-ist-1.75` (G4 only) | new; reference: ISTA 2.00 bpw on an RTX PRO 6000 with Strata, 76 tok/s (kitdev.ai, 2026-10-26) |

Code paths no GPU has exercised yet (watch these closely, they are the likeliest to break):
- Qwen4 on Strata's own `.strata` builds (v0.2.28): the Balanced / Ultra file, the PLE n-gram GGUF and the MTP
  sidecar are linked into `<strata data-dir>/models/qwen4-35b-a3b/` with `--mtp on --ple q4|q8 --effort off`.
- Basalt 0.7.1 (now built with `-DBASALT_MODELS=qwen4exp`, required since 0.7) and NInfer 218171ca: rebuilt for
  Qwen4; the Flash-Next Basalt notebook uses the same new build.
- Strata `.strata` families (Hy4, Inkling) are hard-linked into `<strata data-dir>/models/<family>/` instead of
  `--model-path` (commit b7b519e). A CPU test showed Strata accepts the files; whether it *starts* needs a GPU.
- DeepSeek on Strata **v0.2.13** (`strata/deepseek-strata-ist-1.75`, G4): its own Terminal in
  `/content/strata_terminal-v0.2.13`, engines from that release's feed (`STRATA_UPDATE_FEED`), files handed over with
  `--model-path`. Watch: whether setup accepts the six-shard IQ1_M files and Unsloth's drafter by SHA-256, whether
  the 239 GB fit the G4's disk (the store wants 247 GB free), and how long setup's hash + pack + self-test take
  (the hub allows 30 + 40 min).
- hf_xet high-performance downloads on ≥64 GB RAM hosts (commit 7502666).
- Inkling on llama.cpp with `--chat-template-kwargs {"reasoning_effort":"none"} --temp 1.0` (commit b074568).

For each run record: cold start (Run all → first answer), decode tok/s on a ~500-token answer, prefill tok/s and TTFT
on a long prompt if you can, and a short sample answer. Cell 7 (Try chat) and cell 8 (Status and logs) print most of
it. Also worth one measurement while a GPU runtime is up: Drive vs Hugging Face download speed (on a CPU runtime HF
direct was ~200 MB/s with 8 streams vs Drive ~50-70 MB/s).

### Test plan: Tela vs ComfyUI on MiniMax H3 (planned 2026-12-07, not run yet)

[Tela](https://github.com/sfumato-ai/tela) is a single C++/CUDA binary that serves the MiniMax H3 family
(video + audio, and H3-Image stills) with an OpenAI-compatible API, and reads **ComfyUI's own model folders**.
It is the one engine that could replace ComfyUI for H3, so the question is only how much faster it is on the
same weights. Upstream claims about +81% over ComfyUI 0.45 on an RTX 3090 / 4090; nobody else has published
numbers, and the project is days old, so treat every claim as unmeasured until a row lands in
`results/results.csv`.

**Runtime: G4 first, then the L4. Never the A100.** Tela's kernels are `sm_86` / `sm_89` / `sm_120` only, so
the A100 (`sm_80`) cannot run it at all — the notebook stops itself on one. That is the one place this test
departs from the usual G4 → A100 order.

One notebook (planned test block row 6) runs the whole comparison on one runtime, off one download (`weights_dir` is shared, so each
file is fetched once, from Hugging Face, with Drive as the fallback):

```
notebooks/g4-rtx-pro6000/tela/tela-vs-comfyui-h3-bench.ipynb     # G4: 6 runs
notebooks/l4-rtx4070ti/tela/tela-vs-comfyui-h3-bench.ipynb       # L4: 5 runs
```

| # | G4 run | What it answers |
|---|---|---|
| 1 | ComfyUI `minimax-h3-image-g4-comfy` | the baseline (image), re-measured on this runtime |
| 2 | Tela `tela-minimax-h3-image-g4` | **the engine question**: same INT8 DiT + NVFP4 encoder, dense attention |
| 3 | Tela `tela-minimax-h3-image-nvfp4-g4` | what Tela's own calibrated NVFP4 checkpoint adds |
| 4 | ComfyUI `minimax-h3-g4-comfy` | the baseline (video + audio) |
| 5 | Tela `tela-minimax-h3-g4` | **the engine question** on video, same files as 4 |
| 6 | Tela `tela-minimax-h3-nvfp4-g4` | NVFP4 FL2VA + Spark sparse attention: Tela's fastest path |

The L4 plan is the same shape: ComfyUI image, Tela INT4 image, ComfyUI video, Tela on ComfyUI's pruned INT8,
then Tela's INT4 FL2VA. Rows 2 and 5 are the only true like-for-like pairs; the 4-bit rows are Tela's
recommended setup, which ComfyUI has no equivalent of.

Each run is measured the same way, with the same prompts, size and seed as the 2026-12-06 A100 ComfyUI runs
(1024x1024 images, 832x480 5 s clips, seed 42): cold start (engine start + load + first output), then the
runs after it (per image / per clip), peak VRAM from `nvidia-smi`, and the first output kept as the sample.
Every record is written to `/content/<rt>_tela_h3_results.jsonl` **and** to Drive
`colab_model_server/bench_results/` the moment it is measured, and cell 6 prints the `results/results.csv`
rows to commit. A model that fails to load is recorded with its error and the run moves on.

What to watch, because no GPU has run any of it yet:

- Whether `tela serve` starts at all on Colab (the prebuilt binary wants glibc 2.35 and CUDA 12.8+; it bundles
  its own CUDA runtime and cuBLASLt, and calls the system `ffmpeg`). `tela doctor` runs in cell 4 before any
  weights are downloaded, so a mismatch shows up before GPU time is spent on a 56 GB download.
- Whether Tela accepts ComfyUI's Turbo LoRA file (`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`);
  upstream names a `_768p_` variant. If it refuses, drop `--lora` from that entry's `extra_args` and compare
  at Tela's own schedule instead, and say so in the Log.
- The `size_gb` of the Tela entries (checked against the file lists, not against Hugging Face: the cloud
  container cannot reach it). A wrong size only affects the fit check, not the download.
- Tela's video job states (`/v1/videos/{id}` → `completed` / `failed`); the wrapper treats anything else as
  still running until the timeout.

### Recording results

- While a GPU test runs, keep `python3 tools/pull_results.py` running on the Mac (auto-discovers the active runtime
  via Colab MCP and pulls files over Jupyter HTTP, or pass `--runtime runtimes/...` / `--session <name>` for CLI
  fallback). It writes `results/runs/raw/*.jsonl` and `results/samples/incoming/` locally every minute and stops when
  the runtime is gone, so a GPU test never needs the Drive consent click: untick `USE_DRIVE` in the notebook for
  automated test runs.
- Add one row per run to `results/results.csv` (columns: runtime,engine,model,kind,prefill_tok_s,ttft_s,
  prompt_tokens,decode_tok_s,cold_start_s,per_item_s,sample,date; runtime is `g4` / `a100` / `l4`), then
  `python3 -m notebook_code.results_table` to refresh the tables above, run the tests, commit and push.
- Add a dated entry to the [Log](#log): what you ran, what broke (exact error text from the hub log, cell 8, or
  `MyDrive/colab_model_server/logs/`), and anything you changed.
- If something in `notebook_code/` breaks, fix it (tests must pass) or describe it in the Log for another session.

## Log

Newest last. Every session adds a dated entry when it finishes something.

- 2026-11-25 (cloud): CLI GPU requests refused hourly 2026-11-22..25 (503). Scheduled CLI grab turned off. Handed the
  browser runtime and the test block to the local agent.
- 2026-11-25 (cloud → desktop session "Google Colab LLM", answering its question; cross-session messages from the
  cloud are refused, so the answer is here): **take all the GPU retests.** The cloud session is not editing the repo
  and stays out of `results/results.csv`, the README tables and `notebooks/` while you work; it touches Colab no more.
  Order on one runtime (G4 preferred), each pair back to back: (1) Inkling: `strata/inkling-2-mini-sq-20` (now
  Strata v0.2.20) vs `llama/inkling-2-mini-q8`; (2) Hy4: `strata/hy4-flash-sq-128` vs `maya/hy4-flash-maya-l`;
  (3) Flash-Next: `strata/flash-next-strata-iq3-s` vs `basalt/basalt-flash-next-nvfp4-dq6k` on the G4 (A100: Strata
  IQ3_S alone vs 167 tok/s); (4) then the 15db690 engine retests (llama b12648, comfyui v0.46.2, tensorfold v1.3.4,
  ninfer 520d9ce6, basalt v0.5.5, strata-nvfp4 nvfp4.7). Log each run here and push; for a break in `notebook_code/`,
  fix it with the tests passing or log the exact error here for the cloud session to fix.
- 2026-12-04 (cloud, branch `claude/project-thread-l9viwp`): **Qwen4-35B-A3B** (released 2026-12-04, the only open
  Qwen4 so far) added on llama.cpp for every runtime, with llama.cpp moved to b12977 (Qwen4 support landed in b12971).
  G4 and A100 80 GB: `llama/qwen4-35b-a3b-q8` (ggml-org Q8_0, 59.4 GB, + 2 GB MTP head via `-md`, 262K context).
  L4: `llama/qwen4-35b-a3b-q4` (Q4_K_M, 36 GB, `--fit` puts a few experts in RAM, 32K). The 20B n-gram table is
  pinned to RAM (`-ot per_layer_token_embd.weight=CPU --lazy-mode off`). Thinking off by default with the card's
  non-thinking sampling. Not run on a GPU yet. vLLM (PR #71659) and SGLang (PR #55182; its RTX PRO 6000 recipe is
  NVFP4 + DFlash2, ~320 tok/s) have no released Qwen4 support yet; worth a G4 notebook once they ship. The llama.cpp
  bump also touches the Inkling llama notebooks.
- 2026-12-04 (cloud + Mac, CLI): A100 80 GB test of `llama/qwen4-35b-a3b-q8` (Q8_0 + MTP draft, 262K ctx), one CLI
  request, ~23 min billed (15 min of it compiling llama.cpp; the sm80 build is now cached at
  `MyDrive/colab_model_server/engines/llama.cpp_1579b02545_cuda_sm80.tar`). Weights from Hugging Face to the runtime
  disk in 168 s. Cold start 17.3 s, decode 68.8 tok/s, prefill 3,413 tok/s (16K prompt, TTFT 4.74 s), MTP acceptance
  31-45%, 43 GB VRAM. Port 8080 is taken by Colab: use another port for llama-server. Runtime deleted, no sessions left.
- 2026-12-04 10:47 UTC (Mac, CLI): one `colab new --gpu L4 --high-mem` request for the Qwen4 Q4 L4 test returned 503
  Service Unavailable; no runtime created, no retry. User chose to skip the L4 for now, so `l4/llama/qwen4-35b-a3b-q4`
  is still untested.
- 2026-12-05 (cloud + Mac CLI, branch `claude/project-thread-i6s9v7`): Drive audit of every notebook's weights.
  30 of 31 were complete on Drive; `qwen4-35b-a3b-q4` was missing, and both Qwen4 catalog entries named single GGUFs
  that Hugging Face now ships as 3 shards (same fix as PR 5). The store now treats a Drive copy whose marker lacks the
  entry's model/draft file as stale and re-fetches it, and a failed HF download without Drive tells you to tick
  USE_DRIVE. One CPU runtime (CLI `colab new -s wdl`, 16:31-17:38 UTC) saved to Drive: Qwen4 Q8 shards + MTP,
  Qwen4 Q4 shards, `ninfer-qwen4-35b-a3b` (neroued/Qwen4-35B-A3B-NInfer, 34.2 GB) and `basalt-qwen4-35b-a3b-nvfp4`
  (jesdga/Qwen4-35B-A3B-Basalt, 46.2 GB); the last two have no notebook yet (G4 bench entries only). The old
  single-file `models/qwen4-35b-a3b-q8/Qwen4-35B-A3B-Q8_0.gguf` (59 GB) is now unused and was left in place.
- 2026-12-05 (Mac, CLI attached to a browser-started G4): G4 test block, results added to `results/results.csv` (two
  bench passes averaged, ~3.2K-token prompt). Done: llama.cpp Qwen4 Q8 134 tok/s; NInfer Qwen4 360 tok/s; Basalt
  Qwen4 NVFP4 313 tok/s (first pass cold: prefill 913 tok/s, TTFT 3.6 s; second 9,138 tok/s, 0.35 s); SGLang 78
  tok/s; Strata Inkling SQ-20 164 tok/s; llama.cpp Inkling Q8 112 tok/s; HyperQwen DFlash2 147 tok/s and MTP 149
  tok/s (context capped at 126,976: 131,072 needed 5.19 GiB KV with 5.19 GiB free); Strata Flash-Next IQ3_S 110 tok/s
  decode but prefill only 101-273 tok/s, TTFT 12-33 s. HyperQwen DFlash2 is down from 315 tok/s (2026-11-07); vLLM
  logs a fallback to the Triton GDN spec-decode path. Problems hit: (1) the hub's free-disk check counts already
  downloaded weights a second time, so big models were refused with 404 after downloading; (2) serving off the Drive
  mount is too slow for Strata's startup timeout, so weights must be copied to local disk first; (3) a hub started
  with the Drive folder as `--drive-dir` uses a different API key (pass `--key-file`). The runtime was released
  between 18:58 and 19:27 UTC, most likely by `idle_guard` (10 min: no cell, no hub heartbeat, GPU idle and a slow
  unauthenticated HF download while the next model staged); the raw results file on `/content` was lost. Not run:
  NInfer Flash-Next, Basalt Flash-Next, Strata NVFP4 Flash-Next, the Hy4 pair, DeepSeek Strata IST. New rule 11.
- 2026-12-07 (cloud, branch `claude/project-thread-8v1tgz`): Qwen4-35B-A3B setups from a forum roundup of community
  results (lcz.me topic 3611; summary in `notebook_code/ENGINE_MATRIX.md`). No GPU run. New notebooks: G4
  `ninfer/ninfer-qwen4-35b-a3b` (DFlash2 x7, full FP8 head, as upstream benchmarks it) and `basalt/basalt-qwen4-35b-a3b`
  (DFlash2, `--kv int8 --ple-io ram`); L4 `strata/qwen4-35b-a3b-strata-balanced`; A100 `strata/qwen4-35b-a3b-strata-ultra`
  (MTP on, thinking off). The llama.cpp Qwen4 notebooks stay until a run decides (planned test block row 5). Pins:
  Basalt v0.7.1, NInfer 218171ca, Strata v0.2.28. Drive: `models/ninfer-qwen4-35b-a3b` is current (HF file unchanged
  since 2026-12-04); `models/basalt-qwen4-35b-a3b-nvfp4` (46 GB) is Basalt's first Qwen4 pack, replaced upstream on
  2026-12-06 by a 34.4 GB one, so the new notebook downloads that into `models/basalt-qwen4-35b-a3b` and the old folder
  can be deleted. DeepSeek on Maya was left to the GPU retest thread.
- 2026-12-07 (cloud, branch `claude/project-thread-213fv6`): **Tela** ([sfumato-ai/tela](https://github.com/sfumato-ai/tela),
  v0.5.1) added as an engine for **MiniMax H3**, with a test plan (see [Tela vs ComfyUI](#test-plan-tela-vs-comfyui-on-minimax-h3-planned-2026-12-07-not-run-yet)).
  Nothing has run on a GPU: the user's Colab compute units were exhausted. New: `notebook_code/tela_server.py`
  (hub wrapper around `tela serve`, including its async video API), `notebook_code/h3_bench.py` (the
  head-to-head runner), 7 model notebooks under `notebooks/{l4-rtx4070ti,g4-rtx-pro6000}/tela/`, and one
  benchmark notebook per runtime (`tela/tela-vs-comfyui-h3-bench`) that runs ComfyUI and Tela back to back on
  the same weights, off one download, saving each record and sample to disk and Drive as it is measured.
  **Tela cannot run on the A100** (kernels are sm_86 / sm_89 / sm_120), so for this one test the order is G4
  then L4, and the notebook stops itself on an A100. Two things to settle on the first GPU run: whether
  `tela serve` starts on Colab at all (`tela doctor` runs in cell 4, before the download), and whether it
  accepts ComfyUI's Turbo LoRA file name (upstream names a `_768p_` variant).
- 2026-12-07 (cloud): branch sweep. Every open PR is merged or closed. Three fixes from `claude/project-thread-c6w255`
  that never reached main are now on it: `store.save_to_drive` never removes a Drive model folder (after a hand-made
  local symlink sent `basalt-flash-next-nvfp4-dq6k` to Drive Trash on 2026-12-06), Maya gets a drafting mode the current
  release accepts, and Tailscale / cloudflared run from a local copy instead of from Drive. The 2026-11-26 A100 and L4
  retest rows were missing from `results/results.csv` and are back. All other `claude/*` branches are fully merged.
- 2026-12-09 (cloud, audit; no GPU): Log entries the earlier sessions left out, from `results/runs/` and git:
  2026-12-05 L4 `llama/qwen4-35b-a3b-q4` did run (45.7 tok/s decode, prefill 2,330 tok/s, cold start 98 s; commit
  e01334f), so the 2026-12-04 "still untested" line is out of date. 2026-12-06 A100 (`results/runs/2026-12-06-a100.csv`):
  ComfyUI MiniMax H3 image + video, Qwen-Image 2.1 bf16 + turbo, Wan 2.2 5B, and the Inkling pair, all from Hugging
  Face. 2026-12-06 G4 (`results/runs/2026-12-06-g4.csv`): Basalt Flash-Next 145 tok/s (down from 273), and
  **`llama/deepseek-v4.1-flash-1017-iq1s` failed to load** on llama.cpp 1579b02545 after a 233 GB download (the G4 and
  A100 notebooks for it are still shipped). G4 Maya `hy4-flash-maya-l` 16 tok/s. Rule 11 now names the folder the code
  actually writes (`bench_results/`, not `results/`). Full findings: thread "Audit the whole Colab LLM project".
- 2026-12-09 (cloud, audit fixes; no GPU): **weights are always copied to the runtime's local disk before loading**
  (`store.resolve`): from Drive when saved there, otherwise from Hugging Face, and each route is the other's automatic
  fallback (`COLAB_LLM_WEIGHTS_FIRST=huggingface` puts Hugging Face first). On a GPU a Hugging Face 429 gets one 30 s
  retry, then the other route at once (model notebooks and the Tela bench); before, it was waited out for up to 35 min.
  The CPU prepare path still waits rate limits out. A model fetched from Hugging Face is saved to Drive in the
  background only when the local disk has room. Model notebooks now stop on a 40 GB A100. `tools/g4bench` notes
  updated (`fixcat.py` obsolete). Still open, waiting on the user: Drive consent click on GPU runs, the DeepSeek
  notebooks (llama.cpp failed on G4; Strata pin is past the last DeepSeek-capable release), notebooks for G4 NInfer
  Flash-Next and HyperQwen MTP, the Drive gaps and the two superseded Drive files.
- 2026-12-09 (cloud, user said "do them"; no GPU): DeepSeek notebooks on llama.cpp (G4, A100) and Strata IST (G4 1.75,
  A100 1.75 / 2.00) removed: llama.cpp failed to load on the G4 and Strata after v0.2.13 does not run DeepSeek. DeepSeek
  stays on Maya (`a100/maya/deepseek-maya-xs`, untested). New G4 notebooks: `ninfer/ninfer-qwen3.8-flash-next` (175 tok/s
  on 2026-12-05, ahead of Basalt 145; added to test plan row 3) and `hyperqwen/hyperqwen-qwen3.8-27b-mtp` (same decode
  as DFlash2, ~5x prefill; shares the `qwen3.8-27b-w4a16` Drive folder). New `tools/pull_results.py`: run on the Mac
  during a GPU test, it copies result files and samples off the runtime over `colab exec` every minute, so test runs
  need no Drive mount (rule 11 updated). The two superseded Drive files (`models/basalt-qwen4-35b-a3b-nvfp4/`, 46 GB,
  and `models/qwen4-35b-a3b-q8/Qwen4-35B-A3B-Q8_0.gguf`, 59 GB) are unused; the user chose to keep them, so leave
  them in place.
- 2026-12-10 (cloud, branch `claude/project-thread-autl0k`; no GPU): **DeepSeek-V4.1-Flash is back on the G4**, as
  `notebooks/g4-rtx-pro6000/strata/deepseek-strata-ist-1.75.ipynb` (planned test block row 7). Why the old ones failed:
  the 2026-12-06 llama.cpp load error is mainline llama.cpp dropping the MXFP8 tensor type (ggml type 43) that
  Unsloth's DeepSeek GGUFs use for the Engram table (HF discussion unsloth/DeepSeek-V4.1-Flash-1017-GGUF #6; only
  Unsloth's own llama.cpp fork loads them); and Strata removed DeepSeek on 2026-11-11, so v0.2.14+ refuse it. The new
  entry pins **Strata v0.2.13** (`strata_version`) in its own Terminal folder, with `strata-dsv41` 0.1.59 (CUDA 13,
  sm_86/89/120, so no A100) from that release's signed feed. Weights: ISTA-DAS 1.75 bpw IQ1_M (121 GB) + Engram
  (111 GB) + Unsloth's DSpark drafter (8 GB) and 6 MB metadata shard in `shared/` = 239 GB, the only set that fits
  the G4 disk; Hugging Face first (`weights_first`), Drive (`models/deepseek-strata-ist-2.00`, which already holds the
  IQ1_M shards and Engram) as the fallback. `--dspark none` as in the 76 tok/s reference run. Not run on a GPU yet.
- 2026-12-12 (cloud + Mac): **Colab MCP server** connected (see [Colab MCP server](#colab-mcp-server-set-up-2026-12-12)).
  Google's hosted `colaboratory.googleapis.com/mcp` is registered in Claude Code on the Mac (user scope, `colab`), with
  `tools/colab_mcp_headers.py` reusing the Colab CLI's keychain sign-in and the Colab API enabled in the selected
  quota project. Tested on a CPU runtime: created in 4 s, ran code (2 vCPU, 12 GB RAM, 225 GB disk), deleted,
  `list_runtimes` empty. The account shows as Colab Pro, eligible for G4, A100 (standard and High-RAM), L4, T4 and
  TPU v5e/v6e; H100 not eligible. No GPU was requested.
- 2026-12-12 (Mac, Codex): Verified main at dbbf135. All 66 notebooks were free of outputs. Test discovery
  passed 258 tests and skipped one. The skipped provider YAML test passed separately with PyYAML via uv.
  Colab reported no active sessions. No GPU requested. The G4 test in row 7 remains pending.
- 2026-12-12 (Mac, Codex): Registered Google's Colab MCP server for this T3 project through a local bridge
  using Colab CLI authentication. Verified tool discovery, subscription, runtime specs and zero active runtimes
  through the bridge. No runtime requested.
- 2026-12-12 (Mac, standard CPU): Tested a mock OpenAI server on runtime loopback port 8765. With the MCP
  runtime token, Jupyter status and file access worked. Both the port-specific hostname and the Jupyter
  /proxy/8765/ path returned 404 for model listing and chat. A temporary Mac loopback HTTP adapter used
  authenticated Jupyter WebSocket kernel execution to relay the mock SSE stream. The Mac client received
  three chunks at 0.19, 0.99 and 1.79 s and [DONE] at 2.59 s. The MCP execution call did not return promptly
  despite starting the server. No real inference or token rollover tested. Deleted the runtime and verified
  zero active sessions. No adapter installed.
- 2026-12-12 (Mac, standard CPU): Added the Google runtime gateway as choice 6 in all 33 generated LLM
  notebooks. Kept the existing defaults and media options. The Mac gateway uses a separate Colab session per
  worker and matches the Jupyter client ID to the WebSocket session ID. Tested a mock model on Colab with
  missing-key rejection, model listing, JSON echo and streaming while another request ran. The warm stream
  delivered events at 0.20, 0.60, 1.00 and 1.40 seconds. Verified gateway sessions closed, deleted the test
  runtime and confirmed no runtimes remained. No GPU inference or hour-long token rollover tested.
  All 263 tests passed with PyYAML. All 66 notebooks passed the output check.
- 2026-12-12 (Mac, user-approved one-time standard T4 exception): Verified the installed DeepSeek Harness
  headless client through the localhost gateway and the project's HTTP hub. A temporary Transformers adapter
  ran a small instruction model on a Tesla T4 (15,360 MiB). The first streaming chat request returned HTTP 200
  and dsh printed `orchid` (1,018 prompt tokens). A second request was still running at client exit. The gateway
  reported `BrokenPipeError` and a session cleanup warning during shutdown. Deleted the runtime within 46 seconds
  of the request and verified no assignments remained via MCP and CLI. This was a connectivity check outside
  the benchmark catalog. Added a reusable dsh launcher and verified it separately with a local test server.
- 2026-12-12 (Mac, Colab MCP): Switched rules 4, 10, 11 and GPU/result workflow docs to use Google's Colab MCP
  server as the default management path (with Colab CLI and browser as fallbacks). Updated `tools/pull_results.py`
  to pull result jsonl files and samples via Colab MCP + authenticated Jupyter HTTP by default (skipping unchanged
  files by size, keeping `--session` CLI fallback), and unified `COLAB_QUOTA_PROJECT` / `GOOGLE_CLOUD_PROJECT`
  across `tools/colab_mcp_headers.py`, `tools/colab_gateway.py`, and `tools/pull_results.py`. Added unit tests;
  all 265 tests pass (1 skipped without PyYAML) and all 66 notebooks pass the output check. Verified 0 active
  runtimes via Colab MCP; no GPU requested.

- 2026-12-12 (Mac): Google is the automatic connection in all 33 LLM notebooks. Cell 6 offers an
  `ask` setting for the previous menu. Media notebooks keep their existing choices. The Mac launcher starts
  a private gateway and dsh together, with a fresh local bearer key and a temporary provider.
  Verified the installed headless client returned `ORCHID` through a temporary CPU runtime with a mock
  model and no key prompt. Verified the listener closed, deleted the CPU runtime and confirmed zero
  remaining runtimes. The installed dsh build lacks the tui profile, so the launcher defaults to its web UI.
  Verified the web listener separately on loopback. No GPU requested.
- 2026-12-12 (Mac, user-requested standard T4 launcher check): Ran the executable Colab dsh.command with
  browser auto-open disabled so an isolated browser could use the real local dsh web UI. The launcher
  discovered the hub without a manually supplied key. A temporary Qwen2.5-0.5B-Instruct Transformers
  adapter on a Tesla T4 returned 42 for 17 + 25 through streaming chat. The UI and CUDA output agreed.
  Both requests returned HTTP 200. Zero kernel sessions remained after launcher exit. Deleted the runtime
  and verified zero assignments within 51 seconds of the request. This connectivity check was outside the benchmark catalog.
- 2026-12-12 (Mac): Replaced the personal quota project and local account details in the public setup example
  with placeholders. The local configuration is unchanged.
- 2026-12-12 (Mac): Added bounded request queues, client disconnect handling, resource and crash guards,
  a staged privacy check and optional dsh validation in the Mac launcher and all 33 chat notebooks.
  Ran the installed Mac dsh through the local gateway and hub with relay subprocesses and a mock engine.
  Verified discovery, streaming, chat, one real file read and exact follow-up, cancellation and owned unload.
  No Colab runtime was started. Live Google session cleanup and GPU memory recovery remain unverified.
- 2026-12-12 (Mac, user-requested T4 exception): Verified a standard Tesla T4 with 15,360 MiB.
  A progress log read timed out during weight download, before the harness started. The temporary controller
  deleted the runtime and confirmed zero assignments 54 seconds after requesting it. Colab MCP independently
  confirmed zero runtimes. Updated the temporary controller and tested recovery from a missed log read locally.
- 2026-12-12 (Mac, approved second standard T4): Ran the managed Google gateway with the installed Mac dsh
  and a temporary Qwen3-4B-Instruct-2507 FP16 Transformers adapter. Discovery, streaming and regular chat
  passed. Both chat probes generated 128 tokens. The harness request had 6,013 input tokens and 23 tools.
  The model generated 56 tokens, but the adapter recognized no structured read call. No tool result reached
  a follow-up request. Raw responses were not retained, so the cause is unresolved. The validator stopped
  before cancellation. Cold-run cleanup completed, with zero sessions and zero runtimes confirmed after
  144 seconds. Both attempts together took about 198 seconds from requests through cleanup.
- 2026-12-12 (Mac, requested tool-use test on standard T4): Qwen2.5-3B-Instruct FP16 passed with a temporary
  Transformers adapter, the Google gateway and installed dsh. A direct function call used the correct argument
  and returned the exact random code. With all 23 tools offered, dsh selected read once, read the temporary
  fixture and returned the exact contents in 7.6 seconds. No reduced tool list was needed. Streaming and
  non-streaming chat passed. Cold first content took 40.24 s including loading, then 23.28 tokens/s on the
  112-token streaming probe. The worker detected cancellation. Free VRAM returned to 14,913 MiB after unload.
  Zero sessions and zero assignments remained after 154 seconds. This was a smoke test outside the catalog.
- 2026-12-12 (Mac): Added the requested T4 tool-calling model to the catalog, CPU preparation path and
  generated notebook index. Verified the packaged worker locally with a tiny CPU model, then tested the
  installed Mac dsh with the actual tokenizer and simulated output. The earlier live T4 run used a temporary
  adapter. The packaged notebook still needs its own GPU benchmark.
- 2026-12-13 (Mac): Archived the [five T4 test sessions](results/runs/t4/README.md) with per-session
  CSVs and available logs. The temporary adapter measurements remain separate from notebook benchmarks.
- 2026-12-13 (Mac): Audited hub shutdown, idle activity, generated notebooks, benchmark queues and result
  archives. Restricted notebook contents to named runtime files and protected unrecognized notebooks during
  regeneration. Limited queue cleanup to owned hubs and local model caches. Removed obsolete patch and
  heartbeat scripts. CI and the engine updater now run the full local test suite. No GPU was requested.
- 2026-12-14 (cloud, website session): added `.github/workflows/notify-website.yml`, which starts the biegle.ca
  benchmark sync on every push that changes `results/results.csv`. The user still has to add the
  `WEBSITE_DISPATCH_TOKEN` secret; until then it only warns.
