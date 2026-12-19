# Colab notebooks: runtime → engine → model

`<runtime>/<engine>/<model>.ipynb`. Open the notebook for your runtime and model in Colab, set the runtime
type it names, and Run all. It installs only that engine, serves only that model (one authenticated
OpenAI-compatible API), and keeps the weights and engine builds on Google Drive.

### T4 (15 GiB) — `t4/`

| Engine | Model notebook |
|---|---|
| **Transformers** (`transformers/`) | [`qwen2.5-3b-instruct-fp16`](t4/transformers/qwen2.5-3b-instruct-fp16.ipynb) |

### L4 (RTX 4070 Ti class, 24 GB) — `l4-rtx4070ti/`

| Engine | Model notebook |
|---|---|
| **llama.cpp** (`llama/`) | [`inkling-2-mini-iq4`](l4-rtx4070ti/llama/inkling-2-mini-iq4.ipynb), [`qwen4-35b-a3b-q4`](l4-rtx4070ti/llama/qwen4-35b-a3b-q4.ipynb), [`muse-glimmer-1.5-30b-q4`](l4-rtx4070ti/llama/muse-glimmer-1.5-30b-q4.ipynb) |
| **SGLang** (`sglang/`) | [`qwen3.8-27b-w4a16-sglang`](l4-rtx4070ti/sglang/qwen3.8-27b-w4a16-sglang.ipynb) |
| **Diffusers** (`diffusers/`) | [`qwen-image-2.1-nf4`](l4-rtx4070ti/diffusers/qwen-image-2.1-nf4.ipynb), [`sdxl-turbo`](l4-rtx4070ti/diffusers/sdxl-turbo.ipynb), [`sdxl-base`](l4-rtx4070ti/diffusers/sdxl-base.ipynb) |
| **Strata** (`strata/`) | [`flash-next-gyro-s`](l4-rtx4070ti/strata/flash-next-gyro-s.ipynb), [`inkling-2-mini-sq-20`](l4-rtx4070ti/strata/inkling-2-mini-sq-20.ipynb), [`qwen4-35b-a3b-strata-balanced`](l4-rtx4070ti/strata/qwen4-35b-a3b-strata-balanced.ipynb) |
| **TensorFold** (`tensorfold/`) | [`qwen3.8-27b-exl3-2bpw`](l4-rtx4070ti/tensorfold/qwen3.8-27b-exl3-2bpw.ipynb) |
| **ComfyUI** (`comfyui/`) | [`qwen-image-2.1-turbo-comfy`](l4-rtx4070ti/comfyui/qwen-image-2.1-turbo-comfy.ipynb), [`flux3-klein-comfy`](l4-rtx4070ti/comfyui/flux3-klein-comfy.ipynb), [`minimax-h3-image-l4-comfy`](l4-rtx4070ti/comfyui/minimax-h3-image-l4-comfy.ipynb), [`minimax-h3-l4-comfy`](l4-rtx4070ti/comfyui/minimax-h3-l4-comfy.ipynb) |
| **Tela** (`tela/`) | [`tela-minimax-h3-image-int4-l4`](l4-rtx4070ti/tela/tela-minimax-h3-image-int4-l4.ipynb), [`tela-minimax-h3-int4-l4`](l4-rtx4070ti/tela/tela-minimax-h3-int4-l4.ipynb), [`tela-minimax-h3-l4`](l4-rtx4070ti/tela/tela-minimax-h3-l4.ipynb) |

### A100 80 GB (High-RAM) — `a100/`

| Engine | Model notebook |
|---|---|
| **llama.cpp** (`llama/`) | [`inkling-2-mini-q8`](a100/llama/inkling-2-mini-q8.ipynb), [`qwen4-35b-a3b-q8`](a100/llama/qwen4-35b-a3b-q8.ipynb), [`muse-glimmer-1.5-30b-q8`](a100/llama/muse-glimmer-1.5-30b-q8.ipynb), [`mistral-5-nano-mxfp4-q8`](a100/llama/mistral-5-nano-mxfp4-q8.ipynb) |
| **SGLang** (`sglang/`) | [`qwen3.8-27b-w4a16-sglang`](a100/sglang/qwen3.8-27b-w4a16-sglang.ipynb) |
| **Strata** (`strata/`) | [`flash-next-strata-iq3-s`](a100/strata/flash-next-strata-iq3-s.ipynb), [`hy4-flash-sq-128`](a100/strata/hy4-flash-sq-128.ipynb), [`inkling-2-mini-sq-20`](a100/strata/inkling-2-mini-sq-20.ipynb), [`qwen4-35b-a3b-strata-ultra`](a100/strata/qwen4-35b-a3b-strata-ultra.ipynb) |
| **Maya** (`maya/`) | [`glm-maya-s`](a100/maya/glm-maya-s.ipynb), [`hy4-flash-maya-l`](a100/maya/hy4-flash-maya-l.ipynb), [`deepseek-v4.1-flash-1214-maya-iq2-xxs`](a100/maya/deepseek-v4.1-flash-1214-maya-iq2-xxs.ipynb), [`deepseek-v4.1-flash-1214-maya-iq1-m`](a100/maya/deepseek-v4.1-flash-1214-maya-iq1-m.ipynb) |
| **TensorFold** (`tensorfold/`) | [`qwen3.8-27b-exl3-2bpw`](a100/tensorfold/qwen3.8-27b-exl3-2bpw.ipynb) |
| **ComfyUI** (`comfyui/`) | [`qwen-image-2.1-turbo-bf16-comfy`](a100/comfyui/qwen-image-2.1-turbo-bf16-comfy.ipynb), [`qwen-image-2.1-bf16-comfy`](a100/comfyui/qwen-image-2.1-bf16-comfy.ipynb), [`flux3-klein-comfy`](a100/comfyui/flux3-klein-comfy.ipynb), [`minimax-h3-image-comfy`](a100/comfyui/minimax-h3-image-comfy.ipynb), [`minimax-h3-comfy`](a100/comfyui/minimax-h3-comfy.ipynb) |

### G4 (RTX PRO 6000 Blackwell, 96 GB) — `g4-rtx-pro6000/`

| Engine | Model notebook |
|---|---|
| **llama.cpp** (`llama/`) | [`inkling-2-mini-q8`](g4-rtx-pro6000/llama/inkling-2-mini-q8.ipynb), [`qwen4-35b-a3b-q8`](g4-rtx-pro6000/llama/qwen4-35b-a3b-q8.ipynb), [`muse-glimmer-1.5-30b-q8`](g4-rtx-pro6000/llama/muse-glimmer-1.5-30b-q8.ipynb) |
| **SGLang** (`sglang/`) | [`qwen3.8-27b-w4a16-sglang`](g4-rtx-pro6000/sglang/qwen3.8-27b-w4a16-sglang.ipynb) |
| **Strata** (`strata/`) | [`hy4-flash-sq-128`](g4-rtx-pro6000/strata/hy4-flash-sq-128.ipynb), [`inkling-2-mini-sq-20`](g4-rtx-pro6000/strata/inkling-2-mini-sq-20.ipynb), [`flash-next-strata-iq3-s`](g4-rtx-pro6000/strata/flash-next-strata-iq3-s.ipynb) |
| **Maya** (`maya/`) | [`glm-maya-s`](g4-rtx-pro6000/maya/glm-maya-s.ipynb), [`hy4-flash-maya-l`](g4-rtx-pro6000/maya/hy4-flash-maya-l.ipynb), [`deepseek-v4.1-flash-1214-maya-iq1-m`](g4-rtx-pro6000/maya/deepseek-v4.1-flash-1214-maya-iq1-m.ipynb), [`inkling-2-small-iq2-xxs-mix`](g4-rtx-pro6000/maya/inkling-2-small-iq2-xxs-mix.ipynb), [`minimax-m3.1-flash-maya-s`](g4-rtx-pro6000/maya/minimax-m3.1-flash-maya-s.ipynb), [`glm-5.3-maya-xs`](g4-rtx-pro6000/maya/glm-5.3-maya-xs.ipynb) |
| **ComfyUI** (`comfyui/`) | [`qwen-image-2.1-turbo-bf16-comfy`](g4-rtx-pro6000/comfyui/qwen-image-2.1-turbo-bf16-comfy.ipynb), [`qwen-image-2.1-bf16-comfy`](g4-rtx-pro6000/comfyui/qwen-image-2.1-bf16-comfy.ipynb), [`flux3-klein-comfy`](g4-rtx-pro6000/comfyui/flux3-klein-comfy.ipynb), [`minimax-h3-image-g4-comfy`](g4-rtx-pro6000/comfyui/minimax-h3-image-g4-comfy.ipynb), [`minimax-h3-g4-comfy`](g4-rtx-pro6000/comfyui/minimax-h3-g4-comfy.ipynb) |
| **Tela** (`tela/`) | [`tela-minimax-h3-image-g4`](g4-rtx-pro6000/tela/tela-minimax-h3-image-g4.ipynb), [`tela-minimax-h3-g4`](g4-rtx-pro6000/tela/tela-minimax-h3-g4.ipynb), [`tela-minimax-h3-image-nvfp4-g4`](g4-rtx-pro6000/tela/tela-minimax-h3-image-nvfp4-g4.ipynb), [`tela-minimax-h3-nvfp4-g4`](g4-rtx-pro6000/tela/tela-minimax-h3-nvfp4-g4.ipynb) |
| **HyperQwen** (`hyperqwen/`) | [`hyperqwen-qwen3.8-27b-dflash2`](g4-rtx-pro6000/hyperqwen/hyperqwen-qwen3.8-27b-dflash2.ipynb), [`hyperqwen-qwen3.8-27b-mtp`](g4-rtx-pro6000/hyperqwen/hyperqwen-qwen3.8-27b-mtp.ipynb) |
| **NInfer** (`ninfer/`) | [`ninfer-qwen4-35b-a3b`](g4-rtx-pro6000/ninfer/ninfer-qwen4-35b-a3b.ipynb), [`ninfer-qwen3.8-flash-next`](g4-rtx-pro6000/ninfer/ninfer-qwen3.8-flash-next.ipynb) |
| **Basalt** (`basalt/`) | [`basalt-flash-next-nvfp4-dq6k`](g4-rtx-pro6000/basalt/basalt-flash-next-nvfp4-dq6k.ipynb), [`basalt-qwen4-35b-a3b`](g4-rtx-pro6000/basalt/basalt-qwen4-35b-a3b.ipynb), [`basalt-mistral-5-nano`](g4-rtx-pro6000/basalt/basalt-mistral-5-nano.ipynb) |

## Other

- [`cpu/prepare_cpu.ipynb`](cpu/prepare_cpu.ipynb): on a cheap CPU runtime, download a model to Drive and build
  its engine for the GPU you will use, so the GPU notebook only restores them.
- [`other/unsloth/`](other/unsloth/): official Unsloth Studio.

[Engine notes](ENGINE_MATRIX.md) · [Setup and client instructions](../README.md)
