# Google Colab LLM

Run a chat, image or video model on a Colab GPU. Each notebook includes its server code and downloads its engine and model weights when you run it.

[**Open the notebook selector in Colab**](https://colab.research.google.com/github/Biegle-W/google_colab_llm/blob/main/notebooks/llm_hub_colab.ipynb) · [Browse by GPU](notebooks/README.md) · [Engine notes](notebooks/ENGINE_MATRIX.md) · [Benchmarks](results/results.csv)

Under `MyDrive/colab_model_server/models/`, use `LLM/` for chat models and `Diffusion/` for image and video models.
Each dedicated notebook shows its model folder.
Engines using the same files share a folder. For older saves, move the contents of the old folder,
including hidden completion records, into the displayed folder before launching. Keep distinct variants separate.

## Start a model

1. Choose a notebook for your GPU and open it in Colab. For a small chat model with tool support, try [the T4 notebook](https://colab.research.google.com/github/Biegle-W/google_colab_llm/blob/main/notebooks/t4/transformers/qwen2.5-3b-instruct-fp16.ipynb).
2. Select the matching runtime and run the setup and serving cells in order. Drive can cache weights and builds for later sessions. Some models require access approval and a Colab secret named `HF_TOKEN`.
3. Wait for the hub to start. Use the notebook directly or connect a chat client below.

**When finished, stop the hub and disconnect and delete the Colab runtime.** A connected GPU can consume compute units even after the client exits.

## Connect dsh on macOS

Install [uv](https://docs.astral.sh/uv/) and DeepSeek Harness (dsh). Sign in to the Colab CLI with the notebook account and enable the [Colab API](https://developers.google.com/colab/api/reference/mcp) in your Google Cloud quota project.

Keep the Google connection selected in the chat notebook. On your Mac, run

```sh
git clone https://github.com/Biegle-W/google_colab_llm.git
cd google_colab_llm
uv run tools/colab_dsh.py --project YOUR_PROJECT_ID
```

For one-click startup, save your project ID on one line in `~/.config/colab-gateway/project` and double-click **Colab dsh.command**. The launcher opens the dsh web UI and supplies a temporary local key. Use `--runtime runtimes/...` if several runtimes are active. Press Ctrl+C in the terminal to stop the client and gateway.

## Connect another OpenAI-compatible client

Run `uv run tools/colab_gateway.py --project YOUR_PROJECT_ID`. Enter the notebook hub key at the hidden prompt. Configure your client with the same key, the model ID shown in the notebook and the base URL `http://127.0.0.1:8080/v1`. Keep credentials and executed notebook outputs private.

## Credits and licenses

See [third-party credits](NOTICE.md). Models and engines have their own license terms.
