# Sneo

Run big AI models on your own PC. Sneo is an engine and a desktop app with a coding agent. What does not fit in the video memory goes to the RAM, the CPU and the SSD, so a 70 GB model runs on a 24 GB card. It reads GGUF files directly, with nothing to convert.

Made by Oscar Santana, a developer from the Dominican Republic: [LinkedIn](https://www.linkedin.com/in/oscar-santana-b1503436b/) · [sneo.dev](https://sneo.dev)

<a href="https://buymeacoffee.com/oscaratr20d" target="_blank">
  <img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee" width="180" />
</a>

## Start

1. Download the zip from [Releases](https://github.com/oscarsantanaarias/Sneo/releases) and unzip it.
2. Run `start.bat`. The first time it downloads what is missing.
3. Open the model menu, press **Get models** and pick one. If you already have GGUF files or Ollama models, Sneo can use them where they are.

The first load of a model builds its GPU kernels and can take a minute or two.

### Linux (preview)

This branch runs on Linux with an NVIDIA card. Download the Linux release (Ubuntu 22.04 or newer), unpack it and run `./start.sh`; Sneo opens in the browser.

To build it: `sudo apt install build-essential nodejs npm curl python3-pip libicu-dev`, then `./start.sh`, or `./build.sh` for the engine only.

Not there yet: the desktop app, AMD cards, reading pictures, the Train view and the pool firewall setup. On WSL keep the Ubuntu window open while Sneo runs.

## Speed

Tokens per second on one RTX 3090 24 GB, with drafts on:

| Model | Writing | Text |
|---|---:|---|
| Qwen4 35B-A3B UD-IQ3_S | 307 / 204 | HTML / prose |
| Muse Glimmer 1.5 30B INT4-Q4_K | 225 | average of eight tasks |
| Muse Glimmer 1.5 30B UD-Q5_K_M | 135 | average of four tasks |
| Qwen3.8-Flash-Next IQ3_S (78 GB) | 124 | HTML |
| NemoChonk Nano 95B-A7B UD-IQ3_XXS (41 GB) | 106 | short chats |

The Qwen rows use temperature 0 and the others temperature 1, and each model had its own test, so do not compare one row with another. Speed depends on the text and the PC. How each one was measured: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## What it does

- **Coding agent:** reads, searches, edits and runs your projects, and shows every change side by side.
- **Reverse engineering:** the agent works with IDA and Ghidra.
- **Several agents:** each one on its own model, local or from a service like Claude, OpenAI or Gemini.
- **Two models or two PCs:** load two models at once, or share one model between two PCs.
- **Phone:** chat with the agent and approve what it asks from your home network.
- **Training:** fine-tune a model on your own code.
- **English or Spanish.**

## Models

Qwen4 35B-A3B, Qwen3.8-Flash-Next, Qwen3.8, Qwen3.6, Qwen3.5, Gemma 4, Muse Glimmer 1.5 and NemoChonk Nano. In preview: Hy4-flash, GLM-5.3-Flash and Inkling-2-Mini.

Sizes, downloads, supported formats and where to put the files: [docs/MODELS.md](docs/MODELS.md).

## What you need

- An NVIDIA card with 8 GB or more, GTX 10 series or newer, or an AMD Radeon with 8 GB or more and the AMD HIP SDK. Without a card it runs on the CPU, much slower.
- A CPU with AVX2, 32 GB of RAM or more and a fast SSD.

Card by card: [docs/HARDWARE.md](docs/HARDWARE.md).

## Use it from other apps

The engine listens on this PC only and any API key works:

| API | Base URL |
|---|---|
| OpenAI chat completions | `http://127.0.0.1:8000/v1` |
| Anthropic messages | `http://127.0.0.1:8000` |

On the messages API, thinking is off unless the request turns it on.

## Build it

- Everything: `start.bat` from the source.
- Engine only: `build.bat` (Visual Studio 2026, C++17), then `master.exe 8000 - - modelos`.

How the engine works inside: [docs/ENGINE.md](docs/ENGINE.md).

## License

MIT, see [LICENSE](LICENSE).
