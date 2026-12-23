# Sneo

Sneo runs Qwen4 35B-A3B, Qwen3.8-Flash-Next, Qwen3.6, Qwen3.5 and Gemma 4 models on one NVIDIA or AMD GPU and uses the CPU, RAM and SSD for whatever does not fit in video memory, so a 70 GB model runs on a 24 GB card. It reads the model's GGUF files directly: there is no conversion step and no second copy of the model.

Made by Oscar Santana, a developer from the Dominican Republic: [LinkedIn](https://www.linkedin.com/in/oscar-santana-b1503436b/) · [sneo.dev](https://sneo.dev)

<a href="https://buymeacoffee.com/oscaratr20d" target="_blank">
  <img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee" width="180" />
</a>

## December 22, 2026 • Faster Qwen4 on RTX 30

Qwen4 35B-A3B now writes HTML about 1.4 to 1.5 times as fast as with its MTP draft on the same card, and nothing changes in the model you download. Two things made the difference:

- **A draft that writes whole blocks.** The MTP layer guesses one token at a time, so it usually offers one or two. With DFlash 2, Sneo reads the state of five layers of the main model and guesses up to seven tokens in a single pass. The main model still checks every guess and only the ones it agrees with are kept.
- **Checking 8 tokens costs much less.** From the RTX 30 series on, each quantized weight is opened once to half precision and that one read serves all the tokens on the tensor cores, instead of two integer passes. It covers Q4_K, Q5_K, Q6_K and Q8_0 matrices and the experts in those formats plus IQ3_XXS, IQ3_S and IQ4_XS.

| Qwen4 35B-A3B on one RTX 3090 | HTML decode | Prose decode | 16K decode | 16K prefill |
|---|---:|---:|---:|---:|
| UD-IQ3_S, MTP draft | 214.65 | 178.94 | 164.21 | 5,988.42 |
| **UD-IQ3_S, DFlash 2** | **306.71** | **203.82** | **206.45** | **6,001.87** |
| UD-Q6_K_XL, MTP draft | 156.10 | 135.12 | 118.52 | 4,867.86 |
| **UD-Q6_K_XL, DFlash 2** | **231.74** | **143.82** | **169.99** | **4,670.65** |

**How to read the table**

- All numbers are tokens per second. *Decode* is how fast the answer is written, *prefill* is how fast your message is read.
- **HTML** is the median of three coffee shop pages (41 input and 384 output tokens). **Prose** is the median of three plain explanations in English (22 to 24 input, 384 output). **16K** is one 16,025-token prompt with no reused prefix and 256 output tokens.
- **HTML gains more than prose** because code repeats patterns and more guesses are right. In prose more guesses are thrown away, so expect gains between 6% and 14% there, and up to about half in code. Text in other languages can gain less.
- **The Q6 is slower than the IQ3** because it is 50 GB and does not fit in 24 GB of video memory: part of its experts come from RAM or run on the CPU. The IQ3_S fits whole on the card.
- Both rows of each model already use the new kernels, so the difference between them is only the draft. Prefill was not changed: these single runs differ by 4% or less.
- Method: Windows, one RTX 3090 24 GB, vision off, fast routing on, temperature zero, 131,072 tokens of context and at least 30 seconds of warmup, one run of each. The MTP rows use two guesses.

The time to check 8 tokens at once, on the card alone, went from 19.8 to 16.0 ms with the IQ3_S. One token takes 7.4 ms.

**To use it**, put the DFlash 2 file for Qwen4 35B-A3B (a GGUF whose name starts with `dflash`) beside the model or in an `MTP` folder next to it. Sneo picks it over the MTP draft, prints `draft layer: block of 8` when it loads and falls back to the MTP draft if the file does not match the model. It needs an RTX 30 card or newer and the Q8_0 version of the draft. It has not been measured on Linux or on RTX 40 and 50 cards.

### Faster reading for agents

An agent adds a few hundred or a few thousand tokens at a time: a file, a search, the output of a command. Those short pieces now read faster, above all with Flash-Next.

| One RTX 3090, tokens per second | Before | Now | Change |
|---|---:|---:|---:|
| Flash-Next GSQ-RCO IQ3_S, 12 short pieces | 955 | **1,398** | **+46%** |
| Qwen4 35B-A3B UD-IQ3_S, 12 short pieces | 4,660 | **4,788** | +3% |
| Qwen4 35B-A3B UD-IQ3_S, one 54,000-token prompt | 5,297 | **5,540** | +5% |

- **Flash-Next** does not fit in 24 GB, so part of its experts travel from RAM to the card while it reads. Sneo used to send every expert the block might need. Now it sends first the ones that are almost always used and the rest only when the block asks for them.
- **Qwen4 IQ3_S** fits whole on the card, so it only gains from the new half precision matrix kernel, which adds in FP16 and widens to FP32 every 64 products.
- Writing speed did not change. In a recall test both models found 24 of 24 facts, the same as before.
- The short pieces run from about 300 to 4,000 tokens, sent one after another in the same chat. Windows, vision off, temperature 0.6. Linux has not been measured.

## December 21, 2026 • Inference update

### Qwen3.8 Flash-Next IQ3_S — choosing a draft

The main model writes the answer. A smaller multi-token prediction (MTP) layer guesses a few tokens ahead. Sneo checks those guesses in a batch against the main model, accepts the matching prefix and continues from the first correction. **Q2 and Q8 describe the draft. The main model stays IQ3_S in both tests.**

- **Sneo Q2** uses the Flash-Next MTP weights. `fetchdraft` retrieves the layer from [Qwen's checkpoint](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and writes an intermediate GGUF. `draftbuild` separates the expert projections and packs their weights at two bits. The final `modelos/Qwen3.8-Flash-Next.draft-q2.gguf` is 889,036,800 bytes. This conversion requires no training. Allow 8 GiB of free disk space during preparation.
- **Model Q8** uses the supplied `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`. Sneo looks beside the model, in its parent directory and in their `MTP` subfolders. Keep unrelated drafts out of these directories. **Auto** prefers a local model draft. **Model** restricts selection to that source. **Sneo** selects the shared Q2 for Flash-Next. With speculation enabled, Sneo can prepare a missing Flash-Next Q2 in the background unless Model is selected.
- In the engine settings, select the acceleration source, set the number of guesses and **Minimum draft confidence**, then save to reload. Lowering confidence lets more guesses reach verification. The best setting depends on the workload. Qwen4 has its own MTP file available from the model catalog.

| Flash-Next GSQ-RCO IQ3_S | Experts in VRAM per layer | HTML decode | HTML prefill | 16K decode | 16K prefill |
|---|---:|---:|---:|---:|---:|
| Sneo Q2 | 157 | 123.95 | 145.39 | 80.40 | 2,883.75 |
| Model MTP Q8_0 | 137 | 127.24 | 134.43 | 70.23 | 2,914.17 |

All speeds are tokens per second. Windows, one RTX 3090 24 GB, vision off, fast routing on, temperature zero, four guesses, 45% minimum confidence and at least 30 seconds of warmup. HTML is the median of three coffee shop prompts with 41 input and 384 output tokens. The long test used one 16,025-token prompt with no reused prefix and 256 output tokens. Q8 led on short HTML. Q2 left room for 20 more experts per layer and decoded faster in the long test. Outputs varied, so these runs establish neither quality equivalence nor a universal speed advantage. Linux throughput remains unmeasured for this comparison.

For Qwen4 35B-A3B on the same tests, see the December 22 table above.

### Engine and memory changes

- Qwen now selects the highest logit directly for eligible greedy requests, combines recurrent normalization and quantization, and skips unused output calculations when committing accepted tokens. GPU graphs distinguish sampling paths. Fully resident experts can finish routing before the CPU collects statistics.
- Draft selection checks agreement with copied prompt text. Repeated misses within one round count once for expert caching. The chat UI keeps the previous summary at the beginning of the reused context.
- With dynamic KV allocation, Sneo counts reusable GPU pages before evicting experts and reduces speculative memory reservations under pressure. A fresh short request after a full reset can release pages beyond the initial 16,384-token allocation. Active KV stays on the GPU. In a pinned-memory copy test, returning 64 MiB from RAM took 2.75 ms and 512 MiB took 21.70 ms on the test PC.
- Developer checks include `tools/test_readers.py`, `tools/gdncheck.cpp`, `tools/kvcheck.cpp`, `tools/muse_profile.cpp` and `tools/nemo_cuda.cpp`.

### Targeted file repairs

For focused fixes the agent uses search and replacement or a patch. Sneo hides the whole-file writing tool when it recognizes a repair request. New files and major rewrites still support full content. An ambiguous match requires more context or explicit replacement of all occurrences.

Sneo keeps an undo backup. For same-size edits it writes the byte range between the first and last differences. When the length changes, it rewrites the suffix starting at the first difference.

### Muse Glimmer 1.5 30B — RTX 3090, INT4 and DFlash 2

Sneo drafts several continuations of the text at once as a tree, and Muse checks them all in one pass. One word in each branch is drawn and accepted by its probability, so the draft does not change how the text is chosen: `tools/sorteocheck.cpp` checks this. The network that shapes the tree was fitted with text written by Sneo.

- **Model (recommended):** [`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (15.69 GB)
- **Draft model:** [`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (1.88 GB). Put it in the same folder as the model and turn on drafts: Sneo loads it by itself.

| What it writes | Tokens per second |
|---|---:|
| Changes to existing code | 396–508 |
| JSON | 335–369 |
| New code | 293–398 |
| Math | 314–347 |
| Shell commands | 223–233 |
| Explaining code | 178–224 |
| Advice | 127–154 |
| Prose | 115–125 |
| **All eight together** | **225** |
| The same eight without the draft | 54 |
| Answer after a 25,014-token prompt | 156–169 |
| Reading that 25,014-token prompt | 1,785 |

Windows, one RTX 3090 24 GB, vision off, temperature 1, up to 700 tokens per answer. Muse answers directly, without a reasoning part, as it does in the app; with reasoning the drafts are right less often and it writes slower. The first eight rows are the slowest and fastest of four runs with different seeds, and the total is the mean of those runs. The long prompt was run twice, and the test without the draft once. Speed depends on the text: code repeats patterns, so more guesses are right than in prose. The first load builds the GPU kernels and can take a minute or two.

**With finer weights.** The [`UD-Q5_K_M`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) file (19.2 GB) has its own fast path on NVIDIA cards from the RTX 20 series on. It uses the same draft as the INT4 file, and the app downloads both. Every value in the file is kept as it is.

| `UD-Q5_K_M` | Tokens per second |
|---|---:|
| JSON | 285 |
| New code | 169 |
| Explaining | 95 |
| Prose | 73 |
| **All four together** | **124** |
| Reading an 8,085-token prompt | 800 |

One RTX 3090 24 GB on Windows, vision off, temperature 1, three seeds for each kind of text and up to 300 tokens per answer. In this same test INT4 averages 179, so it is still the fastest file. With the draft and a 64K context `UD-Q5_K_M` takes 22.2 GB of video memory. Other files with `Q4_K`, `Q5_K` and `Q6_K` weights use the same path, but only this one has been measured.

### Experimental model support

| Model | Current status |
|---|---|
| Muse Glimmer 1.5 | CUDA text generation with INT4 Tensor Cores for uniform `Q4_K` files and tree drafts with DFlash 2: **225 tok/s** on average over eight tasks at temperature 1 with `INT4-Q4_K`. Files with `Q4_K`, `Q5_K` and `Q6_K` weights have their own fast path on NVIDIA cards: **124 tok/s** with `UD-Q5_K_M` over four tasks. Other quantizations run on the standard path. |
| Mistral 5 Nano / NemoChonk Nano 95B-A7B Preview | Text generation on one card with the most used experts in video memory and the rest in pinned RAM: about **101 tok/s** in short chats, **106** with its draft and **125 to 140** when it writes web pages with it, at temperature 1 with the 41.4 GB UD-IQ3_XXS file on an RTX 3090 24 GB with 96 GB of RAM. Context up to 131,072 tokens, tried with chats of up to 20,700. It can call tools, reuses the chat between steps and copies repeated text as a draft. Long prompts read at about **1,200 to 1,340 tok/s**, measured with 6,318 and 16,384 tokens; it was 326 before. |
| DeepSeek V4.1 Flash | GGUF inspection and shard validation. Native inference and performance work are still in progress. No generation benchmark yet. |
| ERNIE 5.5 Flash | GGUF inspection and shard validation only. Generation is pending. |


## What the app does

- **Coding agent.** It reads, searches, edits and runs your projects, can hand parts of a task to subagents and understands the tool names other agents use. Every step shows up in a timeline, and every edit as a side by side change you can open in a large window.
- **Reverse engineering with IDA and Ghidra.** The agent talks to IDA and Ghidra directly through a small TCP bridge inside each one (IDA on port 5073, Ghidra on 5093): it decompiles functions, follows cross references, callers and vtables, searches strings and bytes, renames and retypes what it works out, maps whole subsystems and searches the decompiled code by meaning.
- **Live status.** The chat says what the model is doing at every moment: reading the prompt (new and reused tokens, speed), writing a tool call (which tool, which file, how far it got) and the writing speed while it answers.
- **Memory in the open.** The model menu shows the VRAM, RAM and disk the loaded model uses right now, exact to the byte. Messages wait until a model is loaded.
- **Agents on several models.** The Agents view keeps one conversation per agent (orchestrator, coder, researcher, reviewer or your own), each one on its own model: Sneo on this PC, a second local model, Claude, OpenAI, DeepSeek, Gemini, OpenRouter or any chat API like OpenAI's, and Claude Code installed on the PC with your own subscription, no API key. A command center sends an instruction to every agent or to one, any answer can be passed on to another agent, and a team run lets a planner split a task, the agents work it in parallel on their models and a lead merge the answers, drawn live as a graph or as an office where each agent sits at its desk and walks to another one when it hands over work. Keys stay on the PC.
- **Train on your code.** The Train view fine-tunes a model on your own projects: your code is cut into pieces, another model (one of your agents) writes the lessons, and the training runs on your card with an estimate of how long it takes.
- **Two models at once.** Pick both models, the card of the second and, on a shared card, the video memory of each (at least 8 GB each), then load them together; to change them, unload and load again. Windows lets the cards fix at most half of the RAM and both engines share that, so Sneo splits the fixed RAM and the RAM between them before loading and the rest is read from the SSD. Measured with two IQ3 models: IQ3_S on an RTX 3090 writes 76 to 87 tok/s with IQ3_XXS loaded on a GTX 1070 next to it (19 to 21 tok/s there). Engines on one card take turns writing, on two cards they write at the same time. Unloading gives the first model its whole card and settings back.
- **Two PCs as one.** A second PC in the pool, on a cable or Wi-Fi, runs the first layers on its own card. Little crosses the network: the rows go as the model's own quantized blocks (exact, a quarter of the size), the answer comes back in half precision when it fits, checking drafts does not copy any state, and a long prompt goes in parts so the network and both cards work at the same time. Measured on one PC with the network imitated, over a gigabit cable the first token of a 24K token prompt came after 11.8 s instead of 25.7 s and writing went from 68 to 72-76 tok/s; over 300 Mbit Wi-Fi the same prompt took 19.5 s instead of 53 s.
- **From your phone.** Turn on Phone, scan the code and the phone gets a page you can add to the home screen: chat with the agent and approve what it asks, the agent conversations, and the engine with its models. Each phone is paired with its own key that you can remove, and only the home network (or a VPN like Tailscale) can reach it.
- **English or Spanish.** One setting switches the whole app, agent answers included.

## Models

### What Sneo runs

| Model | Kind | Size | Where to get it |
| --- | --- | --- | --- |
| Qwen3.8-Flash-Next IQ3_XXS | 512 experts | 71 GB | [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) |
| Qwen3.8-Flash-Next IQ3_S | 512 experts | 78 GB | [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) |
| Qwen3.8-Flash-Next UD-Q4_K_XL | 512 experts | 104 GB | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) |
| Qwen3.8-Flash-Next Coder IQ1_M | 256 experts, made for code | 54 GB | [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) |
| Swift 1.5 Qwen3.8-Flash-Next IQ2_XS | Fine-tune of Qwen3.8-Flash-Next, 512 experts | 63 GB | [ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF), its IQ3_XXS and IQ3_S files load too |
| Qwen3.6-35B-A3B UD-Q4_K_XL | Mixture of experts, 3B active | 21 GB | [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF), or `qwen3.6:35b` in Ollama |
| Qwen3.8 27B | Dense | 16 GB | `qwen3.8:27b` in Ollama |
| Qwen3.6 27B | Dense | 16 GB | `qwen3.6:27b` in Ollama |
| Qwen3.5 4B | Dense | 2.5 GB | `qwen3.5:4b` in Ollama |
| Gemma 4 26B | Mixture of experts | 16 GB | `gemma4:26b` in Ollama, its draft assistant comes along and makes writing faster |
| Gemma 4 31B | Dense | 17 GB | `gemma4:31b` in Ollama, its draft assistant comes along and makes writing faster |
| Hy4-flash Q4_K_M (preview) | Tencent, 512 experts, 12B active | 157 GB | [AngelSlim/Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF), see [Hy4-flash](#hy4-flash-preview) |
| GLM-5.3-Flash Coder IQ2_XXS (preview) | Z.ai, 152 of 288 experts, made for code | 47 GB | [lapadatbogdan/GLM-5.3-Flash-Coder-RCO-152E-GGUF](https://huggingface.co/lapadatbogdan/GLM-5.3-Flash-Coder-RCO-152E-GGUF), see [GLM-5.3-Flash](#glm-53-flash-preview) |
| GLM-5.3-Flash UD-Q2_K_XL (preview) | Z.ai, 288 experts, 18B active | 109 GB | [unsloth/GLM-5.3-Flash-GGUF](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) |
| Inkling-2-Mini UD-Q4_K_XL (preview) | Thinking Machines, 128 experts, 26B with 2.7B active | 16 GB | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), see [Inkling-2-Mini](#inkling-2-mini-preview) |
| Mistral 5 Nano NemoChonk 95B-A7B UD-IQ3_XXS | 512 experts | 41 GB | [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF), its UD-Q3_K_XL, UD-Q4_K_XL and UD-Q8_K_XL files are in the app too |
| Muse Glimmer 1.5 30B INT4-Q4_K | Dense | 16 GB | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), its draft comes along |
| Muse Glimmer 1.5 30B UD-Q5_K_M | Dense, finer weights | 19 GB | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF), slower than INT4, its draft comes along |

The same models as GGUF files from Hugging Face load too, and so do other quantizations of them, as long as their tensors are of these types: IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q2_0, Q4_K, Q5_K, Q5_1, Q6_K, Q8_0, NVFP4, MXFP4, F16, BF16 and F32 (for example the usual Q4_K_M, Q5_K_M, Q6_K and Q8_0 files, and the NVFP4 ones that keep a scale per expert).

All of them are free. **Get models** in the model menu downloads Qwen3.8-Flash-Next and Qwen3.6-35B-A3B from Hugging Face and marks the one that fits the PC best. A model of another architecture still shows up in the list, and loading it says that it is not supported yet.

For Qwen3.8-Flash-Next, bigger files answer better and need more memory. As a guide, on a PC with an 8 GB GPU and 32 GB of RAM:

| Model | Size | How it runs |
| --- | --- | --- |
| Coder IQ1_M | 54 GB | Fits in VRAM and RAM, the fastest |
| IQ3_XXS | 71 GB | Better answers; part of the experts are read from the SSD |
| IQ3_S | 78 GB | A little better again, more SSD reads |
| UD-Q4_K_XL | 104 GB | Best of these, wants 64 GB of RAM or more |

A model split in parts (`-00001-of-00002.gguf`, `-00002-of-00002.gguf`, ...) needs all its parts.

### Hy4-flash (preview)

Tencent's Hy4-flash runs in Sneo. It is big: 157 GB at Q4_K_M and 12B active parameters per token, so it wants a 24 GB card and 96 GB of RAM.

- Download both parts of the Q4_K_M from [AngelSlim/Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) into one folder.
- For faster writing, make a `dfly2` folder next to them and put `model-00148-of-00148.safetensors` from [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) in it (1.7 GB). That file holds DFly2, the model's own draft layers. Without it Hy4 still runs, only slower.
- The first load after an update builds the GPU kernels, about a minute more; after that a load takes about a minute. The experts used most stay on the card and the list is kept in `profiles\Hy4-flash-Q4_K_M.hy4heat`, so it starts warm and gets faster as you use it.

Each step of writing goes to the card in one launch: the card stops at every layer that needs experts from RAM, the CPU computes them and hands them back through shared memory, without going back to the driver. The experts you use move to the card in the background while it writes, so the card keeps the ones your work needs. On an RTX 3090 with 96 GB of DDR5 it reads long prompts at 400 to 500 tok/s, writes code at 60 to 75 tok/s, code at about 60 tok/s with a 10K token prompt like the coding agent's, and prose at about 40 tok/s after a 10K token prompt. Tool calls work with the coding agent.

### GLM-5.3-Flash (preview)

Z.ai's GLM-5.3-Flash runs in Sneo: linear attention in 34 of its 45 layers, compressed attention that looks at the 2048 tokens its selector picks in the other 11, four residual streams and 288 experts with 18B active parameters per token. The Coder file keeps 152 experts per layer in 47 GB, so it sits whole in RAM next to a 24 GB card.

- On an RTX 3090 with 96 GB of RAM the Coder file loads in about 10 s, reads long prompts at about 300 tok/s and writes at about 20 tok/s on its first run. The experts you use most move to the card and the list is kept in `profiles\<model>.glmheat`, so later runs start warm.
- Tool calls work with the coding agent. Pictures are not read yet.

### Inkling-2-Mini (preview)

Inkling-2-Mini runs in Sneo: 24 layers where the middle 12 run three times, attention over the last 1024 tokens in most layers and over the whole prompt in every sixth, short convolutions on keys and values, and 128 experts with about 2.7B active parameters per token. The UD-Q4_K_XL file is 16 GB and sits whole on a 24 GB card.

- On an RTX 3090 it loads in about 8 s, reads long prompts at about 700 tok/s and writes at about 75 tok/s. The first load after an update builds the GPU kernels, about a minute more.
- Tool calls work with the coding agent. Pictures are not read yet.

### Where to put them

Anywhere. The only rule is that the parts of one model stay together in the same folder.

- The simplest is the `modelos` folder next to `master.exe`: Sneo finds the files there without asking.
- If the models are somewhere else, open **Settings > Engine** and press **Browse** (or **Change folder** in the model menu under the message box). Sneo looks inside that folder and its subfolders, so one subfolder per model works too.
- Files whose name starts with `mmproj` (vision add-ons) are ignored.

Example:

```
D:\Models\
    IQ3_XXS\
        Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
        Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
    coder-IQ1_M\
        Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf
        Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf
```

### Models you already downloaded with Ollama or another app

No need to download them again: Sneo runs them straight from the other app's files, so nothing is copied.

- **Ollama:** nothing to choose. Sneo lists the models Ollama has downloaded (in `%USERPROFILE%\.ollama\models`, or in the folder set in `OLLAMA_MODELS` if you moved them) under the names they have there, for example `qwen3.8:27b`, marked *From another app*.
- **Any other folder with GGUF files:** choose that folder as Sneo's models folder, in **Settings > Engine > Models folder** and **Scan**, or with **Change folder...** in the model menu.

### Files Sneo prepares by itself

Two extra files make Sneo faster. Nobody has to make them by hand: after a model loads, Sneo builds the ones that help in the background, at low disk priority, and shows the progress in the model menu. Both go to the `modelos` folder, never to your models folder, and both are used from the next time the model loads.

| File | What it does | When Sneo makes it |
| --- | --- | --- |
| `Qwen3.8-Flash-Next.draft-q2.gguf` (0.9 GB) | The draft layer for speculative decoding: it guesses the next tokens and the model checks several at once, with results depending on the workload | For the 512 expert models, when it is missing. It downloads the layer from [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (about 5 GB), converts it and deletes the download |
| `<model>.mxpack` (as big as the model's experts) | The experts rewritten so each one is a single aligned block, read from the SSD in one go instead of page by page | When the model's experts do not fit in your RAM (for example IQ3_XXS with 32 GB). A cold 1808 token prompt went from 24 to 19 s on a GTX 1070 |

The release zip already brings the draft layer in `modelos`, so Sneo does not download it. That file is part of Qwen3.8-Flash-Next, so it keeps the model's license, the Qwen Community License 1.0, in `modelos\QWEN_LICENSE.txt`.

To make them by hand: `tools\fetchdraft.exe` then `tools\draftbuild.exe` for the draft layer, `tools\repack.exe <model.gguf>` for the pack.

### Memory

Opening Sneo does not load anything into RAM or VRAM. The model loads with the first message (10 to 15 s once) and stays loaded. **Free memory** in the model menu releases it, and the next message loads it again.

## Running

- **Download:** the [Releases](https://github.com/oscarsantanaarias/Sneo/releases) page has a zip with the engine, its tools and the desktop app already built. Unzip it and run `start.bat`: Visual Studio and Rust are not needed. The first start still gets Node.js if the PC has none, the UI packages, NVRTC and, on NVIDIA cards, cuBLAS.
- **Sneo from the source:** `start.bat`. The first time it gets what is missing by itself: a private copy of Node.js if the PC has none, the UI packages, the page build, the NVIDIA kernel compiler (NVRTC) for the engine, on NVIDIA cards the NVIDIA matrix library (cuBLAS, about 530 MB, used to read long prompts faster; without it the engine reads them with its own kernels) and, when the desktop app has not been built yet, Rust to build it once. If the desktop app cannot be built on that PC, Sneo opens in the browser instead. Then it starts the engine and the app.
- **Engine only:** `master.exe 8000 - - modelos` (the APIs below, no window).
- **Pool worker on another PC:** open Sneo there and join the pool from the Pool view; it starts the worker and opens the firewall by itself.
- **Build the engine:** `build.bat` (Visual Studio 2026, C++17). The GPU kernels are compiled at first start with NVRTC.

### Linux (preview)

This branch runs on Linux too, with an NVIDIA card.

- **Download:** the Linux release has the engine and its tools already built, for Ubuntu 22.04 or newer (any distro with glibc 2.35 or newer). Unpack it and run `./start.sh`. The first start gets the UI packages, NVRTC and cuBLAS, then opens Sneo in the browser.
- **From the source:** `./start.sh`, or `./build.sh` for the engine only. It needs g++ 11 or newer, Node.js with npm, curl, python3 with pip (to get NVRTC and cuBLAS once) and the ICU library. On Ubuntu: `sudo apt install build-essential nodejs npm curl python3-pip libicu-dev`. The NVIDIA driver brings libcuda.
- **Engine only:** `./master 8000 - - modelos`.
- Measured with Qwen3.6-35B-A3B Q4_K_XL on an RTX 3090 inside WSL 2 (Ubuntu 26.04): 134 to 146 tok/s writing code, with the same answer word for word as on Windows, where the same code writes 146 to 149 tok/s. Not measured yet on Linux installed on the PC itself.
- On WSL keep the Ubuntu window open while Sneo runs. If WSL shuts the distro down under a running engine, its GPU driver can hang until `wsl --shutdown`.
- Not there yet: the desktop app (Sneo opens in the browser), AMD cards, reading pictures, the Train view and the pool firewall setup. File pickers use zenity.

### Using it from other apps

The engine listens on `http://127.0.0.1:8000` (this PC only) and speaks two APIs:

| API | Endpoint | Point your client at |
|---|---|---|
| OpenAI chat completions | `POST /v1/chat/completions`, `GET /v1/models` | base URL `http://127.0.0.1:8000/v1` |
| Anthropic messages | `POST /v1/messages`, `POST /v1/messages/count_tokens` | base URL `http://127.0.0.1:8000` (for example `ANTHROPIC_BASE_URL=http://127.0.0.1:8000`) |

Both stream, take tools and return tool calls. Any API key works. On the messages API, thinking is off unless the request turns it on (`"thinking": {"type": "enabled", "budget_tokens": N}`), and the answer comes back as `thinking`, `text` and `tool_use` blocks.

## Hardware

- An x86-64 CPU with AVX2, FMA and F16C (Intel since Haswell, AMD since Ryzen).
- An NVIDIA GPU with 8 GB of VRAM or more, GTX 10 series or newer. RTX 30 series and newer use tensor cores, and RTX 50 cards read the prompts of NVFP4 models on their FP4 tensor cores (not run on a real RTX 50 yet; SNEO_FP4_TENSOR=0 turns it off); RTX 20 and GTX 10 series work too (tested on a GTX 1070). Without a usable GPU the engine runs on the CPU.
- Several NVIDIA cards in one PC work together: the main card runs every layer and the other one keeps the experts that do not fit and computes them, or runs the second model. Any mix from the GTX 10 series up works, as long as one driver runs all the cards: NVIDIA's 580 driver branch is the last one with GTX 10 support, so a PC that mixes a GTX 10 card with a newer one needs a 580 driver (tested with 581.80 on an RTX 3090 with a GTX 1070).
- Or, on a PC without an NVIDIA GPU, an AMD Radeon with 8 GB of VRAM or more: RX 400 and 500 (Polaris, for example the RX 480 and RX 580 8 GB), RX Vega 56 and 64, Radeon VII, RX 5000 (RDNA 1), RX 6000 (RDNA 2), RX 7000 (RDNA 3) and RX 9000 (RDNA 4), and the Radeon Pro cards of those families. It needs the AMD driver and the AMD HIP SDK for Windows, which brings the kernel compiler (hiprtc); the engine finds it through HIP_PATH, or copy the SDK's hiprtc and amd_comgr DLLs into runtime. AMD cards take the same paths as NVIDIA cards without tensor cores; Polaris, Vega and the RX 5700 have no int8 dot instruction, so they do that math in plain instructions and are slower per byte. AMD's HIP runtime for Windows officially lists only recent cards, so an older card depends on the driver it has. This has not been run on a real AMD card yet. If the kernels come out for the wrong chip, set SNEO_GPU_ARCH to the chip name, for example gfx803 for an RX 580, gfx1010 for an RX 5700 XT or gfx1100 for an RX 7900 XTX.
- One PC runs one kind of card, NVIDIA or AMD. In a pool each PC uses its own cards, so an NVIDIA PC and an AMD PC can share one model.
- 32 GB of RAM or more and a fast SSD.

How the engine works inside: [docs/ENGINE.md](docs/ENGINE.md).

## License

MIT, see [LICENSE](LICENSE).
