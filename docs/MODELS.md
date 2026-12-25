# Models

## What Sneo runs

| Model | Kind | Size | Where to get it |
| --- | --- | --- | --- |
| Qwen4 35B-A3B | Mixture of experts, 3B active | UD-IQ3_S fits whole on a 24 GB card, UD-Q6_K_XL is 50 GB | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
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
| DeepSeek V4.1 Flash 1214 GSQ-RCO IQ1_S (preview) | DeepSeek, 384 experts per layer, 6 at a time | 97 GB | see [DeepSeek V4.1 Flash](#deepseek-v41-flash-preview) |
| Hy4.1-flash IQ3_S (preview) | Tencent, 512 experts, 12B active | 108 GB | [Xylolabs/Hy4.1-flash-GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF), see [Hy4.1-flash](#hy41-flash-preview) |
| Hy4.1-flash Q4_K_M (preview) | Tencent, 512 experts, 12B active | 133 GB | [Xylolabs/Hy4.1-flash-GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF), see [Hy4.1-flash](#hy41-flash-preview) |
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

## DeepSeek V4.1 Flash (preview)

DeepSeek V4.1 Flash runs from the GSQ-RCO IQ1_S files (97 GB). It needs an NVIDIA card with 24 GB and 96 GB of RAM: the most used experts stay on the card, the rest in RAM, and the CPU and the card work on them together. Keep the DSpark file in the same folder as the model, or in a folder next to it, and Sneo uses it as the draft. The n-gram table is part of the larger downloads: keep those files in a folder next to the model.

A second NVIDIA card (GTX 10 series or newer) takes the most used experts that do not fit on the main one and computes them beside the CPU. Experts that had to stay on the disk move to RAM when other programs free it.

On an RTX 3090 with 96 GB of DDR5-6400 it writes code at about **39 tok/s** and prose at about 31 with its draft (42 and 31 with a GTX 1070 helping), and reads a 9,000-token prompt at about 520 tok/s, at temperature 0. In long sessions Sneo keeps the clock of the second card from dropping between its jobs. Loading takes about a minute. Pictures, AMD cards and the pool are not supported for this model yet. We are still working on its speed.

## Hy4.1-flash (preview)

The update of Hy4-flash runs in Sneo. It is 108 GB at IQ3_S and 133 GB at Q4_K_M, and wants a 24 GB card, 96 GB of RAM and a fast SSD.

- The model store in the app downloads it with its draft layers, ready to use. By hand: download both parts of the IQ3_S or the Q4_K_M from [Xylolabs/Hy4.1-flash-GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) into one folder.
- With two cards Sneo leaves the second one free for this model unless you pick it as the helper in the settings. On an RTX 3090 with a GTX 1070 it writes about the same either way; other pairs are not measured yet, so try both.
- For faster writing, make a `dfly2` folder next to them and put `model-00132-of-00132.safetensors` from [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) in it (1.7 GB). That file holds the model's own draft layers; the one from Hy4-flash is for the older model. Without it Hy4.1 still runs, only slower.

On an RTX 3090 with 96 GB of DDR5 and with its draft, at temperature 0, the IQ3_S writes code at 69 tok/s and prose at 62, and reads a 9,000-token prompt at about 499 tok/s. The Q4_K_M writes code at 59 and prose at 56, and reads at about 436. That is with no monitor on the card: when the card also drives the screen, Sneo leaves more of its memory free and writes a little slower.

## Hy4-flash (preview)

Tencent's Hy4-flash runs in Sneo. It is big: 157 GB at Q4_K_M and 12B active parameters per token, so it wants a 24 GB card and 96 GB of RAM.

- The model store in the app downloads it with its draft layers, ready to use. By hand: download both parts of the Q4_K_M from [AngelSlim/Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) into one folder.
- For faster writing, make a `dfly2` folder next to them and put `model-00148-of-00148.safetensors` from [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) in it (1.7 GB). That file holds DFly2, the model's own draft layers. Without it Hy4 still runs, only slower.
- The first load after an update builds the GPU kernels, about a minute more; after that a load takes about a minute. The experts used most stay on the card and the list is kept in `profiles\Hy4-flash-Q4_K_M.hy4heat`, so it starts warm and gets faster as you use it.

Each step of writing goes to the card in one launch: the card stops at every layer that needs experts from RAM, the CPU computes them and hands them back through shared memory, without going back to the driver. The experts you use move to the card in the background while it writes, so the card keeps the ones your work needs. On an RTX 3090 with 96 GB of DDR5 it reads long prompts at 400 to 500 tok/s, writes code at 60 to 75 tok/s, code at about 60 tok/s with a 10K token prompt like the coding agent's, and prose at about 40 tok/s after a 10K token prompt. Tool calls work with the coding agent.

## GLM-5.3-Flash (preview)

Z.ai's GLM-5.3-Flash runs in Sneo: linear attention in 34 of its 45 layers, compressed attention that looks at the 2048 tokens its selector picks in the other 11, four residual streams and 288 experts with 18B active parameters per token. The Coder file keeps 152 experts per layer in 47 GB, so it sits whole in RAM next to a 24 GB card.

- On an RTX 3090 with 96 GB of RAM the Coder file loads in about 10 s, reads long prompts at about 300 tok/s and writes at about 20 tok/s on its first run. The experts you use most move to the card and the list is kept in `profiles\<model>.glmheat`, so later runs start warm.
- Pick a second card as the helper in the settings and it computes part of the experts: with a GTX 1070 beside the RTX 3090 the Coder file went from 23.6 to 25.1 tok/s at temperature 0.
- Tool calls work with the coding agent. Pictures are not read yet.

## Inkling-2-Mini (preview)

Inkling-2-Mini runs in Sneo: 24 layers where the middle 12 run three times, attention over the last 1024 tokens in most layers and over the whole prompt in every sixth, short convolutions on keys and values, and 128 experts with about 2.7B active parameters per token. The UD-Q4_K_XL file is 16 GB and sits whole on a 24 GB card.

- On an RTX 3090 it loads in about 5 s, reads long prompts at about 2,000 tok/s and writes at about 110 to 125 tok/s. The first load after an update builds the GPU kernels, about a minute more.
- Tool calls work with the coding agent. Pictures are not read yet.
- With thinking off it answers directly, except when it has tools: without thinking it stops using them. Some requests get odd refusals with thinking off, so leave it on for the best answers.

## Where to put them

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

## Search by meaning

Agent memory and code search compare texts by meaning with a small extra model, nomic-embed-text v1.5. Sneo runs it on the processor, so it takes no video memory and Ollama is not needed. It is downloaded once, 274 MB, the first time an agent saves a memory or searches the code. It works best when the question and the saved text are in the same language.

## Models you already downloaded with Ollama or another app

No need to download them again: Sneo runs them straight from the other app's files, so nothing is copied.

- **Ollama:** nothing to choose. Sneo lists the models Ollama has downloaded (in `%USERPROFILE%\.ollama\models`, or in the folder set in `OLLAMA_MODELS` if you moved them) under the names they have there, for example `qwen3.8:27b`, marked *From another app*.
- **Any other folder with GGUF files:** choose that folder as Sneo's models folder, in **Settings > Engine > Models folder** and **Scan**, or with **Change folder...** in the model menu.

## Files Sneo prepares by itself

Two extra files make Sneo faster. Nobody has to make them by hand: after a model loads, Sneo builds the ones that help in the background, at low disk priority, and shows the progress in the model menu. Both go to the `modelos` folder, never to your models folder, and both are used from the next time the model loads.

| File | What it does | When Sneo makes it |
| --- | --- | --- |
| `Qwen3.8-Flash-Next.draft-q2.gguf` (0.9 GB) | The draft layer for speculative decoding: it guesses the next tokens and the model checks several at once, with results depending on the workload | For the 512 expert models, when it is missing. It downloads the layer from [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (about 5 GB), converts it and deletes the download |
| `<model>.mxpack` (as big as the model's experts) | The experts rewritten so each one is a single aligned block, read from the SSD in one go instead of page by page | When the model's experts do not fit in your RAM (for example IQ3_XXS with 32 GB). A cold 1808 token prompt went from 24 to 19 s on a GTX 1070 |

The release zip already brings the draft layer in `modelos`, so Sneo does not download it. That file is part of Qwen3.8-Flash-Next, so it keeps the model's license, the Qwen Community License 1.0, in `modelos\QWEN_LICENSE.txt`.

To make them by hand: `tools\fetchdraft.exe` then `tools\draftbuild.exe` for the draft layer, `tools\repack.exe <model.gguf>` for the pack.

## Experimental model support

| Model | Current status |
|---|---|
| Muse Glimmer 1.5 | CUDA text generation with INT4 Tensor Cores for uniform `Q4_K` files and tree drafts with DFlash 2: **225 tok/s** on average over eight tasks at temperature 1 with `INT4-Q4_K`. Files with `Q4_K`, `Q5_K` and `Q6_K` weights have their own fast path on NVIDIA cards: **135 tok/s** with `UD-Q5_K_M` over four tasks. Other quantizations run on the standard path. |
| Mistral 5 Nano / NemoChonk Nano 95B-A7B Preview | Text generation on one card with the most used experts in video memory and the rest in pinned RAM: about **101 tok/s** in short chats, **106** with its draft and **125 to 140** when it writes web pages with it, at temperature 1 with the 41.4 GB UD-IQ3_XXS file on an RTX 3090 24 GB with 96 GB of RAM. Context up to 131,072 tokens, tried with chats of up to 20,700. It can call tools, reuses the chat between steps and copies repeated text as a draft. Long prompts read at about **1,200 to 1,340 tok/s**, measured with 6,318 and 16,384 tokens; it was 326 before. Its draft (1.8 GB) is in Get models: **Get draft** downloads it alone, into the `DFlash2` folder beside the model. An 8 GB card with 32 GB of RAM works too, tried on an RTX 4060 Laptop at about 22 tok/s: the experts that do not fit in RAM are read from the disk, the context is limited to 32,768 tokens and the draft is not used. Such a card now reads long prompts about 65% faster: 13,283 tokens went from 725 to 1,202 tok/s with all the experts in RAM, on an RTX 3090 limited to 7 GB. A real 8 GB laptop is slower than that. |
| DeepSeek V4.1 Flash | GGUF inspection and shard validation. Native inference and performance work are still in progress. No generation benchmark yet. |
| ERNIE 5.5 Flash | GGUF inspection and shard validation only. Generation is pending. |
