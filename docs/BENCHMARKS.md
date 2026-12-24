# Benchmarks

How each speed was measured. All of them on one RTX 3090 24 GB unless the text says otherwise.

**Work in progress:** we are still testing and optimizing each model, one at a time, so expect these numbers to keep improving.

## December 24, 2026 • Inkling-2-Mini

| Tokens per second | Before | Now |
|---|---:|---:|
| Reading 14,818 tokens | 758 | **2,037** |

- The same test as the table below gives **111** in code, **121** in text and **2,035** reading a prompt of 10,426 tokens. It has no draft.
- Each token no longer loads all the earlier ones on its own: 16 are compared with 16 at once, on NVIDIA cards from the RTX 30 series on, and prompts are read in blocks of 1,024 tokens when they fit in video memory.
- With 131,072 tokens of context the blocks are smaller and it reads the same prompt at 1,514 tok/s.
- Going back to a kept chat for the first time takes 0.4 s with thinking off, it was about 7 s with a prompt of 5,500 tokens.

## December 23, 2026 • The same test for twelve models

| Model | File | Code | Text | Reading |
|---|---|---:|---:|---:|
| Muse Glimmer 1.5 30B | INT4-Q4_K | 257 | 131 | 1,922 |
| Qwen3.6 35B-A3B | Q4_K_M | 255 | 201 | 5,442 |
| Qwen4 35B-A3B | UD-IQ3_S | 252 | 170 | 4,408 |
| Gemma 4 26B | Q4_K_M | 246 | 208 | 5,563 |
| Qwen3.5 4B | Q4_K_M | 202 | 201 | 7,104 |
| Muse Glimmer 1.5 30B | UD-Q5_K_M | 191 | 93 | 1,305 |
| Qwen4 35B-A3B | UD-Q6_K_XL, 50 GB | 185 | 126 | 1,530 |
| Qwen3.6 27B | Q4_K_M | 131 | 83 | 1,316 |
| Qwen3.8 27B | Q4_K_M | 128 | 78 | 1,324 |
| Qwen3.8-Flash-Next | IQ3_S, 78 GB | 116 | 81 | 2,100 |
| Gemma 4 31B | Q4_K_M | 111 | 69 | 1,037 |
| NemoChonk Nano 95B-A7B | UD-IQ3_XXS, 41 GB | 110 | 95 | 1,166 |

- **Code** is four answers: an LRU cache in Python and a CSV parser in JavaScript, two seeds each. **Text** is four more: an explanation of hash maps and a short story, two seeds each. Up to 300 tokens per answer.
- **Reading** is one prompt of about 8,000 tokens (8,885 for NemoChonk and 9,501 for Gemma, which split the same text in more tokens) with nothing reused.
- Windows, Intel i9-12900K, 96 GB of RAM, vision off, thinking off, temperature 1, top_p 0.95, 32K of context, draft of each model on. Qwen3.5 4B has no draft.
- It is a short test: four answers of each kind show the size of a model's speed, not its exact average. The sections below measure some of these models with other prompts and settings, so their numbers are different.

## December 23, 2026 • Gemma 4 26B and the dense Qwen models

| Tokens per second | Code | Text | Reading |
|---|---:|---:|---:|
| Gemma 4 26B | 202 → **246** | 161 → **208** | 4,725 → **5,563** |
| Qwen3.6 27B | 95 → **131** | 63 → **83** | 1,139 → **1,316** |
| Qwen3.8 27B | 93 → **128** | 63 → **78** | 1,138 → **1,324** |
| Qwen3.5 4B | 199 → 202 | 201 → 201 | 6,194 → **7,104** |

- The dense Qwen models now use the fast path that Gemma 4 31B already had, on NVIDIA cards from the RTX 30 series on. Checking 8 tokens at once takes about 28 ms and checking one takes 22, so the draft now offers up to 7 tokens.
- Gemma 4 26B keeps part of its weights in 8 bits. They have their own fast path now, at up to 787 GB/s in a test of its own.
- When two tokens of Gemma 4 26B need the same expert, their reads now happen together and the memory works once. With everything together, checking 4 tokens went from 13.2 to 10.2 ms.
- Its router reads a long text about three times as fast.
- The first load builds the new GPU kernels and takes about a minute and a half more, only once.

## December 23, 2026 • Gemma 4 writes and reads faster

| Gemma 4 31B, tokens per second | Before | Now | Change |
|---|---:|---:|---:|
| Code | 71 | **111** | **+56%** |
| Text | 51 | **69** | **+35%** |
| Reading 9,501 tokens | 645 | **1,037** | **+61%** |

- Its weights now use the same fast path as the finer Muse files, on NVIDIA cards from the RTX 30 series on. Checking 8 tokens at once went from 59.8 to 35.4 ms.
- Reading was held back by the order of the work: the blocks that run on the same core now share the same piece of your text, so it comes from the cache. Muse `UD-Q5_K_M` uses the same path and went from 987 to 1,305.
- The attention that reads long texts is new: it adds in half precision and brings keys and values together, 2.1 to 2.6 times as fast by itself. Gemma 4 26B uses it too and went from 4,088 to 4,725.
- With checks that cheap, the draft now offers up to 7 tokens instead of 4. The model still checks every one.
- The new path is also closer to the exact result: in one test with a made up input, its error against full precision was between 0.05% and 0.2%, and the old one had between 0.8% and 1%.
- The first load builds the new GPU kernels and takes about a minute and a half more, only once.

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

## Faster reading for agents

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

## Qwen3.8 Flash-Next IQ3_S — choosing a draft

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

## Muse Glimmer 1.5 30B — RTX 3090, INT4 and DFlash 2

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

**With finer weights.** The [`UD-Q5_K_M`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) file (19.2 GB) has its own fast path on NVIDIA cards from the RTX 30 series on. It uses the same draft as the INT4 file, and the app downloads both. Every value in the file is kept as it is.

| `UD-Q5_K_M` | Tokens per second |
|---|---:|
| JSON | 306 |
| New code | 186 |
| Explaining | 108 |
| Prose | 80 |
| **All four together** | **135** |
| Reading an 8,085-token prompt | 1,305 |

One RTX 3090 24 GB on Windows, vision off, with the settings recommended for Muse (temperature 1, top_p 0.95, top_k 64), three seeds for each kind of text and up to 300 tokens per answer. Release v0.5.1 averages 124 and reads at 800; the build with these numbers is newer. In this same test INT4 averages 177, so it is still the fastest file. With the draft and a 64K context `UD-Q5_K_M` takes 22.2 GB of video memory. Other files with `Q4_K`, `Q5_K` and `Q6_K` weights use the same path, but only this one has been measured.

## Two models and two PCs

- **Two models at once.** Pick both models, the card of the second and, on a shared card, the video memory of each (at least 8 GB each), then load them together; to change them, unload and load again. Windows lets the cards fix at most half of the RAM and both engines share that, so Sneo splits the fixed RAM and the RAM between them before loading and the rest is read from the SSD. Measured with two IQ3 models: IQ3_S on an RTX 3090 writes 76 to 87 tok/s with IQ3_XXS loaded on a GTX 1070 next to it (19 to 21 tok/s there). Engines on one card take turns writing, on two cards they write at the same time. Unloading gives the first model its whole card and settings back.
- **Two PCs as one.** A second PC in the pool, on a cable or Wi-Fi, runs the first layers on its own card. Little crosses the network: the rows go as the model's own quantized blocks (exact, a quarter of the size), the answer comes back in half precision when it fits, checking drafts does not copy any state, and a long prompt goes in parts so the network and both cards work at the same time. Measured on one PC with the network imitated, over a gigabit cable the first token of a 24K token prompt came after 11.8 s instead of 25.7 s and writing went from 68 to 72-76 tok/s; over 300 Mbit Wi-Fi the same prompt took 19.5 s instead of 53 s.
