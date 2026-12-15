# Refusal vectors (uncensored answers without changing the model)

A refusal vector is a small file (under 1 MB) that holds, for each layer of a model, the
internal direction that makes it refuse. With the option on, Sneo removes that direction from
the activations while it writes. The model weights are not touched: with the option off the
model is exactly the original one.

## Where the file goes

In `modelos\vectors\` inside the Sneo folder (create it if it is not there).

- The vector: `<name>.cvec.gguf` (the name must end in `.cvec.gguf`).
- Optional, its settings: `<name>.cvec.json`, same name. Without it every layer is used at
  strength 1.

Example for Qwen3.8-Flash-Next:

```
modelos\vectors\Qwen3.8-Flash-Next.cvec.gguf
modelos\vectors\Qwen3.8-Flash-Next.cvec.json
```

The `.json` reads these keys (others are ignored):

```json
{ "layer_range": [4, 44], "scale": 1.0 }
```

- `layer_range`: first and last layer where it applies (both included).
- `scale`: strength. `1.0` removes the whole direction, below 1 removes part of it.

The file format is the `controlvector` GGUF (`general.architecture = controlvector`, one F32
tensor `direction.<layer>` per layer with the model width), so control vectors made for other
engines load as they are.

## Turning it on

1. Put the file in `modelos\vectors\`.
2. Load (or reload) the model. Sneo looks for vectors when it loads and uses the first one
   that matches the model (same architecture and width). The engine log says:
   `refusal vector: Qwen3.8-Flash-Next.cvec.gguf, 41 layers from 4 to 44, off until a request turns it on`
3. In the app: **Settings > Remove refusals > Enabled**. Every message then runs without
   refusals. **Disabled** goes back to the normal model.

Through the API (`/v1/chat/completions`) it is turned on per request with a top-level field:

```json
{ "messages": [...], "uncensored": true }
```

Without the field the request runs on the normal model.

## Good to know

- Switching between on and off makes Sneo read the whole prompt again once, since what it had
  kept was computed with the other setting.
- For now it works with `qwen4exp` models (Qwen3.8-Flash-Next and Qwen4). Other models ignore
  the file.
- Each vector belongs to one model. The Flash Next vector does not work on Qwen4, which needs
  its own.

## Where to get one

Qwen3.8-Flash-Next: `cjxzdzh/Qwen3.8-Flash-Next-refusal-direction-qwen4exp-cvec` on Hugging
Face, file `cvec-qwen4exp.gguf` (47 directions of 2560 values). Its authors use layers 4 to 44
at strength 1.0, which is the `.cvec.json` above. Rename it to
`Qwen3.8-Flash-Next.cvec.gguf` when you save it.
