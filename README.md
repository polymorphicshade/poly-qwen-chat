# poly-qwen-chat

A chat **web UI** and **API** for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and similar models, on one NVIDIA GPU.

- Chat history with search and export. A reply keeps being written if you close the page.
- Images, videos, PDFs, code and other text files: attach them, paste them or drop them on the page.
- Tools: the model searches the web (through your own SearXNG), reads web pages and calculates when it needs to.
- Edit a message or regenerate a reply and go on from there. The old versions stay.
- Saved instructions, such as a role or a style of answer, for single chats or all new ones.
- Formulas and colored code.
- Long chats go on: when the context fills up, the model gets a summary of the oldest messages.
- Adjustable thinking (off, low, high, extra high), with the model's thoughts shown on request.
- Any GGUF or safetensors model that llama.cpp supports, from Hugging Face or from your own disk, set in one line.
- Loads the model with the first message. A button and an API call unload it, so other apps can use the GPU.
- APIs for other programs: OpenAI-compatible, and Anthropic-compatible for Claude Code.

The model runs in [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`, which the app starts and stops by itself.

## Quick start

You need Docker, an NVIDIA driver (570 or newer) and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
cp .env.example .env            # optional: port, model, context size, ...
docker compose up -d --build
```

Open `http://<host>:8000` and send a message. The first one downloads the default model (33 GB); the page shows the progress. To download and load it right away instead, set `POLY_CHAT_SERVE_ARGS=--preload`.

Chats are in the `chats` volume and models in the `models` volume, so both survive updates.

## Choosing a model

Set `POLY_CHAT_MODEL` in `.env`, then run `docker compose up -d`:

| Value | Meaning |
|---|---|
| `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` | A Hugging Face repo, and which quant of it (this is the default) |
| `https://huggingface.co/owner/name/blob/main/model-Q4_K_M.gguf` | The page of a file. The page of a repo or a folder works too |
| `my-model.gguf` | Your own file in `MODELS_DIR` (`./models` by default) |
| `my-model` or `my-model:Q4_K_M` | Your own folder in `MODELS_DIR`, with GGUF or safetensors files |

For a split model, any one of its parts will do. The vision part (`mmproj-*.gguf`) is found by itself if it is in the same repo or folder; without it, the model only reads text. Private and gated models need `HF_TOKEN`.

**Safetensors models** are converted to GGUF on first use, because llama.cpp can't load them directly. The result (`POLY_CHAT_QUANTIZE`, `Q4_K_M` by default) is kept, so this happens once. It is slow and needs a lot of disk space: about 1.5 times the size of a 16-bit model, on top of the original. If a GGUF version exists, use that instead.

### Uncensored Qwen4
```ini
POLY_CHAT_MODEL=bartowski/kitaniai_Qwen4-35B-A3B-Uncensored-GGUF:IQ4_XS
```

### Which quant for which card

| GPU | Suggested | What to expect |
|---|---|---|
| 24 GB (RTX 3090, 4090) | `UD-IQ4_XS` (default) | All of it fits on the GPU |
| 16 GB (RTX 4070 Ti Super, 4080) with 32 GB of RAM | `UD-IQ4_XS` (default) | The experts stay in RAM and the GPU caches the busiest ones |
| 16 GB with less RAM | `UD-IQ2_XXS` | Small enough for the GPU alone, but less precise |

llama.cpp measures the free GPU memory each time it loads the model and arranges the model to match, so there is nothing to set per card. Another app that is using the GPU at that moment leaves less room and makes the model slower: unload that app first, or use `poly-ai-manager`, which does it for you.

The app also turns on the model's built-in draft head (MTP), which speeds up writing, and 8-bit context memory. Qwen4's 11.5 GB lookup table is read from disk as needed, so keep the `models` volume on an SSD.

### Why llama.cpp

| Engine | On a single 16 or 24 GB card |
|---|---|
| **llama.cpp** | Runs on both, fully or partly on the GPU. Loads any GGUF file, and handles images and video. |
| vLLM | Best with many users at once and several GPUs. The [RTX 3090 comparison](https://doug.sh/posts/qwen4-vllm-llamacpp-rtx-3090/) used two cards, and recommends llama.cpp for one. |
| [Basalt](https://github.com/jesdga95/basalt) | Very fast, but only runs on NVIDIA's Blackwell chips (RTX 50 series). |
| [Strata](https://github.com/Niko1221/Strata) | Often faster than llama.cpp when the model doesn't fit on the card, but only for the model families it supports. |

Published speeds for this model with llama.cpp, not measured with this app:

- **RTX 3090:** [about 155 (prose) to 208 (code) tokens per second](https://github.com/feveromo/qwen4-3090) with tuned settings and the draft head, and [110 without it](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks).
- **16 GB card:** [127 tokens per second](https://unsloth.ai/docs/models/qwen4) with the expert cache and 70 without. The source doesn't name the card.

## Web search

The model searches through a [SearXNG](https://docs.searxng.org/) server that you run. Set its address on the settings page of the web UI, or as `POLY_CHAT_SEARXNG_URL` in `.env`. The one on the settings page wins. From Docker, use the machine's address, not `localhost`.

SearXNG only answers programs if its `settings.yml` allows JSON:

```yaml
search:
  formats:
    - html
    - json
```

If you don't have one yet, this runs it on port 8080. Add the lines above to `./searxng/settings.yml` after the first start, then restart it:

```bash
docker run -d --name searxng --restart unless-stopped -p 8080:8080 -v ./searxng:/etc/searxng searxng/searxng
```

**Test** on the settings page tells you what is wrong if it doesn't work. Without SearXNG, the model can still read pages you give it the address of, and calculate. The **Tools** box under the message turns all of it off.

The app only reads public web pages, never addresses on your own network. Still, a web page can contain text that tries to steer the model, so check what it says about pages you don't trust.

## Claude Code

[Claude Code](https://code.claude.com/docs) can work with this model instead of Claude. Save this as `qwen.json`, with the address of this app:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://<host>:8000",
    "ANTHROPIC_AUTH_TOKEN": "local",
    "ANTHROPIC_MODEL": "qwen",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "qwen",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "qwen",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "qwen",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "131072",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"
  }
}
```

Then start it with `claude --settings qwen.json`. Without that option, Claude Code uses Claude as before.

- **Context:** set `POLY_CHAT_CONTEXT=131072` in `.env`, because Claude Code's instructions and the files it reads soon fill the default of 65536. `CLAUDE_CODE_MAX_CONTEXT_TOKENS` must be the same number: it tells Claude Code when to shorten the conversation. If the model gets too slow, lower both.
- **Names and token:** the app accepts any model name and any token. The loaded model always answers.
- **Thinking** follows `/effort`. Medium counts as high and max as extra high, because Qwen4 doesn't have those levels.
- **Web search:** Claude Code's WebSearch tool searches through your SearXNG, once that is set up as described [above](#web-search). It finds pages; to read one, Claude Code uses its own WebFetch, from the computer it runs on.
- **One at a time:** requests wait for each other, so subagents don't make it faster.
- **Network:** Claude Code's WebFetch tool still asks `api.anthropic.com` whether a site is safe. Add `"skipWebFetchPreflight": true` next to `"env"` to stop that.

Anthropic doesn't support using Claude Code with other models, so an update of it can break something. Other programs made for Anthropic's API work too, with `http://<host>:8000` as the base URL. Of the tools that Anthropic's servers run, only `web_search` works.

### Running commands without approval

Claude Code asks before it runs most commands. Its auto mode doesn't help here, because the safety check behind it isn't available with a local model. To turn approvals off, add this next to `"env"` in `qwen.json`:

```json
"permissions": {
  "defaultMode": "bypassPermissions",
  "deny": ["Bash(git push *)"]
}
```

This affects only sessions started with `qwen.json`. Claude Code shows a warning to accept the first time. `deny` rules still apply, and a few dangerous commands, such as `rm` on critical paths, still ask. For a single session, use `claude --settings qwen.json --dangerously-skip-permissions` instead.

**Use this in a container or VM.** The model can run any command as your user, and a mistake or a malicious web page can make it run a harmful one. `deny` rules match the text of a command, so they don't catch everything. Outside a container, commit your work first. That protects the project, but not your other files.

A safer choice is to approve only the tools and commands you use often. Everything else still asks:

```json
"permissions": {
  "allow": ["Edit", "Write", "WebSearch", "Bash(git status *)", "Bash(git diff *)", "Bash(npm test *)"]
}
```

A plain `"Bash"` in that list allows every command.

## Documents and long chats

PDFs and text files are turned into text when you upload them, and the whole text goes to the model. A document that takes more than 70% of the context is refused. Scanned pages go to the model as pictures, which needs the model's vision part.

When a chat gets close to `POLY_CHAT_CONTEXT`, the model writes a summary of the oldest messages and continues with that instead. A line in the chat shows where, and you can read the summary. The chat itself keeps every message.

## Settings

All of them go in `.env`.

| Variable | Default | |
|---|---|---|
| `PORT` | `8000` | Port of the web UI and API |
| `POLY_CHAT_MODEL` | `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` | See above |
| `MODELS_DIR` | `./models` | Folder with your own models. Only read, never written to |
| `POLY_CHAT_CONTEXT` | `65536` | How much a chat can hold, in tokens. More leaves less GPU memory for the model |
| `POLY_CHAT_QUANTIZE` | `Q4_K_M` | What safetensors models are converted to |
| `POLY_CHAT_ENGINE_ARGS` | | More [`llama-server` flags](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md). They replace the app's own choice of the same flag |
| `POLY_CHAT_SERVE_ARGS` | | `--preload` loads the model at startup |
| `POLY_CHAT_SEARXNG_URL` | | SearXNG server for web search. See above |
| `HF_TOKEN` | | Hugging Face token |

If the model runs out of GPU memory, for example on a large image, keep more of it free with `POLY_CHAT_ENGINE_ARGS=--fit-target 2048` (in MiB; the default is 1024).

## HTTPS

```bash
cp .env.https.example .env      # put this machine's address in TLS_SAN
docker compose -f docker-compose.https.yml up -d --build
```

Open `https://<host>:8443`. The certificate is self-signed, so the browser warns once. To use your own, put `fullchain.pem` and `privkey.pem` in `./certs`.

There is no login: anyone who can reach the port can read the chats and change the settings.

## API

Interactive documentation is at `/docs`.

| | |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible, for other programs. Nothing is saved |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic-compatible, for [Claude Code](#claude-code) and others. Nothing is saved |
| `GET /v1/models` | The configured model, for both |
| `GET /api/chats`, `POST /api/chats` | List the chats or search them (`?q=`), start one |
| `GET`, `PATCH`, `DELETE /api/chats/{id}` | Read a chat, rename it or change its instructions, delete it |
| `POST /api/chats/{id}/messages` | Send a message and get the reply, streamed or (`"stream": false`) in one piece. `edit_of` replaces an earlier message |
| `POST /api/chats/{id}/regenerate`, `/stop` | Write the last reply again, or cut it short |
| `POST /api/chats/{id}/version` | Go to another version of a message |
| `GET /api/chats/{id}/export`, `/api/export` | Download a chat as Markdown or JSON (`?format=json`), or all of them as a zip |
| `GET /api/chats/{id}/stream` | Follow a reply that is being written |
| `POST /api/files` | Upload an image, a video or a document to attach to a message |
| `GET`, `POST /api/presets`, `PUT`, `DELETE /api/presets/{id}` | The saved instructions |
| `GET`, `PATCH /api/settings`, `POST /api/settings/test-search` | The SearXNG address, and a test of it |
| `GET /api/health` | What the model is doing: download progress, loaded or not, in use or not |
| `POST /api/load` | Load the model now |
| `POST /api/unload` | Free the GPU memory. Answers 409 while a reply is being written; `?wait=true` waits for it instead |

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}], "reasoning_effort": "low"}'

curl -X POST http://localhost:8000/api/unload
```

## Without Docker

Needs [uv](https://docs.astral.sh/uv/) and a [llama.cpp build](https://github.com/ggml-org/llama.cpp/releases) with CUDA, b13435 or newer.

```bash
uv sync
export POLY_CHAT_LLAMA_DIR=/path/to/llama.cpp   # the folder with llama-server, if it isn't on the PATH
./START.sh                                      # START.bat on Windows; --host 0.0.0.0 for other machines
```

The app doesn't read `.env` here: set the variables in the shell. The folder for your own models is `POLY_CHAT_MODELS_DIR` (`./models`), and everything else goes to `./data`. Videos and WebP images need `ffmpeg` on the PATH. Converting safetensors also needs `llama-quantize` and llama.cpp's `convert_hf_to_gguf.py` in the llama.cpp folder, and a Python with its requirements in `POLY_CHAT_PYTHON`.

`uv run poly-chat download` fetches the model without loading it.

Without `llama-server`, the app uses a **mock engine** with canned answers, to try the UI and API on a machine without a GPU. `POLY_CHAT_ENGINE=mock` forces it.

## Development

```bash
uv run pytest       # no GPU, model or network needed
```

KaTeX and highlight.js are in `src/poly_chat/web/vendor`, so the page needs no internet access.

The llama.cpp version is pinned in the `Dockerfile` (`LLAMA_IMAGE`). It must be b13435 or newer, for `--moe-cache-fit`.
