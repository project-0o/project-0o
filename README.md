# Project 0o

Project 0o is an inference engine and server focused on efficient GGUF inference. It includes both OpenAI- and Anthropic-compatible APIs (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`), a web UI, and numerous optional and default optimizations for faster and cheaper inference: continuous batching with fair prefill scheduling, speculative decoding with DFlash2 drafts, MoE memory and expert-streaming options, custom CUDA decode kernels, a RAM + disk prompt cache that can persist across restarts, and `--0o-quant`, which requantizes GGUF models into faster files for this engine.

Default optimizations keep model output quality unchanged. Options that trade quality for speed or memory (for example `--lossy`, `--expert-opt`, `--pp-opt-4bit`, `--memory-saver-4bit`, and the `-0o-max` file written by `--0o-quant`) are always opt-in.

Prebuilt binaries target DGX Spark, Tesla P100, generic Vulkan GPUs (AMD and NVIDIA), and x86-64 CPUs.

For transparency: Project 0o is a fork of llama.cpp. The distributed executable is named `0o-engine`; the underlying model format is GGUF.

## Choose a binary

| Binary | Intended hardware | Notes |
| --- | --- | --- |
| `0o-engine-spark` | DGX Spark | Native CUDA build for GB10. Recommended for Spark. |
| `0o-engine-p100` | Tesla P100 | CUDA 12 build: about 2x faster decode than Vulkan on the P100. Needs only the NVIDIA driver. |
| `0o-engine-vulkan` | AMD and NVIDIA GPUs | Generic Vulkan build for RTX 3060/4060 Ti, RTX PRO 6000, older NVIDIA GPUs, and other Vulkan-capable GPUs. |
| `0o-engine-cpu-avx2` | Haswell-era x86-64 CPUs and newer | Recommended CPU build; uses AVX2, FMA, F16C, and BMI2. |
| `0o-engine-cpu` | Old x86-64 CPUs without AVX2 | **Last resort only.** Use this only when the AVX2 binary cannot run on your CPU. |

The CPU binaries are statically linked. `0o-engine-p100` is a single static file that contains the CUDA 12 runtime, cuBLAS, and its own C library; the only host requirement is the NVIDIA driver (see [P100 setup](#p100-setup)). The Vulkan download is a self-installing single file that includes a Vulkan loader; a working GPU driver and Vulkan ICD are still required. The Spark binary needs the NVIDIA driver and system glibc.

Make the downloaded file executable:

```bash
chmod +x ./0o-engine-spark
```

Use the matching name in the examples below. Show all server options with:

```bash
./0o-engine-spark --help
```

## Quick start

### DGX Spark

```bash
./0o-engine-spark \
  -m model.gguf \
  -ngl 999 \
  -fa on \
  --pp-opt \
  --host 0.0.0.0 \
  --port 8080
```

### Tesla P100

```bash
./0o-engine-p100 \
  -m model.gguf \
  -ngl 999 \
  --pp-opt \
  --host 0.0.0.0 \
  --port 8080
```

#### P100 setup

The only requirement is the NVIDIA driver, version 525 to 580. Driver 580 is the last series that supports Pascal GPUs such as the P100; newer series (590 and later) do not. No CUDA toolkit, Vulkan, or other libraries are needed. If `nvidia-smi` already prints your GPU, skip this step. Otherwise run the line for your distribution, then reboot:

```bash
# Ubuntu / Debian
sudo apt install -y nvidia-driver-580 && sudo reboot

# Fedora (RPM Fusion legacy 580xx driver)
sudo dnf install -y https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm https://mirrors.rpmfusion.org/nonfree/fedora/rpmfusion-nonfree-release-$(rpm -E %fedora).noarch.rpm && sudo dnf install -y akmod-nvidia-580xx xorg-x11-drv-nvidia-580xx-cuda && sudo reboot

# Arch (AUR legacy 580xx driver)
sudo pacman -S --needed linux-headers && yay -S nvidia-580xx-dkms nvidia-580xx-utils && sudo reboot
```

Then make the binary executable and run it:

```bash
chmod +x ./0o-engine-p100
./0o-engine-p100 -m model.gguf -ngl 999 --pp-opt
```

If the driver is missing or too old, the binary prints these commands instead of starting. On first run it unpacks its runtime (about 270 MB) to `~/.cache/0o/runtime/` (or `$OO_WORKSPACE/runtime/`).

### Generic Vulkan GPU

```bash
./0o-engine-vulkan \
  -m model.gguf \
  -ngl 999 \
  --host 0.0.0.0 \
  --port 8080
```

Add `--pp-opt` when larger prefill batches fit the GPU. On pre-Turing NVIDIA GPUs (such as Pascal) it also switches prefill to the dequantization path, because those GPUs emulate integer dot products; newer GPUs retain their normal integer-dot kernels.

### CPU with AVX2

```bash
./0o-engine-cpu-avx2 \
  -m model.gguf \
  -t 16 \
  --host 0.0.0.0 \
  --port 8080
```

Use the number of physical CPU cores for `-t` as a starting point. On a multi-socket machine, add `--numa-interleave` to use all memory controllers:

```bash
./0o-engine-cpu-avx2 -m model.gguf -t 28 --numa-interleave
```

### Old CPU without AVX2

```bash
./0o-engine-cpu -m model.gguf -t 8
```

This compatibility binary is slower and should only be installed when `0o-engine-cpu-avx2` is incompatible with the processor.

## Convert a Hugging Face model to GGUF

`--hf-gguf` downloads a safetensors repository, converts it, quantizes it as **Q4_K_M**, and exits without starting the server. Both repository IDs and full Hugging Face URLs are accepted:

```bash
./0o-engine-spark --hf-gguf Qwen/Qwen3.5-4B
./0o-engine-spark --hf-gguf https://huggingface.co/Qwen/Qwen3.5-4B
```

Either command creates `Qwen3.5-4B-Q4_K_M.gguf` in the current directory. If that output already exists, the command leaves it untouched and exits successfully. Run the result normally:

```bash
./0o-engine-spark -m Qwen3.5-4B-Q4_K_M.gguf -ngl 999 -fa on --pp-opt
```

DFlash/DFlash2 draft repositories are supported too. Their model card must contain a `base_model` entry; the converter uses that repository's tokenizer and target metadata automatically:

```bash
./0o-engine-spark --hf-gguf https://huggingface.co/incoai/Inkling-2-Mini-DFlash2
# creates Inkling-2-Mini-DFlash2-Q4_K_M.gguf
```

`--hf-gguf-8bit` does the same but quantizes to **Q8_0** and writes `<model>-Q8_0.gguf`. Q8_0 is about twice the size of Q4_K_M and closer to the original weights, which is useful for small models and for DFlash drafts, where draft quality raises acceptance:

```bash
./0o-engine-spark --hf-gguf-8bit https://huggingface.co/incoai/Inkling-2-Mini-DFlash2
# creates Inkling-2-Mini-DFlash2-Q8_0.gguf
```

Checkpoints that already ship 4-bit NVFP4 weights (for example Inkling 2's experts) keep those weights bit-exact: the converter writes them as GGUF NVFP4 and quantization copies NVFP4/MXFP4 tensors instead of requantizing them (`llama-quantize --allow-requantize` still requantizes on request). For Inkling 2 Mini, `--hf-gguf-8bit` therefore gives the original NVFP4 experts with Q8_0 for everything else (~17.6 GB), which measures as indistinguishable from the unquantized checkpoint.

Conversion requires Python 3 with `venv` and `pip`. On first use, missing Python packages are installed into the isolated `~/.cache/0o/hf-gguf/venv` environment rather than into the system Python. The converter source is embedded in the executable. Keep enough free disk space for the source checkpoint, a temporary F16 GGUF, and the final Q4_K_M or Q8_0 file; temporary GGUFs are removed when conversion finishes. Set `HF_TOKEN` or pass `-hft TOKEN` for private/gated repositories. `OO_HF_GGUF_PYTHON` can select a different Python 3 executable.

## Requantize for Project 0o with `--0o-quant`

`--0o-quant FILE.gguf` requantizes a GGUF model for this engine, writes two files in the current directory, and exits without starting the server. `-t N` sets the number of threads.

```bash
./0o-engine-spark --0o-quant Qwen3.8-27B-UD-Q4_K_M.gguf -t 16
# creates Qwen3.8-27B-UD-Q4_K_M-0o.gguf      (careful)
#     and Qwen3.8-27B-UD-Q4_K_M-0o-max.gguf  (fastest)
```

| File | What changes | Use it when |
| --- | --- | --- |
| `<name>-0o.gguf` (careful) | Tensors of 8 bits or more keep that quality: Q8_0 stays Q8_0 and F16/BF16/F32 weights become Q8_0. 5-6 bit tensors (Q5_0, Q5_1, Q5_K, Q6_K) become Q4_K. 4-bit and smaller tensors are copied unchanged. | You want a faster model without a measurable quality loss. |
| `<name>-0o-max.gguf` (fastest) | Every large weight matrix becomes IQ4_XS, the 4-bit type with the fastest decode in this engine, whatever it was before. Small tensors (under about a million weights) and the token embeddings follow the careful rules: they cost almost nothing to read and are sensitive. | You want the most speed and accept a small quality loss. |

Both files keep the tensors that quantization never touches (norms, MoE routers, convolutions, Inkling loop controllers) exactly as they are. Rows whose length is not a multiple of 256 use IQ4_NL instead of Q4_K/IQ4_XS.

Start from a 4-bit file (for example Q4_K_M) to get a 4-bit careful file. Run on a BF16 or F16 model, the careful file is Q8_0 throughout (higher quality, about twice the size), and the max file is the 4-bit one.

Qwen3.8-27B, starting from Unsloth's UD-Q4_K_M, DGX Spark, temperature 0 (decode t/s; quality on wikitext-2, 20 x 2048 tokens, against the source file):

| File | Size | Decode, no draft | With DFlash2 Q4_0 draft (prose / code) | Perplexity | KL divergence |
| --- | --- | --- | --- | --- | --- |
| UD-Q4_K_M (source) | 16.5 GB | 12.8 t/s | - | 6.036 | - |
| `-0o` (careful) | 15.0 GB | 13.8 t/s | 28.7 / 57.5 t/s | 6.029 | 0.029 |
| `-0o-max` | 14.6 GB | 14.9 t/s | 32.9 / 67.6 t/s | 6.099 (+1.1%) | 0.034 |

Qwen3.5-4B Q4_K_M (ggml-org) on a Tesla P100, temperature 0, decode t/s:

| File | Size | `0o-engine-p100` (CUDA) | `0o-engine-vulkan` |
| --- | --- | --- | --- |
| Q4_K_M (source) | 3.0 GB | 60.8 | 53.3 |
| `-0o` (careful) | 3.0 GB | 60.8 | 53.4 |
| `-0o-max` | 2.25 GB | 72.1 (+19%) | 64.3 (+21%) |

That Q4_K_M file has no 5-6 bit tensors (its higher-precision tensors are Q8_0), so its careful file is the same as the source; the careful file helps models that use Q5_K/Q6_K, such as most Q4_K_M files from llama-quantize and Unsloth's UD files.

The same model run twice with different batch sizes gives a KL divergence of 0.005, so the careful file is close to the source while still measurably different; its perplexity does not change. Using IQ4_XS for the careful file's 5-6 bit tensors was faster but raised perplexity by 1.5%, so the careful file uses Q4_K.

The type choice was measured on the GPU builds; CPU builds were not measured. Why IQ4_XS for the max file: single-token decode time of a 17408 x 5120 matrix (microseconds, lower is better; Spark with the GPU idle, P100 without other load):

| Type | Bits/weight | DGX Spark (CUDA) | Tesla P100 (CUDA) | Tesla P100 (Vulkan) |
| --- | --- | --- | --- | --- |
| IQ4_XS | 4.25 | **192** | 164 | **153** |
| Q4_K_M-0o-max | 4.27 | - | - | - |
| Q4_K_M-0o | 4.39 | - | - | - |
| Q4_K | 4.5 | 237 | 165 | 294 |
| Q4_0 | 4.5 | 209 | 176 | 222 |
| Q4_1 | 5.0 | 221 | **159** | 207 |
| IQ4_NL | 4.5 | 210 | 187 | 173 |
| NVFP4 | 4.5 | 197 | 184 | 433 |
| MXFP4 | 4.25 | 202 | 173 | 261 |
| Q8_0 | 8.5 | 417 | 291 | 291 |

Q4_K_M-0o and Q4_K_M-0o-max are the careful and max files converted from Qwen3.8-27B UD-Q4_K_M (4.82 bits per weight on average); their bits per weight are averages over the whole file. They mix several tensor types, so the per-matrix timings do not apply; their end-to-end speed is in the tables above.

IQ4_XS is the smallest of the good 4-bit types and the fastest or within 4% of the fastest on every build; for speculative-decoding verification (2-8 tokens) on the Spark it is within a few percent of the fastest type as well. The Vulkan numbers come from Project 0o's own IQ4_XS shader, used on NVIDIA GPUs for single-token decode (the generic shader took 280 us on the P100 and 242 us on the Spark); AMD and Intel GPUs keep the generic shader.

## OpenAI-compatible API

The server exposes the OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/embeddings`, the Anthropic-compatible `/v1/messages` and `/v1/messages/count_tokens`, plus `/completion`, `/health`, `/metrics`, and the web UI. Anthropic clients (for example Claude Code with `ANTHROPIC_BASE_URL` pointed at the server) and OpenAI clients can use the same server at once. No particular model alias is required by Project 0o; clients can use `0o` as the model name.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "0o",
    "messages": [
      {"role": "user", "content": "Summarize the Titanic in three sentences."}
    ],
    "stream": false
  }'
```

For OpenAI-compatible clients, set the base URL to `http://HOST:8080/v1`. Reasoning is returned through the API's reasoning fields rather than requiring clients to parse `<think>` tags. Laguna models use bundled official chat templates automatically.

Reasoning effort can be chosen per request for models whose chat template has a `reasoning_effort` setting (for example Qwen3.8 and Inkling 2): the OpenAI `reasoning_effort` field and the Anthropic `output_config.effort` field (what Claude Code's `/effort` command and `--effort` option send) both work. The level (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) is mapped to the closest level the model's template knows: Qwen3.8 has `low`, `medium` and `xhigh` (`high` and `max` select `xhigh`), Inkling 2 has all of them. Lower effort means shorter reasoning and faster answers; models without the setting ignore it. An explicit `chat_template_kwargs.reasoning_effort` in the request takes precedence, and a request's effort overrides a `reasoning_effort` set with `--chat-template-kwargs`.

`--reasoning-loop-prevention` guards against a reasoning model getting stuck repeating itself (for example the same sentence over and over with one word changed, which can happen at high reasoning effort on long problems). While the model reasons, the server watches for a 20-token sequence that repeats 16 times within 2,048 tokens. The first time, it adds a short note to the reasoning telling the model it is going in circles and should move on; reasoning then continues normally. If the model loops again, the reasoning is ended and the model writes its final answer from what it has worked out. Only the reasoning is watched, never the answer, and the thresholds were set from recorded reasoning traces so that lists, tables, and repeated code drafts do not trigger it. It can also be set per request with `"reasoning_loop_prevention": true` or `false`, and the server log shows a warning each time it acts.

Streaming requests work behind reverse proxies with idle timeouts (Cloudflare, nginx): if the first token takes longer than 3 seconds, because of a long prompt or a wait for a free slot, the server sends the response headers and an SSE comment (`:`) right away, and repeats the comment every `--sse-ping-interval` seconds (default 30) while nothing else is sent. SSE clients ignore these comments. Errors that occur after the stream has opened arrive as SSE error events.

When several requests run at once, a long prompt no longer stalls the others: prompt processing gets at most half of the GPU time while other requests are generating, is done in small chunks, and shorter prompts go first. `--prefill-share F` sets that share (0.05-1, default 0.5); `--prefill-share 1` processes prompts at full speed regardless of other requests.

## Agent tools

The server can expose built-in tools to the model, and the web UI runs an agentic loop that executes the tool calls the model emits. Enable tools with the `--tools` flag:

```bash
./0o-engine-spark -m model.gguf -ngl 999 --tools all --host 0.0.0.0 --port 8080
```

`--tools all` enables every built-in tool, or enable specific tools by name (`--tools web_search,get_datetime`). Available tools:

- `read_file`, `write_file`, `edit_file` - read, write, and edit local files
- `file_glob_search`, `grep_search` - search local files
- `exec_shell_command` - execute shell commands
- `get_datetime` - get the current date and time
- `web_search` - search the web for up-to-date information (current events, recent news, topics newer than the model's training data)

`web_search` uses DuckDuckGo by default; set `OO_WEB_SEARCH_PROVIDER=bing` to use Bing instead.

In the web UI, the "Add tools" menu (in the chat form) and the Settings > Tools tab let you enable or disable each tool. Disabled tools are never sent to the model and the setting persists in the browser. The UI asks for permission the first time a tool is used (allow, always allow, or deny).

## Speculative decoding

Use `--specdec` to select a draft GGUF:

```bash
./0o-engine-spark \
  -m Ternary-Bonsai-2-27B-Q2_0.gguf \
  --specdec Bonsai-2-27B-DFlash2-Q8_0.gguf \
  -ngl 999 \
  -fa on \
  --pp-opt
```

Project 0o lowercases the draft filename for detection. If it contains `dflash2`, `--specdec` automatically selects `--spec-type draft-dflash`; no separate type flag is needed. An explicit `--spec-type` always wins:

```bash
./0o-engine-spark -m target.gguf \
  --specdec custom-draft.gguf --spec-type draft-dflash
```

If the filename does not identify a supported draft and no type was supplied, startup stops with an error asking for `--spec-type`. This prevents accidentally running a DFlash draft with the wrong algorithm.

Inkling2 targets support DFlash2 through full-state checkpoints. This is correct but currently much slower than ordinary generation (on the DGX Spark about 19 vs 46 t/s with `incoai/Inkling-2-Mini-DFlash2`): every partially accepted draft restores a checkpoint and evaluates the accepted tokens again, and verifying a block costs several times a single token on this MoE. Run Inkling without a draft.

Inkling 2 Mini GGUFs must use the mainline `inkling2_loop` layout: `ggml-org/Inkling-2-Mini-GGUF`, or the files in `Mainline_Support/` of `unsloth/Inkling-2-Mini-GGUF` (rename `.gguf_file` to `.gguf`). The unsloth root files use Unsloth's own layout and do not load.

Inkling's relative-position attention bias runs inside Flash Attention on CUDA and the CPU, so the default `q8_0` cache and long contexts work: a 262k-token slot needs about 4.4 GB of KV cache and a 1.4 GB compute buffer. On Vulkan, Flash Attention turns off for this model automatically and an f16 V cache is used. Recommended DGX Spark setup, four requests with 262k context each:

```bash
# once, with llama-quantize from a source build: Q4_K_M from the ggml-org Q8_0 file,
# with 4-bit expert down projections and Q8_0 loop controllers
llama-quantize --allow-requantize --tensor-type ffn_down_exps=iq4_nl \
  --tensor-type "loop_.*_ctrl_.*=q8_0" Inkling-2-Mini-Q8_0.gguf Inkling-2-Mini-Q4_K_M-0o.gguf Q4_K_M

./0o-engine-spark -m Inkling-2-Mini-Q4_K_M-0o.gguf -ngl 999 -c 1048576 -np 4
```

The expert down projections (1152 wide) cannot use Q4_K, so plain Q4_K_M stores them as Q8_0; IQ4_NL makes the file 15% smaller and decode about 7% faster. Chat output uses Inkling's own parser: reasoning goes to `reasoning_content`, and tool calls are supported.

Useful tuning:

- `--spec-draft-n-max N`: maximum drafted tokens per verification step. DFlash drafts default to 7 (at most the draft's trained block size minus one) while one request is generating and 5 while several are; other draft types default to 3. Setting the flag fixes the length for every case.
- `--spec-draft-n-min N`: minimum draft length.
- `-fa on`: recommended for DFlash2 on Spark and important for hybrid models whose automatic detection can be conservative.
- `--spec-draft-model` and `-md` remain available as the standard equivalents of `--specdec`.

The first token is generated normally; DFlash prompt injection and subsequent
speculative steps begin afterward. This keeps startup behavior correct while
hiding part of the draft setup cost.

The draft only proposes tokens; every token is checked by the target model, so a smaller draft changes speed, not output. A Q4_0 copy of a Q8_0 DFlash2 draft is usually faster:

```bash
llama-quantize --allow-requantize Qwen3.8-27B-DFlash2-Q8_0.gguf Qwen3.8-27B-DFlash2-Q4_0.gguf Q4_0
```

Qwen3.8-27B (Q4_K/IQ4_XS-only file) with its DFlash2 draft on the DGX Spark, temperature 0, one request:

| Setup | Short prompts | Coding tasks (~3k-token prompts) | 42k-token prompt |
| --- | --- | --- | --- |
| No draft | 13.9 t/s | 13.9 t/s | 12.2 t/s |
| Q8_0 draft, 3 tokens per step, before 1.31.0 | 29.9 t/s | 27.3 t/s (one task) | - |
| Q8_0 draft, 5 tokens per step, before 1.31.0 | 33.5 t/s | 36.8 t/s | 21.9 t/s |
| Q4_0 draft, 7 tokens per step (current default) | 36.7 t/s | 43.9 t/s | 28.8 t/s |

Three concurrent requests: 79 t/s in total with the default (7 tokens per step gave 72).

Verification batches of 2-8 tokens use dedicated CUDA paths: with the default `q8_0` KV cache, Flash Attention reads the cache directly instead of converting the whole cache to f16 on every step (about 3x faster attention at 40k+ tokens of context), IQ4_XS weights have their own multi-token kernel on Blackwell, and the DFlash2 candidate selection uses a top-k kernel instead of sorting the whole vocabulary.

Speculative decoding needs a GPU on which checking several tokens costs about as much as one. The DGX Spark is such a GPU; the Tesla P100 is not (it has no hardware integer dot product), so run models there without a draft (see [Ternary Bonsai 2.5](#ternary-bonsai-25-and-ptq1_0)).

## Prompt-processing optimization

### `--pp-opt`

Enables platform-aware prefill optimizations:

- **P100:** keeps the dequantize + cuBLAS FP16 prefill path and increases default batch sizes.
- **Spark:** keeps hardware integer-dot kernels and increases default batch sizes.
- **Vulkan:** increases default batch sizes. On pre-Turing NVIDIA GPUs it also avoids driver-emulated integer-dot matrix multiplication and uses the faster dequantization path; other GPUs keep their normal kernels.

```bash
./0o-engine-p100 -m model.gguf -ngl 999 --pp-opt
./0o-engine-spark -m model.gguf -ngl 999 -fa on --pp-opt
```

The defaults only change `-b` and `-ub` when they were not explicitly set. You can still tune them yourself, for example `-b 4096 -ub 4096`.

### `--pp-opt-4bit`

Includes `--pp-opt` and changes both KV-cache sides from the default `q8_0` to `q4_0`:

```bash
./0o-engine-spark -m model.gguf -ngl 999 -fa on --pp-opt-4bit
```

This reduces KV memory and decode bandwidth but can reduce output quality. Validate it on your model and workload. Explicit `-ctk` and `-ctv` selections override the 4-bit defaults. A 4-bit K cache can break models whose keys have large outliers (see the measurements under `--memory-saver-4bit`); `--memory-saver-4bit` is the safer way to save memory.

## Custom 4-bit decode kernels

Project 0o has its own CUDA kernels for single-token decode of 4-bit weights (Q4_K, Q4_0, Q4_1, IQ4_NL, IQ4_XS, MXFP4 and NVFP4) and of Q5_K and Q6_K: plain matrix-vector products, fused gate/up products, and MoE expert matrix multiplication. They use the same integer arithmetic as the default kernels and differ only in the order floating-point partial sums are added, so greedy output can occasionally pick a different token.

They are used automatically, per GPU generation, only for the types where they measured faster than the default kernels on that hardware; everything else keeps the default kernels:

| GPU generation | Custom kernels used for |
| --- | --- |
| Pascal (e.g. Tesla P100) | Q4_K, MXFP4, IQ4_XS, NVFP4 |
| Blackwell (e.g. DGX Spark) | Q4_K, Q4_0, Q6_K |
| others | none (not measured yet) |

`--custom-Q4-kernels` uses them for every supported type on any NVIDIA GPU (for testing), `--no-custom-Q4-kernels` never uses them. Prefill and non-CUDA backends always use the default implementations.

On Vulkan, NVIDIA GPUs use Project 0o's own IQ4_XS shader for single-token decode (Tesla P100 1.8x and DGX Spark 1.15x faster than the generic shader; `GGML_VK_IQ4XS_0O=0` turns it off, `=1` forces it on other GPUs).

Batches of 2-8 tokens (speculative-decoding verification) have separate kernels for Q4_K and IQ4_XS. On Blackwell IQ4_XS uses them automatically (27B-model matrices 3-17% faster than the default); Q4_K keeps the default, which measured faster. `GGML_CUDA_CUSTOM_NC_KERNELS=1` forces them for both types, `=0` disables them, and `--no-custom-Q4-kernels` turns them off too.

Decode speed, default -> custom kernels:

| GPU | Model | Decode t/s |
| --- | --- | --- |
| Tesla P100 | Qwen3.5-4B MXFP4 | 55.9 -> 63.8 (+14%) |
| Tesla P100 | Llama-3.1-8B MXFP4 | 42.7 -> 51.9 (+22%) |
| Tesla P100 | Qwen3.5-4B IQ4_XS | 55.3 -> 62.6 (+13%) |
| Tesla P100 | Llama-3.1-8B IQ4_XS | 45.4 -> 53.2 (+17%) |
| Tesla P100 | Qwen3.5-4B Q4_K_M | 51.9 -> 56.7 (+9%) |
| Tesla P100 | Llama-3.1-8B Q4_K_M | 39.3 -> 48.5 (+23%) |
| Tesla P100 | Qwen3.5-4B NVFP4 | 54.6 -> 57.5 (+5%) |
| Tesla P100 | Llama-3.1-8B NVFP4 | 43.2 -> 47.4 (+10%) |
| DGX Spark | Ornith 1.5 35B MoE Q4_K_M | 79.9 -> 82.1 (+2.7%) |
| DGX Spark | Inkling 2 Mini Q4_K_M (MoE) | 39.5 -> 40.1 (+1.5%) |
| DGX Spark | Qwen3.8-27B UD-Q4_K_M | 12.7 -> 12.8 (+0.7%) |
| DGX Spark | Qwen3.8-27B UD-Q4_K_M, + Q6_K kernel | 12.76 -> 12.87 (+0.9%) |

On the DGX Spark the Q4_0 kernel is 7.6% faster per call on a 4096x14336 matrix, and the Q6_K kernel 11-14% on 27B-model matrices (output head 248320x5120: 5.17 -> 4.64 ms). The Q5_K kernel is 6-15% faster on the same matrices in isolation but not faster inside a model, so it is only used with `--custom-Q4-kernels`. The gain depends on how much of a model uses the type: Qwen3.8-27B UD-Q4_K_M, for example, is only about a quarter Q4_K.

## KV cache defaults

Project 0o defaults both K and V caches to `q8_0`; no flag is required. Override them when needed:

```bash
./0o-engine-vulkan -m model.gguf -ngl 999 -ctk q8_0 -ctv q8_0
```

Use `--memory-saver-4bit` to save memory, or `--pp-opt-4bit` for the simpler 4-bit configuration.

### `--memory-saver-4bit`

Uses less memory without slowing decode:

- the V cache is stored as `q4_0`; the K cache stays `q8_0`,
- at most 8 context checkpoints per slot instead of 32 (hybrid models such as Qwen3.5/3.8 save their recurrent state in each checkpoint, about 150 MB for a 27B model),
- a 2048 MiB RAM prompt cache instead of 8192 MiB.

```bash
./0o-engine-spark -m model.gguf -ngl 999 -fa on --memory-saver-4bit
```

Each of the three only applies when the matching option (`-ctv`, `--ctx-checkpoints`, `--cache-ram`) was not given. The KV cache is about 24% smaller. Fewer checkpoints and a smaller RAM cache mean long conversations are re-read from an older point more often (more prefill, never slower decode); with `--cache-disk`, entries that leave the RAM cache move to disk.

K stays at 8 bits because a 4-bit K cache breaks some models. KL divergence against an f16 cache (wikitext-2, 20 x 2048 tokens; lower is better):

| KV cache (K / V) | qwen3-0.6B (all attention layers) | Qwen3.5-4B (hybrid) |
| --- | --- | --- |
| f16, different batch size (noise floor) | 0.0014 | 0.0046 |
| q8_0 / q8_0 (default) | 0.0026 | 0.0033 |
| q8_0 / q4_0 (`--memory-saver-4bit`) | 0.0105 (PPL +0.2%) | 0.0057 |
| q4_0 / q4_0 (`--pp-opt-4bit`) | 1.35 (PPL 17.3 -> 50.4) | 0.0114 |

With CUDA, attention reads the q4_0 V cache directly in both single-token decode and speculative verification; on the DGX Spark that attention is about 10% faster than with a q8_0 V cache.

## Ternary Bonsai 2.5 and PTQ1_0

Project 0o supports PrismML's group-128 ternary `PTQ1_0` format (GGML tensor type 143, 1.75 bits per weight) on DGX Spark, P100, generic Vulkan, and both x86-64 CPU builds. Use the publisher's pre-packed GGUF, which contains the Hadamard metadata Bonsai needs, or convert their Q2_0/BF16 release with `--bonsai-quant` (below).

- **P100 (CUDA):** a dedicated decode kernel for GPUs without DP4A, and the 1024-wide Hadamard rotation runs as a fast transform; prompt processing uses dequantize + cuBLAS.
- **DGX Spark:** CUDA MMVQ decode and MMQ prompt processing.
- **Vulkan:** a dedicated PTQ1_0 matrix-vector shader plus batched matmul and dequant kernels.
- **CPU:** the reference CPU dot product.

```bash
./0o-engine-spark \
  -m Ternary-Bonsai-2.5-27B-PTQ1_0.gguf \
  -ngl 999 \
  -fa on \
  --pp-opt \
  --min-p 0 \
  --host 0.0.0.0 \
  --port 8080
```

On a 16 GB Tesla P100, run it without a draft model:

```bash
./0o-engine-p100 \
  -m Ternary-Bonsai-2.5-27B-PTQ1_0.gguf \
  -ngl 999 --pp-opt -c 131072 -np 1 --min-p 0 \
  --host 0.0.0.0 --port 446
```

Measured decode / prompt-processing speed without speculative decoding:

| Hardware | Build | Decode | Prefill |
| --- | --- | --- | --- |
| Tesla P100 16 GB | `0o-engine-p100` (CUDA) | 23 t/s | 204 t/s |
| Tesla P100 16 GB | `0o-engine-vulkan` | 10.5 t/s | 85 t/s |
| DGX Spark | `0o-engine-spark` | 33 t/s | 842 t/s |

On the P100, run Bonsai without a draft. A DFlash2 draft makes it about three times slower (7.6 t/s with the Q4_0 draft and 7 draft tokens, 22.5 t/s without). The P100 has no hardware integer dot product, so its quantized matrix products are limited by arithmetic, not memory bandwidth: checking 8 drafted tokens costs 8.4 times one token (2 tokens already cost 2.4 times), while on the DGX Spark 8 tokens cost about the same as one. Speculative decoding only pays off on GPUs where verification is close to free. This applies to other quantized models on Pascal GPUs too.

Only 16 of the 64 layers keep a KV cache, so context is cheap: about 1.2 GB per 32k tokens with the default q8_0 cache. On a 16 GB P100 (peak memory after a request, `-b 512 -ub 512`): no draft 6.3 GB at 8k and 10.9 GB at 128k, so 128k is comfortable and about 192k fits; with a Q4_K_M draft 13.2 GB at 128k; with a Q8_0 draft 14.1 GB at 128k; with a BF16 draft 13.1 GB at 64k. The model's maximum context is 262144.

### Convert to PTQ1_0 with `--bonsai-quant`

`--bonsai-quant FILE.gguf` converts a GGUF model to PTQ1_0, writes `<name>-PTQ1_0.gguf` in the current directory, and exits without starting the server. `-t N` sets the number of threads.

```bash
./0o-engine-cpu-avx2 --bonsai-quant Ternary-Bonsai-2.5-27B-Q2_0.gguf -t 16
```

Ternary-trained checkpoints convert exactly: PrismML's Q2_0 release stores only the values -1, 0, and 1 with one scale per 128 weights, so the result is byte-for-byte identical to their PTQ1_0 file. Their `prism.hadamard` metadata is copied, tensors that are F32 in the source stay F32, and the token embeddings and output head are PTQ1_0. Converting the 27B model takes about 35 seconds and about 18 GB of RAM. Any other model also converts, but rounding every weight to -1, 0, or 1 without ternary training loses most of its quality; the tool prints a warning when the input has no `prism.hadamard` metadata.

`PQ2_0` remains unsupported.

## Prompt cache

### RAM cache

```bash
./0o-engine-vulkan -m model.gguf -ngl 999 --cache-ram 4096
```

`--cache-ram N` sets the RAM prompt-cache budget in MiB. `0` disables it and `-1` means no fixed limit.

### Disk cache

```bash
./0o-engine-vulkan \
  -m model.gguf \
  -ngl 999 \
  --cache-disk
```

RAM-cache evictions spill to disk asynchronously, and later requests with the same model and token prefix can restore them, including the context checkpoints that hybrid and sliding-window models need to reuse a partial prefix. Prompts too large for the RAM tier go straight to disk. This is useful for many concurrent conversations, repeated agent sessions, and long shared prompts.

By default the disk cache lasts for one server run. Each server process uses its own `run-<pid>` directory inside the cache directory and deletes it on Ctrl+C or SIGTERM. At startup, leftovers from earlier runs (for example after a crash) are removed before the new cache is created; directories owned by other running servers are left alone.

To keep the cache across restarts, add `--keep-cache`:

```bash
./0o-engine-spark -m model.gguf -ngl 999 --keep-cache --cache-ttl 48 --cache-size 50
```

On Ctrl+C or SIGTERM, every slot's current conversation and the whole RAM cache are written to the disk cache (in `keep/` inside the cache directory), and the next `--keep-cache` start reuses them, so a long agent session continues without reprocessing its prompt. At startup, a kept cache made for a different model (path, file size, or modification time), different KV-cache types, or a different draft model is deleted, and entries not used within the TTL are dropped. Starting with the disk cache but without `--keep-cache` deletes the kept cache. Only one server can own the kept cache; a second server with `--keep-cache` on the same directory falls back to a per-run directory.

Options:

- `--keep-cache`: keep the disk cache after the server stops and reuse it on the next start (see above).
- `--cache-ttl H`: entries expire after H hours without use (fractions allowed). `0` means entries never expire: without `--keep-cache` the cache then lasts until the server stops, with it until the cache is deleted for a model or configuration change. Without this option the TTL adapts from 30 minutes under heavy load to 24 hours when idle.
- `--cache-size P`: cache budget as a percentage (1-100) of the free space on the cache filesystem, counting the cache's own files as free. The default is 80.
- `--cache-disk-gb N`: explicit cache cap in GiB instead of a percentage.
- `--cache-disk-dir DIR`: cache location. The default is `$OO_WORKSPACE/prompt-cache`, or `~/.cache/0o/prompt-cache` when `OO_WORKSPACE` is unset.
- `--cache-ram N`: front-end RAM tier. Disk mode automatically supplies a small RAM tier if it was disabled.
- `OO_DISK_CACHE_TTL_S`: optional fixed TTL in seconds (`--cache-ttl` takes precedence).

`--keep-cache`, `--cache-ttl`, and `--cache-size` turn on `--cache-disk` by themselves.

Old entries expire and least-recently-used entries are removed under storage pressure. `/health` exposes cache entries, bytes, budget, hits, misses, hit rate, TTL, and KV-pool usage for monitoring; hits and misses count disk lookups made after a RAM-cache miss during the current run. The web UI shows the same information under Settings > Server Health, refreshed every 5 seconds.

## MoE optimizations

These flags apply to Mixture-of-Experts models. They do not make dense models faster.

### `--lossy`

Routes to 60% of the model's usual experts per token and renormalizes the router weights:

```bash
./0o-engine-vulkan -m moe-model.gguf -ngl 999 --lossy
```

This is lossy and opt-in. Test response quality before deploying it. On dense models it only prints a warning and runs normally.

### `--expert-opt N`

Optimizes expert usage to N% of the usual routed experts, rounded up and clamped to at least two experts:

```bash
./0o-engine-vulkan -m moe-model.gguf -ngl 999 --expert-opt 75
```

`N` must be between 1 and 99. Higher values are generally safer for quality; lower values reduce more expert work.

### `--colibri-opt`

Streams MoE expert weights from the mmap'd GGUF instead of keeping all experts resident:

```bash
./0o-engine-vulkan -m large-moe.gguf -ngl 999 --colibri-opt
```

This is intended for models that do not fit comfortably in memory. Experts are paged in on demand, frequently used experts become hot, and cold pages can be evicted. Workspace files are capped at 80% of available storage. Colibri forces mmap on, mlock off, warmup off, and disables repacking so expert pages remain evictable. With GPU offload, non-expert tensors run on the GPU while experts remain on CPU.

It is usually slower when the whole model already fits in RAM, so do not enable it unconditionally.

### `--expert-cache` and `--expert-cache-gb N`

Adds a RAM hot/cold expert arena:

```bash
./0o-engine-cpu-avx2 -m moe-model.gguf --expert-cache --expert-cache-gb 8
```

Frequently used experts are copied into a compact arena; cold experts remain mmap'd. This is for memory-constrained systems and can be slower than ordinary inference when RAM is plentiful.

## Scheduling and concurrency

Set total context and slot count explicitly:

```bash
./0o-engine-vulkan -m model.gguf -ngl 999 \
  -c 262144 -np 32 --kv-unified
```

Enable the scheduler when admission control and preemption are needed:

```bash
./0o-engine-vulkan -m model.gguf -ngl 999 \
  -c 262144 -np 32 --kv-unified --scheduler
```

With unified KV, the scheduler defers work until the shared pool can satisfy the request. Under pressure it preempts the running request that would lose the least work (the fewest prompt and generated tokens so far) and restarts it from its original prompt. Partial output from a preempted request is discarded, so streaming clients can observe a restart. The scheduler also overlaps part of response processing with GPU compute.

## CPU and NUMA tuning

```bash
./0o-engine-cpu-avx2 -m model.gguf -t 28 --numa-interleave
```

- Start with physical cores rather than hardware-thread count.
- `--numa-interleave` distributes allocations across NUMA nodes and is useful on dual-socket servers.
- Prefer the AVX2 binary whenever the CPU supports it.
- The compatibility CPU binary has AVX but no AVX2/FMA/F16C/BMI2 and is strictly a fallback.

## Monitoring

- `http://HOST:8080/health`: readiness, uptime, average decode and prefill speed since startup, KV usage, and disk-cache statistics (also shown in the web UI under Settings > Server Health). The speed averages are token-weighted over finished requests; prefill counts only computed prompt tokens, not cache reuse.
- `http://HOST:8080/metrics`: server and generation metrics.
- `http://HOST:8080`: web UI.

## Building from source

The build script is `packaging/build.sh` in the source tree. It builds into `0o.cpp-built/` next to the source checkout (override with `OO_OUT`):

```bash
packaging/build.sh cpu      # last-resort non-AVX2 CPU binary
packaging/build.sh avx2     # recommended CPU binary
packaging/build.sh p100     # P100 CUDA 12 binary
packaging/build.sh vulkan   # generic Vulkan launcher
packaging/build.sh spark    # native CUDA build on a DGX Spark over ssh
packaging/build.sh all      # CPU, AVX2, generic Vulkan, and P100
```

Requirements: cmake, gcc/g++, and binutils for every target. The Vulkan build needs the Vulkan SDK 1.4.350.1 (`OO_VULKAN_SDK`, default `third_party/1.4.350.1/x86_64` next to the checkout). The P100 build needs CUDA 12.x `nvcc` and `nvprune` (`OO_CUDA12_NVCC`) plus a host compiler CUDA 12 accepts (`OO_CUDA12_HOST_CXX`, default `g++-12`); CUDA 13 cannot target Pascal. The Spark build needs ssh and rsync access to the Spark (`OO_SPARK_HOST`). The launcher sources are in `packaging/launcher/`.

After a full iteration, stage the binaries and archives with:

```bash
packaging/build.sh stage VERSION
```

Packages are written under `OO_STAGE_DIR/VERSION/` (default `stage/VERSION/` next to the checkout) with dots removed from binary suffixes. There is no specialized PRO 6000 build; use `0o-engine-vulkan` on that GPU.
