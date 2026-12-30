# aitop

A btop for local AI models on Apple Silicon: tokens per second, context, KV cache,
memory broken down by use, per-process GPU and power. One small binary, no sudo.

![aitop while a model writes: tokens per second, context, KV cache, memory, GPU, power and latest requests](docs/screen.png)

*A real run on an M5 Max with 128 GB. Other apps are left out of the process table in this picture.*

## Install

Ready-made, for Apple Silicon:

```sh
curl -L https://github.com/TinyWorkshopDesign/aitop/releases/latest/download/aitop-macos-arm64.tar.gz | tar xz
./aitop                  # move it to a folder in your PATH to run it from anywhere
```

It is not notarized by Apple: if you download it with a browser, macOS blocks it until you run
`xattr -d com.apple.quarantine aitop`. Or build it yourself, with Rust:

```sh
cargo install --git https://github.com/TinyWorkshopDesign/aitop
```

## Use

```sh
aitop                    # live screen (q quits, p pauses, t changes theme)
aitop --once 130x46      # print one screen and exit
aitop --json             # one snapshot as JSON, for scripts
aitop --menubar          # icon in the menu bar
```

The themes are steel (the default), green, amber and mono. Each has shades for dark and for light terminals, chosen by itself. Yellow and red always mean a problem. aitop remembers the one chosen with `t`; `--theme NAME` sets it for one run.

The menu bar icon shows `64 t/s` while a model writes, `read 36%` while it reads a prompt and
`stall 33s` when tokens stop. Its menu has the details, opens the full screen and can start the
icon at login. macOS keeps it running: it does not close with the terminal and comes back after a
crash. After an update, choose Quit aitop and run `aitop --menubar` again. "Terminal App" chooses the terminal: Terminal, Ghostty, iTerm, WezTerm, kitty or Alacritty.

<img src="docs/menubar.png" width="359" alt="The menu of the menu bar icon: speed, context, GPU and memory">

It is read-only: it never changes the servers and does not sit in the request path. It reads their
logs and, for llama.cpp only, asks the local server for `GET /slots`.

## Where the data comes from

| Data | Source |
| --- | --- |
| Tokens/s, prefill, context, cache, stalls | ds4 and mlx_vlm: the server's log, found through its stdout/stderr. llama.cpp: `GET /slots` |
| Weights, KV and buffers | ds4: the memory plan it logs at startup. llama.cpp: model file size and process memory |
| Per-process GPU | IOKit, averaged over 8 seconds |
| CPU, RAM, clocks, watts, temperatures | [macmon](https://github.com/vladkens/macmon), used as a library |
| Model names | optional `~/MLX/models.conf` (or `AITOP_MODELS_CONF`), matched by port |

Only numbers and states are kept, never prompts or answers.

The output of ds4-server and mlx_vlm.server must be redirected to a file, otherwise there is no log
to read and aitop shows only CPU, GPU and memory. llama-server needs no log.

## Engines

- **ds4-server (DwarfStar)**, with DeepSeek, Qwen and Mistral, and **mlx_vlm.server**: everything.
- **llama-server (llama.cpp)**: everything, with the limits below.
- **mlx_lm, Ollama, vLLM**: CPU, GPU and memory only.

### llama.cpp

- `/slots` is on by default. With `--no-slots`, or an API key that is not on the command line
  (`--api-key`), aitop shows only CPU, GPU and memory.
- There is no history to read: requests and totals count from when aitop started.
- `/slots` is a live reading, taken at each refresh. Very short requests can be missed or have no
  speed (`-`), and a request followed at once by another can lose its last tokens.
- aitop asks only while the server is working, so `--sleep-idle-seconds` still works.

## Reading some of the values

- **stall**: generation seconds in which the server produced no tokens. Excluded from `gen/s`.
- **RAM priv.**: the process's private memory. It does not include the weights, which are a mapped file.
- **cancelled**: a request that left the log without a result, usually closed by the client.

## Model names

`models.conf` has one model per line; aitop reads the first field (the name) and the third
(the port):

```
my-model|ds4|8101|
```

## License

[MITNC-1.0](LICENSE)
