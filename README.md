# aitop

A btop for local AI models on Apple Silicon: tokens per second, context, KV cache,
memory broken down by use, per-process GPU and power. One small binary, no sudo.

```sh
cargo install --git https://github.com/TinyWorkshopDesign/aitop
aitop                    # live screen (q quits, p pauses)
aitop --once 130x46      # print one screen and exit
aitop --json             # one snapshot as JSON, for scripts
aitop --menubar          # icon in the menu bar
```

The menu bar icon shows `64 t/s` while a model writes, `read 36%` while it reads a prompt and
`stall 33s` when tokens stop. Its menu has the details, opens the full screen and can start the
icon at login.

It is read-only: it never contacts the servers, never changes them, and does not sit in the
request path.

## Where the data comes from

| Data | Source |
| --- | --- |
| Tokens/s, prefill, context, cache, stalls | the server's log, found through its stdout/stderr |
| Weights, KV and buffers | the memory plan ds4 logs at startup |
| Per-process GPU | IOKit, averaged over 8 seconds |
| CPU, RAM, clocks, watts, temperatures | [macmon](https://github.com/vladkens/macmon), used as a library |
| Model names | optional `~/MLX/models.conf` (or `AITOP_MODELS_CONF`), matched by port |

Only numbers and states are read from the logs, never prompts or answers.

The server's output must be redirected to a file, otherwise there is no log to read and
aitop shows only CPU, GPU and memory.

## Engines

- **ds4-server (DwarfStar)**, with DeepSeek, Qwen and Mistral, and **mlx_vlm.server**: everything.
- **llama-server, mlx_lm, Ollama, vLLM**: CPU, GPU and memory only.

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

[MIT](LICENSE)
