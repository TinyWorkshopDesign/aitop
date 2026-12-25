# aitop

Un btop per i modelli AI locali su Apple Silicon: token al secondo, contesto, cache KV,
memoria divisa per uso, GPU per processo, consumi. Un solo binario, senza sudo.

```sh
cargo install --path .   # installa in ~/.cargo/bin
aitop                    # schermata live (q esce, p mette in pausa)
aitop --once 130x46      # stampa una schermata ed esce
aitop --json             # fotografia in JSON, per script
```

È in sola lettura: non contatta i server, non li modifica e non sta nel percorso delle richieste.

## Da dove arrivano i dati

| Dato | Fonte |
| --- | --- |
| Token/s, prefill, contesto, cache, stalli | log del server, trovato dal suo stdout/stderr |
| Pesi, KV e buffer | piano di memoria che ds4 scrive nel log all'avvio |
| GPU per processo | IOKit, media su 8 secondi |
| CPU, RAM, frequenze, watt, temperature | [macmon](https://github.com/vladkens/macmon) come libreria |
| Nomi dei modelli | `~/MLX/models.conf` (o `AITOP_MODELS_CONF`), in base alla porta |

Dal log si leggono solo numeri e stati, mai prompt o risposte.

## Motori

- **ds4-server (DwarfStar)**, con DeepSeek, Qwen e Mistral, e **mlx_vlm.server**: tutti i dati.
- **llama-server, mlx_lm, Ollama, vLLM**: solo CPU, GPU e memoria.

## Come leggere alcuni valori

- **stallo**: secondi di generazione in cui il server non ha prodotto token. Sono esclusi da `gen/s`.
- **RAM priv.**: memoria privata del processo. Non comprende i pesi, che sono un file mappato.
- **interrotta**: richiesta sparita dal log senza esito, di solito chiusa dal client.

## Licenza

[MIT](LICENSE)
