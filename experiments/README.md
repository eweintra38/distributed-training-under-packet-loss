# Experiments

All training runs of the thesis use the packet-loss simulator in Megatron-LM, in `megatron/` of this
repository (commit `ea9b0c3` of
[eweintra38/Megatron-LM-PacketLoss](https://github.com/eweintra38/Megatron-LM-PacketLoss)).
The simulator, its settings and its measurements are documented in `megatron/PACKET_LOSS.md`.

The thesis reports the main experiments. All experiments, with every table and figure, are in the
supplement [`additional-results.pdf`](additional-results.pdf) (source: `additional-results.tex`).

## Results of all runs

`experiments.csv` has one row per run (147 runs).

| Columns | Meaning |
|---|---|
| `group`, `name`, `run_type`, `model`, `tokens_B`, `iterations` | Experiment group, run name, run type (see the tables below), model size, training tokens in billions, iterations |
| `p_g`, `p_theta` | Loss rate of gradient pieces and of parameter broadcasts |
| `repeat`, `model_seed`, `drop_seed` | Repeat number and its seeds |
| `status`, `hours`, `ms_per_it` | Run status, duration, time per iteration |
| `val_loss`, `val_ppl` | Final validation loss and perplexity |
| `piqa`, `hellaswag`, `lambada_acc`, `lambada_ppl`, `arc_easy`, `arc_challenge`, `sciq`, `winogrande` | Zero-shot benchmarks on the final checkpoint |
| `late_age`, `late_owner_copy`, `late_pair_drift`, `late_var_factor` | Measured staleness age, owner-copy error, pair drift (both in units of the mean squared update) and variance factor, over the last 50% of training |

## Running one experiment

Each run is one call of `examples/llama/pretrain_llama.sh` in `megatron/`, configured through
environment variables. Repeat 1 of the main model at loss rates 0.4 and 0.4:

```bash
HL_NUM_NODES=1 HL_DP=8 HL_TP=1 HL_PP=1 HL_LLAMA_VER=2 HL_LLAMA_MODEL_SIZE=7 \
HL_DATA_DIR_ROOT=/path/to/red_pajama \
HL_TOKENIZER_MODEL=/path/to/tokenizer.model \
HL_NUM_LAYERS=12 HL_HIDDEN_SIZE=768 HL_NUM_HEADS=12 HL_NUM_QUERY_GROUPS=12 \
HL_FFN_HIDDEN_SIZE=2048 HL_SEQ_LEN=1024 HL_GBS=256 HL_MICRO_BATCH=8 \
HL_TRAIN_ITERS=10000 HL_LR=6e-4 HL_MIN_LR=6e-5 HL_LR_WARMUP_ITERS=200 \
HL_SEED=1235 EW_DROP_SEED=1 EW_DROP_LOG_INTERVAL=100 \
EW_PACKET_LOSS_PROB_GRAD=0.4 EW_PACKET_LOSS_PROB_PARAM=0.4 \
examples/llama/pretrain_llama.sh
```

## Measurements

With `EW_DROP_LOG_INTERVAL=100`, global rank 0 appends one JSON record per 100 iterations to
`drop_metrics.jsonl` in the output directory, or to the file given by `EW_DROP_LOG_FILE`. Each
record holds the mean staleness age (`mean_age`), the staleness error (`stale_err`), the squared
update (`update_sq`), the pair drift (`pair_drift`), the survivor count and its inverse (`mean_S`,
`mean_inv_S`), and the realized loss rates (`param_loss_rate`, `grad_loss_rate`).

`tools/packet_loss_summary.py` turns the logs of the repeats of a setting into the early-window and
late-window values reported in the thesis, normalized by the mean squared update. Its defaults,
`--early 0.1` and `--late 0.5`, are the windows of the thesis:

```bash
python tools/packet_loss_summary.py \
    run1/drop_metrics.jsonl run2/drop_metrics.jsonl run3/drop_metrics.jsonl
```

## Evaluation

The benchmarks are computed on the final checkpoint. The converter of the base release turns it into
a Hugging Face checkpoint, and lm-evaluation-harness 0.4.13 evaluates it zero-shot on the host CPU in
float32:

```bash
python tools/checkpoint/convert_mlm_to_hf_checkpoint.py \
    --ckpt-dir-name iter_0010000 --source-model-type llama2 \
    --target-params-dtype bf16 --load-path run1/checkpoints --save-path run1/hf
python -m lm_eval --model hf --model_args pretrained=run1/hf,dtype=float32 \
    --tasks piqa,hellaswag,lambada_openai,arc_easy,arc_challenge,sciq,winogrande \
    --num_fewshot 0 --device cpu --batch_size 32 --seed 1234 --output_path run1/lmeval
```

The reported measures are the accuracy on PIQA, ARC-Easy, ARC-Challenge, SciQ and WinoGrande, the
length-normalized accuracy (`acc_norm`) on HellaSwag, and the accuracy and perplexity on LAMBADA
(OpenAI version). The same pipeline reproduces the published scores of GPT-2 small (PIQA 62.9%,
HellaSwag 31.1%, LAMBADA 32.6% at perplexity 40.1). A converted checkpoint gives the same validation
loss as Megatron-LM within the sampling error.

## Software environment

- Intel Gaudi software 1.24.1 (PyTorch 2.10) in lazy mode. The 1.21.0-based code runs unchanged
  after building its dataset helper for Python 3.12:
  `make -C megatron/core/datasets LIBEXT=$(python3-config --extension-suffix)`
- Data: RedPajama-Data-1T, tokenized with the LLaMA SentencePiece tokenizer. The document order is
  shuffled once by permuting the index file of the tokenized corpus (seed 1234), before the default
  969/30/1 split into training, validation and test sets.
- The token file is memory-mapped with a random-access hint (`madvise(MADV_RANDOM)`) to avoid
  read-ahead on network storage. This changes only the input speed.
- Compute: the 33 runs of the main grid took about 48 node-hours. All 147 runs took about 1,070
  node-hours (8,580 accelerator-hours), of which the 15 runs of the 1.16B model took 750 node-hours.
  One node has eight Gaudi 3 accelerators.

## Cost of the simulation

The column `ms_per_it` of `experiments.csv` gives the time per iteration. On eight workers,
simulating losses at rates 0.4 and 0.4 lengthens an iteration by about 2% compared with the same
code without loss (308 against 302 ms for the 134M model, 587 against 573 ms for the 374M model,
means over three repeats). The simulator costs more with more workers: 48% to 83% for the 134M model
on 16 to 64 workers, and 142% for the 1.16B model on 32 workers. This is the cost of the simulation,
not of a lossy transport.

## Settings of the main grid

| Setting | Variables | 134M model | 374M model |
|---|---|---|---|
| Loss rates | `EW_PACKET_LOSS_PROB_GRAD`, `EW_PACKET_LOSS_PROB_PARAM` | 0 to 0.4 | 0 or 0.4 |
| Model seed of repeat r | `HL_SEED` | 1234 + r | 1234 + r |
| Drop seed of repeat r | `EW_DROP_SEED` | r | r |
| Base preset | `HL_LLAMA_VER`, `HL_LLAMA_MODEL_SIZE` | 2, 7 | 2, 7 |
| Layers | `HL_NUM_LAYERS` | 12 | 24 |
| Hidden size | `HL_HIDDEN_SIZE` | 768 | 1024 |
| Attention heads | `HL_NUM_HEADS`, `HL_NUM_QUERY_GROUPS` | 12 | 16 |
| Feed-forward size | `HL_FFN_HIDDEN_SIZE` | 2048 | 2816 |
| Sequence length | `HL_SEQ_LEN` | 1024 | 1024 |
| Global batch, micro-batch | `HL_GBS`, `HL_MICRO_BATCH` | 256, 8 | 256, 8 |
| Iterations | `HL_TRAIN_ITERS` | 10000 | 20000 |
| Peak, minimum learning rate | `HL_LR`, `HL_MIN_LR` | 6e-4, 6e-5 | 3e-4, 3e-5 |
| Warmup iterations | `HL_LR_WARMUP_ITERS` | 200 | 400 |
| Nodes, DP, TP, PP | `HL_NUM_NODES`, `HL_DP`, `HL_TP`, `HL_PP` | 1, 8, 1, 1 | 1, 8, 1, 1 |
| Validation interval, batches | `HL_EVAL_INTERVAL`, `HL_EVAL_ITERS` | 1000, 100 | 1000, 100 |
| Measurement interval | `EW_DROP_LOG_INTERVAL` | 100 | 100 |

## Additional run types

Changes relative to the main grid. A run is named by its type, loss rates and repeat, for example
`mainlong_g0.4_t0.4_r1`.

| Run type | Model | Iterations (tokens) | Changes |
|---|---|---|---|
| `mainlong` | 134M | 40,000 (10.5B) | `HL_TRAIN_ITERS`. The cosine decay spans the longer schedule. Validation every 2,000 iterations |
| `mainxl` | 134M | 100,000 (26.2B) | As `mainlong`. Validation every 5,000 iterations |
| `large75` | 374M | 28,610 (7.5B) | As `mainlong`. Validation every 2,000 iterations and at the end |
| `main16`, `main32`, `main64` | 134M | 10,000 (2.6B) | 16, 32, 64 workers on 2, 4, 8 nodes (`HL_NUM_NODES`, `HL_DP`). Micro-batch 8, 8, 4 with 2, 1, 1 accumulation steps |
| `main_gbs160`, `main_gbs208` | 134M | 10,000 (1.6B, 2.1B) | `HL_GBS` 160, 208. `HL_MICRO_BATCH` 4, 2 (5 and 13 accumulation steps) |
| `main_ge`, `main_geb10`, `main_geb50` | 134M | 10,000 (2.6B) | `HL_DROP_MODEL=ge`. `EW_GE_P`, `EW_GE_R`, `EW_GE_PG`, `EW_GE_PB` (good to bad, bad to good, loss in good, loss in bad) = (0.01, 0.10, 0.01, 0.70), (0.06, 0.10, 0.10, 0.90), (0.012, 0.02, 0.10, 0.90) |
| `main_fp32` | 134M | 10,000 (2.6B) | Without `--bf16` (fp32 parameters and copies). Eager mode (`HL_USE_LAZY_MODE=0`), because the first graph execution of the fp32 model fails in lazy mode in version 1.24.1 |
| `main_b10` | 134M | 10,000 (2.6B) | AdamW beta1 = 0 (`--adam-beta1 0`) |
| `m1b` | 1.16B | 88,000 (23.1B) | `HL_NUM_LAYERS` 20, `HL_HIDDEN_SIZE` 2048, `HL_NUM_HEADS` and `HL_NUM_QUERY_GROUPS` 16, `HL_FFN_HIDDEN_SIZE` 5632 (1,158,760,448 parameters). `HL_LR` 2e-4, `HL_MIN_LR` 2e-5, `HL_LR_WARMUP_ITERS` 1000. 32 workers on 4 nodes, micro-batch 8 without accumulation. Validation every 4,000 iterations |

The fp32 runs and the runs without momentum use a copy of `pretrain_llama.sh` in which only the
flags `--bf16` and `--adam-beta1` are settings.
