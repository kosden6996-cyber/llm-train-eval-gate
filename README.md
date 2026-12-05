# LLM train, evaluate, release gate

[![release](https://github.com/kosden6996-cyber/llm-train-eval-gate/actions/workflows/release.yml/badge.svg)](https://github.com/kosden6996-cyber/llm-train-eval-gate/actions/workflows/release.yml)

A model version goes into use only if it is measurably better than the one in
use now. This repository shows that process end to end and runs it in CI on
every push:

1. **Train from scratch.** Three versions of a small decoder-only transformer
   (`model.py`, character level) are trained on public-domain text.
2. **Evaluate on held-out data, in levels** (`evaluate.py`):
   - L1 sanity: the checkpoint loads, training did not diverge, generation works;
   - L2 quality: test loss, bits per character, perplexity, on a test split that
     training and checkpoint selection never see;
   - L3 behaviour: fixed prompts; generated text must not loop, must use real
     words and keep the expected format;
   - L4 efficiency: parameters and generation latency.
3. **Gate** (`gate.py`, rules in `configs/gate.json`): the candidate replaces the
   current model only if every check passes and quality improves by at least 1%.
   Every decision is written down with its reasons.
4. **Release** (`release.py`): v1 becomes the current model, v2 and v3 are each
   compared with whatever is current at that moment.

v3 is a deliberate regression (same model as v2, learning rate 15x higher, no
warmup), the kind of tuning mistake that looks harmless in a config file. The
gate must reject it, and the CI summary shows why.

The latest results table is in the job summary of the most recent
[release run](https://github.com/kosden6996-cyber/llm-train-eval-gate/actions/workflows/release.yml).

## Fine-tuning open models: LoRA SFT, then DPO

`finetune/` holds the two-step recipe for open 7B-8B models on a rented GPU:

- `sft_lora.py`: supervised fine-tuning with LoRA on prompt/response pairs,
  optional merge of the adapter into the base model;
- `dpo.py`: preference tuning (Direct Preference Optimization) on
  prompt/chosen/rejected pairs, starting from the merged SFT model, with the
  frozen SFT model as the reference and reward accuracy on a held-out split.

CI runs both scripts end to end on a tiny model on CPU (two steps each), so the
code is executed on every push, not only read. The sample data in `data/` is a
small illustration (classifying test failures), not a training set.

### Where this comes from

I used this process in a private project: LoRA SFT and then DPO of open
7B models (Qwen2.5-7B-Instruct) on rented A100/H100 GPUs, with
about 68,000 preference pairs prepared from parsed data, merged adapters,
GGUF quantization for local inference, and versioned comparisons: a new version
went into use only if it beat the previous one on the test tasks; otherwise
the errors were analysed, the data or settings fixed and the cycle repeated.
The data and models of that project are not public. This repository reproduces
the method on public data so every step can be run and checked.

## Run locally

```bash
pip install -r requirements.txt          # CPU is enough for the release gate
python release.py                        # trains v1-v3, evaluates, applies the gate

pip install -r requirements-finetune.txt # fine-tuning scripts; use a GPU for real models
python finetune/sft_lora.py --model Qwen/Qwen2.5-7B-Instruct --data data/sft_train.jsonl --out runs/sft --merge
python finetune/dpo.py --model runs/sft-merged --data data/dpo_train.jsonl --out runs/dpo
```

## Layout

| Path | What |
|---|---|
| `model.py` | decoder-only transformer, trained from scratch |
| `data.py` | dataset download, vocabulary, fixed train/validation/test split |
| `train.py` | training loop: AdamW, warmup and cosine schedule, best checkpoint by validation loss, divergence detection |
| `evaluate.py` | L1-L4 evaluation on the test split |
| `gate.py` | promote or reject, with reasons |
| `release.py` | the whole pipeline and the summary table |
| `configs/` | versions, gate rules, behaviour suite |
| `finetune/` | LoRA SFT and DPO for open models |

Related: [ai-assisted-playwright-qa](https://github.com/kosden6996-cyber/ai-assisted-playwright-qa),
the same idea applied to AI-generated test code.
