"""Supervised fine-tuning of an open model with LoRA (step 1 of 2).

GPU run (rented A100/H100, 7B-8B model):
    python finetune/sft_lora.py --model Qwen/Qwen2.5-7B-Instruct --data data/sft_train.jsonl \
        --out runs/sft --epochs 3 --batch-size 4 --lr 2e-4 --merge

CI smoke test (CPU, tiny model, two steps): see .github/workflows/release.yml.

Data: JSONL with {"prompt": ..., "response": ...}. The adapter is trained on the
response only through the prompt/response template below; --merge writes a
merged model that the DPO step (dpo.py) starts from.
"""
import argparse
import json

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

TEMPLATE = "### Instruction\n{prompt}\n\n### Response\n{response}"


def load(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return Dataset.from_list([{"text": TEMPLATE.format(**r)} for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)

    data = load(args.data).train_test_split(test_size=0.1, seed=0)
    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=1,
        eval_strategy="steps" if args.max_steps < 0 else "no",
        eval_steps=200,
        save_strategy="no",
        max_seq_length=512,
        dataset_text_field="text",
        report_to="none",
    )
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=data["train"], eval_dataset=data["test"],
                         processing_class=tok, peft_config=lora)
    trainer.train()
    trainer.save_model(args.out)
    if args.merge:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(args.out + "-merged")
        tok.save_pretrained(args.out + "-merged")
    print("train loss history:", [round(h["loss"], 4) for h in trainer.state.log_history if "loss" in h])


if __name__ == "__main__":
    main()
