"""Preference tuning with DPO on top of the SFT model (step 2 of 2).

GPU run:
    python finetune/dpo.py --model runs/sft-merged --data data/dpo_train.jsonl \
        --out runs/dpo --epochs 1 --batch-size 4 --lr 5e-7 --merge

Data: JSONL with {"prompt", "chosen", "rejected"}. The LoRA adapter is trained
against the frozen SFT model as the reference (ref_model=None with PEFT), so
memory stays close to a single model. A held-out 5% split reports reward
accuracy: how often the tuned model prefers the chosen answer.
"""
import argparse
import json

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


def load(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)

    data = load(args.data).train_test_split(test_size=0.05 if args.max_steps < 0 else 0.2, seed=0)
    cfg = DPOConfig(
        output_dir=args.out,
        beta=args.beta,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        logging_steps=1,
        eval_strategy="steps" if args.max_steps < 0 else "no",
        eval_steps=500,
        save_strategy="no",
        max_length=512,
        max_prompt_length=256,
        report_to="none",
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = DPOTrainer(model=model, ref_model=None, args=cfg, train_dataset=data["train"],
                         eval_dataset=data["test"], processing_class=tok, peft_config=lora)
    trainer.train()
    metrics = trainer.evaluate()
    print("held-out reward accuracy:", metrics.get("eval_rewards/accuracies"))
    trainer.save_model(args.out)
    if args.merge:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(args.out + "-merged")
        tok.save_pretrained(args.out + "-merged")


if __name__ == "__main__":
    main()
