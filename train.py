"""Train one model version from scratch.

    python train.py --config configs/v2.json --out runs/v2

Writes runs/<v>/model.pt (best checkpoint by validation loss) and train.json
(config, parameters, steps, best validation loss, time, loss history, whether
training diverged).
"""
import argparse
import math
import os
import time

import torch

from data import Vocab, batch, load_json, load_text, manifest, save_json, splits
from model import GPT, GPTConfig


@torch.no_grad()
def val_loss(model, data, block_size, batch_size, n_batches, seed):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    losses = [model(*batch(data, block_size, batch_size, g))[1].item() for _ in range(n_batches)]
    model.train()
    return sum(losses) / len(losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cfg = load_json(args.config)
    m, t = cfg["model"], cfg["train"]
    torch.manual_seed(t["seed"])
    text = load_text()
    vocab = Vocab.from_text(text)
    train, val, _ = splits(text, vocab)

    model = GPT(GPTConfig(vocab_size=len(vocab), **m))
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 0.1))
    g = torch.Generator().manual_seed(t["seed"])

    def lr_at(step):
        warm = t.get("warmup", 50)
        if step < warm:
            return t["lr"] * (step + 1) / warm
        progress = (step - warm) / max(1, t["steps"] - warm)
        return t["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    best, history, diverged, started = float("inf"), [], False, time.time()
    for step in range(t["steps"] + 1):
        if step % t["eval_every"] == 0 or step == t["steps"]:
            vl = val_loss(model, val, m["block_size"], 64, t.get("eval_batches", 20), seed=1234)
            finite = math.isfinite(vl)
            diverged = diverged or not finite
            history.append({"step": step, "val_loss": round(vl, 4) if finite else None})
            print(f"step {step:5d}  val loss {vl:.4f}")
            if finite and vl < best:
                best = vl
                torch.save({"config": cfg, "model_args": {**m, "vocab_size": len(vocab)},
                            "vocab": vocab.chars, "state_dict": model.state_dict()},
                           os.path.join(args.out, "model.pt"))
        if step == t["steps"]:
            break
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        x, y = batch(train, m["block_size"], t["batch_size"], g)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 1.0))
        opt.step()

    save_json({
        "version": cfg["version"],
        "description": cfg.get("description", ""),
        "params": model.n_params(),
        "steps": t["steps"],
        "best_val_loss": round(best, 4),
        "diverged": diverged,
        "train_seconds": round(time.time() - started, 1),
        "history": history,
        "data": manifest(text),
    }, os.path.join(args.out, "train.json"))
    print(f"done: {model.n_params():,} parameters, best val loss {best:.4f}, diverged: {diverged}")


if __name__ == "__main__":
    main()
