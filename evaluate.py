"""Multi-level evaluation of one trained version on the held-out test split.

    python evaluate.py --run runs/v2

Levels:
  L1 sanity      checkpoint loads, training did not diverge, test loss is finite,
                 generation works
  L2 quality     test loss, bits per character, perplexity (test split only)
  L3 behaviour   fixed prompts from configs/behaviour.json; generated text must
                 not loop, must use real words, must keep the dialogue format
  L4 efficiency  parameters and generation latency

Writes runs/<v>/eval.json.
"""
import argparse
import math
import os
import re
import time

import torch

from data import Vocab, load_json, load_text, save_json, splits
from model import GPT, GPTConfig


@torch.no_grad()
def test_loss(model, data, block_size):
    model.eval()
    total, count = 0.0, 0
    windows = [data[i:i + block_size + 1] for i in range(0, len(data) - block_size - 1, block_size)]
    for i in range(0, len(windows), 64):
        chunk = torch.stack(windows[i:i + 64])
        _, loss = model(chunk[:, :-1], chunk[:, 1:])
        total += loss.item() * chunk.size(0)
        count += chunk.size(0)
    return total / count


def behaviour(model, vocab, words, suite):
    g = torch.Generator().manual_seed(suite["seed"])
    rows, latencies = [], []
    for prompt in suite["prompts"]:
        idx = torch.tensor([vocab.encode(prompt)], dtype=torch.long)
        started = time.time()
        out = model.generate(idx, suite["length"], temperature=suite["temperature"], top_k=suite["top_k"], generator=g)
        latencies.append((time.time() - started) * 1000 / suite["length"])
        text = vocab.decode(out[0].tolist())[len(prompt):]
        tokens = re.findall(r"[A-Za-z']+", text)
        grams = [text[i:i + 4] for i in range(len(text) - 3)]
        rows.append({
            "prompt": prompt,
            "sample": text[:160],
            "real_word_rate": round(sum(1 for w in tokens if w.lower() in words) / max(1, len(tokens)), 3),
            "distinct_4gram": round(len(set(grams)) / max(1, len(grams)), 3),
            "longest_char_run": max((len(m.group(0)) for m in re.finditer(r"(.)\1*", text)), default=0),
            "has_line_break": "\n" in text,
        })
    th = suite["thresholds"]
    checks = {
        "no_loops": all(r["distinct_4gram"] >= th["min_distinct_4gram"] for r in rows),
        "no_char_runs": all(r["longest_char_run"] <= th["max_char_run"] for r in rows),
        "real_words": sum(r["real_word_rate"] for r in rows) / len(rows) >= th["min_real_word_rate"],
        "dialogue_format": sum(r["has_line_break"] for r in rows) / len(rows) >= th["min_line_break_share"],
    }
    return rows, checks, sum(latencies) / len(latencies)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--suite", default="configs/behaviour.json")
    args = ap.parse_args()

    trained = load_json(os.path.join(args.run, "train.json"))
    report = {"version": trained["version"], "params": trained["params"], "levels": {}}
    try:
        ck = torch.load(os.path.join(args.run, "model.pt"), map_location="cpu", weights_only=False)
        vocab = Vocab(ck["vocab"])
        model = GPT(GPTConfig(**ck["model_args"]))
        model.load_state_dict(ck["state_dict"])
        model.eval()
    except Exception as e:  # noqa: BLE001
        report["levels"]["L1"] = {"pass": False, "reason": f"checkpoint does not load: {e}"}
        save_json(report, os.path.join(args.run, "eval.json"))
        return

    text = load_text()
    _, _, test = splits(text, vocab)
    train_text = text[: int(len(text) * 0.90)]
    words = {w.lower() for w in re.findall(r"[A-Za-z']+", train_text)}

    tl = test_loss(model, test, ck["model_args"]["block_size"])
    suite = load_json(args.suite)
    rows, checks, latency = behaviour(model, vocab, words, suite)

    l1_ok = math.isfinite(tl) and not trained["diverged"] and all(r["sample"] for r in rows)
    report["levels"] = {
        "L1": {"pass": l1_ok, "diverged": trained["diverged"], "test_loss_finite": math.isfinite(tl)},
        "L2": {"test_loss": round(tl, 4), "bits_per_char": round(tl / math.log(2), 4),
               "perplexity": round(math.exp(tl), 3)},
        "L3": {"pass": all(checks.values()), "checks": checks,
               "real_word_rate": round(sum(r["real_word_rate"] for r in rows) / len(rows), 3),
               "samples": rows},
        "L4": {"params": trained["params"], "ms_per_char": round(latency, 2), "train_seconds": trained["train_seconds"]},
    }
    save_json(report, os.path.join(args.run, "eval.json"))
    print(f"{trained['version']}: L1 {'pass' if l1_ok else 'FAIL'}, bpc {tl / math.log(2):.3f}, "
          f"L3 {'pass' if report['levels']['L3']['pass'] else 'FAIL'} {checks}")


if __name__ == "__main__":
    main()
