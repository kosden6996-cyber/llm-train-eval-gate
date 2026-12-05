"""Release pipeline: train every version in order, evaluate, and let the gate decide.

    python release.py                      # versions from configs/versions.json

The first version becomes the current model. Each next version is compared with
the current one and replaces it only if the gate says PROMOTE. The summary goes
to results/release.md and the CI job summary.
"""
import os
import subprocess
import sys

from data import load_json, save_json


def run(*cmd):
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], check=True)


def main():
    versions = load_json("configs/versions.json")["versions"]
    current, rows = None, []
    for v in versions:
        out = os.path.join("runs", v)
        run("train.py", "--config", f"configs/{v}.json", "--out", out)
        run("evaluate.py", "--run", out)
        ev = load_json(os.path.join(out, "eval.json"))
        tr = load_json(os.path.join(out, "train.json"))
        lv = ev["levels"]
        row = {"version": v, "description": tr["description"], "params": tr["params"],
               "bpc": lv.get("L2", {}).get("bits_per_char"), "real_words": lv.get("L3", {}).get("real_word_rate"),
               "train_s": tr["train_seconds"]}
        if current is None:
            row.update(decision="CURRENT", reasons=["first version becomes the current model"])
            current = out
        else:
            run("gate.py", "--champion", current, "--candidate", out)
            g = load_json(os.path.join(out, "gate.json"))
            row.update(decision=g["decision"], reasons=g["reasons"], against=g["champion"])
            if g["decision"] == "PROMOTE":
                current = out
        rows.append(row)

    final = os.path.basename(current)
    md = ["## Release gate: current model is " + final, "",
          "| Version | What changed | Parameters | Test bits/char | Real-word rate | Train, s | Decision |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['version']} | {r['description']} | {r['params']:,} | {r['bpc']} | {r['real_words']} | {r['train_s']} | "
                  f"**{r['decision']}**{(' vs ' + r['against']) if r.get('against') else ''} |")
    md += ["", "### Why", ""]
    for r in rows:
        md.append(f"**{r['version']}**: " + "; ".join(r["reasons"]))
        md.append("")
    text = "\n".join(md)
    os.makedirs("results", exist_ok=True)
    with open("results/release.md", "w", encoding="utf-8") as f:
        f.write(text)
    save_json({"current": final, "rows": rows}, "results/release.json")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
