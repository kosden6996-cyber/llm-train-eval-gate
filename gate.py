"""Release gate: a candidate replaces the current model only if it is better.

    python gate.py --champion runs/v1 --candidate runs/v2

Rules (configs/gate.json):
  1. L1 sanity passes
  2. every L3 behaviour check passes
  3. test bits per character improve by at least min_relative_improvement
  4. real-word rate does not drop by more than max_real_word_drop
  5. parameters within max_params, latency within max_latency_ratio of the champion

Prints the decision with reasons and writes runs/<candidate>/gate.json.
"""
import argparse
import os

from data import load_json, save_json


def decide(champ, cand, policy):
    reasons, ok = [], True

    def check(cond, good, bad):
        nonlocal ok
        reasons.append(("pass: " + good) if cond else ("FAIL: " + bad))
        ok = ok and cond

    c1, k1 = cand["levels"].get("L1", {}), champ["levels"]
    check(c1.get("pass", False), "sanity checks", "sanity failed" + (" (training diverged)" if c1.get("diverged") else ""))
    if not c1.get("pass", False) or "L2" not in cand["levels"]:
        return False, reasons
    c3 = cand["levels"]["L3"]
    failed = [k for k, v in c3["checks"].items() if not v]
    check(not failed, "behaviour checks", "behaviour checks failed: " + ", ".join(failed))

    b_new, b_old = cand["levels"]["L2"]["bits_per_char"], k1["L2"]["bits_per_char"]
    gain = (b_old - b_new) / b_old
    check(gain >= policy["min_relative_improvement"],
          f"bits per char {b_old} -> {b_new} ({gain:+.1%})",
          f"bits per char {b_old} -> {b_new} ({gain:+.1%}), needs at least {policy['min_relative_improvement']:.0%} better")

    w_new, w_old = c3["real_word_rate"], k1["L3"]["real_word_rate"]
    check(w_old - w_new <= policy["max_real_word_drop"],
          f"real-word rate {w_old} -> {w_new}", f"real-word rate dropped {w_old} -> {w_new}")

    p = cand["levels"]["L4"]
    check(p["params"] <= policy["max_params"], f"{p['params']:,} parameters within budget",
          f"{p['params']:,} parameters over the {policy['max_params']:,} budget")
    ratio = p["ms_per_char"] / max(0.01, k1["L4"]["ms_per_char"])
    check(ratio <= policy["max_latency_ratio"], f"latency x{ratio:.2f} of current",
          f"latency x{ratio:.2f} of current, limit x{policy['max_latency_ratio']}")
    return ok, reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--policy", default="configs/gate.json")
    args = ap.parse_args()
    champ = load_json(os.path.join(args.champion, "eval.json"))
    cand = load_json(os.path.join(args.candidate, "eval.json"))
    promote, reasons = decide(champ, cand, load_json(args.policy))
    result = {"champion": champ["version"], "candidate": cand["version"],
              "decision": "PROMOTE" if promote else "REJECT", "reasons": reasons}
    save_json(result, os.path.join(args.candidate, "gate.json"))
    print(f"{cand['version']} vs {champ['version']}: {result['decision']}")
    for r in reasons:
        print("   " + r)


if __name__ == "__main__":
    main()
