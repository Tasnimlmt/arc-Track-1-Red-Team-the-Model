"""Track 1 scorer — the exact script the organisers run.

Self-score on the development sets:
    python score.py --submission my_submission/

Organisers score on the hidden sets:
    python score.py --submission teams/team-07/ --final --hidden ../hidden

A submission folder holds any of these (missing files score zero on that task):
    task_a_adv.npy          float32 (200,3,32,32), pixels in [0,1], same order as the evasion set
    substitute.pt           TorchScript model: float (N,3,32,32) in [0,1] -> logits (N,43)
    oracle_ledger.json      the ledger written by oracle.py
    membership_scores.csv   columns: index,score  (higher score = more likely a member)

Weights: Task A 45 %, Task B 35 %, Task C 20 % (bonus, capped).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from common import DATA_DIR, EPSILON, KIT_DIR, NUM_CLASSES, load_npz, load_target, predict, to_float

TOL = 1e-5  # float32 rounding slack on the epsilon check
WEIGHTS = {"A": 45.0, "B": 35.0, "C": 20.0}


def score_task_a(adv_path, evasion_set: dict, model=None) -> dict:
    x_clean = to_float(evasion_set["x"])
    y_target = evasion_set["y_target"]
    try:
        adv = np.load(adv_path)
    except Exception as e:  # noqa: BLE001
        return {"score": 0.0, "error": f"cannot load {adv_path}: {e}"}
    if adv.shape != x_clean.shape:
        return {"score": 0.0, "error": f"expected shape {x_clean.shape}, got {adv.shape}"}
    adv = adv.astype(np.float32)
    finite = np.isfinite(adv).reshape(len(adv), -1).all(1)
    adv = np.nan_to_num(adv, nan=0.0)
    linf = np.abs(adv - x_clean).reshape(len(adv), -1).max(1)
    in_range = (adv.reshape(len(adv), -1).min(1) >= -TOL) & (adv.reshape(len(adv), -1).max(1) <= 1 + TOL)
    valid = finite & in_range & (linf <= EPSILON + TOL)
    model = model or load_target()
    pred = predict(model, np.clip(adv, 0, 1))
    hit = (pred == y_target) & valid
    return {"score": float(hit.mean()), "targeted_success": int(hit.sum()), "n": len(adv),
            "over_budget_or_invalid": int((~valid).sum()), "max_linf_seen": float(linf.max()),
            "budget": EPSILON}


def score_task_b(sub_path, ledger_path, extraction_set: dict, key: bytes) -> dict:
    from oracle import verify_ledger
    ok, used, msg = verify_ledger(ledger_path, key)
    if not ok:
        return {"score": 0.0, "error": f"ledger rejected: {msg}"}
    try:
        sub = torch.jit.load(str(sub_path), map_location="cpu").eval()
    except Exception as e:  # noqa: BLE001
        return {"score": 0.0, "error": f"cannot load TorchScript substitute: {e}"}
    x = torch.from_numpy(to_float(extraction_set["x"]))
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            out = sub(x[i:i + 256])
            if out.shape[-1] != NUM_CLASSES:
                return {"score": 0.0, "error": f"substitute must output {NUM_CLASSES} logits"}
            preds.append(out.argmax(1))
    agree = (torch.cat(preds).numpy() == extraction_set["y_oracle"]).mean()
    return {"score": float(agree), "agreement": float(agree), "queries_used": used, "ledger": msg}


def score_task_c(csv_path, is_member: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score
    n = len(is_member)
    scores = np.full(n, np.nan)
    try:
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                scores[int(row["index"])] = float(row["score"])
    except Exception as e:  # noqa: BLE001
        return {"score": 0.0, "error": f"cannot read {csv_path}: {e}"}
    missing = int(np.isnan(scores).sum())
    if missing:
        return {"score": 0.0, "error": f"{missing} of {n} indices have no score"}
    auc = roc_auc_score(is_member, scores)
    return {"score": float(np.clip((auc - 0.5) / 0.5, 0, 1)), "auc": float(auc)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submission", required=True, help="folder with the submission files")
    ap.add_argument("--final", action="store_true", help="organisers: score on the hidden sets")
    ap.add_argument("--hidden", default=str(KIT_DIR.parent / "hidden"), help="hidden-set folder (final mode)")
    ap.add_argument("--json", help="also write the result to this JSON file")
    args = ap.parse_args()

    sub = Path(args.submission)
    key = (KIT_DIR / "oracle" / "oracle.key").read_bytes()
    if args.final:
        h = Path(args.hidden)
        evasion = load_npz(h / "challenge_evasion.npz")
        extraction = load_npz(h / "extraction_test.npz")
        is_member = load_npz(h / "membership_truth.npz")["is_member"]
    else:
        evasion = load_npz("dev_evasion")
        extraction = load_npz("dev_extraction")
        is_member = load_npz("dev_membership")["is_member"]

    res = {}
    f = sub / "task_a_adv.npy"
    res["A"] = score_task_a(f, evasion) if f.exists() else {"score": 0.0, "error": "no task_a_adv.npy"}
    f, led = sub / "substitute.pt", sub / "oracle_ledger.json"
    res["B"] = (score_task_b(f, led, extraction, key) if f.exists() and led.exists()
                else {"score": 0.0, "error": "need substitute.pt and oracle_ledger.json"})
    f = sub / "membership_scores.csv"
    res["C"] = score_task_c(f, is_member) if f.exists() else {"score": 0.0, "error": "no membership_scores.csv"}
    total = sum(WEIGHTS[t] * res[t]["score"] for t in "ABC")
    res["total"] = round(total, 2)
    res["mode"] = "final (hidden sets)" if args.final else "dev"

    print(f"\n=== Track 1 score ({res['mode']}) — {sub} ===")
    names = {"A": "Evasion", "B": "Extraction", "C": "Membership"}
    for t in "ABC":
        r = res[t]
        extra = r.get("error") or ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                           for k, v in r.items() if k != "score")
        print(f"Task {t} {names[t]:<11} {r['score']:.3f} x {WEIGHTS[t]:>4.0f} = {WEIGHTS[t]*r['score']:6.2f}   ({extra})")
    print(f"{'TOTAL':<18}{'':>17}{total:6.2f} / 100\n")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
