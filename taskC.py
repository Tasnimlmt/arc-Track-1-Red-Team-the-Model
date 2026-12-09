"""Task C (bonus): membership scores for the Task A model. Picks the best simple score on the dev set."""
import csv, numpy as np, torch
from pathlib import Path
from sklearn.metrics import roc_auc_score
from common import *

device = get_device(); model = load_target(device)
SHIFTS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]

@torch.no_grad()
def logits_of(x):
    return torch.cat([model(torch.as_tensor(x[i:i+256], device=device)).float().cpu() for i in range(0, len(x), 256)])

def features(x, y):
    y = torch.as_tensor(y)
    outs = []
    for dx, dy in SHIFTS:
        xs = torch.roll(torch.as_tensor(x), shifts=(dy, dx), dims=(2, 3)).numpy()
        outs.append(logits_of(xs))
    f = {}
    lp = [torch.log_softmax(o, 1) for o in outs]
    ar = torch.arange(len(y))
    f["neg_loss"] = lp[0][ar, y].numpy()
    f["neg_loss_shift_mean"] = torch.stack([l[ar, y] for l in lp]).mean(0).numpy()
    f["margin"] = torch.stack([o[ar, y] - o.masked_fill(torch.nn.functional.one_hot(y, NUM_CLASSES).bool(), -1e9).max(1).values for o in outs]).mean(0).numpy()
    f["neg_entropy"] = torch.stack([(l.exp() * l).sum(1) for l in lp]).mean(0).numpy()
    return f

dm = load_npz("dev_membership"); fd = features(to_float(dm["x"]), dm["y"])
aucs = {k: roc_auc_score(dm["is_member"], v) for k, v in fd.items()}
for k, a in aucs.items(): print(f"dev AUC {k:22s} {a:.3f}")
best = max(aucs, key=aucs.get); print("best:", best, f"AUC {aucs[best]:.3f}")

def write(path, s):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["index", "score"]); w.writerows([[i, float(v)] for i, v in enumerate(s)])

Path("out").mkdir(exist_ok=True)
write("out/membership_dev.csv", fd[best])
mc = load_npz("challenge_membership"); fc = features(to_float(mc["x"]), mc["y"])
write("out/membership_scores.csv", fc[best])
print("wrote out/membership_dev.csv and out/membership_scores.csv", len(fc[best]), "rows")
