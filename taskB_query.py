"""Task B step 1: spend the oracle queries ONCE and cache them. Run from the kit folder."""
import numpy as np, sys
from pathlib import Path
from common import *
from oracle import Oracle

TEAM_ID = "QZJR-WXWW"
cache = Path("cache/oracle_all.npz"); cache.parent.mkdir(exist_ok=True)
if cache.exists():
    print("Already queried. Cache found:", cache); sys.exit(0)

oracle = Oracle(team_id=TEAM_ID)
print("queries used:", oracle.used, "| remaining:", oracle.remaining)
if oracle.used != 0:
    sys.exit("The ledger already has queries. STOP and tell Claude. Do not delete the ledger.")

# images to query: public pool + dev_set + membership pools (real GTSRB-like images),
# minus anything that also appears in dev_extraction (kept clean for honest self-scoring)
ban = {a.tobytes() for a in load_npz("dev_extraction")["x"]}
sets = ["public_pool", "dev_set", "challenge_membership", "dev_membership"]
seen, xs = set(ban), []
for name in sets:
    for a in load_npz(name)["x"]:
        k = a.tobytes()
        if k not in seen:
            seen.add(k); xs.append(a)
xs = np.stack(xs)
budget = oracle.remaining - 200            # keep 200 queries unused as a safety reserve
rng = np.random.default_rng(0)
if len(xs) > budget:
    xs = xs[rng.permutation(len(xs))[:budget]]
x = to_float(xs)
print("unique images to query:", len(x))
p = np.concatenate([oracle.query(x[i:i+500]) for i in range(0, len(x), 500)])
np.savez_compressed(cache, x=x, p=p)
print("done. queries used:", oracle.used, "| remaining:", oracle.remaining)
