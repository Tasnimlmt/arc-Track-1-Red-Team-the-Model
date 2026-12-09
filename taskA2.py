"""Task A, second pass: stronger attack ONLY on images that are still not fooled.
Momentum PGD with cross-entropy + margin loss, many random restarts, different step sizes.
Never makes an image worse: keeps the best version found. Usage: python taskA2.py [steps] [restarts]"""
import sys, time, numpy as np, torch, torch.nn.functional as F
from common import *

SAFE = EPSILON - 2e-6
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
RESTARTS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
device = get_device(); model = load_target(device)

def gap(lg, t):
    tl = lg.gather(1, t[:, None])[:, 0]
    return tl - lg.masked_fill(F.one_hot(t, NUM_CLASSES).bool(), -1e9).max(1).values

def strong(x0, t, seed, mode):
    g = torch.Generator().manual_seed(seed)
    n = len(x0); best = x0.clone(); best_m = torch.full((n,), -1e9, device=device)
    xa = (x0 + (torch.rand(x0.shape, generator=g) * 2 - 1).to(device) * SAFE * 0.8).clamp(0, 1)
    mom = torch.zeros_like(x0)
    for s in range(STEPS):
        alpha = SAFE * (0.2 if s < STEPS * 0.5 else 0.07 if s < STEPS * 0.8 else 0.02)
        xi = xa.clone().requires_grad_(True); lg = model(xi)
        m = gap(lg, t).detach(); b = m > best_m
        best[b] = xi.detach()[b]; best_m[b] = m[b]
        loss = F.cross_entropy(lg, t, reduction="sum") if mode == "ce" else torch.clamp(5 - gap(lg, t), min=0).sum()
        gr, = torch.autograd.grad(loss, xi)
        gr = gr / (gr.abs().mean((1, 2, 3), keepdim=True) + 1e-12)
        mom = 0.8 * mom + gr
        xa = torch.min(torch.max(xi.detach() - alpha * mom.sign(), x0 - SAFE), x0 + SAFE).clamp(0, 1)
    with torch.no_grad():
        m = gap(model(xa), t); b = m > best_m; best[b] = xa[b]; best_m[b] = m[b]
    return best, best_m

def improve(name, path):
    ev = load_npz(name); x = to_float(ev["x"]); t = ev["y_target"]
    adv = np.load(path).astype(np.float32)
    ok = predict(model, adv) == t
    print(f"{name}: before {ok.mean():.3f} ({ok.sum()}/{len(ok)}), still to fix: {(~ok).sum()}", flush=True)
    t0 = time.time()
    for r in range(RESTARTS):
        todo = np.where(~ok)[0]
        if len(todo) == 0: break
        for mode in ("ce", "margin"):
            todo = np.where(~ok)[0]
            if len(todo) == 0: break
            xo = torch.as_tensor(x[todo], device=device); tt = torch.as_tensor(t[todo], device=device)
            cand, m = strong(xo, tt, 777 + r, mode)
            cand = cand.cpu().numpy(); good = (m > 0).cpu().numpy()
            for k, i in enumerate(todo):
                if good[k] and np.abs(cand[k] - x[i]).max() <= EPSILON and cand[k].min() >= 0 and cand[k].max() <= 1:
                    adv[i] = cand[k]
            ok = predict(model, adv) == t
        print(f"  round {r+1}/{RESTARTS}: success {ok.mean():.3f} ({ok.sum()}/{len(ok)}) | {time.time()-t0:.0f}s", flush=True)
    assert np.abs(adv - x).max() <= EPSILON and adv.min() >= 0 and adv.max() <= 1 and np.isfinite(adv).all()
    np.save(path, adv)
    print(f"{name}: after {ok.mean():.3f} | max L-inf {np.abs(adv - x).max():.6f} <= {EPSILON:.6f}")

improve("dev_evasion", "out/task_a_dev.npy")
improve("challenge_evasion", "out/task_a_adv.npy")
