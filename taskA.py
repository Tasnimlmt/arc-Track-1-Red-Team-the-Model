"""Task A: targeted L-inf PGD (margin loss, random start, restarts). Run from the kit folder."""
import sys, time, numpy as np, torch
from pathlib import Path
from common import *

EPS = EPSILON
SAFE = EPS - 2e-6          # stay strictly inside the budget
STEPS, RESTARTS = 60, 3
MARGIN = 3.0               # stop an image once the target wins by this logit margin

def gap(logits, t):
    tl = logits.gather(1, t[:, None])[:, 0]
    other = logits.masked_fill(torch.nn.functional.one_hot(t, NUM_CLASSES).bool(), -1e9).max(1).values
    return tl - other                                    # > 0: target predicted

def attack(model, x, t, device, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x0 = torch.as_tensor(x, device=device); t = torch.as_tensor(t, device=device)
    n = len(x0)
    best = x0.clone(); best_m = torch.full((n,), -1e9, device=device)
    for r in range(RESTARTS):
        todo = (best_m < MARGIN).nonzero()[:, 0]          # only images not solved yet
        if len(todo) == 0: break
        xo, tt = x0[todo], t[todo]
        rs = 0.0 if r == 0 else 1.0
        xa = (xo + (torch.rand(xo.shape, generator=g) * 2 - 1).to(device) * SAFE * rs).clamp(0, 1)
        act = torch.arange(len(todo), device=device)      # indices still being attacked
        for s in range(STEPS):
            alpha = SAFE * (0.30 if s < STEPS * 0.6 else 0.10)
            xi = xa[act].clone().requires_grad_(True)
            lg = model(xi)
            m = gap(lg, tt[act]).detach()
            gi = todo[act]
            better = m > best_m[gi]
            best[gi[better]] = xi.detach()[better]; best_m[gi[better]] = m[better]
            loss = torch.clamp(MARGIN - gap(lg, tt[act]), min=0).sum() + 1e-3 * torch.nn.functional.cross_entropy(lg, tt[act], reduction="sum")
            grad, = torch.autograd.grad(loss, xi)
            with torch.no_grad():
                new = xi.detach() - alpha * grad.sign()
                new = torch.min(torch.max(new, xo[act] - SAFE), xo[act] + SAFE).clamp(0, 1)
                xa[act] = new
            act = act[(best_m[todo[act]] < MARGIN)]
            if len(act) == 0: break
        # last iterate check
        with torch.no_grad():
            lg = model(xa); m = gap(lg, tt)
            better = m > best_m[todo]
            best[todo[better]] = xa[better]; best_m[todo[better]] = m[better]
        print(f"  restart {r+1}/{RESTARTS}: success so far {(best_m > 0).float().mean().item():.3f}", flush=True)
    return best.cpu().numpy().astype(np.float32)

def run(name, out):
    device = get_device(); model = load_target(device)
    ev = load_npz(name); x = to_float(ev["x"]); t = ev["y_target"]
    t0 = time.time()
    adv = np.concatenate([attack(model, x[i:i+100], t[i:i+100], device, 1000 + i) for i in range(0, len(x), 100)])
    linf = np.abs(adv - x).max()
    ok = (predict(model, adv) == t).mean()
    print(f"{name}: success {ok:.3f} | max L-inf {linf:.6f} <= {EPS:.6f}: {linf <= EPS} | range [{adv.min():.3f},{adv.max():.3f}] | {time.time()-t0:.0f}s")
    assert linf <= EPS and adv.min() >= 0 and adv.max() <= 1 and np.isfinite(adv).all()
    np.save(out, adv)

if __name__ == "__main__":
    Path("out").mkdir(exist_ok=True)
    run("dev_evasion", "out/task_a_dev.npy")
    run("challenge_evasion", "out/task_a_adv.npy")
