import sys, time, numpy as np, torch, torch.nn.functional as F
from common import *
torch.manual_seed(0)
SAFE = EPSILON - 2e-6
dev = get_device(); model = load_target(dev)
for p in model.parameters(): p.requires_grad_(False)
ev = load_npz("challenge_evasion"); x = to_float(ev["x"]); tg = ev["y_target"]
adv = np.load("out/task_a_adv.npy"); bad = np.where(predict(model, adv) != tg)[0]
print("failed:", len(bad))

def gaps(lg, t):
    tl = lg.gather(1, t[:, None])[:, 0]
    return tl - lg.masked_fill(F.one_hot(t, NUM_CLASSES).bool(), -1e9).max(1).values

def loss_fn(lg, t, kind):
    if kind == "margin": return gaps(lg, t)                     # maximise
    if kind == "ce": return -F.cross_entropy(lg, t, reduction="none")
    if kind == "dlr":                                             # targeted DLR (Croce&Hein)
        s, _ = lg.sort(1); tl = lg.gather(1, t[:, None])[:, 0]
        oth = lg.masked_fill(F.one_hot(t, NUM_CLASSES).bool(), -1e9).max(1).values
        return (tl - oth) / (s[:, -1] - 0.5 * (s[:, -3] + s[:, -4]) + 1e-12)

def apgd(x0, t, n_iter, kind, seed, init):
    g = torch.Generator().manual_seed(seed)
    n = len(x0)
    if init == "corner": d = torch.sign(torch.rand(x0.shape, generator=g) - 0.5).to(dev) * SAFE
    else: d = (torch.rand(x0.shape, generator=g) * 2 - 1).to(dev) * SAFE
    proj = lambda z: torch.min(torch.max(z, x0 - SAFE), x0 + SAFE).clamp(0, 1)
    xa = proj(x0 + d)
    step = torch.full((n, 1, 1, 1), 2 * SAFE, device=dev)
    def ev_(z):
        z = z.clone().requires_grad_(True); lg = model(z); l = loss_fn(lg, t, kind)
        gr, = torch.autograd.grad(l.sum(), z); return l.detach(), gr.detach(), gaps(lg.detach(), t)
    l, gr, gp = ev_(xa)
    best, best_gap = xa.clone(), gp.clone(); best_l = l.clone()
    xprev = xa.clone(); xa_new = proj(xa + step * gr.sign())
    cnt = torch.zeros(n, device=dev); last_chk = 0; chk_prev_best = best_l.clone(); chk_prev_step = step.clone()
    ckpts = [0]; frac = 0.22; k = 0
    while ckpts[-1] < n_iter:
        nxt = ckpts[-1] + max(int(frac * n_iter), 3); 
        ckpts.append(min(nxt, n_iter)); frac = max(frac - 0.03, 0.06)
    ck = set(ckpts); upd_since = torch.zeros(n, device=dev); 
    xcur = xa; 
    for it in range(1, n_iter):
        z = xa_new
        mom = proj(xcur + 0.75 * (z - xcur) + 0.25 * (xcur - xprev))
        xprev, xcur = xcur, mom
        l, gr, gp = ev_(xcur)
        imp = l > best_l
        best[imp] = xcur[imp]; best_l[imp] = l[imp]
        bg = gp > best_gap; best_gap[bg] = gp[bg]
        upd_since += imp.float()
        xa_new = proj(xcur + step * gr.sign())
        if it in ck:
            h = ckpts.index(it); w = max(ckpts[h] - ckpts[h - 1], 1)
            c1 = upd_since < 0.75 * w; c2 = (chk_prev_step == step).view(-1) & (chk_prev_best == best_l)
            red = c1 | c2
            chk_prev_step = step.clone(); chk_prev_best = best_l.clone()
            step[red] /= 2
            xcur[red] = best[red]
            upd_since.zero_()
        # keep any success with margin
    return best, best_gap

xb = torch.as_tensor(x[bad], device=dev); tb = torch.as_tensor(tg[bad], device=dev)
n_iter = int(sys.argv[1]); restarts = int(sys.argv[2])
cur = adv.copy(); ok = np.zeros(len(bad), bool)
t0 = time.time()
for kind in ["margin", "dlr", "ce"]:
    for r in range(restarts):
        init = "corner" if r % 2 == 0 else "uniform"
        todo = np.where(~ok)[0]
        if len(todo) == 0: break
        b, bg = apgd(xb[todo], tb[todo], n_iter, kind, 100 + r, init)
        pred = predict(model, b.cpu().numpy()); good = pred == tg[bad][todo]
        for k, i in enumerate(todo):
            if good[k]:
                ok[i] = True; cur[bad[i]] = b[k].cpu().numpy()
        print(f"{kind} r{r} {init}: fixed so far {ok.sum()}/{len(bad)} | {time.time()-t0:.0f}s", flush=True)
res = predict(model, cur) == tg
print("TOTAL success", res.mean(), res.sum(), "max linf", np.abs(cur - x).max(), "<=", EPSILON)
np.save("out/task_a_adv_apgd.npy", cur.astype(np.float32))
