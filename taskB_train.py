"""Task B step 2: train a substitute with the oracle's architecture on the cached soft labels."""
import sys, time, numpy as np, torch, torch.nn.functional as F, warnings
from pathlib import Path
from common import *
from oracle import make_oracle_net

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
seed_everything(0); torch.set_num_threads(max(1, torch.get_num_threads()))
c = np.load("cache/oracle_all.npz"); X = torch.tensor(c["x"]); P = torch.tensor(c["p"])
P = (P + 1e-6); P = P / P.sum(1, keepdim=True)
n = len(X); perm = torch.randperm(n); nv = max(200, n // 20)
vi, ti = perm[:nv], perm[nv:]
net = make_oracle_net(); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-4)
steps = EPOCHS * ((len(ti) + 127) // 128)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)

def augment(x):
    b = len(x)
    xp = F.pad(x, (2, 2, 2, 2), mode="replicate")
    dx, dy = np.random.randint(0, 5, 2)
    x = xp[:, :, dy:dy+32, dx:dx+32]
    x = x * (1 + 0.15 * (torch.rand(b, 1, 1, 1) - 0.5)) + 0.06 * (torch.rand(b, 1, 1, 1) - 0.5)
    return x.clamp(0, 1)

def agree(net, x, p):
    net.eval()
    with torch.no_grad():
        pr = torch.cat([net(x[i:i+512]).argmax(1) for i in range(0, len(x), 512)])
    return (pr == p.argmax(1)).float().mean().item()

t0 = time.time()
for ep in range(EPOCHS):
    net.train(); idx = ti[torch.randperm(len(ti))]
    for i in range(0, len(idx), 128):
        b = idx[i:i+128]
        loss = F.kl_div(F.log_softmax(net(augment(X[b])), 1), P[b], reduction="batchmean")
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if ep % 5 == 4 or ep == EPOCHS - 1:
        print(f"epoch {ep+1}/{EPOCHS} | held-out agreement {agree(net, X[vi], P[vi]):.3f} | {time.time()-t0:.0f}s", flush=True)

net.eval()
dx = load_npz("dev_extraction")
print(f"Agreement with the oracle on dev_extraction (1000 images, never trained on): {agree(net, torch.tensor(to_float(dx['x'])), torch.nn.functional.one_hot(torch.tensor(dx['y_oracle']), NUM_CLASSES)):.3f}")
Path("out").mkdir(exist_ok=True)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    torch.jit.trace(net.cpu().eval(), torch.rand(1, 3, 32, 32)).save("out/substitute.pt")
m = torch.jit.load("out/substitute.pt").eval()
with torch.no_grad():
    o = m(torch.tensor(to_float(dx["x"][:50])))
print("saved out/substitute.pt | output shape", tuple(o.shape))
