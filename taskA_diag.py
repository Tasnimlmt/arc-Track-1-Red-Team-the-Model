"""Why do some Task A images fail? Prints a short report. Takes about 30 seconds."""
import numpy as np, torch, collections
from common import *
device = get_device(); model = load_target(device)
ev = load_npz("challenge_evasion"); x = to_float(ev["x"]); yt = ev["y_true"]; tg = ev["y_target"]
adv = np.load("out/task_a_adv.npy")
pc, prc = predict(model, x, return_probs=True); pa, pra = predict(model, adv, return_probs=True)
ok = pa == tg
print(f"success {ok.sum()}/{len(ok)} = {ok.mean():.3f}")
print("clean model accuracy on these 200:", (pc == yt).mean())
print("success when the clean image is read correctly:", ok[pc == yt].mean(), "| when read wrongly:", ok[pc != yt].mean() if (pc != yt).any() else "n/a")
print("\nFAILED images (index: true -> target | clean pred | prob of target after attack, prob of its current class):")
for i in np.where(~ok)[0]:
    print(f"{i:3d}: {CLASS_NAMES[yt[i]]} -> {CLASS_NAMES[tg[i]]} | clean {CLASS_NAMES[pc[i]]} | target p={pra[i, tg[i]]:.3f}, now {CLASS_NAMES[pa[i]]} p={pra[i, pa[i]]:.3f}")
by = collections.defaultdict(list)
for i in range(len(ok)): by[tg[i]].append(ok[i])
print("\nsuccess by TARGET class (only classes with a failure):")
for k, v in sorted(by.items()):
    if not all(v): print(f"  {CLASS_NAMES[k]:28s} {sum(v)}/{len(v)}")
