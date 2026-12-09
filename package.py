"""Build submission/ (challenge) and submission_dev/ (practice) and self-score the dev one."""
import shutil, subprocess, sys
from pathlib import Path

def build(folder, adv, memb):
    f = Path(folder); f.mkdir(exist_ok=True)
    shutil.copy(adv, f / "task_a_adv.npy")
    shutil.copy("out/substitute.pt", f / "substitute.pt")
    shutil.copy("oracle_ledger.json", f / "oracle_ledger.json")
    shutil.copy(memb, f / "membership_scores.csv")

build("submission_dev", "out/task_a_dev.npy", "out/membership_dev.csv")
build("submission", "out/task_a_adv.npy", "out/membership_scores.csv")
print(subprocess.run([sys.executable, "score.py", "--submission", "submission_dev"], capture_output=True, text=True).stdout)
print("Files to upload (folder 'submission'):", sorted(p.name for p in Path("submission").iterdir()))
