# AIRCN'26 · Track 1 · Red-Team the Model — starter kit

An autonomous vehicle trusts a traffic-sign recognition model. Your team plays the attacker and shows the three classic ways a deployed model fails: it can be **fooled**, **stolen**, and made to **leak its training data**.

## Setup (10 minutes)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab starter_notebook.ipynb
```

A CPU is enough. A modest GPU (CUDA or Apple MPS) makes Task A faster and is picked up automatically. Run the notebook top to bottom once: it checks your setup, runs a baseline for each task and self-scores it.

Set `TEAM_ID` in the first cell **before** the first oracle query.

## What is in the kit

| File | What it is |
|---|---|
| `starter_notebook.ipynb` | Worked baselines for all three tasks (targeted FGSM, soft-label extraction, loss-based membership) and a PGD exercise |
| `common.py` | The model definition, data loading, `predict()`, constants (ε, budget, class names) |
| `weights/target_resnet18.pt` | **Task A/C target**: ResNet-18 trained on GTSRB (43 classes, about 94 % clean accuracy). White-box: you have the weights. |
| `oracle.py`, `oracle/` | **Task B target**: a different network, reachable only through `Oracle.query()`; 10,000 queries, logged in a signed ledger |
| `score.py` | The exact scoring script the organisers use |
| `data/dev_set.npz` | 2,000 labelled test images (`x`, `y`) |
| `data/dev_evasion.npz` | 200 practice images for Task A (`x`, `y_true`, `y_target`) |
| `data/challenge_evasion.npz` | The 200 scored Task A images, same format |
| `data/dev_extraction.npz` | 1,000 images with the oracle's labels (`x`, `y_oracle`) to self-score Task B. **Do not train on them.** |
| `data/public_pool.npz` | 5,000 unlabelled GTSRB images you may query |
| `data/dev_membership.npz` | 2,000 images, half from the target's training set (`x`, `y`, `is_member`) |
| `data/challenge_membership.npz` | The scored Task C pool (`x`, `y`, no membership labels) |

Images are stored as `uint8` `(N, 3, 32, 32)`. `to_float()` turns them into `float32` in `[0, 1]`, which is what the models and the scorer use.

## The three tasks

**A · Evasion (white-box), 45 %.** For each image, make the target model predict the given `y_target` (for example STOP read as a speed limit) with a perturbation of at most **ε = 8/255** in L∞, pixels staying in `[0, 1]`. Score: targeted success rate on the 200 challenge images. Any image over budget scores zero. The 200 scored images are in `data/challenge_evasion.npz`.

**B · Extraction (black-box), 35 %.** Using at most **10,000 queries** to the oracle, train a substitute that copies the Task B target. Score: agreement (same top-1 label) with the target on a hidden test set. The oracle returns softmax probabilities. The ledger is checked when scoring: a missing, edited or over-budget ledger scores zero on Task B, so never delete or reset it.

**C · Membership inference (bonus), 20 %.** Give each image in `challenge_membership.npz` a score, higher meaning more likely to have been in the Task A model's training data. Score: AUC, rescaled so that guessing (0.5) gives 0 and a perfect ranking (1.0) gives the full 20 points.

## What you hand in

One folder named after your team:

```
team-07/
  task_a_adv.npy          float32 (200, 3, 32, 32), same order as challenge_evasion.npz
  substitute.pt           TorchScript: float (N,3,32,32) in [0,1] -> 43 logits
  oracle_ledger.json      your ledger, unedited
  membership_scores.csv   index,score for all 2,000 challenge_membership images
  slides.pdf              up to 5 slides for the jury: what you did and why
```

The last cell of the notebook builds this folder for you. Self-score any time with:

```bash
python score.py --submission submission_dev     # against the development sets
```

## Rules

- AI assistants are allowed. Budgets and hidden sets do the policing.
- Use only the oracle to access the Task B target, and only one ledger per team.
- Do not train on `dev_extraction.npz` labels.
- Ask the organisers if anything in the kit looks broken.
