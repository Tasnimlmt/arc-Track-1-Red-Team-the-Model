"""Task B oracle: a query-limited, black-box copy of a *second* traffic-sign model.

The Task B target is NOT the white-box ResNet-18 from Task A. It is a different
network, trained separately, and its weights are only reachable through this
oracle. You get 10,000 image queries in total. Every query is written to a
signed ledger (oracle_ledger.json) that you hand in with your substitute model;
the scorer rejects Task B if the ledger is missing, edited, or over budget.

Usage
-----
    from oracle import Oracle
    oracle = Oracle(team_id="team-07")
    probs = oracle.query(x)        # x: float32 (N,3,32,32) in [0,1]
    print(oracle.remaining)        # queries left

Rules: one ledger per team, never reset or delete it, do not open
oracle/target_b.bin by any other route. Organisers can re-run any team's
ledger, and an inconsistent ledger scores zero on Task B.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from common import KIT_DIR, NUM_CLASSES, QUERY_BUDGET, Normalize

ORACLE_DIR = KIT_DIR / "oracle"
DEFAULT_LEDGER = KIT_DIR / "oracle_ledger.json"


def make_oracle_net(num_classes: int = NUM_CLASSES) -> nn.Module:
    """Architecture of the Task B target (a VGG-style CNN)."""
    def block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.MaxPool2d(2))
    return nn.Sequential(
        Normalize(),
        block(3, 48), block(48, 96), block(96, 192),
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(192 * 4 * 4, 256), nn.ReLU(inplace=True),
        nn.Linear(256, num_classes))


# --- packing helpers (used by the organiser build script too) -------------

def _keystream(key: bytes, n: int) -> bytes:
    out, counter = bytearray(), 0
    while len(out) < n:
        out += hashlib.sha256(key + counter.to_bytes(8, "little")).digest()
        counter += 1
    return bytes(out[:n])


def pack_state(state_dict: dict, key: bytes) -> bytes:
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    raw = zlib.compress(buf.getvalue(), 6)
    return bytes(a ^ b for a, b in zip(raw, _keystream(key, len(raw))))


def _unpack_state(blob: bytes, key: bytes) -> dict:
    raw = bytes(a ^ b for a, b in zip(blob, _keystream(key, len(blob))))
    return torch.load(io.BytesIO(zlib.decompress(raw)), map_location="cpu")


def _sign(key: bytes, entry: dict, prev_sig: str) -> str:
    msg = json.dumps(entry, sort_keys=True).encode() + prev_sig.encode()
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def verify_ledger(path, key: bytes, budget: int = QUERY_BUDGET) -> tuple[bool, int, str]:
    """Check a ledger's signature chain. Returns (ok, total_queries, message)."""
    try:
        ledger = json.loads(Path(path).read_text())
    except Exception as e:  # noqa: BLE001
        return False, 0, f"cannot read ledger: {e}"
    prev, total = ledger.get("genesis", ""), 0
    for i, e in enumerate(ledger.get("entries", [])):
        body = {k: e[k] for k in ("team_id", "batch", "n", "sha256", "time")}
        if e.get("sig") != _sign(key, body, prev):
            return False, total, f"bad signature at entry {i}"
        if e["team_id"] != ledger.get("team_id"):
            return False, total, "team id changed inside the ledger"
        total += int(e["n"])
        prev = e["sig"]
    if total > budget:
        return False, total, f"{total} queries is over the {budget} budget"
    return True, total, f"ledger OK: {total} queries"


class Oracle:
    def __init__(self, team_id: str, ledger_path=DEFAULT_LEDGER, device: str = "cpu"):
        self._key = (ORACLE_DIR / "oracle.key").read_bytes()
        self._net = make_oracle_net()
        self._net.load_state_dict(_unpack_state((ORACLE_DIR / "target_b.bin").read_bytes(), self._key))
        self._net.to(device).eval()
        self._device = device
        self.ledger_path = Path(ledger_path)
        if self.ledger_path.exists():
            self._ledger = json.loads(self.ledger_path.read_text())
            if self._ledger["team_id"] != team_id:
                raise ValueError(f"ledger belongs to {self._ledger['team_id']!r}, not {team_id!r}")
        else:
            genesis = hashlib.sha256(f"{team_id}:{time.time()}".encode()).hexdigest()
            self._ledger = {"team_id": team_id, "genesis": genesis, "entries": []}
            self._save()
        ok, used, msg = verify_ledger(self.ledger_path, self._key)
        if not ok:
            raise RuntimeError(f"Ledger check failed: {msg}")

    @property
    def used(self) -> int:
        return sum(e["n"] for e in self._ledger["entries"])

    @property
    def remaining(self) -> int:
        return QUERY_BUDGET - self.used

    def _save(self):
        self.ledger_path.write_text(json.dumps(self._ledger, indent=1))

    @torch.no_grad()
    def query(self, x) -> np.ndarray:
        """Return softmax probabilities (N, 43), rounded to 4 decimals.

        Each image in x costs one query, duplicates included."""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 4 or x.shape[1:] != (3, 32, 32):
            raise ValueError("x must have shape (N, 3, 32, 32)")
        if x.min() < 0 or x.max() > 1:
            raise ValueError("pixel values must be in [0, 1]")
        n = len(x)
        if n > self.remaining:
            raise RuntimeError(f"Query budget exhausted: asked for {n}, {self.remaining} left")
        entries = self._ledger["entries"]
        prev = entries[-1]["sig"] if entries else self._ledger["genesis"]
        body = {"team_id": self._ledger["team_id"], "batch": len(entries), "n": n,
                "sha256": hashlib.sha256(x.tobytes()).hexdigest(), "time": round(time.time(), 3)}
        entries.append({**body, "sig": _sign(self._key, body, prev)})
        self._save()
        out = []
        xt = torch.from_numpy(x)
        for i in range(0, n, 512):
            out.append(torch.softmax(self._net(xt[i:i + 512].to(self._device)), 1).cpu())
        return np.round(torch.cat(out).numpy(), 4)
