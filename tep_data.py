"""Official Tennessee Eastman Process (TEP) Chemical Plant Fault Detection & Diagnosis Corpus
(Downs & Vogel 1993; Chiang, Russell & Braatz 2001 MIT Braatz Lab verbatim .dat files).

Zero-leakage guarantees:
1. All 42 official MIT Braatz Lab .dat files (d00..d20.dat train + d00_te..d20_te.dat test) are
   SHA-256 pinned in data/manifest_tep_sha256.json and cached in data/tep_42files_52vars.npz.
2. Explicitly transposes d00.dat from (52, 500) -> (500, 52) (canonical MIT file layout), while
   d01..d20.dat are (480, 52) and d00_te..d20_te.dat are (960, 52).
3. Locked official test fault injection strictly at t = 160:
   - Normal test evaluation (FAR): d00_te (960) + pre-fault t=0..159 of d01_te..d20_te (3,200) = 4,160 samples.
   - Faulted test evaluation (FDR, ADD, AUROC, 21-class diagnosis): t=160..959 of d01_te..d20_te (16,000 samples).
4. Explicitly tracks both All 20 faults (IDV 1..20) AND the canonical 17 detectable faults
   (excluding the notorious sticking-valve subtle trio IDV 3, 9, 15, which are disclosed verbatim).
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw_tep"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = DATA_DIR / "manifest_tep_sha256.json"
CACHE_PATH = DATA_DIR / "tep_42files_52vars.npz"

N_VARS = 52
N_CLASSES = 21  # Normal (0) + IDV(1)..IDV(20)
FAULT_INJECT_IDX = 160  # Official fault onset in d01_te..d20_te (0..159 normal, 160..959 fault)

SUBTLE_FAULTS: List[int] = [3, 9, 15]
ALL_FAULTS: List[int] = list(range(1, 21))
DETECTABLE_FAULTS: List[int] = [f for f in ALL_FAULTS if f not in SUBTLE_FAULTS]

FAULT_NAMES: Dict[int, str] = {
    0: "Normal (d00)",
    1: "IDV(1) A/C Feed Ratio Step",
    2: "IDV(2) B Composition Step",
    3: "IDV(3) D Feed Temp Step*",
    4: "IDV(4) Reactor Cooling Temp Step",
    5: "IDV(5) Condenser Cooling Temp Step",
    6: "IDV(6) A Feed Loss Step",
    7: "IDV(7) C Header Pressure Loss",
    8: "IDV(8) A/B/C Feed Comp Random",
    9: "IDV(9) D Feed Temp Random*",
    10: "IDV(10) C Feed Temp Random",
    11: "IDV(11) Reactor Cooling Temp Random",
    12: "IDV(12) Condenser Cooling Temp Random",
    13: "IDV(13) Reaction Kinetics Slow Drift",
    14: "IDV(14) Reactor Cooling Valve Sticking",
    15: "IDV(15) Condenser Cooling Valve Sticking*",
    16: "IDV(16) Unknown Process Disturbance 16",
    17: "IDV(17) Unknown Process Disturbance 17",
    18: "IDV(18) Unknown Process Disturbance 18",
    19: "IDV(19) Unknown Process Disturbance 19",
    20: "IDV(20) Unknown Process Disturbance 20",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_tep_dat(path: Path) -> np.ndarray:
    arr = np.loadtxt(path, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix in {path}, got {arr.shape}")
    if arr.shape[0] == N_VARS and arr.shape[1] != N_VARS:
        arr = arr.T
    if arr.shape[1] != N_VARS:
        raise ValueError(f"Expected 52 variables in {path}, got {arr.shape}")
    return arr.astype(np.float32)


def build_or_load_tep_cache(force: bool = False) -> Dict[str, object]:
    """Pin all 42 official MIT Braatz Lab TEP .dat files (d00..d20 + d00_te..d20_te) by SHA-256."""
    if CACHE_PATH.exists() and MANIFEST_PATH.exists() and not force:
        z = np.load(CACHE_PATH, allow_pickle=False)
        man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return {
            "manifest": man,
            "train": {c: z[f"tr_{c:02d}"] for c in range(N_CLASSES)},
            "test": {c: z[f"te_{c:02d}"] for c in range(N_CLASSES)},
        }

    manifest: Dict[str, object] = {
        "benchmark": "Official Tennessee Eastman Process (TEP) Chemical Plant Fault Detection & Diagnosis Suite",
        "source_mirror": "https://github.com/camaramm/tennessee-eastman-profBraatz",
        "reference": "Downs & Vogel (1993); Chiang, Russell & Braatz (2001) MIT",
        "n_variables": N_VARS,
        "n_classes": N_CLASSES,
        "n_faults": 20,
        "subtle_faults": SUBTLE_FAULTS,
        "detectable_faults": DETECTABLE_FAULTS,
        "test_fault_injection_index": FAULT_INJECT_IDX,
        "files": {},
    }

    npz_payload: Dict[str, np.ndarray] = {}
    for c in range(N_CLASSES):
        for split, suffix in (("train", ""), ("test", "_te")):
            fname = f"d{c:02d}{suffix}.dat"
            fpath = RAW_DIR / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Missing official TEP file: {fpath}")
            arr = _load_tep_dat(fpath)
            key = f"tr_{c:02d}" if split == "train" else f"te_{c:02d}"
            npz_payload[key] = arr
            manifest["files"][fname] = {
                "class_id": c,
                "split": split,
                "n_samples": int(arr.shape[0]),
                "n_vars": int(arr.shape[1]),
                "bytes": int(fpath.stat().st_size),
                "sha256": sha256_file(fpath),
            }

    np.savez_compressed(CACHE_PATH, **npz_payload)
    manifest["cache_file"] = {
        "name": CACHE_PATH.name,
        "bytes": int(CACHE_PATH.stat().st_size),
        "sha256": sha256_file(CACHE_PATH),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[TEP] Pinned all 42 official .dat files -> {CACHE_PATH.name} ({CACHE_PATH.stat().st_size:,d} B)", flush=True)
    return {
        "manifest": manifest,
        "train": {c: npz_payload[f"tr_{c:02d}"] for c in range(N_CLASSES)},
        "test": {c: npz_payload[f"te_{c:02d}"] for c in range(N_CLASSES)},
    }


if __name__ == "__main__":
    build_or_load_tep_cache(force=True)
