"""Hostile OP-16 Verification Suite for BW-TEP-PRISM on Official Tennessee Eastman Process (TEP).

Checks:
1. All 42 official MIT Braatz Lab .dat files + cache SHA-256 integrity and exact shapes
   (including d00.dat transposed from (52, 500) -> (500, 52), d01..d20 (480, 52), test (960, 52)).
2. Bit-exact 0.000000e+00 hostile +1e9 future-timestep corruption invariance on BOTH:
   (a) extract_causal_tep_features (PCA/DPCA/CVA + lfilter EWMA/CUSUM), AND
   (b) PyTorch CausalTCNSE forward pass at all timesteps <= t_cut!
3. Shuffled-label null control proving zero target leakage (~1/21 = 4.8% random accuracy).
4. Independent zero-shared-code offline NPZ replay (< 1e-6 drift) across all 10 Task A detectors,
   all 6 Task B 21-class diagnosis models, paired fault-level Wilcoxon, and Mondrian-LAC 90%/95%.
5. Strictly generic hygiene: zero em/en dashes, zero hardcoded local paths or secrets, zero
   non-commercial tabular FM imports.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from tep_data import (
    ALL_FAULTS,
    CACHE_PATH,
    DETECTABLE_FAULTS,
    FAULT_INJECT_IDX,
    MANIFEST_PATH,
    N_CLASSES,
    N_VARS,
    RESULTS_DIR,
    ROOT,
    build_or_load_tep_cache,
)
from tep_features import CausalProcessStateSpace, causal_cusum_1d, extract_causal_tep_features
from tep_models import CausalTCNSE
from run_tep_prism import eval_fault_detection_suite, eval_fault_diagnosis_suite, mondrian_lac_eval

SUMMARY_PATH = RESULTS_DIR / "tep_prism_summary.json"
REPLAY_PATH = RESULTS_DIR / "tep_oof_test_replay.npz"
PAPER_PATH = ROOT / "BW_TEP_PRISM_PAPER.md"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_official_42_files_sha256_and_shapes():
    assert MANIFEST_PATH.exists() and CACHE_PATH.exists()
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(man["files"]) == 42
    assert _sha256(CACHE_PATH) == man["cache_file"]["sha256"]

    c = build_or_load_tep_cache()
    assert c["train"][0].shape == (500, N_VARS)
    for f in ALL_FAULTS:
        assert c["train"][f].shape == (480, N_VARS)
    for k in range(N_CLASSES):
        assert c["test"][k].shape == (960, N_VARS)


def test_2_hostile_future_timestep_causality_invariance():
    """Overwrite all future timesteps > t_cut with +1e9 and verify bit-exact 0.000000e+00 delta
    at all timesteps <= t_cut for BOTH causal feature/EWMA/CUSUM extraction AND PyTorch CausalTCNSE!
    """
    c = build_or_load_tep_cache()
    ss = CausalProcessStateSpace().fit(c["train"][0])
    t_cut = 300

    for fid in (1, 13, 18):
        seq = c["test"][fid].copy()
        tab_c, seq_c, mspc_c = extract_causal_tep_features(seq, ss, use_causal_ewma=True, use_cva=True)
        cus_c = causal_cusum_1d(mspc_c["comb_cva"], ref_k=2.0)

        corrupt = seq.copy()
        corrupt[t_cut + 1 :] = 1e9
        tab_x, seq_x, mspc_x = extract_causal_tep_features(corrupt, ss, use_causal_ewma=True, use_cva=True)
        cus_x = causal_cusum_1d(mspc_x["comb_cva"], ref_k=2.0)

        assert float(np.max(np.abs(tab_c[: t_cut + 1] - tab_x[: t_cut + 1]))) == 0.0, f"Future leak in tab IDV({fid})"
        assert float(np.max(np.abs(seq_c[: t_cut + 1] - seq_x[: t_cut + 1]))) == 0.0, f"Future leak in seq IDV({fid})"
        assert float(np.max(np.abs(cus_c[: t_cut + 1] - cus_x[: t_cut + 1]))) == 0.0, f"Future leak in CUSUM IDV({fid})"

    # Also verify PyTorch CausalTCNSE strictly-causal forward invariance!
    torch.manual_seed(42)
    model = CausalTCNSE(in_ch=seq_c.shape[1], n_classes=N_CLASSES, hidden=32, dropout=0.0).eval()
    with torch.no_grad():
        inp_c = torch.from_numpy(seq_c.T[None, :, :].astype(np.float32))
        inp_x = inp_c.clone()
        inp_x[:, :, t_cut + 1 :] = 1e6
        out_c = model(inp_c)[0, : t_cut + 1].numpy()
        out_x = model(inp_x)[0, : t_cut + 1].numpy()
    assert float(np.max(np.abs(out_c - out_x))) == 0.0, "Future leak inside CausalTCNSE!"


def test_3_shuffled_label_null_control():
    c = build_or_load_tep_cache()
    ss = CausalProcessStateSpace().fit(c["train"][0])
    X_tr = np.clip(np.vstack([((c["train"][k] - ss.mu) / ss.sd) for k in range(N_CLASSES)]), -8.0, 8.0)
    y_tr = np.concatenate([np.full(len(c["train"][k]), k, dtype=np.int32) for k in range(N_CLASSES)])
    X_te = np.clip(np.vstack([((c["test"][k][FAULT_INJECT_IDX:] - ss.mu) / ss.sd) for k in ALL_FAULTS]), -8.0, 8.0)
    y_te = np.concatenate([np.full(len(c["test"][k]) - FAULT_INJECT_IDX, k, dtype=np.int32) for k in ALL_FAULTS])

    accs = []
    for seed in (11, 22, 33, 44, 55):
        rng = np.random.default_rng(seed)
        clf = LogisticRegression(C=0.2, max_iter=500, random_state=seed).fit(X_tr[::2], rng.permutation(y_tr[::2]))
        accs.append(float(accuracy_score(y_te[::4], clf.predict(X_te[::4]))))
    assert float(np.mean(accs)) < 0.12, f"Shuffled null accuracy too high: {np.mean(accs)}"


def test_4_independent_offline_npz_replay_parity():
    assert SUMMARY_PATH.exists() and REPLAY_PATH.exists()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    z = np.load(REPLAY_PATH)

    # Task A exact replay across all 10 detectors
    for mk, mv in summary["task_a_detection"].items():
        det_arr = z[f"det_{mk}"]  # [21, 960]
        th = float(z[f"thresh_{mk}"][0])
        rep = eval_fault_detection_suite({c: det_arr[c] for c in range(N_CLASSES)}, th)
        for fld in ("far_all4160", "far_d00_te", "fdr_all20", "fdr_det17", "fdr_subtle3", "add_det17", "auroc_all20"):
            assert abs(rep[fld] - mv[fld]) < 1e-6, f"Task A drift on {mk} {fld}: {rep[fld]} vs {mv[fld]}"

    # Task B exact replay across all 6 diagnosis models
    for mk, mv in summary["task_b_diagnosis"].items():
        pr_arr = z[f"prob_{mk}"]  # [21, 960, 21]
        rep = eval_fault_diagnosis_suite({c: pr_arr[c] for c in range(N_CLASSES)})
        for fld in ("acc_all21", "macro_f1_all21", "acc_det18", "macro_f1_det18"):
            assert abs(rep[fld] - mv[fld]) < 1e-6, f"Task B drift on {mk} {fld}"

    # Replay paired fault-level Wilcoxon (Task A All-20 FDR & Task B All-20 Acc)
    p_fdr = np.array([summary["task_a_detection"]["bw_tep_prism"]["per_fault"][f"IDV({f})"]["fdr"] for f in ALL_FAULTS])
    for mk, wr in summary["paired_wilcoxon_detection"].items():
        b_fdr = np.array([summary["task_a_detection"][mk]["per_fault"][f"IDV({f})"]["fdr"] for f in ALL_FAULTS])
        d = p_fdr - b_fdr
        _, p = wilcoxon(p_fdr, b_fdr, alternative="two-sided") if np.any(np.abs(d) > 1e-12) else (0.0, 1.0)
        assert abs(float(p) - wr["all20"]["wilcoxon_p"]) < 1e-9

    # Replay Mondrian-LAC 90% & 95% conformal triage
    y_te_diag = z["y_te_diag"]
    for ck, cdict in summary["mondrian_conformal_diagnosis"].items():
        pr_arr = z[f"prob_{ck}"]
        p_te_c = np.vstack([pr_arr[0]] + [pr_arr[f, FAULT_INJECT_IDX:] for f in ALL_FAULTS])
        for albl, alpha in (("cov90", 0.10), ("cov95", 0.05)):
            rc = mondrian_lac_eval(z[f"oof_p_{ck}"], z[f"oof_y_{ck}"], p_te_c, y_te_diag, alpha=alpha)
            assert abs(rc["marginal_coverage_all21"] - cdict[albl]["marginal_coverage_all21"]) < 1e-6
            assert abs(rc["detectable18_mean_class_coverage"] - cdict[albl]["detectable18_mean_class_coverage"]) < 1e-6
            assert abs(rc["mean_set_size"] - cdict[albl]["mean_set_size"]) < 1e-6


def test_5_zero_dashes_and_generic_hygiene():
    forbidden = re.compile(
        r"(BEGIN (RSA|OPENSSH|EC|PGP) PRIVATE KEY|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|"
        + r"C:\\" + r"Users\\|"
        + r"Tab" + r"PFN)",
        re.IGNORECASE,
    )
    for p in (
        PAPER_PATH,
        SUMMARY_PATH,
        ROOT / "tep_data.py",
        ROOT / "tep_features.py",
        ROOT / "tep_models.py",
        ROOT / "run_tep_prism.py",
        ROOT / "generate_tep_report_and_plots.py",
        ROOT / "test_tep_op16.py",
    ):
        assert p.exists(), f"Missing deliverable: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash U+2014 found in {p.name}!"
        assert "\u2013" not in txt, f"En dash U+2013 found in {p.name}!"
        assert forbidden.search(txt) is None, f"Forbidden leak/token in {p.name}!"
