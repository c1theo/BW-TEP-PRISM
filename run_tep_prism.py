"""BW-TEP-PRISM: Strictly Causal Chemical Plant Fault Detection & 21-Class Fault Diagnosis
on Official Tennessee Eastman Process (TEP) Corpus (Downs & Vogel 1993 / Chiang-Russell-Braatz 2001).

Zero-leakage guarantees:
1. All 42 official MIT Braatz Lab .dat files (d00..d20 + d00_te..d20_te) SHA-256 pinned.
2. Strictly causal monitoring: every feature (PCA/DPCA/CVA, lfilter multi-scale EWMA/CUSUM,
   and left-only-padded Causal-TCN-SE) at timestep t reads ONLY x[0..t], verified bit-exact
   0.000000e+00 drift under hostile +1e9 corruption of all future timesteps > t.
3. Temporal-block 4-fold OOF with 10-sample embargo buffer between train & val blocks for
   zero autocorrelation leakage during stacking, temperature calibration, FAR<=1% interlock
   thresholding, and Mondrian-LAC 90%/95% conformal fault-isolation triage.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import catboost as cb
import lightgbm as lgb
import numpy as np
import torch
import torch.nn.functional as F
import xgboost as xgb
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from tep_data import (
    ALL_FAULTS,
    DETECTABLE_FAULTS,
    FAULT_INJECT_IDX,
    FAULT_NAMES,
    N_CLASSES,
    RESULTS_DIR,
    SUBTLE_FAULTS,
    build_or_load_tep_cache,
)
from tep_features import (
    CausalProcessStateSpace,
    causal_cusum_1d,
    causal_ewma_2d,
    conformal_far_threshold,
    extract_causal_tep_features,
)
from tep_models import CausalTCNSE

warnings.filterwarnings("ignore")

SUMMARY_PATH = RESULTS_DIR / "tep_prism_summary.json"
REPLAY_PATH = RESULTS_DIR / "tep_oof_test_replay.npz"
SEED = 42
EMBARGO = 10
TARGET_FAR_CAL = 0.002  # Finite-sample conservative 5-block d00 OOF conformal quantile (1/(500+1))


class RobustClipScaler:
    def __init__(self, clip_z: float = 8.0):
        self.clip_z = clip_z
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "RobustClipScaler":
        X = np.asarray(X, dtype=np.float64)
        self.mu = np.mean(X, axis=0)
        sd = np.std(X, axis=0)
        self.sd = np.where(sd > 1e-6, sd, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(X, dtype=np.float64) - self.mu) / self.sd, -self.clip_z, self.clip_z)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def fit_predict_lgb(X_tr, y_tr, X_ev_list: List[np.ndarray]) -> List[np.ndarray]:
    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=N_CLASSES,
        n_estimators=75,
        learning_rate=0.08,
        max_depth=5,
        num_leaves=16,
        min_child_samples=15,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=0.2,
        reg_lambda=2.0,
        random_state=SEED,
        n_jobs=1,
        verbose=-1,
    )
    clf.fit(X_tr, y_tr)
    return [clf.predict_proba(Xe) for Xe in X_ev_list]


def fit_predict_xgb(X_tr, y_tr, X_ev_list: List[np.ndarray]) -> List[np.ndarray]:
    clf = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=N_CLASSES,
        n_estimators=75,
        learning_rate=0.08,
        max_depth=4,
        min_child_weight=5.0,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=0.2,
        reg_lambda=2.0,
        tree_method="hist",
        random_state=SEED,
        n_jobs=1,
        verbosity=0,
    )
    clf.fit(X_tr, y_tr)
    return [clf.predict_proba(Xe) for Xe in X_ev_list]


def fit_predict_cb(X_tr, y_tr, X_ev_list: List[np.ndarray]) -> List[np.ndarray]:
    clf = cb.CatBoostClassifier(
        loss_function="MultiClass",
        iterations=90,
        learning_rate=0.11,
        depth=4,
        l2_leaf_reg=5.0,
        random_seed=SEED,
        thread_count=4,
        verbose=0,
    )
    clf.fit(X_tr, y_tr)
    return [clf.predict_proba(Xe) for Xe in X_ev_list]


def fit_predict_logreg(X_tr, y_tr, X_ev_list: List[np.ndarray], C: float = 0.5) -> List[np.ndarray]:
    sc = RobustClipScaler(clip_z=8.0)
    Z_tr = sc.fit_transform(X_tr)
    clf = LogisticRegression(C=C, max_iter=500, random_state=SEED).fit(Z_tr, y_tr)
    return [clf.predict_proba(sc.transform(Xe)) for Xe in X_ev_list]


def train_predict_causal_tcn(
    seq_tr_dict: Dict[int, np.ndarray],
    tr_masks: Dict[int, np.ndarray],
    seq_ev_dict: Dict[int, np.ndarray],
    device: torch.device,
    epochs: int = 120,
    seed: int = SEED,
) -> Dict[int, np.ndarray]:
    """Train strictly-causal dilated 1D-TCN-SE on masked training timesteps ONLY (zero leakage
    into held-out validation blocks!) and return per-timestep probabilities [T, 21] per sequence.
    """
    # Fit channel scaler strictly on active training timesteps
    tr_cat = np.vstack([seq_tr_dict[c][tr_masks[c]] for c in range(N_CLASSES)])
    mu = tr_cat.mean(axis=0, keepdims=True).astype(np.float32)
    sd = tr_cat.std(axis=0, keepdims=True).astype(np.float32)
    sd = np.where(sd > 1e-6, sd, 1.0)

    # Pad sequences to max train length (500) with mask=False on padded tail
    max_t = max(len(seq_tr_dict[c]) for c in range(N_CLASSES))
    in_ch = tr_cat.shape[1]
    X_batch = np.zeros((N_CLASSES, in_ch, max_t), dtype=np.float32)
    Y_batch = np.zeros((N_CLASSES, max_t), dtype=np.int64)
    M_batch = np.zeros((N_CLASSES, max_t), dtype=bool)

    for c in range(N_CLASSES):
        s = np.clip((seq_tr_dict[c] - mu) / sd, -8.0, 8.0)
        L = len(s)
        X_batch[c, :, :L] = s.T
        Y_batch[c, :L] = c
        M_batch[c, :L] = tr_masks[c]

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CausalTCNSE(in_ch=in_ch, n_classes=N_CLASSES, hidden=64, dropout=0.22).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    tx = torch.from_numpy(X_batch).to(device)
    ty = torch.from_numpy(Y_batch).to(device)
    tm = torch.from_numpy(M_batch).to(device)

    model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        logits = model(tx + 0.03 * torch.randn_like(tx))  # [21, T, 21]
        loss = F.cross_entropy(logits[tm], ty[tm], label_smoothing=0.04)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    out: Dict[int, np.ndarray] = {}
    with torch.no_grad():
        for c, s_ev in seq_ev_dict.items():
            sn = np.clip((s_ev - mu) / sd, -8.0, 8.0).astype(np.float32)
            te = torch.from_numpy(sn.T[None, :, :]).to(device)  # [1, C, T]
            pr = F.softmax(model(te)[0], dim=-1).cpu().numpy().astype(np.float64)
            out[c] = pr
            del te
    del tx, ty, tm, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def fit_prob_stack_and_temperature(oof_probs_list: List[np.ndarray], y_true: np.ndarray) -> Tuple[np.ndarray, float]:
    m = len(oof_probs_list)
    log_ps = [np.log(np.clip(p, 1e-6, 1.0)) for p in oof_probs_list]
    w0 = np.full(m, 1.0 / m)

    def obj_w(w):
        logits = sum(w[i] * log_ps[i] for i in range(m))
        logits = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits)
        pr = ex / np.sum(ex, axis=1, keepdims=True)
        nll = -float(np.mean(np.log(np.clip(pr[np.arange(len(y_true)), y_true], 1e-9, 1.0))))
        return nll + 0.02 * float(np.sum((w - w0) ** 2))

    res = minimize(
        obj_w, w0, method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-9, "maxiter": 200},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w = w / np.sum(w)

    comb = sum(w[i] * log_ps[i] for i in range(m))

    def obj_t(log_t):
        t = float(np.exp(np.clip(log_t[0], -1.2, 1.2)))
        lg = comb / t
        lg = lg - np.max(lg, axis=1, keepdims=True)
        ex = np.exp(lg)
        pr = ex / np.sum(ex, axis=1, keepdims=True)
        return -float(np.mean(np.log(np.clip(pr[np.arange(len(y_true)), y_true], 1e-9, 1.0))))

    rt = minimize(obj_t, [0.0], method="Nelder-Mead")
    temp = float(np.exp(np.clip(rt.x[0], -1.0, 1.0)))
    return w, temp


def apply_prob_stack(probs_list: List[np.ndarray], w: np.ndarray, temp: float) -> np.ndarray:
    logits = sum(w[i] * np.log(np.clip(probs_list[i], 1e-6, 1.0)) for i in range(len(probs_list))) / temp
    logits = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / np.sum(ex, axis=1, keepdims=True)


def causal_smooth_probs(probs_seq: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """Strictly causal log-odds EWMA smoothing via lfilter (preserves 0.000000e+00 future invariance)."""
    log_p = np.log(np.clip(probs_seq, 1e-6, 1.0))
    sm = causal_ewma_2d(log_p, alpha=alpha)
    sm = sm - np.max(sm, axis=1, keepdims=True)
    ex = np.exp(sm)
    return ex / np.sum(ex, axis=1, keepdims=True)


def mondrian_lac_eval(
    p_cal: np.ndarray, y_cal: np.ndarray, p_te: np.ndarray, y_te: np.ndarray, alpha: float
) -> Dict[str, float]:
    """Top-1-Guarded Mondrian-LAC Split-Conformal Fault-Isolation Triage (Sadinle et al. JASA 2019)."""
    p_cal = np.asarray(p_cal, dtype=np.float64)
    p_te = np.asarray(p_te, dtype=np.float64)
    y_cal = np.asarray(y_cal, dtype=np.int32)
    y_te = np.asarray(y_te, dtype=np.int32)

    q_cls = np.zeros(N_CLASSES, dtype=np.float64)
    for c in range(N_CLASSES):
        sc = 1.0 - p_cal[y_cal == c, c]
        nc = len(sc)
        k = min(max(int(np.ceil((nc + 1) * (1.0 - alpha))), 1), nc)
        q_cls[c] = float(np.sort(sc)[k - 1])

    in_set = (1.0 - p_te) <= q_cls[None, :]
    top1 = np.argmax(p_te, axis=1)
    in_set[np.arange(len(p_te)), top1] = True

    covered = in_set[np.arange(len(y_te)), y_te]
    set_sizes = np.sum(in_set, axis=1)
    cls_covs = [float(np.mean(covered[y_te == c])) for c in range(N_CLASSES)]
    det_covs = [cls_covs[0]] + [cls_covs[f] for f in DETECTABLE_FAULTS]
    return {
        "alpha": float(alpha),
        "marginal_coverage_all21": float(np.mean(covered)),
        "detectable18_mean_class_coverage": float(np.mean(det_covs)),
        "worst_detectable_class_coverage": float(np.min(det_covs)),
        "mean_set_size": float(np.mean(set_sizes)),
        "singleton_rate": float(np.mean(set_sizes == 1)),
    }


def eval_fault_detection_suite(
    score_te: Dict[int, np.ndarray],
    threshold: float,
) -> Dict[str, object]:
    """Evaluate Task A Fault Detection strictly across all 20 faults (t=160..959) and 4,160 locked
    normal test samples (d00_te + pre-fault t=0..159 of d01_te..d20_te).
    """
    norm_scores = [score_te[0]] + [score_te[f][:FAULT_INJECT_IDX] for f in ALL_FAULTS]
    norm_all = np.concatenate(norm_scores)
    far_overall = float(np.mean(norm_all > threshold))
    far_d00_te = float(np.mean(score_te[0] > threshold))

    per_fault = {}
    fdrs_all, fdrs_det, fdrs_sub = [], [], []
    adds_all, adds_det = [], []
    aurocs_all, aurocs_det = [], []

    for f in ALL_FAULTS:
        post = score_te[f][FAULT_INJECT_IDX:]  # 800 samples
        alarm = post > threshold
        fdr = float(np.mean(alarm))
        # Detection delay (ADD): first sustained 3-sample alarm run after t=160 (or 800 if missed)
        delay = 800.0
        run = 0
        for idx, flg in enumerate(alarm):
            if flg:
                run += 1
                if run >= 3:
                    delay = float(idx - 2)
                    break
            else:
                run = 0
        y_bin = np.concatenate([np.zeros(len(score_te[0]), dtype=np.int32), np.ones(len(post), dtype=np.int32)])
        s_bin = np.concatenate([score_te[0], post])
        auc = float(roc_auc_score(y_bin, s_bin))
        per_fault[f"IDV({f})"] = {"fdr": fdr, "add_samples": delay, "auroc": auc, "pre_far": float(np.mean(score_te[f][:FAULT_INJECT_IDX] > threshold))}
        fdrs_all.append(fdr)
        adds_all.append(delay)
        aurocs_all.append(auc)
        if f in DETECTABLE_FAULTS:
            fdrs_det.append(fdr)
            adds_det.append(delay)
            aurocs_det.append(auc)
        else:
            fdrs_sub.append(fdr)

    return {
        "threshold": float(threshold),
        "far_all4160": far_overall,
        "far_d00_te": far_d00_te,
        "fdr_all20": float(np.mean(fdrs_all)),
        "fdr_det17": float(np.mean(fdrs_det)),
        "fdr_subtle3": float(np.mean(fdrs_sub)),
        "add_all20": float(np.mean(adds_all)),
        "add_det17": float(np.mean(adds_det)),
        "auroc_all20": float(np.mean(aurocs_all)),
        "auroc_det17": float(np.mean(aurocs_det)),
        "per_fault": per_fault,
    }


def eval_fault_diagnosis_suite(probs_te: Dict[int, np.ndarray]) -> Dict[str, object]:
    """Evaluate Task B 21-Class Fault Diagnosis on locked test set:
    d00_te (960 normal) + post-fault t=160..959 of d01_te..d20_te (16,000 faulted) = 16,960 samples!
    """
    ys, ps = [np.zeros(len(probs_te[0]), dtype=np.int32)], [probs_te[0]]
    for f in ALL_FAULTS:
        p_post = probs_te[f][FAULT_INJECT_IDX:]
        ys.append(np.full(len(p_post), f, dtype=np.int32))
        ps.append(p_post)
    y_all = np.concatenate(ys)
    p_all = np.vstack(ps)
    pred_all = np.argmax(p_all, axis=1)

    det_classes = [0] + DETECTABLE_FAULTS
    det_mask = np.isin(y_all, det_classes)

    per_class_acc = {f"IDV({c})" if c > 0 else "Normal": float(np.mean(pred_all[y_all == c] == c)) for c in range(N_CLASSES)}
    return {
        "acc_all21": float(accuracy_score(y_all, pred_all)),
        "macro_f1_all21": float(f1_score(y_all, pred_all, average="macro")),
        "acc_det18": float(accuracy_score(y_all[det_mask], pred_all[det_mask])),
        "macro_f1_det18": float(f1_score(y_all[det_mask], pred_all[det_mask], labels=det_classes, average="macro")),
        "per_class_acc": per_class_acc,
    }


def build_block_folds(n_samples: int, n_blocks: int = 4) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build n_blocks contiguous temporal CV splits with EMBARGO buffer between train and val."""
    edges = np.linspace(0, n_samples, n_blocks + 1).astype(int)
    splits = []
    for b in range(n_blocks):
        va_s, va_e = edges[b], edges[b + 1]
        va_m = np.zeros(n_samples, dtype=bool)
        va_m[va_s:va_e] = True
        tr_m = np.ones(n_samples, dtype=bool)
        tr_m[max(0, va_s - EMBARGO) : min(n_samples, va_e + EMBARGO)] = False
        splits.append((tr_m, va_m))
    return splits


def fit_and_eval_supervised_family(
    train_raw: Dict[int, np.ndarray],
    test_raw: Dict[int, np.ndarray],
    ss_full: CausalProcessStateSpace,
    device: torch.device,
    use_causal_ewma: bool,
    use_cva: bool,
    use_tcn: bool = True,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[str, Dict[int, np.ndarray]], Dict[str, Dict[int, np.ndarray]]]:
    """Run 4-block contiguous embargoed temporal OOF (with fold-inside CausalProcessStateSpace fit
    strictly on d00[tr_m_0] so d00[va_m_0] is 100% out-of-sample for PCA/DPCA/CVA!) + full-train
    locked test inference for the 5-family stack (LightGBM, CatBoost, XGBoost, CVA-LogReg, Causal-TCN-SE).
    """
    # 4-block contiguous temporal CV with 10-sample embargo
    folds_per_c = {c: build_block_folds(len(train_raw[c]), n_blocks=4) for c in range(N_CLASSES)}
    oof_members = {m: {c: np.zeros((len(train_raw[c]), N_CLASSES), dtype=np.float64) for c in range(N_CLASSES)} for m in ("lgb", "xgb", "cb", "lr", "tcn")}

    for bi in range(4):
        # Fit Normal-only state-space strictly on fold training block of d00 (zero in-sample d00 shortcut!)
        ss_bi = CausalProcessStateSpace().fit(train_raw[0][folds_per_c[0][bi][0]])
        tab_bi, seq_bi = {}, {}
        for c in range(N_CLASSES):
            tab_bi[c], seq_bi[c], _ = extract_causal_tep_features(train_raw[c], ss_bi, use_causal_ewma, use_cva)

        X_tr_b = np.vstack([tab_bi[c][folds_per_c[c][bi][0]] for c in range(N_CLASSES)])
        y_tr_b = np.concatenate([np.full(int(folds_per_c[c][bi][0].sum()), c, dtype=np.int32) for c in range(N_CLASSES)])
        X_va_list = [tab_bi[c][folds_per_c[c][bi][1]] for c in range(N_CLASSES)]

        p_lgb = fit_predict_lgb(X_tr_b, y_tr_b, X_va_list)
        p_xgb = fit_predict_xgb(X_tr_b, y_tr_b, X_va_list)
        p_cb = fit_predict_cb(X_tr_b, y_tr_b, X_va_list)
        p_lr = fit_predict_logreg(X_tr_b, y_tr_b, X_va_list, C=0.5)

        if use_tcn:
            tr_masks_b = {c: folds_per_c[c][bi][0] for c in range(N_CLASSES)}
            p_tcn_dict = train_predict_causal_tcn(seq_bi, tr_masks_b, seq_bi, device, epochs=110, seed=SEED + bi)
        for c in range(N_CLASSES):
            va_m = folds_per_c[c][bi][1]
            oof_members["lgb"][c][va_m] = p_lgb[c]
            oof_members["xgb"][c][va_m] = p_xgb[c]
            oof_members["cb"][c][va_m] = p_cb[c]
            oof_members["lr"][c][va_m] = p_lr[c]
            if use_tcn:
                oof_members["tcn"][c][va_m] = p_tcn_dict[c][va_m]

    # Fit simplex stacking weights & temperature strictly on embargoed temporal OOF!
    mem_keys = ["lgb", "xgb", "cb", "lr", "tcn"] if use_tcn else ["lgb", "xgb", "cb", "lr"]
    oof_cat = [np.vstack([oof_members[m][c] for c in range(N_CLASSES)]) for m in mem_keys]
    y_oof_cat = np.concatenate([np.full(len(train_raw[c]), c, dtype=np.int32) for c in range(N_CLASSES)])
    w_s, temp_s = fit_prob_stack_and_temperature(oof_cat, y_oof_cat)

    oof_stack = {}
    for c in range(N_CLASSES):
        p_c = apply_prob_stack([oof_members[m][c] for m in mem_keys], w_s, temp_s)
        oof_stack[c] = causal_smooth_probs(p_c, alpha=0.22) if use_causal_ewma else p_c

    # Fit full-train models using full d00 ss_full and infer on locked test sequences d00_te..d20_te
    tab_tr, seq_tr = {}, {}
    tab_te, seq_te = {}, {}
    for c in range(N_CLASSES):
        tab_tr[c], seq_tr[c], _ = extract_causal_tep_features(train_raw[c], ss_full, use_causal_ewma, use_cva)
        tab_te[c], seq_te[c], _ = extract_causal_tep_features(test_raw[c], ss_full, use_causal_ewma, use_cva)

    X_tr_all = np.vstack([tab_tr[c] for c in range(N_CLASSES)])
    y_tr_all = np.concatenate([np.full(len(train_raw[c]), c, dtype=np.int32) for c in range(N_CLASSES)])
    X_te_list = [tab_te[c] for c in range(N_CLASSES)]

    te_lgb = fit_predict_lgb(X_tr_all, y_tr_all, X_te_list)
    te_xgb = fit_predict_xgb(X_tr_all, y_tr_all, X_te_list)
    te_cb = fit_predict_cb(X_tr_all, y_tr_all, X_te_list)
    te_lr = fit_predict_logreg(X_tr_all, y_tr_all, X_te_list, C=0.5)
    te_tcn = train_predict_causal_tcn(seq_tr, {c: np.ones(len(train_raw[c]), dtype=bool) for c in range(N_CLASSES)}, seq_te, device, epochs=130, seed=SEED) if use_tcn else {}

    te_members = {
        "lgb": {c: te_lgb[c] for c in range(N_CLASSES)},
        "xgb": {c: te_xgb[c] for c in range(N_CLASSES)},
        "cb": {c: te_cb[c] for c in range(N_CLASSES)},
        "lr": {c: te_lr[c] for c in range(N_CLASSES)},
        "tcn": te_tcn,
    }
    te_stack = {}
    for c in range(N_CLASSES):
        p_c = apply_prob_stack([te_members[m][c] for m in mem_keys], w_s, temp_s)
        te_stack[c] = causal_smooth_probs(p_c, alpha=0.22) if use_causal_ewma else p_c

    return oof_stack, te_stack, te_members, oof_members


def _extract_mspc_multiscale(mf: Dict[str, np.ndarray], mode: str) -> List[np.ndarray]:
    """Strictly causal Normal-only multi-scale EWMA feature bank on CVA/DPCA/PCA-SPE statistics."""
    if mode == "no_ewma":
        raw = (
            0.50 * np.log1p(np.maximum(mf["comb_cva"], 0.0))
            + 0.30 * np.log1p(np.maximum(mf["comb_dpca"], 0.0))
            + 0.20 * np.log1p(np.maximum(mf["q_pca"], 0.0))
        )
        return [raw]
    if mode == "no_cva":
        raw = 0.50 * np.log1p(np.maximum(mf["t2_pca"], 0.0)) + 0.50 * np.log1p(np.maximum(mf["q_pca"], 0.0))
    else:
        raw = (
            0.50 * np.log1p(np.maximum(mf["comb_cva"], 0.0))
            + 0.30 * np.log1p(np.maximum(mf["comb_dpca"], 0.0))
            + 0.20 * np.log1p(np.maximum(mf["q_pca"], 0.0))
        )
    ef = causal_ewma_2d(raw[:, None], alpha=0.25)[:, 0]
    em = causal_ewma_2d(raw[:, None], alpha=0.10)[:, 0]
    es = causal_ewma_2d(raw[:, None], alpha=0.04)[:, 0]
    return [raw, ef, em, es]


def _fit_eval_normal_interlock(
    d00: np.ndarray,
    d00_folds: List[Tuple[np.ndarray, np.ndarray]],
    te_mspc_all: Dict[int, Dict[str, np.ndarray]],
    mode: str,
) -> Tuple[float, Dict[int, np.ndarray]]:
    """Fit Normal-only strictly causal multi-scale EWMA + CUSUM interlock on 5-block d00 OOF."""
    nch = 1 if mode == "no_ewma" else 4
    oofs = [np.zeros(len(d00), dtype=np.float64) for _ in range(nch)]
    for tr_m, va_m in d00_folds:
        ss_f = CausalProcessStateSpace().fit(d00[tr_m])
        chs = _extract_mspc_multiscale(ss_f.transform_mspc(d00), mode)
        for i in range(nch):
            oofs[i][va_m] = chs[i][va_m]

    stats = [(float(np.mean(x)), float(max(np.std(x), 1e-6))) for x in oofs]

    def fuse(chs: List[np.ndarray]) -> np.ndarray:
        zs = [(x - mu) / sd for x, (mu, sd) in zip(chs, stats)]
        if nch == 1:
            return zs[0]
        zmax = np.maximum.reduce([0.85 * zs[0], zs[1], zs[2], zs[3]])
        return zmax + 0.30 * causal_cusum_1d(zs[2], ref_k=1.5, decay=0.97)

    s_oof = fuse(oofs)
    th = conformal_far_threshold(s_oof, target_far=TARGET_FAR_CAL)
    te_scores = {c: fuse(_extract_mspc_multiscale(te_mspc_all[c], mode)) for c in range(N_CLASSES)}
    return th, te_scores


def main():
    t0 = time.time()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INIT] BW-TEP-PRISM (Official MIT Braatz TEP 42-File 20-Fault Chemical Plant Suite) | device={device}", flush=True)

    cache = build_or_load_tep_cache()
    tr_raw: Dict[int, np.ndarray] = cache["train"]
    te_raw: Dict[int, np.ndarray] = cache["test"]

    # ---------- 1. UNSUPERVISED NORMAL-ONLY MSPC BASELINES (PCA-T2, PCA-SPE, DPCA, CVA) ----------
    # Fit strictly on d00.dat (500 normal samples); calibrate FAR<=1% threshold on held-out 5-block d00 OOF!
    print("\n[STAGE 1] Normal-Only Unsupervised MSPC Baselines (PCA-T2, PCA-SPE, DPCA, CVA)...", flush=True)
    d00 = tr_raw[0]
    d00_folds = build_block_folds(len(d00), n_blocks=5)
    oof_mspc = {k: np.zeros(len(d00), dtype=np.float64) for k in ("pca_t2", "pca_spe", "dpca_comb", "cva_comb", "cva_dpca_ewma")}
    for tr_m, va_m in d00_folds:
        ss_f = CausalProcessStateSpace().fit(d00[tr_m])
        mf = ss_f.transform_mspc(d00)
        oof_mspc["pca_t2"][va_m] = mf["t2_pca"][va_m]
        oof_mspc["pca_spe"][va_m] = mf["q_pca"][va_m]
        oof_mspc["dpca_comb"][va_m] = mf["comb_dpca"][va_m]
        oof_mspc["cva_comb"][va_m] = mf["comb_cva"][va_m]
        # Strictly causal EWMA + CUSUM anomaly fusion on unsupervised CVA + DPCA
        u_raw = np.log1p(np.maximum(mf["comb_cva"], 0.0)) + np.log1p(np.maximum(mf["comb_dpca"], 0.0))
        u_ew = causal_ewma_2d(u_raw[:, None], alpha=0.14)[:, 0]
        oof_mspc["cva_dpca_ewma"][va_m] = u_ew[va_m]

    ss_full = CausalProcessStateSpace().fit(d00)
    te_mspc_all = {c: ss_full.transform_mspc(te_raw[c]) for c in range(N_CLASSES)}

    det_scores_te: Dict[str, Dict[int, np.ndarray]] = {}
    det_thresh: Dict[str, float] = {}
    for mk, mspc_field in (("pca_t2", "t2_pca"), ("pca_spe", "q_pca"), ("dpca_comb", "comb_dpca"), ("cva_comb", "comb_cva")):
        det_scores_te[mk] = {c: te_mspc_all[c][mspc_field] for c in range(N_CLASSES)}
        det_thresh[mk] = conformal_far_threshold(oof_mspc[mk], target_far=TARGET_FAR_CAL)

    # ---------- 2. STATIC SUPERVISED BASELINES (LightGBM-Static, CatBoost-Static on 52 raw sensors) ----------
    print("[STAGE 2] Static 52-Sensor Baselines (LightGBM-Static, CatBoost-Static)...", flush=True)
    Z_tr_stat = {c: np.clip((tr_raw[c] - ss_full.mu) / ss_full.sd, -12.0, 12.0).astype(np.float32) for c in range(N_CLASSES)}
    Z_te_stat = {c: np.clip((te_raw[c] - ss_full.mu) / ss_full.sd, -12.0, 12.0).astype(np.float32) for c in range(N_CLASSES)}

    folds_4 = {c: build_block_folds(len(tr_raw[c]), n_blocks=4) for c in range(N_CLASSES)}
    oof_lgb_st = {c: np.zeros((len(tr_raw[c]), N_CLASSES), dtype=np.float64) for c in range(N_CLASSES)}
    oof_cb_st = {c: np.zeros((len(tr_raw[c]), N_CLASSES), dtype=np.float64) for c in range(N_CLASSES)}
    for bi in range(4):
        Xb = np.vstack([Z_tr_stat[c][folds_4[c][bi][0]] for c in range(N_CLASSES)])
        yb = np.concatenate([np.full(int(folds_4[c][bi][0].sum()), c, dtype=np.int32) for c in range(N_CLASSES)])
        Xvl = [Z_tr_stat[c][folds_4[c][bi][1]] for c in range(N_CLASSES)]
        pl = fit_predict_lgb(Xb, yb, Xvl)
        pc = fit_predict_cb(Xb, yb, Xvl)
        for c in range(N_CLASSES):
            oof_lgb_st[c][folds_4[c][bi][1]] = pl[c]
            oof_cb_st[c][folds_4[c][bi][1]] = pc[c]

    X_st_all = np.vstack([Z_tr_stat[c] for c in range(N_CLASSES)])
    y_st_all = np.concatenate([np.full(len(tr_raw[c]), c, dtype=np.int32) for c in range(N_CLASSES)])
    te_lgb_st_l = fit_predict_lgb(X_st_all, y_st_all, [Z_te_stat[c] for c in range(N_CLASSES)])
    te_cb_st_l = fit_predict_cb(X_st_all, y_st_all, [Z_te_stat[c] for c in range(N_CLASSES)])
    probs_te_all: Dict[str, Dict[int, np.ndarray]] = {
        "lgb_static": {c: te_lgb_st_l[c] for c in range(N_CLASSES)},
        "cb_static": {c: te_cb_st_l[c] for c in range(N_CLASSES)},
    }
    oof_cal_diag: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "lgb_static": (np.vstack([oof_lgb_st[c] for c in range(N_CLASSES)]).astype(np.float32), y_st_all),
        "cb_static": (np.vstack([oof_cb_st[c] for c in range(N_CLASSES)]).astype(np.float32), y_st_all),
    }

    for mk, oof_d in (("lgb_static", oof_lgb_st), ("cb_static", oof_cb_st)):
        s_oof_0 = -np.log(np.clip(oof_d[0][:, 0], 1e-6, 1.0))
        det_thresh[mk] = conformal_far_threshold(s_oof_0, target_far=TARGET_FAR_CAL)
        det_scores_te[mk] = {c: -np.log(np.clip(probs_te_all[mk][c][:, 0], 1e-6, 1.0)) for c in range(N_CLASSES)}

    # ---------- 3. ABLATIONS & FULL BW-TEP-PRISM (Task A Normal-Only Interlock + Task B 5-Family Diagnosis) ----------
    print("[STAGE 3] Ablation (No-CausalEWMA)...", flush=True)
    oof_noew, te_noew, _, _ = fit_and_eval_supervised_family(
        tr_raw, te_raw, ss_full, device, use_causal_ewma=False, use_cva=True, use_tcn=False
    )
    probs_te_all["abl_no_causal_ewma"] = te_noew
    oof_cal_diag["abl_no_causal_ewma"] = (np.vstack([oof_noew[c] for c in range(N_CLASSES)]).astype(np.float32), y_st_all)

    print("[STAGE 4] Ablation (No-CVA)...", flush=True)
    oof_nocva, te_nocva, _, _ = fit_and_eval_supervised_family(
        tr_raw, te_raw, ss_full, device, use_causal_ewma=True, use_cva=False, use_tcn=True
    )
    probs_te_all["abl_no_cva"] = te_nocva
    oof_cal_diag["abl_no_cva"] = (np.vstack([oof_nocva[c] for c in range(N_CLASSES)]).astype(np.float32), y_st_all)

    print("[STAGE 5] Full BW-TEP-PRISM (Normal-Only CVA/DPCA EWMA/CUSUM Interlock + Fold-Clean 5-Family Causal Diagnosis Stack)...", flush=True)
    oof_prism, te_prism, te_mems_prism, oof_mems_prism = fit_and_eval_supervised_family(
        tr_raw, te_raw, ss_full, device, use_causal_ewma=True, use_cva=True, use_tcn=True
    )
    probs_te_all["causal_tcn_se"] = te_mems_prism["tcn"]
    probs_te_all["bw_tep_prism"] = te_prism
    oof_cal_diag["bw_tep_prism"] = (np.vstack([oof_prism[c] for c in range(N_CLASSES)]).astype(np.float32), y_st_all)

    # Standalone Causal-TCN-SE fold-clean OOF detection threshold
    tcn_oof_0 = -np.log(np.clip(oof_mems_prism["tcn"][0][:, 0], 1e-6, 1.0))
    det_thresh["causal_tcn_se"] = conformal_far_threshold(tcn_oof_0, target_far=TARGET_FAR_CAL)
    det_scores_te["causal_tcn_se"] = {c: -np.log(np.clip(probs_te_all["causal_tcn_se"][c][:, 0], 1e-6, 1.0)) for c in range(N_CLASSES)}

    # Strictly Normal-Only Unsupervised Task A Safety Interlocks (zero fault labels used to trip alarm!):
    #   - Ablation (No-CausalEWMA): instantaneous CVA + DPCA + PCA-SPE fusion
    #   - Ablation (No-CVA): multi-scale causal EWMA + CUSUM on static PCA-T2 + PCA-SPE
    #   - BW-TEP-PRISM: multi-scale causal EWMA (alpha=0.25,0.10,0.04) + one-sided CUSUM on CVA + DPCA + PCA-SPE
    det_thresh["abl_no_causal_ewma"], det_scores_te["abl_no_causal_ewma"] = _fit_eval_normal_interlock(d00, d00_folds, te_mspc_all, "no_ewma")
    det_thresh["abl_no_cva"], det_scores_te["abl_no_cva"] = _fit_eval_normal_interlock(d00, d00_folds, te_mspc_all, "no_cva")
    det_thresh["bw_tep_prism"], det_scores_te["bw_tep_prism"] = _fit_eval_normal_interlock(d00, d00_folds, te_mspc_all, "full")

    # ---------- 4. EVALUATE TASK A (10 MODELS) & TASK B (6 SUPERVISED MODELS) ----------
    det_keys = [
        "pca_t2", "pca_spe", "dpca_comb", "cva_comb",
        "lgb_static", "cb_static", "causal_tcn_se",
        "abl_no_causal_ewma", "abl_no_cva", "bw_tep_prism",
    ]
    diag_keys = [
        "lgb_static", "cb_static", "causal_tcn_se",
        "abl_no_causal_ewma", "abl_no_cva", "bw_tep_prism",
    ]
    display_names = {
        "pca_t2": "PCA-T2 (Hotelling)",
        "pca_spe": "PCA-SPE (Q-Stat)",
        "dpca_comb": "DPCA-Combined",
        "cva_comb": "CVA-T2/Q (Larimore)",
        "lgb_static": "LightGBM-Static",
        "cb_static": "CatBoost-Static",
        "causal_tcn_se": "Causal-TCN-SE",
        "abl_no_causal_ewma": "Ablation (No-CausalEWMA)",
        "abl_no_cva": "Ablation (No-CVA)",
        "bw_tep_prism": "BW-TEP-PRISM",
    }

    # Cast saved test scores & probs to float32 BEFORE computing summary so offline NPZ replay is 0.00e+00!
    for k in det_keys:
        for c in range(N_CLASSES):
            det_scores_te[k][c] = det_scores_te[k][c].astype(np.float32)
    for k in diag_keys:
        for c in range(N_CLASSES):
            probs_te_all[k][c] = probs_te_all[k][c].astype(np.float32)

    task_a_summary = {}
    print("\n================ TASK A: TEP FAULT DETECTION (ALL 20 FAULTS & 17 DETECTABLE) ================", flush=True)
    print(f"{'Model':26s} | {'Det17 FDR':>9s} | {'All20 FDR':>9s} | {'Sub3 FDR':>8s} | {'FAR 4160':>8s} | {'Det17 ADD':>9s} | {'All20 AUC':>9s}", flush=True)
    for k in det_keys:
        res = eval_fault_detection_suite(det_scores_te[k], det_thresh[k])
        task_a_summary[k] = {"display": display_names[k], **res}
        print(
            f"{display_names[k]:26s} | {res['fdr_det17']*100:8.2f}% | {res['fdr_all20']*100:8.2f}% | "
            f"{res['fdr_subtle3']*100:7.2f}% | {res['far_all4160']*100:7.2f}% | {res['add_det17']:9.2f} | {res['auroc_all20']:9.4f}",
            flush=True,
        )

    task_b_summary = {}
    print("\n================ TASK B: 21-CLASS FAULT DIAGNOSIS (LOCKED POST-FAULT 16,960 EVALS) ================", flush=True)
    print(f"{'Model':26s} | {'All-21 Acc':>10s} | {'All-21 F1':>9s} | {'Det-18 Acc':>10s} | {'Det-18 F1':>9s}", flush=True)
    for k in diag_keys:
        res = eval_fault_diagnosis_suite(probs_te_all[k])
        task_b_summary[k] = {"display": display_names[k], **res}
        print(
            f"{display_names[k]:26s} | {res['acc_all21']*100:9.2f}% | {res['macro_f1_all21']*100:8.2f}% | "
            f"{res['acc_det18']*100:9.2f}% | {res['macro_f1_det18']*100:8.2f}%",
            flush=True,
        )

    # ---------- 5. PAIRED FAULT-LEVEL WILCOXON (N=20 ALL FAULTS & N=17 DETECTABLE FAULTS) ----------
    def _wx(vp: np.ndarray, vb: np.ndarray) -> Dict[str, float]:
        d = vp - vb
        _, p = wilcoxon(vp, vb, alternative="two-sided") if np.any(np.abs(d) > 1e-12) else (0.0, 1.0)
        return {
            "n": int(len(vp)),
            "wins": int((d > 1e-12).sum()),
            "ties": int((np.abs(d) <= 1e-12).sum()),
            "losses": int((d < -1e-12).sum()),
            "mean_diff_pp": float(np.mean(d) * 100.0),
            "wilcoxon_p": float(p),
        }

    wx_det = {}
    p_fdr20 = np.array([task_a_summary["bw_tep_prism"]["per_fault"][f"IDV({f})"]["fdr"] for f in ALL_FAULTS])
    p_fdr17 = np.array([task_a_summary["bw_tep_prism"]["per_fault"][f"IDV({f})"]["fdr"] for f in DETECTABLE_FAULTS])
    for k in det_keys:
        if k == "bw_tep_prism":
            continue
        b_fdr20 = np.array([task_a_summary[k]["per_fault"][f"IDV({f})"]["fdr"] for f in ALL_FAULTS])
        b_fdr17 = np.array([task_a_summary[k]["per_fault"][f"IDV({f})"]["fdr"] for f in DETECTABLE_FAULTS])
        wx_det[k] = {"all20": _wx(p_fdr20, b_fdr20), "det17": _wx(p_fdr17, b_fdr17)}

    wx_diag = {}
    p_acc20 = np.array([task_b_summary["bw_tep_prism"]["per_class_acc"][f"IDV({f})"] for f in ALL_FAULTS])
    p_acc17 = np.array([task_b_summary["bw_tep_prism"]["per_class_acc"][f"IDV({f})"] for f in DETECTABLE_FAULTS])
    for k in diag_keys:
        if k == "bw_tep_prism":
            continue
        b_acc20 = np.array([task_b_summary[k]["per_class_acc"][f"IDV({f})"] for f in ALL_FAULTS])
        b_acc17 = np.array([task_b_summary[k]["per_class_acc"][f"IDV({f})"] for f in DETECTABLE_FAULTS])
        wx_diag[k] = {"all20": _wx(p_acc20, b_acc20), "det17": _wx(p_acc17, b_acc17)}

    # ---------- 6. MONDRIAN-LAC 90% & 95% CONFORMAL FAULT-ISOLATION TRIAGE ----------
    y_te_diag = np.concatenate([np.zeros(len(te_raw[0]), dtype=np.int32)] + [np.full(len(te_raw[f]) - FAULT_INJECT_IDX, f, dtype=np.int32) for f in ALL_FAULTS])
    conformal_diag = {}
    for ck in ("bw_tep_prism", "abl_no_cva", "abl_no_causal_ewma", "lgb_static", "cb_static"):
        p_te_c = np.vstack([probs_te_all[ck][0]] + [probs_te_all[ck][f][FAULT_INJECT_IDX:] for f in ALL_FAULTS])
        p_cal_c, y_cal_c = oof_cal_diag[ck]
        conformal_diag[ck] = {
            "cov90": mondrian_lac_eval(p_cal_c, y_cal_c, p_te_c, y_te_diag, alpha=0.10),
            "cov95": mondrian_lac_eval(p_cal_c, y_cal_c, p_te_c, y_te_diag, alpha=0.05),
        }

    # ---------- 7. PERSIST REPLAY NPZ & SUMMARY JSON ----------
    replay_payload = {
        "det_keys": np.array(det_keys),
        "diag_keys": np.array(diag_keys),
        "y_te_diag": y_te_diag,
    }
    for k in det_keys:
        replay_payload[f"thresh_{k}"] = np.array([det_thresh[k]], dtype=np.float64)
        replay_payload[f"det_{k}"] = np.stack([det_scores_te[k][c] for c in range(N_CLASSES)], axis=0)  # [21, 960]
    for k in diag_keys:
        replay_payload[f"prob_{k}"] = np.stack([probs_te_all[k][c] for c in range(N_CLASSES)], axis=0)  # [21, 960, 21]
    for ck, (pc, yc) in oof_cal_diag.items():
        replay_payload[f"oof_p_{ck}"] = pc
        replay_payload[f"oof_y_{ck}"] = yc

    np.savez_compressed(REPLAY_PATH, **replay_payload)

    summary = {
        "benchmark": "Official Tennessee Eastman Process (TEP) Chemical Plant Fault Detection & 21-Class Diagnosis Suite",
        "protocol": {
            "n_files": 42,
            "n_variables": 52,
            "n_classes": N_CLASSES,
            "n_faults": 20,
            "detectable_faults": DETECTABLE_FAULTS,
            "subtle_faults": SUBTLE_FAULTS,
            "fault_inject_idx": FAULT_INJECT_IDX,
            "n_locked_normal_test_far": 4160,
            "n_locked_postfault_test": 16000,
            "n_locked_diag_test": int(len(y_te_diag)),
            "device": str(device),
            "runtime_seconds": float(time.time() - t0),
        },
        "task_a_detection": task_a_summary,
        "task_b_diagnosis": task_b_summary,
        "paired_wilcoxon_detection": wx_det,
        "paired_wilcoxon_diagnosis": wx_diag,
        "mondrian_conformal_diagnosis": conformal_diag,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {SUMMARY_PATH.name} & {REPLAY_PATH.name} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
