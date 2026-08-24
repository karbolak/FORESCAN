# forescan_pipeline_multisubject.py
#
# Multi-subject training + subject-held-out evaluation for:
#   - LOGREG on hand-crafted window features
#   - TCN on raw window sequences
#
# Overload definition (final configuration):
#   - Hysteresis on pupil z-score: enter when >= high_percentile, exit when < low_percentile
#   - Optional slope gate on entry (reduces "flat high" episodes)
#
# Labels:
#   - Early warning: y_window = 1 if an overload onset occurs within (horizon_s + early_window_s)
#     after the window end (causal, t = end of window)
#
# Trigger policies (3):
#   A) A_threshold: fixed threshold on risk, with cooldown
#   B) B_hysteresis: hysteresis on risk (hi/lo), with cooldown
#   C) C_budget_ranked: global ranked triggers under cooldown until budget_tpm satisfied
#
# Evaluation:
#   - Train/Val/Test split is by SUBJECT (prevents subject leakage)
#   - Reports AUC-PR (per subject + macro), baseline slope AUC-PR
#   - For each policy: early recall, median lead-to-onset, triggers/min
#
# Requires: numpy pandas scipy scikit-learn matplotlib
# For TCN:  pip install torch
#
# Example:
#   python forescan_pipeline_multisubject.py --root ./ds003838 --model both \
#       --win_s 5.0 --step_s 1.0 --horizon_s 2.5 --early_window_s 2.0 \
#       --high_percentile 95 --low_percentile 90 --slope_gate \
#       --cooldown_s 10 --budget_tpm 6 --epochs 20 --lr 3e-4
#
# Tip:
#   Start with --model both and one seed, then run 3 seeds for stability.

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score


# -----------------------------
# Data loading + preprocessing
# -----------------------------
def load_sfreq(eyetrack_json: Path, default=120.0) -> float:
    """Try to read SamplingFrequency from *_eyetrack.json; fall back to default."""
    if eyetrack_json.exists():
        with open(eyetrack_json, "r") as f:
            meta = json.load(f)
        if "SamplingFrequency" in meta:
            return float(meta["SamplingFrequency"])
    return float(default)


def load_subject(root: Path, sub: str):
    pupil_path = root / sub / "pupil" / f"{sub}_task-memory_pupil.tsv"
    events_path = root / sub / "pupil" / f"{sub}_task-memory_events.tsv"
    eyetrack_json = root / sub / "pupil" / f"{sub}_task-memory_eyetrack.json"

    if not pupil_path.exists():
        raise FileNotFoundError(pupil_path)
    if not events_path.exists():
        raise FileNotFoundError(events_path)

    sfreq = load_sfreq(eyetrack_json, default=120.0)

    df = pd.read_csv(pupil_path, sep="\t", low_memory=False)
    events = pd.read_csv(events_path, sep="\t")

    # Choose pupil diameter (2D) if possible
    if "diameter" in df.columns:
        pupil = pd.to_numeric(df["diameter"], errors="coerce").to_numpy().copy()
    elif "diameter_3d" in df.columns:
        pupil = pd.to_numeric(df["diameter_3d"], errors="coerce").to_numpy().copy()
    else:
        raise RuntimeError(f"{sub}: No 'diameter' or 'diameter_3d' in pupil TSV.")

    # Mask bad samples
    if "confidence" in df.columns:
        conf = pd.to_numeric(df["confidence"], errors="coerce").to_numpy()
        pupil[conf < 0.6] = np.nan
    if "blink" in df.columns:
        blink = pd.to_numeric(df["blink"], errors="coerce").to_numpy()
        pupil[blink == 1] = np.nan

    # Interpolate NaNs
    x = np.arange(len(pupil))
    nans = np.isnan(pupil)
    if np.any(nans) and np.any(~nans):
        pupil[nans] = np.interp(x[nans], x[~nans], pupil[~nans])

    # Smooth lightly (~20 ms)
    sigma = max(1, int(0.02 * sfreq))
    pupil_smooth = gaussian_filter1d(pupil, sigma=sigma)

    # Z-score per subject
    mu, sd = np.mean(pupil_smooth), np.std(pupil_smooth) + 1e-8
    pupil_z = (pupil_smooth - mu) / sd

    return pupil_z.astype(np.float32), events, float(sfreq)


# -----------------------------
# Overload definition (hysteresis + optional slope gate)
# -----------------------------
def find_overload_episodes_hysteresis(
    pupil_z: np.ndarray,
    sfreq: float,
    high_percentile: float = 95.0,
    low_percentile: float = 90.0,
    min_episode_s: float = 0.5,
    merge_gap_s: float = 0.25,
    slope_gate: bool = False,
    slope_gate_lag_s: float = 0.5,
    slope_gate_min_dz: float = 0.05,
) -> Tuple[List[Tuple[float, float]], float, float]:
    """
    Hysteresis overload:
      - enter when pupil_z >= z_hi
      - exit when pupil_z <  z_lo
    Optional slope gate on entry: require pupil_z[t] - pupil_z[t-lag] >= slope_gate_min_dz

    Returns:
      episodes: list of (onset_s, duration_s)
      z_hi, z_lo
    """
    z_hi = float(np.percentile(pupil_z, high_percentile))
    z_lo = float(np.percentile(pupil_z, low_percentile))
    if z_lo > z_hi:
        z_lo, z_hi = z_hi, z_lo

    n = len(pupil_z)
    in_ep = False
    start = None
    episodes_idx = []

    lag = int(max(1, slope_gate_lag_s * sfreq))
    min_len = int(min_episode_s * sfreq)
    merge_gap = int(merge_gap_s * sfreq)

    def gate_ok(i: int) -> bool:
        if not slope_gate:
            return True
        j = max(0, i - lag)
        return float(pupil_z[i] - pupil_z[j]) >= float(slope_gate_min_dz)

    i = 0
    while i < n:
        if not in_ep:
            if pupil_z[i] >= z_hi and gate_ok(i):
                in_ep = True
                start = i
        else:
            if pupil_z[i] < z_lo:
                end = i - 1
                if start is not None and (end - start + 1) >= min_len:
                    episodes_idx.append((start, end))
                in_ep = False
                start = None
        i += 1

    # close if ended in-episode
    if in_ep and start is not None:
        end = n - 1
        if (end - start + 1) >= min_len:
            episodes_idx.append((start, end))

    # merge gaps
    if not episodes_idx:
        return [], z_hi, z_lo

    merged = []
    cur_s, cur_e = episodes_idx[0]
    for s, e in episodes_idx[1:]:
        if s - cur_e <= merge_gap:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))

    episodes = [(s / sfreq, (e - s + 1) / sfreq) for (s, e) in merged]
    return episodes, z_hi, z_lo


# -----------------------------
# Windowing + labels
# -----------------------------
def window_features(pupil_z: np.ndarray, sfreq: float, win_s=5.0, step_s=1.0):
    win = int(win_s * sfreq)
    step = int(step_s * sfreq)

    feats = []
    t_idx = []
    for start in range(0, len(pupil_z) - win, step):
        seg = pupil_z[start : start + win]
        m = float(np.mean(seg))
        s = float(np.std(seg))
        slope = float(np.polyfit(np.arange(len(seg)), seg, 1)[0])
        v = float(np.mean(np.abs(np.diff(seg))))
        p95 = float(np.percentile(seg, 95))
        feats.append([m, s, slope, v, p95])
        t_idx.append(start + win - 1)  # end-of-window
    return np.asarray(feats, dtype=np.float32), np.asarray(t_idx, dtype=np.int64)


def window_sequences(pupil_z: np.ndarray, sfreq: float, win_s=5.0, step_s=1.0):
    win = int(win_s * sfreq)
    step = int(step_s * sfreq)

    starts = np.arange(0, len(pupil_z) - win, step, dtype=np.int64)
    X = np.empty((len(starts), win), dtype=np.float32)
    t_idx = starts + win - 1

    for i, s in enumerate(starts):
        X[i] = pupil_z[s : s + win].astype(np.float32)

    return X, t_idx


def build_window_labels_earlywarning(
    t_idx: np.ndarray,
    overload_episodes: List[Tuple[float, float]],
    sfreq: float,
    horizon_s: float,
    early_window_s: float,
) -> np.ndarray:
    """
    y_window[i]=1 if there exists overload onset within:
        (t_i, t_i + horizon_s + early_window_s]
    where t_i is end-of-window time index in samples.
    """
    if len(t_idx) == 0:
        return np.zeros((0,), dtype=np.int64)

    onsets = np.array([int(o * sfreq) for (o, _d) in overload_episodes], dtype=np.int64)
    onsets.sort()
    if len(onsets) == 0:
        return np.zeros((len(t_idx),), dtype=np.int64)

    max_dt = int((horizon_s + early_window_s) * sfreq)
    y = np.zeros((len(t_idx),), dtype=np.int64)

    # two-pointer scan
    j = 0
    for i, ti in enumerate(t_idx):
        # advance j to first onset > ti
        while j < len(onsets) and onsets[j] <= ti:
            j += 1
        if j < len(onsets) and (onsets[j] - ti) <= max_dt:
            y[i] = 1

    return y


# -----------------------------
# Baseline risk
# -----------------------------
def heuristic_risk_slope(pupil_z: np.ndarray, t_idx: np.ndarray, sfreq: float):
    """Reactive baseline: risk ~ recent slope (fast increases)."""
    lag = int(1.0 * sfreq)
    idx0 = np.clip(t_idx - lag, 0, len(pupil_z) - 1)
    slope = pupil_z[t_idx] - pupil_z[idx0]
    return 1.0 / (1.0 + np.exp(-3.0 * slope))


# -----------------------------
# Triggers + metrics
# -----------------------------
def simulate_triggers_threshold(
    risk: np.ndarray, t_idx: np.ndarray, sfreq: float, thr: float, cooldown_s: float
) -> np.ndarray:
    cooldown = int(cooldown_s * sfreq)
    out = []
    last = -10**18
    for r, ti in zip(risk, t_idx):
        if r >= thr and (ti - last) >= cooldown:
            out.append(int(ti))
            last = int(ti)
    return np.asarray(out, dtype=np.int64)


def simulate_triggers_hysteresis(
    risk: np.ndarray,
    t_idx: np.ndarray,
    sfreq: float,
    thr_hi: float,
    thr_lo: float,
    cooldown_s: float,
) -> np.ndarray:
    cooldown = int(cooldown_s * sfreq)
    out = []
    last = -10**18
    armed = True  # allow a new trigger only when "armed"
    for r, ti in zip(risk, t_idx):
        if armed:
            if r >= thr_hi and (ti - last) >= cooldown:
                out.append(int(ti))
                last = int(ti)
                armed = False
        else:
            if r < thr_lo:
                armed = True
    return np.asarray(out, dtype=np.int64)


def triggers_per_minute(triggers_idx: np.ndarray, t_idx: np.ndarray, sfreq: float) -> float:
    if len(t_idx) < 2:
        return 0.0
    duration_s = float((t_idx[-1] - t_idx[0]) / sfreq)
    return float(len(triggers_idx) / max(duration_s / 60.0, 1e-8))


def early_recall_and_lead_to_onset(
    triggers_idx: np.ndarray,
    overload_episodes: List[Tuple[float, float]],
    sfreq: float,
    horizon_s: float,
    early_window_s: float,
) -> Tuple[float, float, List[float]]:
    """
    EARLY recall: episode counted if a trigger occurs in:
       [onset - (horizon+early_window), onset]
    Lead-to-onset = onset - trigger_time (seconds), using earliest trigger in that window.
    """
    if len(overload_episodes) == 0:
        return 0.0, 0.0, []

    win = int((horizon_s + early_window_s) * sfreq)
    lead_times = []
    detected = 0

    for onset_s, _dur_s in overload_episodes:
        onset = int(onset_s * sfreq)
        a = max(0, onset - win)
        b = onset
        hits = triggers_idx[(triggers_idx >= a) & (triggers_idx <= b)]
        if len(hits) > 0:
            detected += 1
            t_trig = int(hits[0])
            lead_times.append((onset - t_trig) / sfreq)

    recall = detected / len(overload_episodes)
    med = float(np.median(lead_times)) if lead_times else 0.0
    return float(recall), med, lead_times


def budget_ranked_triggers_global(
    risks_by_sub: Dict[str, np.ndarray],
    t_idx_by_sub: Dict[str, np.ndarray],
    sfreq_by_sub: Dict[str, float],
    budget_tpm: float,
    cooldown_s: float,
) -> Dict[str, np.ndarray]:
    """
    Policy C: sort ALL windows across ALL subjects by risk (desc), then add triggers greedily
    if they satisfy per-subject cooldown, until overall triggers/min <= budget_tpm is just met.
    Returns triggers per subject (dict of arrays).
    """
    # total minutes across all subjects in the evaluated span
    total_minutes = 0.0
    for sub, t_idx in t_idx_by_sub.items():
        if len(t_idx) >= 2:
            total_minutes += float((t_idx[-1] - t_idx[0]) / sfreq_by_sub[sub]) / 60.0
    total_minutes = max(total_minutes, 1e-8)
    max_triggers = int(np.floor(budget_tpm * total_minutes + 1e-9))
    if max_triggers <= 0:
        return {sub: np.asarray([], dtype=np.int64) for sub in risks_by_sub.keys()}

    # build global candidate list: (risk, sub, time_index)
    cand = []
    for sub, risk in risks_by_sub.items():
        t_idx = t_idx_by_sub[sub]
        for r, ti in zip(risk, t_idx):
            cand.append((float(r), sub, int(ti)))
    cand.sort(key=lambda x: x[0], reverse=True)

    cooldown_samples = {sub: int(cooldown_s * sfreq_by_sub[sub]) for sub in risks_by_sub.keys()}
    last_trig = {sub: -10**18 for sub in risks_by_sub.keys()}
    out = {sub: [] for sub in risks_by_sub.keys()}

    for r, sub, ti in cand:
        if len(sum(out.values(), [])) >= max_triggers:
            break
        if (ti - last_trig[sub]) >= cooldown_samples[sub]:
            out[sub].append(ti)
            last_trig[sub] = ti

    return {sub: np.asarray(v, dtype=np.int64) for sub, v in out.items()}


# -----------------------------
# Threshold selection on VAL (global, across subjects)
# -----------------------------
def choose_threshold_by_budget_global(
    risks_by_sub: Dict[str, np.ndarray],
    t_idx_by_sub: Dict[str, np.ndarray],
    episodes_by_sub: Dict[str, List[Tuple[float, float]]],
    sfreq_by_sub: Dict[str, float],
    cooldown_s: float,
    budget_tpm: float,
    horizon_s: float,
    early_window_s: float,
    n_candidates: int = 200,
) -> Tuple[float, float, float]:
    """
    Choose a single threshold thr on VAL that maximizes EARLY recall
    subject-averaged (actually pooled by episodes), under triggers/min budget.
    Returns (thr, val_tpm, val_early_recall).
    """
    all_risk = np.concatenate([r for r in risks_by_sub.values() if len(r) > 0], axis=0)
    if len(all_risk) == 0:
        return 0.5, 0.0, 0.0

    # high->low candidates
    qs = np.linspace(0.995, 0.01, n_candidates)
    candidates = np.quantile(all_risk, qs)

    best_thr = float(candidates[0])
    best_recall = -1.0
    best_tpm = 0.0

    for thr in candidates:
        # triggers per subject
        trig_by_sub = {}
        total_trigs = 0
        total_minutes = 0.0

        # pooled early recall (by episodes)
        det = 0
        tot = 0

        for sub, risk in risks_by_sub.items():
            t_idx = t_idx_by_sub[sub]
            sf = sfreq_by_sub[sub]
            tr = simulate_triggers_threshold(risk, t_idx, sf, float(thr), cooldown_s)
            trig_by_sub[sub] = tr
            total_trigs += int(len(tr))

            if len(t_idx) >= 2:
                total_minutes += float((t_idx[-1] - t_idx[0]) / sf) / 60.0

            ep = episodes_by_sub[sub]
            r, _med, _ = early_recall_and_lead_to_onset(tr, ep, sf, horizon_s, early_window_s)
            # convert recall back to counts to pool by episode count
            tot += len(ep)
            det += int(round(r * len(ep)))

        total_minutes = max(total_minutes, 1e-8)
        tpm = float(total_trigs / total_minutes)

        if tpm <= budget_tpm + 1e-12:
            recall = float(det / tot) if tot > 0 else 0.0
            if recall > best_recall + 1e-12:
                best_recall = recall
                best_thr = float(thr)
                best_tpm = float(tpm)

    return best_thr, best_tpm, float(max(best_recall, 0.0))



def has_real_tsv(root: Path, sub: str) -> bool:
    """
    Robust existence check:
    - exists(): true for symlink even if broken
    - is_file(): false for broken symlink (what we want)
    """
    pupil = root / sub / "pupil" / f"{sub}_task-memory_pupil.tsv"
    events = root / sub / "pupil" / f"{sub}_task-memory_events.tsv"
    return pupil.is_file() and events.is_file()


def split_time_indices(t_idx: np.ndarray, val_time_frac: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Time-ordered split: last val_time_frac windows -> VAL, rest -> TRAIN.
    Returns indices into arrays aligned with t_idx.
    """
    n = int(len(t_idx))
    if n < 10:
        tr = np.arange(n, dtype=int)
        va = np.array([], dtype=int)
        return tr, va

    cut = int(np.floor((1.0 - float(val_time_frac)) * n))
    cut = int(np.clip(cut, 1, n - 1))
    tr = np.arange(0, cut, dtype=int)
    va = np.arange(cut, n, dtype=int)
    return tr, va


def tcn_predict_probs(model, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """
    Predict probabilities for a trained TCN model on sequences X shaped (N, L).
    """
    import torch

    if len(X) == 0:
        return np.array([], dtype=float)

    device = next(model.parameters()).device
    model.eval()
    probs = []
    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[s : s + batch_size]).float().unsqueeze(1).to(device)  # (B,1,L)
            logits = model(xb)
            p = torch.sigmoid(logits).detach().cpu().numpy()
            probs.append(p)
    return np.concatenate(probs, axis=0)


def tcn_train_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    epochs: int = 20,
    lr: float = 3e-4,
    batch_size: int = 256,
    seed: int = 0,
    patience: int = 5,
    weight_decay: float = 1e-4,
    verbose: bool = True,
    **kwargs,
):
    """
    Returns: (val_probs, test_probs, best_val_ap, trained_model)

    Robustness:
      - If y_val has zero positives, AUC-PR is undefined; we report 0.0 and still train.
    """
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except Exception as e:
        raise RuntimeError("TCN requested but PyTorch not available. Install: pip install torch") from e

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class TemporalBlock(nn.Module):
        def __init__(self, in_ch, out_ch, k, dilation, dropout=0.1):
            super().__init__()
            pad = (k - 1) * dilation
            self.conv1 = nn.Conv1d(in_ch, out_ch, k, padding=pad, dilation=dilation)
            self.conv2 = nn.Conv1d(out_ch, out_ch, k, padding=pad, dilation=dilation)
            self.dropout = nn.Dropout(dropout)
            self.down = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

        def forward(self, x):
            out = self.conv1(x)
            out = out[..., : x.shape[-1]]  # causal crop
            out = F.relu(out)
            out = self.dropout(out)
            out = self.conv2(out)
            out = out[..., : x.shape[-1]]
            out = F.relu(out)
            out = self.dropout(out)
            res = x if self.down is None else self.down(x)
            return F.relu(out + res)

    channels = tuple(kwargs.get("tcn_channels", (16, 24, 24)))
    kernel_size = int(kwargs.get("tcn_k", 5))
    dropout = float(kwargs.get("tcn_dropout", 0.2))

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            blocks = []
            in_ch = 1
            for i, out_ch in enumerate(channels):
                blocks.append(TemporalBlock(in_ch, out_ch, k=kernel_size, dilation=2**i, dropout=dropout))
                in_ch = out_ch
            self.net = nn.Sequential(*blocks)
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(in_ch, 1),
            )

        def forward(self, x):
            z = self.net(x)
            return self.head(z).squeeze(-1)

    model = TCN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    pos = float(np.sum(y_train))
    neg = float(len(y_train) - np.sum(y_train))
    pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

    idx = np.arange(len(X_train), dtype=int)

    def eval_loss_and_probs(Xnp, ynp=None):
        model.eval()
        probs_all = []
        total_loss = 0.0
        n = 0
        with torch.no_grad():
            for s in range(0, len(Xnp), batch_size):
                sl = slice(s, s + batch_size)
                xb = torch.from_numpy(Xnp[sl]).float().unsqueeze(1).to(device)
                logits = model(xb)
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                probs_all.append(probs)

                if ynp is not None:
                    yb = torch.from_numpy(ynp[sl].astype(np.float32)).to(device)
                    loss = bce(logits, yb)
                    total_loss += float(loss.item()) * len(xb)
                    n += len(xb)

        probs_all = np.concatenate(probs_all, axis=0) if len(probs_all) else np.array([], dtype=float)
        avg_loss = (total_loss / max(n, 1)) if ynp is not None else None
        return avg_loss, probs_all

    best_val_ap = -1.0
    best_state = None
    best_epoch = 0
    no_improve = 0

    if verbose and np.sum(y_val) == 0:
        print("[WARN] Validation has 0 positives -> val AUC-PR will be reported as 0.0; early stopping may be noisy.")

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(idx)

        for s in range(0, len(idx), batch_size):
            b = idx[s : s + batch_size]
            xb = torch.from_numpy(X_train[b]).float().unsqueeze(1).to(device)
            yb = torch.from_numpy(y_train[b].astype(np.float32)).to(device)

            opt.zero_grad()
            logits = model(xb)
            loss = bce(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        train_loss, _ = eval_loss_and_probs(X_train, y_train)
        val_loss, val_probs = eval_loss_and_probs(X_val, y_val)

        # AUC-PR robust
        if np.sum(y_val) > 0:
            val_ap = float(average_precision_score(y_val, val_probs))
        else:
            val_ap = 0.0

        scheduler.step(val_ap)

        if verbose:
            lr_now = opt.param_groups[0]["lr"]
            print(
                f"[TCN] epoch {ep:02d}/{epochs}  "
                f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                f"val AUC-PR={val_ap:.3f}  lr={lr_now:.1e}"
            )

        if val_ap > best_val_ap + 1e-4:
            best_val_ap = float(val_ap)
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print(f"[TCN] early stop at epoch {ep} (best epoch={best_epoch}, best val AUC-PR={best_val_ap:.3f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    _, val_probs = eval_loss_and_probs(X_val, y_val)
    _, test_probs = eval_loss_and_probs(X_test, None)
    return val_probs, test_probs, best_val_ap, model


def run_multisubject(args):
    """Run leave-one-subject-out evaluation across the requested subjects.

    Each fold trains on all non-test subjects. The tail of each training subject is
    held out for validation so trigger thresholds are selected without using the
    test subject. Model ranking and alert behavior are evaluated separately.
    """
    root = Path(args.root)
    models_to_run = {"logreg", "tcn"} if args.model == "both" else {args.model}

    if getattr(args, "subs", None):
        subjects = list(args.subs)
    else:
        subjects = [p.name for p in sorted(root.glob(args.sub_pattern))]

    subjects = [s for s in subjects if has_real_tsv(root, s)]
    print(f"Subjects with available TSVs: {len(subjects)} -> {subjects}")
    if len(subjects) < 2:
        raise RuntimeError("Need >= 2 subjects with pupil and events TSVs to run LOSO evaluation.")

    data: Dict[str, SubData] = {}
    for s in subjects:
        data[s] = build_subject_data(
            root,
            s,
            win_s=args.win_s,
            step_s=args.step_s,
            horizon_s=args.horizon_s,
            early_window_s=args.early_window_s,
            high_percentile=args.high_percentile,
            low_percentile=args.low_percentile,
            slope_gate=args.slope_gate,
        )

    if not getattr(args, "loso", False):
        raise RuntimeError("This pipeline uses leave-one-subject-out evaluation. Add --loso.")

    val_time_frac = float(getattr(args, "val_time_frac", 0.2))
    rng = np.random.default_rng(args.seed)
    subs = list(subjects)
    rng.shuffle(subs)

    print(f"LOSO: total={len(subs)} | val_time_frac={val_time_frac:.2f} | models={sorted(models_to_run)}")
    rows = []

    for test_sub in subs:
        train_subs = [s for s in subs if s != test_sub]
        sd_te = data[test_sub]
        ap_base = average_precision_score(sd_te.y, sd_te.risk_base) if sd_te.y.sum() > 0 else 0.0

        Xtr_feat, ytr, Xva_feat, yva = [], [], [], []
        Xtr_seq, Xva_seq = [], []
        val_tidx_by_sub: Dict[str, np.ndarray] = {}
        val_eps_by_sub: Dict[str, List[Tuple[float, float]]] = {}
        val_sfreq_by_sub: Dict[str, float] = {}

        for s in train_subs:
            sd = data[s]
            idx_tr, idx_va = split_time_indices(sd.t_idx, val_time_frac)
            Xtr_feat.append(sd.X_feat[idx_tr])
            ytr.append(sd.y[idx_tr])
            Xva_feat.append(sd.X_feat[idx_va])
            yva.append(sd.y[idx_va])
            Xtr_seq.append(sd.X_seq[idx_tr])
            Xva_seq.append(sd.X_seq[idx_va])

            if len(idx_va) > 0:
                val_start = int(sd.t_idx[idx_va[0]])
                val_end = int(sd.t_idx[idx_va[-1]])
                val_end_onset = val_end + int((args.horizon_s + args.early_window_s) * sd.sfreq)
                val_eps_by_sub[s] = [
                    (o, d)
                    for (o, d) in sd.episodes
                    if val_start <= int(o * sd.sfreq) <= val_end_onset
                ]
                val_tidx_by_sub[s] = sd.t_idx[idx_va]
            else:
                val_eps_by_sub[s] = []
                val_tidx_by_sub[s] = np.asarray([], dtype=np.int64)
            val_sfreq_by_sub[s] = sd.sfreq

        X_train_feat = np.concatenate(Xtr_feat, axis=0)
        y_train = np.concatenate(ytr, axis=0)
        X_val_feat = np.concatenate(Xva_feat, axis=0)
        y_val = np.concatenate(yva, axis=0)
        X_train_seq = np.concatenate(Xtr_seq, axis=0)
        X_val_seq = np.concatenate(Xva_seq, axis=0)

        model_outputs = {}

        if "logreg" in models_to_run:
            clf = LogisticRegression(max_iter=500, class_weight="balanced")
            clf.fit(X_train_feat, y_train)
            val_risk_by_sub = {}
            for s in train_subs:
                sd = data[s]
                _, idx_va = split_time_indices(sd.t_idx, val_time_frac)
                val_risk_by_sub[s] = (
                    clf.predict_proba(sd.X_feat[idx_va])[:, 1]
                    if len(idx_va) > 0
                    else np.asarray([], dtype=float)
                )
            risk_te = clf.predict_proba(sd_te.X_feat)[:, 1]
            thr, val_tpm, val_rec = choose_threshold_by_budget_global(
                risks_by_sub=val_risk_by_sub,
                t_idx_by_sub=val_tidx_by_sub,
                episodes_by_sub=val_eps_by_sub,
                sfreq_by_sub=val_sfreq_by_sub,
                cooldown_s=args.cooldown_s,
                budget_tpm=args.budget_tpm,
                horizon_s=args.horizon_s,
                early_window_s=args.early_window_s,
            )
            model_outputs["LOGREG"] = (risk_te, thr)
            print(f"[LOGREG] VAL thr={thr:.4f} -> val_tpm={val_tpm:.3f} early_recall_val={val_rec:.3f}")

        if "tcn" in models_to_run:
            _, _, _, tcn_model = tcn_train_predict(
                X_train_seq,
                y_train,
                X_val_seq,
                y_val,
                sd_te.X_seq,
                epochs=args.epochs,
                lr=args.lr,
                batch_size=args.batch_size,
                seed=args.seed,
                patience=args.patience,
                weight_decay=args.weight_decay,
                verbose=True,
                tcn_channels=tuple(args.tcn_channels),
                tcn_k=args.tcn_k,
                tcn_dropout=args.tcn_dropout,
            )
            risk_te = tcn_predict_probs(tcn_model, sd_te.X_seq, batch_size=args.batch_size)
            val_risk_by_sub = {}
            for s in train_subs:
                sd = data[s]
                _, idx_va = split_time_indices(sd.t_idx, val_time_frac)
                val_risk_by_sub[s] = (
                    tcn_predict_probs(tcn_model, sd.X_seq[idx_va], batch_size=args.batch_size)
                    if len(idx_va) > 0
                    else np.asarray([], dtype=float)
                )
            thr, val_tpm, val_rec = choose_threshold_by_budget_global(
                risks_by_sub=val_risk_by_sub,
                t_idx_by_sub=val_tidx_by_sub,
                episodes_by_sub=val_eps_by_sub,
                sfreq_by_sub=val_sfreq_by_sub,
                cooldown_s=args.cooldown_s,
                budget_tpm=args.budget_tpm,
                horizon_s=args.horizon_s,
                early_window_s=args.early_window_s,
            )
            model_outputs["TCN"] = (risk_te, thr)
            print(f"[TCN]    VAL thr={thr:.4f} -> val_tpm={val_tpm:.3f} early_recall_val={val_rec:.3f}")

        for model_name, (risk_te, thr_hi) in model_outputs.items():
            ap_model = average_precision_score(sd_te.y, risk_te) if sd_te.y.sum() > 0 else 0.0
            thr_lo = float(args.risk_hyst_lo_frac) * float(thr_hi)

            tr_a = simulate_triggers_threshold(
                risk_te, sd_te.t_idx, sd_te.sfreq, thr=thr_hi, cooldown_s=args.cooldown_s
            )
            rec_a, med_a, _ = early_recall_and_lead_to_onset(
                tr_a, sd_te.episodes, sd_te.sfreq, args.horizon_s, args.early_window_s
            )
            rows.append({
                "test_sub": test_sub,
                "model": model_name,
                "policy": "A_threshold",
                "auc_pr_test": float(ap_model),
                "auc_pr_baseline_test": float(ap_base),
                "delta_auc_pr": float(ap_model - ap_base),
                "early_recall": rec_a,
                "median_lead_to_onset_s": med_a,
                "triggers_per_min": triggers_per_minute(tr_a, sd_te.t_idx, sd_te.sfreq),
                "n_triggers": int(len(tr_a)),
                "thr_used": float(thr_hi),
                "risk_hyst_lo": np.nan,
            })

            tr_b = simulate_triggers_hysteresis(
                risk_te,
                sd_te.t_idx,
                sd_te.sfreq,
                thr_hi=thr_hi,
                thr_lo=thr_lo,
                cooldown_s=args.cooldown_s,
            )
            rec_b, med_b, _ = early_recall_and_lead_to_onset(
                tr_b, sd_te.episodes, sd_te.sfreq, args.horizon_s, args.early_window_s
            )
            rows.append({
                "test_sub": test_sub,
                "model": model_name,
                "policy": "B_hysteresis",
                "auc_pr_test": float(ap_model),
                "auc_pr_baseline_test": float(ap_base),
                "delta_auc_pr": float(ap_model - ap_base),
                "early_recall": rec_b,
                "median_lead_to_onset_s": med_b,
                "triggers_per_min": triggers_per_minute(tr_b, sd_te.t_idx, sd_te.sfreq),
                "n_triggers": int(len(tr_b)),
                "thr_used": float(thr_hi),
                "risk_hyst_lo": float(thr_lo),
            })

            tr_c = budget_ranked_triggers_global(
                risks_by_sub={test_sub: risk_te},
                t_idx_by_sub={test_sub: sd_te.t_idx},
                sfreq_by_sub={test_sub: sd_te.sfreq},
                budget_tpm=args.budget_tpm,
                cooldown_s=args.cooldown_s,
            )[test_sub]
            rec_c, med_c, _ = early_recall_and_lead_to_onset(
                tr_c, sd_te.episodes, sd_te.sfreq, args.horizon_s, args.early_window_s
            )
            rows.append({
                "test_sub": test_sub,
                "model": model_name,
                "policy": "C_budget_ranked",
                "auc_pr_test": float(ap_model),
                "auc_pr_baseline_test": float(ap_base),
                "delta_auc_pr": float(ap_model - ap_base),
                "early_recall": rec_c,
                "median_lead_to_onset_s": med_c,
                "triggers_per_min": triggers_per_minute(tr_c, sd_te.t_idx, sd_te.sfreq),
                "n_triggers": int(len(tr_c)),
                "thr_used": np.nan,
                "risk_hyst_lo": np.nan,
            })

            print(
                f"[LOSO fold] test={test_sub} | baseline={ap_base:.3f} "
                f"| {model_name}={ap_model:.3f} (delta={ap_model-ap_base:+.3f})"
            )

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["model", "policy"])[
            [
                "auc_pr_test",
                "auc_pr_baseline_test",
                "delta_auc_pr",
                "early_recall",
                "triggers_per_min",
                "median_lead_to_onset_s",
            ]
        ]
        .mean()
        .round(4)
    )

    print("\n=== LOSO summary (macro over folds) ===")
    print(summary)
    print("\n=== Per-fold results ===")
    print(df.sort_values(["test_sub", "model", "policy"]).to_string(index=False))

    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_dir / "loso_results.csv", index=False)
        summary.reset_index().to_csv(output_dir / "loso_summary.csv", index=False)
        print(f"\nSaved results to: {output_dir.resolve()}")

    return df, summary


# -----------------------------
# Dataset container
# -----------------------------
@dataclass
class SubData:
    sub: str
    sfreq: float
    pupil_z: np.ndarray
    episodes: List[Tuple[float, float]]
    X_feat: np.ndarray
    X_seq: np.ndarray
    t_idx: np.ndarray
    y: np.ndarray
    risk_base: np.ndarray


def list_subjects(root: Path, pattern: str = "sub-*") -> List[str]:
    subs = sorted([p.name for p in root.glob(pattern) if p.is_dir() and p.name.startswith("sub-")])
    return subs


def build_subject_data(
    root: Path,
    sub: str,
    win_s: float,
    step_s: float,
    horizon_s: float,
    early_window_s: float,
    high_percentile: float,
    low_percentile: float,
    slope_gate: bool,
) -> SubData:
    pupil_z, _events, sfreq = load_subject(root, sub)
    episodes, z_hi, z_lo = find_overload_episodes_hysteresis(
        pupil_z, sfreq,
        high_percentile=high_percentile,
        low_percentile=low_percentile,
        slope_gate=slope_gate,
    )

    X_feat, t_idx = window_features(pupil_z, sfreq, win_s=win_s, step_s=step_s)
    X_seq, _t2 = window_sequences(pupil_z, sfreq, win_s=win_s, step_s=step_s)
    assert np.all(_t2 == t_idx)

    y = build_window_labels_earlywarning(t_idx, episodes, sfreq, horizon_s, early_window_s)
    risk_base = heuristic_risk_slope(pupil_z, t_idx, sfreq)

    return SubData(
        sub=sub,
        sfreq=sfreq,
        pupil_z=pupil_z,
        episodes=episodes,
        X_feat=X_feat,
        X_seq=X_seq,
        t_idx=t_idx,
        y=y,
        risk_base=risk_base,
    )

# -----------------------------
# Main experiment
# -----------------------------



def main():
    p = argparse.ArgumentParser(
        description="FORESCAN: early-warning cognitive-overload forecasting from pupillometry"
    )
    p.add_argument("--root", type=str, default="./ds003838", help="Path to the OpenNeuro ds003838 dataset")
    p.add_argument("--sub_pattern", type=str, default="sub-*")
    p.add_argument(
        "--subs",
        nargs="+",
        default=None,
        help="Explicit subject list, e.g. --subs sub-013 sub-033 sub-026",
    )
    p.add_argument("--model", choices=["logreg", "tcn", "both"], default="both")

    p.add_argument("--win_s", type=float, default=5.0)
    p.add_argument("--step_s", type=float, default=1.0)
    p.add_argument("--horizon_s", type=float, default=2.5)
    p.add_argument("--early_window_s", type=float, default=2.0)

    p.add_argument("--high_percentile", type=float, default=95.0)
    p.add_argument("--low_percentile", type=float, default=90.0)
    p.add_argument("--slope_gate", action="store_true")

    p.add_argument("--cooldown_s", type=float, default=10.0)
    p.add_argument("--budget_tpm", type=float, default=6.0)
    p.add_argument("--risk_hyst_lo_frac", type=float, default=0.8)

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--loso", action="store_true", help="Run leave-one-subject-out evaluation")
    p.add_argument(
        "--val_time_frac",
        type=float,
        default=0.2,
        help="Tail fraction of each training subject reserved for validation",
    )
    p.add_argument("--output_dir", type=str, default=None, help="Optional directory for CSV results")

    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--tcn_channels", nargs="+", type=int, default=[16, 24, 24])
    p.add_argument("--tcn_k", type=int, default=5)
    p.add_argument("--tcn_dropout", type=float, default=0.2)

    run_multisubject(p.parse_args())


if __name__ == "__main__":
    main()