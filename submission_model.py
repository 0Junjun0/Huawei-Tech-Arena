# This section enforces single-threaded execution across all numerical libraries before importing them.
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import pathlib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
import onnxruntime as ort
from adm_base_class import ADM_Base

LABELS = ["Rest", "Stress", "Activity"]
SENSOR_COLS = ["BVP", "EDA", "HR", "IBI_dt", "IBI_duration", "Temperature"]

# Auto-updated by train_model.py to match the winning cross-validation configuration
FEATURE_DIM = 60
STAY_BONUS = 2.0
CLASS_WEIGHTS = [1.05, 0.6397, 1.05]


def _ffill_bfill_1d(arr: np.ndarray) -> np.ndarray:
    """This subprogram forward-fills missing values and backfills leading NaNs in a 1D NumPy array."""
    n = len(arr)
    if n == 0:
        return arr
    mask = np.isnan(arr)
    if not np.any(mask):
        return arr
    idx_f = np.where(~mask, np.arange(n), 0)
    np.maximum.accumulate(idx_f, axis=0, out=idx_f)
    out = arr[idx_f]

    mask2 = np.isnan(out)
    if np.any(mask2):
        idx_b = np.where(~mask2, np.arange(n), n - 1)
        idx_b = np.minimum.accumulate(idx_b[::-1])[::-1]
        out = out[idx_b]
    return np.nan_to_num(out, nan=0.0)


def _rolling_mean_causal_1d(arr: np.ndarray, k: int) -> np.ndarray:
    """This subprogram computes a trailing k-window mean in O(N) via cumulative sums."""
    n = len(arr)
    cs = np.zeros(n + 1, dtype=np.float64)
    cs[1:] = np.cumsum(arr, dtype=np.float64)
    idx = np.arange(n)
    left = np.maximum(0, idx - k + 1)
    right = idx + 1
    return ((cs[right] - cs[left]) / (right - left)).astype(np.float32)


def _rolling_mean_centered_1d(arr: np.ndarray, half_k: int) -> np.ndarray:
    """This subprogram computes a symmetric centered rolling mean over [t - half_k, t + half_k]."""
    n = len(arr)
    cs = np.zeros(n + 1, dtype=np.float64)
    cs[1:] = np.cumsum(arr, dtype=np.float64)
    idx = np.arange(n)
    left = np.maximum(0, idx - half_k)
    right = np.minimum(n, idx + half_k + 1)
    return ((cs[right] - cs[left]) / (right - left)).astype(np.float32)


def _rolling_max_1d(arr: np.ndarray, k: int) -> np.ndarray:
    """This subprogram computes a vectorized trailing k-window maximum via sliding_window_view."""
    n = len(arr)
    if n == 0 or k <= 1:
        return arr.copy()
    if n < k:
        return np.maximum.accumulate(arr).astype(np.float32)
    padded = np.empty(n + k - 1, dtype=np.float32)
    padded[: k - 1] = arr[0]
    padded[k - 1 :] = arr
    return sliding_window_view(padded, k).max(axis=1)


def _rolling_min_1d(arr: np.ndarray, k: int) -> np.ndarray:
    """This subprogram computes a vectorized trailing k-window minimum via sliding_window_view."""
    n = len(arr)
    if n == 0 or k <= 1:
        return arr.copy()
    if n < k:
        return np.minimum.accumulate(arr).astype(np.float32)
    padded = np.empty(n + k - 1, dtype=np.float32)
    padded[: k - 1] = arr[0]
    padded[k - 1 :] = arr
    return sliding_window_view(padded, k).min(axis=1)


def _calm_baseline(arr: np.ndarray, calm_mask: np.ndarray, fallback_q: float = 25.0) -> tuple[float, float]:
    """This subprogram estimates a subject's calm resting median and robust IQR scale."""
    sub = arr[calm_mask] if np.any(calm_mask) else arr
    med = float(np.percentile(sub, fallback_q)) if not np.any(calm_mask) else float(np.median(sub))
    q75, q25 = np.percentile(sub, [75, 25])
    iqr = float(q75 - q25)
    if iqr < 1e-3:
        iqr = max(float(np.std(sub)), 1e-2)
    return med, iqr


def _get_10s_raw_bins(dt_index: pd.DatetimeIndex, win_sec: int = 10) -> np.ndarray:
    """This subprogram converts any DatetimeIndex resolution (s, ms, us, ns) into integer 10s floor bins."""
    asi8 = dt_index.asi8
    unit = getattr(dt_index, "unit", None)
    if unit == "ns":
        return asi8 // (win_sec * 1_000_000_000)
    if unit == "us":
        return asi8 // (win_sec * 1_000_000)
    if unit == "ms":
        return asi8 // (win_sec * 1_000)
    if unit == "s":
        return asi8 // win_sec
    return dt_index.as_unit("ns").asi8 // (win_sec * 1_000_000_000)


def _extract_bvp_window_stats(bvp: np.ndarray, bin_ids: np.ndarray, n_bins: int):
    """This subprogram computes 64 Hz BVP pulse and motion stats via zero-copy 2D blocks and 2D jitter fallback."""
    n_rows = len(bvp)
    change_idx = np.flatnonzero(np.r_[True, bin_ids[1:] != bin_ids[:-1]])
    end_idx = np.r_[change_idx[1:], n_rows]
    active_bins = bin_ids[change_idx]
    active_cnt = end_idx - change_idx

    bvp_std = np.zeros(n_bins, dtype=np.float32)
    bvp_min = np.full(n_bins, np.nan, dtype=np.float32)
    bvp_max = np.full(n_bins, np.nan, dtype=np.float32)
    bvp_diff1_rms = np.zeros(n_bins, dtype=np.float32)
    bvp_diff2_rms = np.zeros(n_bins, dtype=np.float32)
    bvp_zcr = np.zeros(n_bins, dtype=np.float32)
    bvp_ac16 = np.zeros(n_bins, dtype=np.float32)

    def _compute_2d(mat: np.ndarray, target_bins: np.ndarray) -> None:
        m = mat.mean(axis=1)
        centered = mat - m[:, None]
        s = centered.std(axis=1, ddof=1)
        d1 = np.diff(mat, axis=1)
        d2 = np.diff(d1, axis=1)
        bvp_std[target_bins] = s
        bvp_min[target_bins] = mat.min(axis=1)
        bvp_max[target_bins] = mat.max(axis=1)
        bvp_diff1_rms[target_bins] = np.sqrt(np.mean(d1 * d1, axis=1))
        bvp_diff2_rms[target_bins] = np.sqrt(np.mean(d2 * d2, axis=1))
        bvp_zcr[target_bins] = np.mean((centered[:, 1:] * centered[:, :-1]) < 0, axis=1, dtype=np.float32)
        bvp_ac16[target_bins] = np.mean(centered[:, 16:] * centered[:, :-16], axis=1) / (s * s + np.float32(1e-3))

    def _fill_short(w_indices) -> None:
        for w in w_indices:
            b = int(active_bins[w])
            seg = bvp[change_idx[w] : end_idx[w]]
            L = len(seg)
            bvp_min[b] = float(np.min(seg))
            bvp_max[b] = float(np.max(seg))
            c = seg - np.float32(np.mean(seg))
            if L > 1:
                bvp_std[b] = np.sqrt(max(0.0, float(np.dot(c, c)) / (L - 1)))
                d1 = np.diff(seg)
                bvp_diff1_rms[b] = np.sqrt(float(np.dot(d1, d1)) / (L - 1))
                bvp_zcr[b] = float(np.sum((c[1:] * c[:-1]) < 0)) / (L - 1)
            if L > 2:
                d2 = np.diff(seg, n=2)
                bvp_diff2_rms[b] = np.sqrt(float(np.dot(d2, d2)) / (L - 2))
            if L > 16:
                bvp_ac16[b] = (float(np.dot(c[16:], c[:-16])) / (L - 16)) / (bvp_std[b] * bvp_std[b] + 1e-3)

    n_act = len(active_bins)
    if n_act >= 1 and np.all(active_cnt == 640):
        _compute_2d(bvp.reshape(n_act, 640), active_bins)
    elif n_act >= 3 and np.all(active_cnt[1:-1] == 640):
        _compute_2d(bvp[change_idx[1] : change_idx[-1]].reshape(n_act - 2, 640), active_bins[1:-1])
        _fill_short((0, n_act - 1))
    else:
        full_mask = active_cnt >= 600
        if np.any(full_mask):
            starts = change_idx[full_mask]
            idx_2d = starts[:, None] + np.arange(600, dtype=np.intp)[None, :]
            _compute_2d(bvp[idx_2d], active_bins[full_mask])
        _fill_short(np.flatnonzero(~full_mask))

    bvp_ptp = _ffill_bfill_1d(bvp_max) - _ffill_bfill_1d(bvp_min)
    return active_bins, active_cnt, bvp_std, bvp_ptp, bvp_diff1_rms, bvp_diff2_rms, bvp_zcr, bvp_ac16


def _agg_sparse_col(col: np.ndarray, bin_ids: np.ndarray, n_bins: int, with_rise_fall: bool = False):
    """This subprogram aggregates sparse 1Hz/4Hz sensor columns using only non-NaN rows for maximum speed."""
    valid = ~np.isnan(col)
    if not np.any(valid):
        z = np.zeros(n_bins, dtype=np.float32)
        if with_rise_fall:
            return z, z.copy(), z.copy(), z.copy(), z.copy(), z.copy(), z.copy(), z.copy()
        return z, z.copy(), z.copy(), z.copy(), z.copy()

    v = col[valid]
    b = bin_ids[valid]
    cnt = np.bincount(b, minlength=n_bins)
    has = cnt > 0

    v64 = v.astype(np.float64)
    s1 = np.bincount(b, weights=v64, minlength=n_bins)
    s2 = np.bincount(b, weights=v64 * v64, minlength=n_bins)

    mean = np.full(n_bins, np.nan, dtype=np.float32)
    m = np.zeros(n_bins, dtype=np.float64)
    m[has] = s1[has] / cnt[has]
    mean[has] = m[has].astype(np.float32)

    std = np.zeros(n_bins, dtype=np.float32)
    gt1 = cnt > 1
    ss = np.maximum(0.0, s2[gt1] - cnt[gt1] * m[gt1] * m[gt1])
    std[gt1] = np.sqrt(ss / (cnt[gt1] - 1)).astype(np.float32)

    c_idx = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    a_bins = b[c_idx]
    c_min = np.full(n_bins, np.nan, dtype=np.float32)
    c_max = np.full(n_bins, np.nan, dtype=np.float32)
    c_min[a_bins] = np.minimum.reduceat(v, c_idx)
    c_max[a_bins] = np.maximum.reduceat(v, c_idx)

    mean = _ffill_bfill_1d(mean)
    c_min = _ffill_bfill_1d(c_min)
    c_max = _ffill_bfill_1d(c_max)
    ptp = c_max - c_min

    abs_diff = np.zeros(n_bins, dtype=np.float32)
    if len(v) > 1:
        same_b = b[1:] == b[:-1]
        if np.any(same_b):
            dv = v[1:][same_b] - v[:-1][same_b]
            db = b[1:][same_b]
            dc = np.maximum(1, np.bincount(db, minlength=n_bins))
            abs_diff = (np.bincount(db, weights=np.abs(dv).astype(np.float64), minlength=n_bins) / dc).astype(np.float32)
            if with_rise_fall:
                pos_rise = (np.bincount(db, weights=np.maximum(0.0, dv).astype(np.float64), minlength=n_bins) / dc).astype(np.float32)
                neg_fall = (np.bincount(db, weights=np.maximum(0.0, -dv).astype(np.float64), minlength=n_bins) / dc).astype(np.float32)
                scr_peaks = (np.bincount(db, weights=(dv > 0.015).astype(np.float64), minlength=n_bins) / dc).astype(np.float32)
                return mean, std, ptp, c_max, abs_diff, pos_rise, neg_fall, scr_peaks

    if with_rise_fall:
        z = np.zeros(n_bins, dtype=np.float32)
        return mean, std, ptp, c_max, abs_diff, z, z.copy(), z.copy()
    return mean, std, ptp, c_max, abs_diff


def compute_window_features(df: pd.DataFrame, win_sec: int = 10, feature_dim: int = FEATURE_DIM) -> tuple[np.ndarray, np.ndarray]:
    """This subprogram extracts 60 calm-anchored, phasic, and cross-modal physiological features per 10s window."""
    dt_index = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df.index)
    if getattr(dt_index, "tz", None) is not None:
        dt_index = dt_index.tz_convert("UTC").tz_localize(None)

    raw_bins = _get_10s_raw_bins(dt_index, win_sec=win_sec)
    if not dt_index.is_monotonic_increasing:
        order = np.argsort(raw_bins, kind="mergesort")
        raw_bins = raw_bins[order]
        cols = [df[c].to_numpy(dtype=np.float32)[order] for c in SENSOR_COLS]
    else:
        cols = [df[c].to_numpy(dtype=np.float32) for c in SENSOR_COLS]

    start_bin = int(raw_bins.min())
    end_bin = int(raw_bins.max())
    n_bins = end_bin - start_bin + 1
    bin_ids = raw_bins - start_bin

    # 1. Fast 64 Hz BVP extraction
    bvp = _ffill_bfill_1d(cols[0])
    active_bins, active_cnt, bvp_std, bvp_ptp, bvp_diff1_rms, bvp_diff2_rms, bvp_zcr, bvp_ac16 = _extract_bvp_window_stats(
        bvp, bin_ids, n_bins
    )
    bvp_log_std = np.log1p(np.maximum(bvp_std, 0.0))
    bvp_hf_ratio = bvp_diff1_rms / (bvp_std + np.float32(1e-4))
    bvp_jerk_ratio = bvp_diff2_rms / (bvp_diff1_rms + np.float32(1e-4))
    bvp_crest = bvp_ptp / (bvp_std + np.float32(1e-4))

    # 2. Sparse 1Hz / 4Hz sensors
    eda_mean, eda_std, eda_ptp, eda_max, _, eda_pos_rise, eda_neg_fall, eda_scr_peaks = _agg_sparse_col(
        cols[1], bin_ids, n_bins, with_rise_fall=True
    )
    hr_mean, hr_std, hr_ptp, _, _ = _agg_sparse_col(cols[2], bin_ids, n_bins, with_rise_fall=False)
    ibi_dt_mean, _, _, ibi_dt_max, _ = _agg_sparse_col(cols[3], bin_ids, n_bins, with_rise_fall=False)
    ibi_dur_mean, ibi_dur_std, _, _, ibi_dur_abs_diff = _agg_sparse_col(cols[4], bin_ids, n_bins, with_rise_fall=False)
    temp_mean, temp_std, _, _, _ = _agg_sparse_col(cols[5], bin_ids, n_bins, with_rise_fall=False)

    eda_log = np.log1p(np.maximum(eda_mean, 0.0))

    raw_ibi = cols[4]
    valid_ibi = ~np.isnan(raw_ibi)
    ibi_beat_count = np.bincount(bin_ids[valid_ibi], minlength=n_bins).astype(np.float32)
    tot_cnt = np.zeros(n_bins, dtype=np.float32)
    tot_cnt[active_bins] = active_cnt.astype(np.float32)
    ibi_valid_ratio = ibi_beat_count / np.maximum(1.0, tot_cnt)

    rmssd = np.full(n_bins, np.nan, dtype=np.float32)
    if np.any(valid_ibi):
        ib_b = bin_ids[valid_ibi]
        ib_v = raw_ibi[valid_ibi]
        same_ib = ib_b[1:] == ib_b[:-1]
        if np.any(same_ib):
            diffs = ib_v[1:][same_ib] - ib_v[:-1][same_ib]
            db = ib_b[1:][same_ib]
            dc = np.bincount(db, minlength=n_bins)
            dsq = np.bincount(db, weights=(diffs * diffs).astype(np.float64), minlength=n_bins)
            hd = dc > 0
            rmssd[hd] = np.sqrt(dsq[hd] / dc[hd]).astype(np.float32)
    rmssd = _ffill_bfill_1d(rmssd)
    log_rmssd = np.log1p(np.maximum(rmssd, 0.0))
    ibi_cv = ibi_dur_std / (ibi_dur_mean + np.float32(1e-4))

    # 3. Calm-Anchored Subject-Level Normalization
    calm_mask = (bvp_std <= np.percentile(bvp_std, 45)) & (hr_mean <= np.percentile(hr_mean, 60))
    if np.sum(calm_mask) < 3:
        calm_mask = bvp_std <= np.percentile(bvp_std, 50)

    hr_rest, hr_iqr = _calm_baseline(hr_mean, calm_mask, fallback_q=25.0)
    eda_rest, eda_iqr = _calm_baseline(eda_log, calm_mask, fallback_q=25.0)
    temp_rest, temp_iqr = _calm_baseline(temp_mean, calm_mask, fallback_q=50.0)
    bvp_rest, bvp_iqr = _calm_baseline(bvp_log_std, calm_mask, fallback_q=25.0)
    rmssd_rest, rmssd_iqr = _calm_baseline(log_rmssd, calm_mask, fallback_q=75.0)

    hr_z_sess = np.clip((hr_mean - hr_rest) / hr_iqr, -6.0, 10.0).astype(np.float32)
    eda_z_sess = np.clip((eda_log - eda_rest) / eda_iqr, -6.0, 10.0).astype(np.float32)
    temp_z_sess = np.clip((temp_mean - temp_rest) / temp_iqr, -6.0, 6.0).astype(np.float32)
    bvp_z_sess = np.clip((bvp_log_std - bvp_rest) / bvp_iqr, -6.0, 10.0).astype(np.float32)
    rmssd_z_sess = np.clip((log_rmssd - rmssd_rest) / rmssd_iqr, -6.0, 6.0).astype(np.float32)

    hr_ratio_rest = (hr_mean / max(hr_rest, 40.0)).astype(np.float32)
    rmssd_ratio_rest = (log_rmssd / max(rmssd_rest, 0.01)).astype(np.float32)

    # 4. Phasic EDA & Multi-Scale Short Trajectories
    eda_tonic_60 = _rolling_mean_causal_1d(eda_mean, k=6)
    eda_phasic_60 = eda_mean - eda_tonic_60
    eda_phasic_rel = eda_phasic_60 / (np.maximum(eda_tonic_60, 0.0) + np.float32(0.1))
    eda_min_60 = _rolling_min_1d(eda_mean, 6)
    eda_swing_rel_60 = (_rolling_max_1d(eda_max, 6) - eda_min_60) / (eda_tonic_60 + np.float32(0.1))
    eda_rise_fall_ratio = (eda_pos_rise + np.float32(1e-4)) / (eda_neg_fall + np.float32(1e-4))

    hr_delta = np.zeros(n_bins, dtype=np.float32)
    eda_delta = np.zeros(n_bins, dtype=np.float32)
    temp_delta = np.zeros(n_bins, dtype=np.float32)
    if n_bins > 1:
        hr_delta[1:] = hr_mean[1:] - hr_mean[:-1]
        eda_delta[1:] = eda_mean[1:] - eda_mean[:-1]
        temp_delta[1:] = temp_mean[1:] - temp_mean[:-1]

    hr_slope_30 = np.zeros(n_bins, dtype=np.float32)
    eda_slope_30 = np.zeros(n_bins, dtype=np.float32)
    if n_bins > 3:
        hr_slope_30[3:] = hr_mean[3:] - hr_mean[:-3]
        eda_slope_30[3:] = eda_log[3:] - eda_log[:-3]

    temp_slope_60 = np.zeros(n_bins, dtype=np.float32)
    if n_bins > 6:
        temp_slope_60[6:] = temp_mean[6:] - temp_mean[:-6]

    temp_slope_120 = np.zeros(n_bins, dtype=np.float32)
    if n_bins > 12:
        temp_slope_120[12:] = temp_mean[12:] - temp_mean[:-12]

    hr_diff_ctx40 = hr_mean - _rolling_mean_causal_1d(hr_mean, k=4)
    hr_sym_diff50 = hr_mean - _rolling_mean_centered_1d(hr_mean, half_k=2)
    temp_diff_ctx40 = temp_mean - _rolling_mean_causal_1d(temp_mean, k=4)
    bvp_motion_ctx40 = bvp_log_std - _rolling_mean_causal_1d(bvp_log_std, k=4)
    bvp_motion_sym50 = bvp_log_std - _rolling_mean_centered_1d(bvp_log_std, half_k=2)

    # 5. Cross-Modal Autonomic & Motion Ratios (Exact V14 60-Feature Ordering)
    motion_denom = bvp_log_std + np.float32(0.5)
    vagal_suppression = hr_mean / (rmssd + np.float32(0.02))
    hr_per_motion = hr_mean / motion_denom
    eda_per_motion = eda_log / motion_denom
    scr_per_motion = (eda_pos_rise * np.float32(10.0)) / motion_denom
    motion_hr_product = hr_mean * bvp_log_std
    stress_dissociation = (hr_z_sess + eda_z_sess) - np.float32(1.5) * np.maximum(np.float32(0.0), bvp_z_sess)
    sympathovagal_index = hr_z_sess - rmssd_z_sess
    autonomic_arousal = hr_z_sess + eda_z_sess - np.float32(0.5) * rmssd_z_sess - np.float32(0.3) * temp_z_sess
    vasoconstriction_idx = np.maximum(np.float32(0.0), -temp_slope_120) * np.maximum(np.float32(0.0), hr_z_sess)

    X_60 = np.column_stack([
        hr_mean, hr_std, hr_ptp,
        eda_mean, eda_log, eda_std, eda_ptp,
        rmssd, log_rmssd, ibi_dur_mean, ibi_dur_std, ibi_dur_abs_diff, ibi_cv, ibi_valid_ratio, ibi_dt_mean, ibi_dt_max,
        temp_mean, temp_std,
        bvp_std, bvp_log_std, bvp_ptp, bvp_hf_ratio, bvp_jerk_ratio, bvp_crest, bvp_zcr, bvp_ac16,
        hr_z_sess, eda_z_sess, temp_z_sess, bvp_z_sess, rmssd_z_sess,
        hr_ratio_rest, rmssd_ratio_rest,
        eda_tonic_60, eda_phasic_60, eda_phasic_rel, eda_pos_rise, eda_neg_fall, eda_rise_fall_ratio,
        eda_scr_peaks, eda_swing_rel_60,
        hr_delta, hr_slope_30, hr_diff_ctx40, hr_sym_diff50,
        eda_delta, eda_slope_30,
        temp_delta, temp_slope_60, temp_slope_120, temp_diff_ctx40,
        bvp_motion_ctx40, bvp_motion_sym50,
        vagal_suppression, hr_per_motion, eda_per_motion, scr_per_motion,
        motion_hr_product, stress_dissociation, sympathovagal_index, autonomic_arousal, vasoconstriction_idx,
    ]).astype(np.float32)

    if feature_dim < X_60.shape[1]:
        X_60 = X_60[:, :feature_dim]

    return bin_ids, np.nan_to_num(X_60, nan=0.0, posinf=0.0, neginf=0.0)


def decode_viterbi_3state(probs: np.ndarray, class_weights: np.ndarray, stay_bonus: float = STAY_BONUS) -> np.ndarray:
    """This subprogram performs fast 3-state Viterbi sequence decoding over 10s windows to suppress isolated spikes."""
    log_emit = np.log(np.maximum(probs * class_weights[None, :], 1e-6))
    T = log_emit.shape[0]
    if T <= 1 or stay_bonus <= 0.0:
        return np.argmax(log_emit, axis=1)

    b = float(stay_bonus)
    backptr = np.zeros((T, 3), dtype=np.int32)
    dp0 = float(log_emit[0, 0])
    dp1 = float(log_emit[0, 1])
    dp2 = float(log_emit[0, 2])

    for t in range(1, T):
        e0 = float(log_emit[t, 0])
        e1 = float(log_emit[t, 1])
        e2 = float(log_emit[t, 2])

        s00, s10, s20 = dp0 + b, dp1, dp2
        if s00 >= s10 and s00 >= s20:
            ndp0, bp0 = s00 + e0, 0
        elif s10 >= s20:
            ndp0, bp0 = s10 + e0, 1
        else:
            ndp0, bp0 = s20 + e0, 2

        s01, s11, s21 = dp0, dp1 + b, dp2
        if s11 >= s01 and s11 >= s21:
            ndp1, bp1 = s11 + e1, 1
        elif s01 >= s21:
            ndp1, bp1 = s01 + e1, 0
        else:
            ndp1, bp1 = s21 + e1, 2

        s02, s12, s22 = dp0, dp1, dp2 + b
        if s22 >= s02 and s22 >= s12:
            ndp2, bp2 = s22 + e2, 2
        elif s02 >= s12:
            ndp2, bp2 = s02 + e2, 0
        else:
            ndp2, bp2 = s12 + e2, 1

        dp0, dp1, dp2 = ndp0, ndp1, ndp2
        backptr[t, 0] = bp0
        backptr[t, 1] = bp1
        backptr[t, 2] = bp2

    states = np.empty(T, dtype=np.int64)
    if dp0 >= dp1 and dp0 >= dp2:
        cur = 0
    elif dp1 >= dp2:
        cur = 1
    else:
        cur = 2
    states[-1] = cur
    for t in range(T - 1, 0, -1):
        cur = int(backptr[t, cur])
        states[t - 1] = cur
    return states


class TechArenaModel(ADM_Base):
    """This class implements ADM_Base using strictly single-threaded ONNX Runtime inference."""

    def __init__(self, onnx_file: pathlib.Path) -> None:
        self.load_model(onnx_file)
        inp_meta = self.session.get_inputs()[0]
        self.input_name = inp_meta.name
        shape_dim = inp_meta.shape[1] if len(inp_meta.shape) > 1 else None
        self.expected_dim = int(shape_dim) if isinstance(shape_dim, int) and shape_dim > 0 else FEATURE_DIM
        self.class_weights = np.array(CLASS_WEIGHTS, dtype=np.float32)

    def load_model(self, onnx_file: pathlib.Path) -> None:
        """This subprogram loads the ONNX classifier with single-threaded execution and warning suppression."""
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.log_severity_level = 3

        self.session = ort.InferenceSession(
            str(onnx_file),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

    def run(self, input: pd.DataFrame) -> pd.DataFrame:
        """This subprogram extracts 10s features, runs ONNX inference, decodes sequence, and maps 64 Hz labels."""
        if input.empty:
            return pd.DataFrame({"Activity": pd.Series(dtype=str)}, index=input.index)

        req_dim = max(self.expected_dim, FEATURE_DIM)
        bin_ids, feats = compute_window_features(input, win_sec=10, feature_dim=req_dim)
        if feats.shape[1] > self.expected_dim:
            feats = feats[:, : self.expected_dim]

        ort_outs = self.session.run(None, {self.input_name: feats})

        if len(ort_outs) > 1:
            probs = np.asarray(ort_outs[1], dtype=np.float32)
            if probs.ndim == 2 and probs.shape[1] == len(LABELS):
                pred_ids = decode_viterbi_3state(probs, self.class_weights, stay_bonus=STAY_BONUS)
            else:
                pred_ids = np.asarray(ort_outs[0]).reshape(-1).astype(np.int64)
        else:
            pred_ids = np.asarray(ort_outs[0]).reshape(-1).astype(np.int64)

        win_labels = np.array(LABELS, dtype=object)[np.clip(pred_ids, 0, len(LABELS) - 1)]
        mapped = win_labels[bin_ids]
        return pd.DataFrame({"Activity": mapped}, index=input.index)


def get_model() -> ADM_Base:
    """This subprogram instantiates TechArenaModel and loads submission_model.onnx from the same directory."""
    onnx_path = pathlib.Path(__file__).with_suffix(".onnx")
    return TechArenaModel(onnx_path)