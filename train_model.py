import hashlib
import json
import pathlib
import re
import time
import warnings
import numpy as np
import pandas as pd
import onnxruntime as ort
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from submission_model import LABELS, SENSOR_COLS, compute_window_features, decode_viterbi_3state

warnings.filterwarnings("ignore")

LABEL_TO_IDX = {label: i for i, label in enumerate(LABELS)}
STRESS_PHASES = {"stroop", "tmct", "real opinion", "opposite opinion", "subtraction"}
ACTIVITY_PHASES = {"warm-up", "sprint", "cooldown"}
REST_PHASES = {"baseline", "rest"}
CACHE_PATH = pathlib.Path(".feature_cache_v16.npz")
METRICS_PATH = pathlib.Path("oof_metrics.json")


def find_huawei_dataset_root() -> pathlib.Path:
    """This subprogram locates Huawei's official starter-kit data/ directory (STRESS, AEROBIC, ANAEROBIC)."""
    for candidate in [pathlib.Path("."), pathlib.Path("TechArena-Finland-2026")]:
        data_dir = candidate / "data"
        if data_dir.is_dir():
            has_huawei_folders = any((data_dir / proto).is_dir() for proto in ["STRESS", "AEROBIC", "ANAEROBIC"])
            if has_huawei_folders or list(data_dir.rglob("*.parquet")):
                return candidate
    raise FileNotFoundError(
        "Could not find Huawei's 'data/' folder (containing STRESS, AEROBIC, ANAEROBIC parquet files)."
    )


def extract_subject_id(parquet_path: pathlib.Path) -> str:
    """This subprogram extracts the canonical subject ID across STRESS, AEROBIC, and ANAEROBIC folders to prevent leakage."""
    stem = parquet_path.stem.strip()
    cleaned = re.sub(r"(?i)(stress|aerobic|anaerobic|session|data|subject|sub)", "", stem)
    cleaned = re.sub(r"^[_.\-\s]+|[_.\-\s]+$", "", cleaned)
    return cleaned if cleaned else stem


def map_phase_to_activity(phase_val) -> str | None:
    """This subprogram maps protocol Phase strings to Rest, Stress, Activity, or None using phases_to_activity.txt rules."""
    if pd.isna(phase_val):
        return None
    low = str(phase_val).strip().lower()
    if low in STRESS_PHASES:
        return "Stress"
    if low in REST_PHASES:
        return "Rest"
    if low in ACTIVITY_PHASES or "rpm" in low:
        return "Activity"
    return None


def _compute_cache_fingerprint(parquet_files: list[pathlib.Path]) -> str:
    """This subprogram hashes submission_model.py and parquet file metadata to invalidate stale feature caches."""
    h = hashlib.sha256()
    sub_file = pathlib.Path("submission_model.py")
    if sub_file.exists():
        clean_src = re.sub(
            r"^(FEATURE_DIM|STAY_BONUS|CLASS_WEIGHTS)\s*=.*$",
            "",
            sub_file.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
        h.update(clean_src.encode("utf-8"))
    for p in parquet_files:
        st = p.stat()
        h.update(f"{p.as_posix()}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    return h.hexdigest()


def build_dataset(root_dir: pathlib.Path, win_sec: int = 10) -> dict:
    """This subprogram extracts 60 calm-anchored window features and exact 64 Hz row mappings."""
    data_dir = root_dir / "data"
    parquet_files = sorted(data_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found in {data_dir}")

    fingerprint = _compute_cache_fingerprint(parquet_files)
    if CACHE_PATH.exists():
        try:
            cached = np.load(CACHE_PATH, allow_pickle=True)
            if str(cached["fingerprint"].item()) == fingerprint:
                starts = cached["slice_starts"]
                ends = cached["slice_ends"]
                file_slices = [slice(int(s), int(e)) for s, e in zip(starts, ends)]
                row_bin_list = list(cached["row_bin_list"])
                row_y_list = list(cached["row_y_list"])
                print(f"[CACHE] Loaded extracted Huawei features from {CACHE_PATH}")
                return {
                    "X": cached["X"],
                    "y": cached["y"],
                    "groups": cached["groups"],
                    "file_slices": file_slices,
                    "row_bin_list": row_bin_list,
                    "row_y_list": row_y_list,
                }
        except Exception:
            pass

    X_list, y_list, groups_list, file_slices = [], [], [], []
    row_bin_list, row_y_list = [], []
    offset = 0

    for parquet_path in parquet_files:
        subject_id = extract_subject_id(parquet_path)
        df = pd.read_parquet(parquet_path)
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        if not df.index.is_monotonic_increasing:
            df = df.sort_index()

        for col in SENSOR_COLS:
            if col not in df.columns:
                df[col] = np.nan

        if "Phase" not in df.columns:
            continue

        bin_ids, X_win = compute_window_features(df, win_sec=win_sec, feature_dim=60)
        n_bins = len(X_win)

        mapped_phase = df["Phase"].map(map_phase_to_activity)
        valid_mask = mapped_phase.notna().to_numpy()
        if not np.any(valid_mask):
            continue

        v_bins = bin_ids[valid_mask]
        v_labels = mapped_phase.iloc[valid_mask].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)

        counts = np.zeros((n_bins, 3), dtype=np.int64)
        np.add.at(counts, (v_bins, v_labels), 1)
        has_label = counts.sum(axis=1) > 0
        if not np.any(has_label):
            continue

        bin_remap = np.full(n_bins, -1, dtype=np.int64)
        bin_remap[has_label] = np.arange(int(np.sum(has_label)), dtype=np.int64)
        mapped_row_bins = bin_remap[v_bins]
        keep_rows = mapped_row_bins >= 0

        y_win = np.argmax(counts[has_label], axis=1)
        X_list.append(X_win[has_label])
        y_list.append(y_win)
        groups_list.append(np.full(len(y_win), subject_id, dtype=object))

        row_bin_list.append(mapped_row_bins[keep_rows])
        row_y_list.append(v_labels[keep_rows])

        file_slices.append(slice(offset, offset + len(y_win)))
        offset += len(y_win)

    X_arr = np.vstack(X_list)
    y_arr = np.concatenate(y_list)
    groups_arr = np.concatenate(groups_list)

    np.savez_compressed(
        CACHE_PATH,
        fingerprint=np.array(fingerprint),
        X=X_arr,
        y=y_arr,
        groups=groups_arr,
        slice_starts=np.array([s.start for s in file_slices], dtype=np.int64),
        slice_ends=np.array([s.stop for s in file_slices], dtype=np.int64),
        row_bin_list=np.array(row_bin_list, dtype=object),
        row_y_list=np.array(row_y_list, dtype=object),
    )

    return {
        "X": X_arr,
        "y": y_arr,
        "groups": groups_arr,
        "file_slices": file_slices,
        "row_bin_list": row_bin_list,
        "row_y_list": row_y_list,
    }


def _make_power_sample_weights(y: np.ndarray, power: float) -> np.ndarray | None:
    """This subprogram computes power-scaled inverse-frequency class weights."""
    if power <= 0.0:
        return None
    classes, counts = np.unique(y, return_counts=True)
    total = float(len(y))
    n_cls = float(len(classes))
    w_map = {int(c): (total / (n_cls * float(cnt))) ** power for c, cnt in zip(classes, counts)}
    return np.array([w_map[int(yi)] for yi in y], dtype=np.float32)


def make_candidate_model(model_name: str, seed: int = 42) -> Pipeline:
    """This subprogram builds compact, regularized 3-class GBDT pipelines for ONNX export."""
    if model_name == "gbdt_90_p10":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=90,
                    max_depth=3,
                    learning_rate=0.055,
                    subsample=0.75,
                    min_samples_leaf=22,
                    max_features=0.7,
                    random_state=seed,
                ),
            ),
        ])

    if model_name == "gbdt_90_p05":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=90,
                    max_depth=3,
                    learning_rate=0.055,
                    subsample=0.75,
                    min_samples_leaf=22,
                    max_features=0.7,
                    random_state=seed,
                ),
            ),
        ])

    if model_name == "gbdt_90_p00":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=90,
                    max_depth=3,
                    learning_rate=0.055,
                    subsample=0.75,
                    min_samples_leaf=22,
                    max_features=0.7,
                    random_state=seed,
                ),
            ),
        ])

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "clf",
            GradientBoostingClassifier(
                n_estimators=135,
                max_depth=3,
                learning_rate=0.045,
                subsample=0.75,
                min_samples_leaf=22,
                max_features=0.7,
                random_state=seed,
            ),
        ),
    ])


def _get_weight_power(model_name: str) -> float:
    """This subprogram returns the sample-weight exponent associated with each candidate."""
    if model_name.endswith("p00"):
        return 0.0
    if model_name.endswith("p05"):
        return 0.50
    return 1.0


def _fast_macro_f1_3class(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """This subprogram computes exact 3-class Macro-F1 in pure NumPy."""
    f1_sum = 0.0
    for c in range(3):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        denom = float(np.sum(y_true == c) + np.sum(y_pred == c))
        if denom > 0.0:
            f1_sum += (2.0 * tp) / denom
    return f1_sum / 3.0


def _fast_macro_f1_batch(y_true: np.ndarray, y_preds_2d: np.ndarray) -> np.ndarray:
    """This subprogram computes exact 3-class Macro-F1 across M candidate prediction columns simultaneously."""
    f1_sum = np.zeros(y_preds_2d.shape[1], dtype=np.float64)
    for c in range(3):
        yt_c = (y_true == c)[:, None]
        yp_c = y_preds_2d == c
        tp = np.sum(yt_c & yp_c, axis=0, dtype=np.float64)
        denom = float(np.sum(yt_c)) + np.sum(yp_c, axis=0, dtype=np.float64)
        valid = denom > 0.0
        f1_sum[valid] += (2.0 * tp[valid]) / denom[valid]
    return f1_sum / 3.0


def _compute_row_level_macro_f1(
    win_preds: np.ndarray,
    file_slices: list[slice],
    row_bin_list: list[np.ndarray],
    row_y_list: list[np.ndarray],
) -> tuple[float, np.ndarray]:
    """This subprogram maps 10s window predictions back onto 64 Hz sample rows to match the official server metric."""
    all_true, all_pred = [], []
    for sl, r_bins, r_y in zip(file_slices, row_bin_list, row_y_list):
        f_preds = win_preds[sl]
        all_true.append(r_y)
        all_pred.append(f_preds[r_bins])
    y_t = np.concatenate(all_true)
    y_p = np.concatenate(all_pred)
    per_cls = f1_score(y_t, y_p, labels=[0, 1, 2], average=None, zero_division=0)
    return float(np.mean(per_cls)), per_cls


def _decode_all_slices(
    probs: np.ndarray,
    file_slices: list[slice],
    weights: np.ndarray,
    stay_bonus: float,
    subset_mask: np.ndarray | None = None,
) -> np.ndarray:
    """This subprogram applies per-session 3-state Viterbi decoding across recording slices."""
    preds = np.empty(len(probs), dtype=np.int64)
    for sl in file_slices:
        if subset_mask is None or subset_mask[sl.start]:
            preds[sl] = decode_viterbi_3state(probs[sl], weights, stay_bonus=stay_bonus)
    return preds


def search_weights_and_viterbi(
    probs: np.ndarray,
    y_true: np.ndarray,
    file_slices: list[slice],
    subset_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """This subprogram jointly tunes class multipliers and Viterbi stay_bonus via vectorized grid search."""
    if subset_mask is None:
        subset_mask = np.ones(len(y_true), dtype=bool)

    p_sub = probs[subset_mask]
    y_sub = y_true[subset_mask]

    best_f1 = _fast_macro_f1_3class(y_sub, np.argmax(p_sub, axis=1))
    best_w = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    best_stay = 0.0

    w_s = np.arange(0.50, 3.05, 0.05, dtype=np.float32)
    w_r = np.array([0.90, 0.95, 1.00, 1.05], dtype=np.float32)
    w_a = np.array([0.90, 0.95, 1.00, 1.05], dtype=np.float32)
    grid = np.array(np.meshgrid(w_r, w_s, w_a, indexing="ij")).reshape(3, -1).T

    for start in range(0, len(grid), 128):
        chunk = grid[start : start + 128]
        preds = np.argmax(p_sub[:, None, :] * chunk[None, :, :], axis=2)
        f1s = _fast_macro_f1_batch(y_sub, preds)
        idx_best = int(np.argmax(f1s))
        if f1s[idx_best] > best_f1:
            best_f1 = float(f1s[idx_best])
            best_w = chunk[idx_best].copy()

    for stay in [0.0, 0.50, 1.00, 1.50, 2.00, 2.75]:
        for scale_s in [0.92, 1.0, 1.08]:
            w_try = best_w.copy()
            w_try[1] *= scale_s
            preds_seq = _decode_all_slices(probs, file_slices, w_try, stay_bonus=stay, subset_mask=subset_mask)
            f1_seq = _fast_macro_f1_3class(y_sub, preds_seq[subset_mask])
            if f1_seq > best_f1:
                best_f1 = f1_seq
                best_w = w_try
                best_stay = stay

    return best_w, best_stay, best_f1


def clean_unused_onnx_initializers(onnx_model) -> None:
    """This subprogram strips orphaned initializers such as 'classes_ind' from the exported ONNX graph."""
    try:
        used_names = {out.name for out in onnx_model.graph.output}
        for node in onnx_model.graph.node:
            used_names.update(node.input)
        kept = [init for init in onnx_model.graph.initializer if init.name in used_names]
        del onnx_model.graph.initializer[:]
        onnx_model.graph.initializer.extend(kept)
    except Exception:
        pass


def export_verified_onnx(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    out_onnx: pathlib.Path,
) -> str:
    """This subprogram exports the winning GBDT pipeline to ONNX and verifies input shape and probability parity."""
    final_model = make_candidate_model(model_name=model_name, seed=42)
    sw = _make_power_sample_weights(y_train, _get_weight_power(model_name))
    if sw is not None:
        final_model.fit(X_train, y_train, clf__sample_weight=sw)
    else:
        final_model.fit(X_train, y_train)

    last_step = final_model.steps[-1][1]
    initial_type = [("float_input", FloatTensorType([None, X_train.shape[1]]))]
    onnx_model = convert_sklearn(
        final_model,
        initial_types=initial_type,
        options={id(last_step): {"zipmap": False}},
        target_opset=15,
    )
    clean_unused_onnx_initializers(onnx_model)
    out_onnx.write_bytes(onnx_model.SerializeToString())

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    inp_shape = sess.get_inputs()[0].shape
    assert int(inp_shape[1]) == X_train.shape[1], f"ONNX input dim {inp_shape[1]} != {X_train.shape[1]}"

    onnx_probs = np.asarray(sess.run(None, {"float_input": X_train[:200]})[1], dtype=np.float32)
    sk_probs = final_model.predict_proba(X_train[:200]).astype(np.float32)
    assert np.allclose(sk_probs, onnx_probs, atol=1e-4), "ONNX probability parity mismatch!"
    return model_name


def update_submission_config(sub_py_path: pathlib.Path, feat_dim: int, stay_bonus: float, weights: np.ndarray) -> None:
    """This subprogram writes the winning FEATURE_DIM, STAY_BONUS, and CLASS_WEIGHTS into submission_model.py."""
    if not sub_py_path.exists():
        return
    text = sub_py_path.read_text(encoding="utf-8")
    text = re.sub(r"^FEATURE_DIM\s*=.*$", f"FEATURE_DIM = {int(feat_dim)}", text, flags=re.MULTILINE)
    text = re.sub(r"^STAY_BONUS\s*=.*$", f"STAY_BONUS = {round(float(stay_bonus), 4)}", text, flags=re.MULTILINE)
    w_list = [round(float(w), 4) for w in weights]
    text = re.sub(r"^CLASS_WEIGHTS\s*=.*$", f"CLASS_WEIGHTS = {w_list}", text, flags=re.MULTILINE)
    sub_py_path.write_text(text, encoding="utf-8")


def main() -> None:
    """This subprogram benchmarks calm-anchored 3-class GBDTs under 35-subject GroupKFold CV."""
    t_start = time.perf_counter()
    root_dir = find_huawei_dataset_root()
    ds = build_dataset(root_dir, win_sec=10)
    X_full, y, groups, file_slices = ds["X"], ds["y"], ds["groups"], ds["file_slices"]
    row_bin_list, row_y_list = ds["row_bin_list"], ds["row_y_list"]

    uniq_subj = sorted(np.unique(groups).tolist())
    print(f"Huawei Dataset: X={X_full.shape}, y={y.shape}, recordings={len(file_slices)}, unique_subjects={len(uniq_subj)}")

    n_splits = min(5, len(uniq_subj))
    gkf = GroupKFold(n_splits=n_splits)
    fold_indices = list(gkf.split(X_full, y, groups))

    candidates = [
        ("60-feat Fast GBDT (90t, p=0.0)", 60, "gbdt_90_p00"),
        ("60-feat Fast GBDT (90t, p=0.5)", 60, "gbdt_90_p05"),
        ("60-feat Fast GBDT (90t, p=1.0)", 60, "gbdt_90_p10"),
        ("60-feat Full GBDT (135t, p=1.0)", 60, "gbdt_135_p10"),
    ]

    best_result = None

    for label_name, f_dim, model_name in candidates:
        X_sub = X_full[:, :f_dim]
        oof_probs = np.zeros((len(y), 3), dtype=np.float32)
        w_pow = _get_weight_power(model_name)

        for fold, (tr_idx, va_idx) in enumerate(fold_indices):
            clf = make_candidate_model(model_name=model_name, seed=42 + fold)
            sw = _make_power_sample_weights(y[tr_idx], w_pow)
            if sw is not None:
                clf.fit(X_sub[tr_idx], y[tr_idx], clf__sample_weight=sw)
            else:
                clf.fit(X_sub[tr_idx], y[tr_idx])
            oof_probs[va_idx] = clf.predict_proba(X_sub[va_idx]).astype(np.float32)

        raw_f1 = _fast_macro_f1_3class(y, np.argmax(oof_probs, axis=1))
        opt_w, opt_stay, tuned_f1 = search_weights_and_viterbi(oof_probs, y, file_slices)

        nested_preds = np.zeros_like(y)
        for tr_idx, va_idx in fold_indices:
            tr_mask = np.zeros(len(y), dtype=bool)
            tr_mask[tr_idx] = True
            va_mask = ~tr_mask
            w_f, stay_f, _ = search_weights_and_viterbi(oof_probs, y, file_slices, subset_mask=tr_mask)
            fold_seq = _decode_all_slices(oof_probs, file_slices, w_f, stay_bonus=stay_f, subset_mask=va_mask)
            nested_preds[va_idx] = fold_seq[va_idx]

        nested_win_f1 = _fast_macro_f1_3class(y, nested_preds)
        nested_row_f1, nested_row_per_cls = _compute_row_level_macro_f1(
            nested_preds, file_slices, row_bin_list, row_y_list
        )

        print(
            f"[{label_name:31s}] "
            f"Raw={raw_f1:.4f} | Win-OOF={nested_win_f1:.4f} ({nested_win_f1*80:.2f}/80) | "
            f"Row-OOF={nested_row_f1:.4f} ({nested_row_f1*80:.2f}/80)"
        )

        if best_result is None or nested_row_f1 > best_result["nested_row_f1"]:
            best_result = {
                "label_name": label_name,
                "feat_dim": f_dim,
                "model_name": model_name,
                "stay_bonus": opt_stay,
                "weights": opt_w,
                "raw_f1": raw_f1,
                "tuned_f1": tuned_f1,
                "nested_win_f1": nested_win_f1,
                "nested_row_f1": nested_row_f1,
                "nested_row_per_cls": nested_row_per_cls,
                "nested_preds": nested_preds,
            }

    assert best_result is not None
    print("\n" + "=" * 76)
    print(f"WINNER: {best_result['label_name']} | stay_bonus={best_result['stay_bonus']}")
    print(f"Nested 10s-Window OOF Macro-F1: {best_result['nested_win_f1']:.4f} -> Quality: {best_result['nested_win_f1']*80:.2f} / 80.00")
    print(f"Nested 64Hz-Row OOF Macro-F1:   {best_result['nested_row_f1']:.4f} -> Quality: {best_result['nested_row_f1']*80:.2f} / 80.00")
    print(f"Deployment weights [Rest, Stress, Activity]: {[round(float(w), 4) for w in best_result['weights']]}")
    print("=" * 76)
    print("\nPer-class 10s-Window Breakdown (Nested Subject-OOF):")
    print(classification_report(y, best_result["nested_preds"], target_names=LABELS, digits=4))

    per_cls_row = best_result["nested_row_per_cls"]
    METRICS_PATH.write_text(
        json.dumps(
            {
                "winner": best_result["label_name"],
                "feat_dim": int(best_result["feat_dim"]),
                "unique_subjects": len(uniq_subj),
                "nested_win_f1": round(float(best_result["nested_win_f1"]), 6),
                "nested_win_quality_80": round(float(best_result["nested_win_f1"] * 80.0), 4),
                "nested_row_f1": round(float(best_result["nested_row_f1"]), 6),
                "nested_row_quality_80": round(float(best_result["nested_row_f1"] * 80.0), 4),
                "per_class_row_f1": {
                    "Rest": round(float(per_cls_row[0]), 4),
                    "Stress": round(float(per_cls_row[1]), 4),
                    "Activity": round(float(per_cls_row[2]), 4),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    update_submission_config(
        pathlib.Path("submission_model.py"),
        feat_dim=int(best_result["feat_dim"]),
        stay_bonus=best_result["stay_bonus"],
        weights=best_result["weights"],
    )

    X_win_final = X_full[:, : best_result["feat_dim"]]
    out_onnx = pathlib.Path("submission_model.onnx")
    exported_name = export_verified_onnx(
        model_name=best_result["model_name"],
        X_train=X_win_final,
        y_train=y,
        out_onnx=out_onnx,
    )

    print(
        f"Verified & saved {out_onnx} (model={exported_name}, dim={X_win_final.shape[1]}, "
        f"size={out_onnx.stat().st_size / 1024:.1f} KB) in {time.perf_counter() - t_start:.1f}s"
    )


if __name__ == "__main__":
    main()