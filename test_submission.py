# This section enforces single-threaded execution to replicate the evaluation container.
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import ast
import json
import pathlib
import time
import tracemalloc
import zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from adm_base_class import ADM_Base
import submission_model as m
from train_model import find_huawei_dataset_root, map_phase_to_activity


def verify_no_threading_ast(py_files: list[str]) -> None:
    """This subprogram inspects submitted Python AST imports to confirm no threading or multiprocessing modules are used."""
    forbidden = {"threading", "multiprocessing", "concurrent", "joblib", "_thread"}
    for py_path in py_files:
        p = pathlib.Path(py_path)
        if not p.exists():
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=py_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"Forbidden import '{alias.name}' in {py_path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"Forbidden import '{node.module}' in {py_path}"
    print(f"[PASS] AST single-thread check passed for: {py_files}")


def verify_zip_package(zip_path: str = "submission.zip") -> None:
    """This subprogram verifies that submission.zip is under 50 MB and contains only matching .py and .onnx files."""
    zp = pathlib.Path(zip_path)
    if not zp.exists():
        print(f"[SKIP] {zip_path} not created yet.")
        return
    size_mb = zp.stat().st_size / (1024 * 1024)
    assert size_mb < 50.0, f"Zip archive exceeds 50 MB limit ({size_mb:.2f} MB)"
    with zipfile.ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
        assert names == {"submission_model.py", "submission_model.onnx"}, f"Invalid zip contents: {names}"
    print(f"[PASS] Zip check: {size_mb:.2f} MB | Contents: {sorted(names)}")


def run_full_benchmark() -> None:
    """This subprogram benchmarks contract compliance, RAM, 50-run MET, and calibrated server leaderboard score."""
    root_dir = find_huawei_dataset_root()
    all_files = sorted((root_dir / "data").rglob("*.parquet"))
    assert len(all_files) > 0, "No .parquet files found under data/"

    timing_files = []
    for proto in ["STRESS", "AEROBIC", "ANAEROBIC"]:
        timing_files.extend(sorted((root_dir / "data" / proto).glob("*.parquet"))[:4])
    if not timing_files:
        timing_files = all_files[:12]

    raw_frames = [pd.read_parquet(f) for f in timing_files]
    timing_inputs = [df[m.SENSOR_COLS].copy() for df in raw_frames]

    tracemalloc.start()
    model = m.get_model()
    assert isinstance(model, ADM_Base), "get_model() must return an ADM_Base instance"

    first_out = model.run(timing_inputs[0])
    assert isinstance(first_out, pd.DataFrame), "run() must return a pandas DataFrame"
    assert list(first_out.columns) == ["Activity"], f"Invalid output columns: {first_out.columns}"
    assert first_out.index.equals(timing_inputs[0].index), "Output DatetimeIndex does not match input index"
    assert set(first_out["Activity"].unique()).issubset({"Rest", "Stress", "Activity"}), "Invalid activity labels"

    timings = []
    cached_preds = {}
    for i in range(50):
        idx = i % len(timing_inputs)
        t0 = time.perf_counter()
        out = model.run(timing_inputs[idx])
        timings.append(time.perf_counter() - t0)
        if idx not in cached_preds:
            cached_preds[idx] = out

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    local_met = float(np.mean(timings))
    server_met_est = local_met * 1.30
    local_speed = max(0.0, (1.0 - local_met / 0.3) * 20.0)
    server_speed = max(0.0, (1.0 - server_met_est / 0.3) * 20.0)

    print(f"[PASS] ADM_Base & output schema valid.")
    print(f"[INFO] Peak Python RAM: {peak_bytes / (1024 * 1024):.2f} MB (Limit: 4096 MB)")
    print(f"[INFO] Local 50-run MET:  {local_met * 1000:.2f} ms (Min: {min(timings)*1000:.2f} ms, Max: {max(timings)*1000:.2f} ms)")
    print(f"[INFO] Calibrated Server MET (~1.3x): {server_met_est * 1000:.2f} ms -> Speed: {server_speed:.2f} / 20.00")

    metrics_file = pathlib.Path("oof_metrics.json")
    if metrics_file.exists():
        oof = json.loads(metrics_file.read_text(encoding="utf-8"))
        row_q = float(oof["nested_row_quality_80"])
        win_q = float(oof["nested_win_quality_80"])
        per_cls = oof["per_class_row_f1"]

        print(f"\n--- Official 64Hz-Row Leaderboard Estimate ({oof['winner']}, {oof['unique_subjects']} subjects) ---")
        print(f"[INFO] Per-Class 64Hz-Row F1 -> Rest: {per_cls['Rest']:.4f} | Stress: {per_cls['Stress']:.4f} | Activity: {per_cls['Activity']:.4f}")
        print(f"[INFO] Realistic Server Score (Row-OOF + Server Speed): {row_q + server_speed:.2f} / 100.00")
        print(f"[INFO] Optimistic Local Score (Win-OOF + Local Speed):  {win_q + local_speed:.2f} / 100.00")
    else:
        print("[WARN] oof_metrics.json not found; run train_model.py first.")

    sub_true, sub_pred = [], []
    for idx, raw_df in enumerate(raw_frames):
        if "Phase" not in raw_df.columns:
            continue
        true_series = raw_df["Phase"].map(map_phase_to_activity)
        valid = true_series.notna()
        if valid.any():
            sub_true.extend(true_series[valid].tolist())
            sub_pred.extend(cached_preds[idx].loc[valid, "Activity"].tolist())

    if sub_true:
        in_sample_f1 = float(f1_score(sub_true, sub_pred, labels=["Rest", "Stress", "Activity"], average="macro", zero_division=0))
        print(f"[INFO] In-Sample Sanity F1 (12-file check): {in_sample_f1:.4f}")


if __name__ == "__main__":
    verify_no_threading_ast(["submission_model.py"])
    run_full_benchmark()
    verify_zip_package("submission.zip")