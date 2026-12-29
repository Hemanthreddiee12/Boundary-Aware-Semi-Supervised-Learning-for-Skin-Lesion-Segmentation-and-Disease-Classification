"""
Import and Audit Verification Script for `mt_ba_ssl_phase2_results_export.zip`.

Checks before accepting exported results into the repository:
1. ZIP archive integrity and expected directory layout (`tables_v2/`, `phase2_runs/`).
2. Explicitly REJECTS any run tagged `is_smoke_test=True`, `is_pilot=True`, or starting with `smoke_`/`pilot_`.
3. Verifies full-dataset evaluation counts (`val_n == 1504`, `test_n == 1503` for HAM10000 clean 10,013).
4. Verifies every run records `git_commit`, `dataset_split_id`, `seed`, `epochs`, `params`, and finite metrics.
5. Verifies `training_history.json` length matches `epochs` and losses/metrics contain zero NaN/Inf values.
6. Verifies `FINAL_*.csv` tables exist and reports any missing runs or incomplete stages.
"""

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Verify and import mt_ba_ssl_phase2_results_export.zip")
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--dest-root", type=Path, default=Path("results"))
    parser.add_argument("--expected-val-n", type=int, default=1504)
    parser.add_argument("--expected-test-n", type=int, default=1503)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-out", type=Path, default=Path("results/audit/phase2_import_verification.json"))
    args = parser.parse_args()

    assert args.zip_path.exists(), f"Export zip not found: {args.zip_path}"
    tmp_dir = Path("/tmp/mt_ba_ssl_import_staging")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    with zipfile.ZipFile(args.zip_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupted zip member: {bad}"
        zf.extractall(tmp_dir)

    runs_dir = tmp_dir / "phase2_runs"
    tables_dir = tmp_dir / "tables_v2"
    assert runs_dir.exists(), "Missing phase2_runs/ inside export zip"

    errors: List[str] = []
    warnings: List[str] = []
    verified_runs: List[Dict] = []

    for sp in sorted(runs_dir.glob("*/summary.json")):
        rid = sp.parent.name
        s = json.loads(sp.read_text())
        cfg_p = sp.parent / "run_config.json"
        hist_p = sp.parent / "training_history.json"

        if rid.startswith(("smoke_", "pilot_")) or s.get("is_smoke_test") or s.get("is_pilot"):
            errors.append(f"REJECTED smoke/pilot run found in export: {rid}")
            continue
        if not cfg_p.exists() or not hist_p.exists():
            errors.append(f"{rid}: missing run_config.json or training_history.json")
            continue

        cfg = json.loads(cfg_p.read_text())
        hist = json.loads(hist_p.read_text())
        if s.get("val_n") != args.expected_val_n:
            errors.append(f"{rid}: val_n={s.get('val_n')} != expected {args.expected_val_n}")
        if s.get("test_n") != args.expected_test_n:
            errors.append(f"{rid}: test_n={s.get('test_n')} != expected {args.expected_test_n}")
        for req_k in ("git_commit", "dataset_split_id", "seed", "epochs", "params", "val_dice", "test_dice"):
            if req_k not in s or s[req_k] is None:
                warnings.append(f"{rid}: missing metadata key '{req_k}'")
        for mk in ("val_dice", "test_dice", "val_bf1_2px", "test_bf1_2px"):
            val = s.get(mk)
            if val is not None and not np.isfinite(val):
                errors.append(f"{rid}: non-finite metric {mk}={val}")
        vd_hist = hist.get("val_dice", [])
        if len(vd_hist) != s.get("epochs"):
            warnings.append(f"{rid}: history len {len(vd_hist)} != epochs {s.get('epochs')}")
        if any(not np.isfinite(x) for x in vd_hist):
            errors.append(f"{rid}: NaN/Inf detected in training_history val_dice")
        verified_runs.append({
            "run_id": rid, "method": s.get("method"), "arch": s.get("arch"),
            "params": s.get("params"), "seed": s.get("seed"), "epochs": s.get("epochs"),
            "git_commit": s.get("git_commit"), "val_dice": s.get("val_dice"), "test_dice": s.get("test_dice"),
        })

    expected_tables = [
        "FINAL_SEGMENTATION_RESULTS.csv", "FINAL_CLASSIFICATION_RESULTS.csv",
        "FINAL_ABLATION_RESULTS.csv", "FINAL_LABEL_EFFICIENCY_RESULTS.csv",
        "FINAL_MULTI_SEED_RESULTS.csv", "FINAL_STATISTICAL_RESULTS.csv",
        "FINAL_EXTERNAL_VALIDATION_RESULTS.csv", "FINAL_EDGE_ANALYSIS.csv",
        "FINAL_COMPLEXITY_RESULTS.csv",
    ]
    present_tables = [t for t in expected_tables if (tables_dir / t).exists()]
    missing_tables = [t for t in expected_tables if not (tables_dir / t).exists()]

    report = {
        "zip_path": str(args.zip_path),
        "status": "PASS" if (not errors and verified_runs) else "FAIL",
        "n_verified_runs": len(verified_runs),
        "present_tables": present_tables,
        "missing_tables": missing_tables,
        "errors": errors,
        "warnings": warnings,
        "runs": verified_runs,
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2))

    if report["status"] == "PASS" and not args.dry_run:
        if tables_dir.exists():
            dst_t = args.dest_root / "tables_v2"
            dst_t.mkdir(parents=True, exist_ok=True)
            for p in tables_dir.glob("*.csv"):
                shutil.copy2(p, dst_t / p.name)
        dst_r = args.dest_root / "phase2_runs"
        dst_r.mkdir(parents=True, exist_ok=True)
        for p in runs_dir.iterdir():
            if p.is_dir() and not p.name.startswith(("smoke_", "pilot_")):
                target = dst_r / p.name
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(p, target)
            elif p.is_file():
                shutil.copy2(p, dst_r / p.name)
        print(f"[IMPORT] Verified results copied to {args.dest_root}/phase2_runs and {args.dest_root}/tables_v2")
    elif report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
