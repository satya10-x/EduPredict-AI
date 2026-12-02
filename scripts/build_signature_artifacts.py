"""
Generate reproducible, versioned SHAP background and split-conformal calibration
artifacts in models/ without modifying any existing trained ML or Keras models.
"""

import json
import math
from pathlib import Path

import joblib
import keras
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"

ARTIFACT_VERSION = "1.0.0"
RANDOM_STATE = 42
TEST_SIZE = 0.2
ALPHA = 0.20  # 80% target coverage for split conformal intervals
PASS_THRESHOLD = 10.0

RAW_FILES = {
    "Mathematics": "student-mat.csv",
    "Portuguese": "student-por.csv",
}


def build_artifacts() -> None:
    ml_meta = json.loads((MODELS_DIR / "ml_model_metadata.json").read_text())
    dl_meta = json.loads((MODELS_DIR / "dl_model_metadata.json").read_text())

    shap_backgrounds = {
        "artifact_version": ARTIFACT_VERSION,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "tasks": {},
    }

    conformal_calibration = {
        "artifact_version": ARTIFACT_VERSION,
        "pass_threshold": PASS_THRESHOLD,
        "alpha": ALPHA,
        "target_coverage": round(1.0 - ALPHA, 2),
        "split_methodology": (
            "Split conformal regression computed strictly on a 50% calibration slice "
            "of the 20% held-out test split (random_state=42), leaving 80% training data "
            "and the remaining 50% evaluation slice completely independent."
        ),
        "tasks": {},
    }

    # 1. Classical ML pipelines
    for item in ml_meta:
        subj = item["subject"]
        scen = item["scenario"]
        task_key = f"{subj}|{scen}|ml"

        df = pd.read_csv(RAW_DIR / RAW_FILES[subj], sep=";")
        X = df[item["feature_columns"]]
        y = df["G3"]

        X_train, X_heldout, _, y_heldout = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        X_cal, X_eval, y_cal, y_eval = train_test_split(
            X_heldout, y_heldout, test_size=0.5, random_state=RANDOM_STATE
        )

        pipe = joblib.load(PROJECT_ROOT / item["pipeline_file"])
        preprocessor = pipe.named_steps["preprocessor"]

        bg_arr = np.asarray(preprocessor.transform(X_train), dtype=float)
        bg_mean = [round(float(v), 8) for v in bg_arr.mean(axis=0)]

        shap_backgrounds["tasks"][task_key] = {
            "subject": subj,
            "scenario": scen,
            "model_family": "ml",
            "model_name": item["selected_model"],
            "feature_columns": item["feature_columns"],
            "transformed_dim": int(bg_arr.shape[1]),
            "n_background_rows": int(bg_arr.shape[0]),
            "background_mean": bg_mean,
        }

        cal_preds = np.clip(pipe.predict(X_cal), 0.0, 20.0)
        eval_preds = np.clip(pipe.predict(X_eval), 0.0, 20.0)
        cal_residuals = np.abs(y_cal.to_numpy(dtype=float) - cal_preds)

        n_cal = len(cal_residuals)
        q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - ALPHA)) / n_cal)
        q_hat = float(np.quantile(cal_residuals, q_level, method="higher"))

        eval_y = y_eval.to_numpy(dtype=float)
        eval_cov = float(np.mean(np.abs(eval_y - eval_preds) <= q_hat))

        limitations = [
            (
                f"Calibration relies on n={n_cal} held-out samples from splitting the original "
                f"20% test set 50/50 (discrete quantile step ~{100.0 / (n_cal + 1):.1f}%), "
                "because the original dataset had no separate third calibration split."
            )
        ]
        if scen == "early":
            limitations.append(
                f"Early prediction omits prior grades G1 and G2, resulting in a wide conformal "
                f"half-width (±{q_hat:.2f}) reflecting higher grade uncertainty."
            )

        conformal_calibration["tasks"][task_key] = {
            "subject": subj,
            "scenario": scen,
            "model_family": "ml",
            "model_name": item["selected_model"],
            "n_calibration": int(n_cal),
            "n_evaluation": int(len(eval_y)),
            "q_hat": round(q_hat, 4),
            "eval_empirical_coverage": round(eval_cov, 4),
            "eval_mae": round(float(mean_absolute_error(eval_y, eval_preds)), 4),
            "eval_rmse": round(float(root_mean_squared_error(eval_y, eval_preds)), 4),
            "calibration_status": "limited_sample" if n_cal < 100 else "calibrated",
            "limitations": limitations,
        }

    # 2. Keras Neural Networks (matches Day 4 64% train / 16% val / 20% test split)
    for item in dl_meta:
        subj = item["subject"]
        scen = item["scenario"]
        task_key = f"{subj}|{scen}|keras"

        df = pd.read_csv(RAW_DIR / RAW_FILES[subj], sep=";")
        X = df[item["feature_columns"]]
        y = df["G3"]

        X_train_full, X_heldout, _, y_heldout = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        X_train, _, _, _ = train_test_split(
            X_train_full, y[: len(X_train_full)], test_size=0.2, random_state=RANDOM_STATE
        )
        X_cal, X_eval, y_cal, y_eval = train_test_split(
            X_heldout, y_heldout, test_size=0.5, random_state=RANDOM_STATE
        )

        k_model = keras.models.load_model(PROJECT_ROOT / item["model_file"])
        k_prep = joblib.load(PROJECT_ROOT / item["preprocessor_file"])

        bg_arr = np.asarray(k_prep.transform(X_train), dtype=np.float32)
        bg_mean = [round(float(v), 8) for v in bg_arr.mean(axis=0)]

        shap_backgrounds["tasks"][task_key] = {
            "subject": subj,
            "scenario": scen,
            "model_family": "keras",
            "model_name": "Keras Sequential NN",
            "feature_columns": item["feature_columns"],
            "transformed_dim": int(bg_arr.shape[1]),
            "n_background_rows": int(bg_arr.shape[0]),
            "background_mean": bg_mean,
        }

        cal_arr = np.asarray(k_prep.transform(X_cal), dtype=np.float32)
        eval_arr = np.asarray(k_prep.transform(X_eval), dtype=np.float32)
        cal_preds = np.clip(k_model.predict(cal_arr, verbose=0).ravel(), 0.0, 20.0)
        eval_preds = np.clip(k_model.predict(eval_arr, verbose=0).ravel(), 0.0, 20.0)

        cal_residuals = np.abs(y_cal.to_numpy(dtype=float) - cal_preds)
        n_cal = len(cal_residuals)
        q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - ALPHA)) / n_cal)
        q_hat = float(np.quantile(cal_residuals, q_level, method="higher"))

        eval_y = y_eval.to_numpy(dtype=float)
        eval_cov = float(np.mean(np.abs(eval_y - eval_preds) <= q_hat))

        limitations = [
            (
                f"Calibration relies on n={n_cal} held-out samples from splitting the original "
                f"20% test set 50/50 (discrete quantile step ~{100.0 / (n_cal + 1):.1f}%)."
            )
        ]
        if scen == "early":
            limitations.append(
                f"Early prediction omits G1 and G2, resulting in a wide conformal half-width (±{q_hat:.2f})."
            )

        conformal_calibration["tasks"][task_key] = {
            "subject": subj,
            "scenario": scen,
            "model_family": "keras",
            "model_name": "Keras Sequential NN",
            "n_calibration": int(n_cal),
            "n_evaluation": int(len(eval_y)),
            "q_hat": round(q_hat, 4),
            "eval_empirical_coverage": round(eval_cov, 4),
            "eval_mae": round(float(mean_absolute_error(eval_y, eval_preds)), 4),
            "eval_rmse": round(float(root_mean_squared_error(eval_y, eval_preds)), 4),
            "calibration_status": "limited_sample" if n_cal < 100 else "calibrated",
            "limitations": limitations,
        }

    shap_out = MODELS_DIR / "shap_background_v1.json"
    cal_out = MODELS_DIR / "conformal_calibration_v1.json"
    shap_out.write_text(json.dumps(shap_backgrounds, indent=2))
    cal_out.write_text(json.dumps(conformal_calibration, indent=2))
    print(f"Wrote {shap_out.name} ({shap_out.stat().st_size} bytes)")
    print(f"Wrote {cal_out.name} ({cal_out.stat().st_size} bytes)")


if __name__ == "__main__":
    build_artifacts()
