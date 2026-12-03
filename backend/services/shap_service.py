"""Hardened SHAP Explainable AI service with versioned backgrounds and bounded cache."""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from backend.schemas import (
    ExplainResponse,
    FeatureContribution,
    ScenarioType,
    StudentFeatures,
    SubjectType,
)
from backend.services.model_service import ModelService

EXPECTED_BACKGROUND_VERSION = "1.0.0"


class ShapUnavailableError(RuntimeError):
    """Raised when the shap package is missing or disabled."""


class ShapBackgroundError(RuntimeError):
    """Raised when the versioned SHAP background artifact is missing or incompatible."""


class ShapExplanationError(RuntimeError):
    """Raised when SHAP explanation fails unexpectedly."""


class ShapService:
    """
    Computes per-student SHAP feature attributions for the exact model used
    by ModelService, using a versioned background artifact and a bounded LRU
    cache for static explainers (never caching per-student outputs).
    """

    def __init__(
        self,
        project_root: Path | None = None,
        background_path: Path | None = None,
        max_explainers: int | None = None,
    ) -> None:
        self.project_root = project_root or Path(__file__).resolve().parent.parent.parent
        self.background_path = background_path or (self.project_root / "models" / "shap_background_v1.json")
        default_cap = int(os.getenv("SHAP_CACHE_MAX_EXPLAINERS", "2"))
        self.max_explainers = max(1, max_explainers if max_explainers is not None else default_cap)

        # Bounded LRU cache for static explainer instances only (never student outputs)
        self._explainers: OrderedDict[tuple[str, str, str], tuple[Any, str]] = OrderedDict()
        self._feature_maps: dict[tuple[str, str, str], list[str]] = {}
        self._background_cache: dict[str, Any] | None = None

    def _import_shap(self):
        """Lazily import shap only when /explain is invoked."""
        try:
            import shap
        except ImportError as exc:
            raise ShapUnavailableError(
                "SHAP library is not installed on the server. Install shap to enable explanations."
            ) from exc
        return shap

    def _load_background_artifact(self) -> dict[str, Any]:
        """Load and validate the versioned SHAP background dataset artifact."""
        if self._background_cache is not None:
            return self._background_cache

        if not self.background_path.is_file():
            raise ShapBackgroundError(
                f"Versioned SHAP background artifact not found at {self.background_path.name}."
            )

        try:
            data = json.loads(self.background_path.read_text())
        except Exception as exc:
            raise ShapBackgroundError(
                f"Failed to parse SHAP background artifact: {exc}"
            ) from exc

        version = data.get("artifact_version")
        if version != EXPECTED_BACKGROUND_VERSION or not isinstance(data.get("tasks"), dict):
            raise ShapBackgroundError(
                f"Incompatible SHAP background artifact version '{version}' "
                f"(expected '{EXPECTED_BACKGROUND_VERSION}')."
            )

        self._background_cache = data
        return data

    def _get_task_background(
        self,
        subject: SubjectType,
        scenario: ScenarioType,
        model_family: Literal["ml", "keras"],
        expected_dim: int,
        expected_features: list[str],
    ) -> np.ndarray:
        """Retrieve and validate the exact background vector for a task."""
        artifact = self._load_background_artifact()
        task_key = f"{subject}|{scenario}|{model_family}"
        entry = artifact["tasks"].get(task_key)
        if not entry:
            raise ShapBackgroundError(
                f"Missing SHAP background entry for task '{task_key}'."
            )

        bg_vec = entry.get("background_mean")
        bg_cols = entry.get("feature_columns")
        if not isinstance(bg_vec, list) or len(bg_vec) != expected_dim:
            raise ShapBackgroundError(
                f"SHAP background dimension mismatch for '{task_key}': "
                f"expected {expected_dim}, got {len(bg_vec) if isinstance(bg_vec, list) else 'invalid'}."
            )
        if bg_cols != expected_features:
            raise ShapBackgroundError(
                f"SHAP background feature columns mismatch for '{task_key}'."
            )

        dtype = np.float32 if model_family == "keras" else float
        return np.asarray([bg_vec], dtype=dtype)

    def _get_transformed_feature_origins(
        self,
        preprocessor: Any,
        raw_columns: list[str],
        expected_dim: int,
    ) -> list[str]:
        """
        Map every column produced by ColumnTransformer back to its original
        human-readable UCI feature name (handling multi-category OneHotEncoder columns).
        """
        origins: list[str] = []
        for name, transformer, cols in preprocessor.transformers_:
            if name == "remainder":
                continue
            col_list = list(cols)
            if name == "num":
                origins.extend(col_list)
            elif name == "cat":
                categories = transformer.categories_
                for col_name, cats in zip(col_list, categories):
                    origins.extend([col_name] * len(cats))
            else:
                raise ShapExplanationError(
                    f"Unsupported preprocessor step '{name}' in SHAP feature mapping."
                )

        if len(origins) != expected_dim:
            raise ShapExplanationError(
                f"Transformed feature origin count ({len(origins)}) does not match "
                f"transformed vector width ({expected_dim})."
            )
        if set(origins) != set(raw_columns):
            raise ShapExplanationError(
                "Mapped SHAP feature origins do not match expected model input columns."
            )
        return origins

    def _cache_put(self, key: tuple[str, str, str], explainer: Any, explainer_type: str) -> None:
        """Store explainer in bounded LRU cache and evict oldest if over capacity."""
        if key in self._explainers:
            self._explainers.move_to_end(key)
        self._explainers[key] = (explainer, explainer_type)
        while len(self._explainers) > self.max_explainers:
            evicted_key, _ = self._explainers.popitem(last=False)
            self._feature_maps.pop(evicted_key, None)

    def _get_or_build_ml_explainer(
        self,
        subject: SubjectType,
        scenario: ScenarioType,
        pipeline: Any,
        feature_columns: list[str],
        transformed_dim: int,
    ) -> tuple[Any, str]:
        """Return bounded-cached SHAP explainer for the exact Scikit-learn estimator."""
        cache_key = (subject, scenario, "ml")
        if cache_key in self._explainers:
            self._explainers.move_to_end(cache_key)
            return self._explainers[cache_key]

        shap = self._import_shap()
        preprocessor = pipeline.named_steps["preprocessor"]
        estimator = pipeline.named_steps["model"]
        estimator_name = type(estimator).__name__

        origins = self._get_transformed_feature_origins(preprocessor, feature_columns, transformed_dim)

        if estimator_name in {"RandomForestRegressor", "DecisionTreeRegressor"}:
            explainer = shap.TreeExplainer(estimator)
            explainer_type = "TreeExplainer"
        elif estimator_name == "LinearRegression":
            bg_mean = self._get_task_background(
                subject, scenario, "ml", transformed_dim, feature_columns
            )
            explainer = shap.LinearExplainer(estimator, bg_mean)
            explainer_type = "LinearExplainer"
        else:
            bg_mean = self._get_task_background(
                subject, scenario, "ml", transformed_dim, feature_columns
            )
            explainer = shap.KernelExplainer(estimator.predict, bg_mean)
            explainer_type = "KernelExplainer"

        self._feature_maps[cache_key] = origins
        self._cache_put(cache_key, explainer, explainer_type)
        return explainer, explainer_type

    def _get_or_build_keras_explainer(
        self,
        subject: SubjectType,
        scenario: ScenarioType,
        keras_model: Any,
        preprocessor: Any,
        feature_columns: list[str],
        transformed_dim: int,
    ) -> tuple[Any, str]:
        """Return bounded-cached model-agnostic KernelExplainer for the exact Keras model."""
        cache_key = (subject, scenario, "keras")
        if cache_key in self._explainers:
            self._explainers.move_to_end(cache_key)
            return self._explainers[cache_key]

        shap = self._import_shap()
        origins = self._get_transformed_feature_origins(preprocessor, feature_columns, transformed_dim)
        bg_summary = self._get_task_background(
            subject, scenario, "keras", transformed_dim, feature_columns
        )

        def predict_fn(arr: np.ndarray) -> np.ndarray:
            arr_f32 = np.asarray(arr, dtype=np.float32)
            return keras_model.predict(arr_f32, verbose=0).ravel()

        explainer = shap.KernelExplainer(predict_fn, bg_summary)
        explainer_type = "KernelExplainer"
        self._feature_maps[cache_key] = origins
        self._cache_put(cache_key, explainer, explainer_type)
        return explainer, explainer_type

    def _aggregate_to_original_features(
        self,
        shap_vector: np.ndarray,
        origins: list[str],
        feature_columns: list[str],
        student_dict: dict[str, Any],
    ) -> list[FeatureContribution]:
        """Sum one-hot SHAP values back into each original UCI input feature."""
        grouped: dict[str, float] = {col: 0.0 for col in feature_columns}
        for val, origin in zip(shap_vector, origins):
            grouped[origin] = grouped.get(origin, 0.0) + float(val)

        contributions: list[FeatureContribution] = []
        for col in feature_columns:
            shap_val = round(float(grouped[col]), 4)
            abs_val = round(abs(shap_val), 4)
            if shap_val > 0.0005:
                direction: Literal["positive", "negative", "neutral"] = "positive"
            elif shap_val < -0.0005:
                direction = "negative"
            else:
                direction = "neutral"

            contributions.append(
                FeatureContribution(
                    feature=col,
                    feature_value=student_dict[col],
                    shap_value=shap_val,
                    abs_impact=abs_val,
                    direction=direction,
                )
            )

        contributions.sort(key=lambda item: item.abs_impact, reverse=True)
        return contributions

    def _build_human_summary(
        self,
        subject: SubjectType,
        scenario: ScenarioType,
        model_name: str,
        base_value: float,
        predicted_grade: float,
        top_pos: list[FeatureContribution],
        top_neg: list[FeatureContribution],
    ) -> str:
        """Create a clear, beginner-friendly natural-language explanation."""
        pos_text = (
            ", ".join(f"{f.feature}={f.feature_value} ({f.shap_value:+.2f})" for f in top_pos[:3])
            if top_pos
            else "none"
        )
        neg_text = (
            ", ".join(f"{f.feature}={f.feature_value} ({f.shap_value:+.2f})" for f in top_neg[:3])
            if top_neg
            else "none"
        )
        return (
            f"For {subject} ({scenario} prediction), the {model_name} starts from a baseline "
            f"expectation of {base_value:.2f}/20 and predicts {predicted_grade:.2f}/20. "
            f"Top factors pushing the grade higher: {pos_text}. "
            f"Top factors pulling the grade lower: {neg_text}."
        )

    def explain(
        self,
        model_service: ModelService,
        subject: SubjectType,
        scenario: ScenarioType,
        student: StudentFeatures,
        model_type: Literal["ml", "keras"] = "ml",
        top_n: int = 5,
    ) -> ExplainResponse:
        """
        Compute a fresh SHAP explanation for the exact selected model and student input.
        Never imports TensorFlow when explaining ML models.
        """
        model_service.ensure_loaded()
        key = (subject, scenario)
        student_dict = student.model_dump()

        if model_type == "ml":
            meta = model_service.ml_meta[key]
            feature_columns = meta["feature_columns"]
            pipeline = model_service.ml_pipelines[key]
            preprocessor = pipeline.named_steps["preprocessor"]
            model_name = meta["selected_model"]

            input_df = pd.DataFrame([{col: student_dict[col] for col in feature_columns}])
            transformed = np.asarray(preprocessor.transform(input_df), dtype=float)
            raw_pred = float(pipeline.predict(input_df)[0])

            explainer, explainer_type = self._get_or_build_ml_explainer(
                subject, scenario, pipeline, feature_columns, transformed.shape[1]
            )
            try:
                shap_raw = explainer.shap_values(transformed)
            except Exception as exc:
                raise ShapExplanationError(f"Failed to compute SHAP values: {exc}") from exc

            shap_vec = np.asarray(shap_raw, dtype=float).ravel()
            base_val = float(np.asarray(explainer.expected_value, dtype=float).ravel()[0])
            origins = self._feature_maps[(subject, scenario, "ml")]
        else:
            model_service._ensure_keras_task_loaded(key)
            meta = model_service.dl_meta[key]
            feature_columns = meta["feature_columns"]
            keras_model = model_service.keras_models[key]
            preprocessor = model_service.keras_preprocessors[key]
            model_name = "Keras Sequential NN"

            input_df = pd.DataFrame([{col: student_dict[col] for col in feature_columns}])
            transformed = np.asarray(preprocessor.transform(input_df), dtype=np.float32)
            raw_pred = float(keras_model.predict(transformed, verbose=0).ravel()[0])

            explainer, explainer_type = self._get_or_build_keras_explainer(
                subject, scenario, keras_model, preprocessor, feature_columns, transformed.shape[1]
            )
            try:
                shap_raw = explainer.shap_values(transformed, nsamples=128, silent=True)
            except Exception as exc:
                raise ShapExplanationError(f"Failed to compute Keras SHAP values: {exc}") from exc

            shap_vec = np.asarray(shap_raw, dtype=float).ravel()
            base_val = float(np.asarray(explainer.expected_value, dtype=float).ravel()[0])
            origins = self._feature_maps[(subject, scenario, "keras")]

        contributions = self._aggregate_to_original_features(
            shap_vec, origins, feature_columns, student_dict
        )
        top_positive = sorted(
            [c for c in contributions if c.shap_value > 0],
            key=lambda c: c.shap_value,
            reverse=True,
        )[:top_n]
        top_negative = sorted(
            [c for c in contributions if c.shap_value < 0],
            key=lambda c: c.shap_value,
        )[:top_n]

        clipped_grade = round(float(np.clip(raw_pred, 0.0, 20.0)), 2)
        summary = self._build_human_summary(
            subject, scenario, model_name, base_val, clipped_grade, top_positive, top_negative
        )

        return ExplainResponse(
            subject=subject,
            scenario=scenario,
            model_family=model_type,
            model_name=model_name,
            explainer_type=explainer_type,
            base_value=round(base_val, 4),
            predicted_value=round(raw_pred, 4),
            predicted_grade=clipped_grade,
            top_positive_features=top_positive,
            top_negative_features=top_negative,
            feature_contributions=contributions,
            explanation_summary=summary,
        )
