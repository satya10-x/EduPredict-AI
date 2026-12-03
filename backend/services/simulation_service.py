"""What-If Simulator service reusing ModelService for baseline vs scenario predictions."""

from __future__ import annotations

from typing import Any, Literal

from backend.schemas import (
    EARLY_SIMULATABLE_FEATURES,
    LATE_SIMULATABLE_FEATURES,
    ChangedFeature,
    ScenarioType,
    SimulationResponse,
    StudentFeatures,
    SubjectType,
)
from backend.services.model_service import ModelService


class SimulationService:
    """
    Runs baseline and modified What-If predictions using the exact same
    selected model pipeline without altering saved models or claiming causality.
    """

    def simulate(
        self,
        model_service: ModelService,
        subject: SubjectType,
        scenario: ScenarioType,
        student: StudentFeatures,
        modified_features: dict[str, Any],
        model_type: Literal["ml", "keras"] = "ml",
    ) -> SimulationResponse:
        """Compute baseline and scenario predictions and track changed inputs."""
        supported = list(
            EARLY_SIMULATABLE_FEATURES if scenario == "early" else LATE_SIMULATABLE_FEATURES
        )

        baseline_dict = student.model_dump()
        simulated_dict = baseline_dict.copy()
        simulated_dict.update(modified_features)
        simulated_student = StudentFeatures(**simulated_dict)

        baseline_resp = model_service.predict(
            subject=subject,
            scenario=scenario,
            student=student,
            model_type=model_type,
        )
        scenario_resp = model_service.predict(
            subject=subject,
            scenario=scenario,
            student=simulated_student,
            model_type=model_type,
        )

        base_pred = baseline_resp.prediction
        scen_pred = scenario_resp.prediction

        changed: list[ChangedFeature] = []
        for feat in supported:
            if feat in modified_features and baseline_dict[feat] != simulated_dict[feat]:
                changed.append(
                    ChangedFeature(
                        feature=feat,
                        original_value=baseline_dict[feat],
                        simulated_value=simulated_dict[feat],
                    )
                )

        diff_raw = round(scen_pred.raw_prediction - base_pred.raw_prediction, 4)
        diff_grade = round(scen_pred.predicted_grade - base_pred.predicted_grade, 2)

        return SimulationResponse(
            subject=subject,
            scenario=scenario,
            model_family=model_type,
            model_name=base_pred.model_name,
            baseline_raw_prediction=base_pred.raw_prediction,
            scenario_raw_prediction=scen_pred.raw_prediction,
            baseline_predicted_grade=base_pred.predicted_grade,
            scenario_predicted_grade=scen_pred.predicted_grade,
            prediction_difference_raw=diff_raw,
            prediction_difference_grade=diff_grade,
            baseline_passed=base_pred.passed,
            scenario_passed=scen_pred.passed,
            changed_features=changed,
            supported_features=supported,
            disclaimer=(
                "Hypothetical model simulation only: predicted differences reflect model "
                "sensitivity to input changes, not guaranteed or causal academic improvement."
            ),
        )
