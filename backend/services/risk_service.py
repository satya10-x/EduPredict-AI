"""Student Risk Detection service using ModelService, conformal calibration, and SHAP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from backend.schemas import (
    FeatureContribution,
    PredictionInterval,
    RiskAssessmentResponse,
    ScenarioType,
    StudentFeatures,
    SubjectType,
    ThresholdComparison,
)
from backend.services.model_service import ModelService
from backend.services.shap_service import (
    ShapBackgroundError,
    ShapExplanationError,
    ShapService,
    ShapUnavailableError,
)

EXPECTED_CALIBRATION_VERSION = "1.0.0"
PASS_THRESHOLD = 10.0
UNCALIBRATED_MARGIN = 2.0


class RiskService:
    """
    Assesses academic risk against G3 >= 10 using:
    1. Existing ModelService predictions
    2. Split conformal intervals from held-out calibration residuals (when available)
    3. Real SHAP feature attributions from ShapService (when available, never fabricated)
    """

    def __init__(
        self,
        project_root: Path | None = None,
        calibration_path: Path | None = None,
    ) -> None:
        self.project_root = project_root or Path(__file__).resolve().parent.parent.parent
        self.calibration_path = calibration_path or (
            self.project_root / "models" / "conformal_calibration_v1.json"
        )

    def _load_calibration_entry(
        self,
        subject: SubjectType,
        scenario: ScenarioType,
        model_family: Literal["ml", "keras"],
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
        """Load held-out calibration entry; return explicit error note if missing/invalid."""
        if not self.calibration_path.is_file():
            return None, None, "Conformal calibration artifact is missing; prediction interval omitted rather than fabricated."

        try:
            data = json.loads(self.calibration_path.read_text())
        except Exception:
            return None, None, "Conformal calibration artifact is unreadable; prediction interval omitted rather than fabricated."

        if data.get("artifact_version") != EXPECTED_CALIBRATION_VERSION or not isinstance(data.get("tasks"), dict):
            return None, None, "Conformal calibration artifact version is invalid; prediction interval omitted."

        task_key = f"{subject}|{scenario}|{model_family}"
        entry = data["tasks"].get(task_key)
        if not entry or not isinstance(entry.get("q_hat"), (int, float)) or float(entry["q_hat"]) <= 0:
            return None, None, f"Calibration data unavailable for task '{task_key}'; prediction interval omitted."

        return data, entry, None

    def _classify_risk(
        self,
        predicted_grade: float,
        interval: PredictionInterval | None,
    ) -> tuple[Literal["Low", "Medium", "High"], ThresholdComparison]:
        """
        Apply documented threshold & interval rules:
        - With valid calibration:
          * High:   predicted_grade < 10.0 or upper_bound < 10.0
          * Medium: predicted_grade >= 10.0 and lower_bound < 10.0
          * Low:    predicted_grade >= 10.0 and lower_bound >= 10.0
        - Without calibration (uncalibrated fallback):
          * High:   predicted_grade < 10.0
          * Medium: 10.0 <= predicted_grade < 12.0
          * Low:    predicted_grade >= 12.0
        """
        margin = round(predicted_grade - PASS_THRESHOLD, 2)
        projected_pass = predicted_grade >= PASS_THRESHOLD

        if interval is not None:
            crosses = interval.lower_bound < PASS_THRESHOLD <= interval.upper_bound
            if predicted_grade < PASS_THRESHOLD or interval.upper_bound < PASS_THRESHOLD:
                category: Literal["Low", "Medium", "High"] = "High"
                rule = "Predicted grade is below the pass threshold (G3 < 10.0)."
            elif interval.lower_bound < PASS_THRESHOLD:
                category = "Medium"
                rule = (
                    "Predicted grade meets the pass threshold (G3 >= 10.0), "
                    "but the calibrated lower prediction bound crosses below 10.0."
                )
            else:
                category = "Low"
                rule = (
                    "Predicted grade and calibrated lower prediction bound both remain "
                    "at or above the pass threshold (G3 >= 10.0)."
                )
            comparison = ThresholdComparison(
                pass_threshold=PASS_THRESHOLD,
                predicted_grade=predicted_grade,
                margin_to_threshold=margin,
                projected_pass=projected_pass,
                interval_crosses_threshold=crosses,
                rule_applied=rule,
            )
            return category, comparison

        # Uncalibrated fallback (no interval fabricated)
        if predicted_grade < PASS_THRESHOLD:
            category = "High"
            rule = "Uncalibrated fallback: predicted grade is below the pass threshold (G3 < 10.0)."
        elif predicted_grade < PASS_THRESHOLD + UNCALIBRATED_MARGIN:
            category = "Medium"
            rule = (
                "Uncalibrated fallback: predicted grade is within 2.0 points above the pass "
                "threshold (10.0 <= G3 < 12.0)."
            )
        else:
            category = "Low"
            rule = (
                "Uncalibrated fallback: predicted grade is at least 2.0 points above the pass "
                "threshold (G3 >= 12.0)."
            )
        comparison = ThresholdComparison(
            pass_threshold=PASS_THRESHOLD,
            predicted_grade=predicted_grade,
            margin_to_threshold=margin,
            projected_pass=projected_pass,
            interval_crosses_threshold=None,
            rule_applied=rule,
        )
        return category, comparison

    def _build_recommended_actions(
        self,
        risk_category: Literal["Low", "Medium", "High"],
        scenario: ScenarioType,
        student: StudentFeatures,
    ) -> list[str]:
        """Generate grounded academic support actions based on observed risk & student inputs."""
        actions: list[str] = []

        if risk_category == "High":
            actions.append("Prioritize immediate academic intervention and schedule regular teacher/tutor check-ins.")
        elif risk_category == "Medium":
            actions.append("Monitor progress closely; performance is borderline relative to the 10/20 pass threshold.")
        else:
            actions.append("Maintain current study routine and verify understanding before final assessments.")

        if student.absences >= 6:
            actions.append(f"Reduce class absences (currently {student.absences}) and review missed lesson notes promptly.")
        if student.studytime <= 2 and risk_category in ("High", "Medium"):
            actions.append("Increase weekly structured study time toward 5–10 hours (level 3) with timed practice.")
        if student.failures > 0:
            actions.append(f"Focus on prerequisite concepts given {student.failures} past class failure(s).")
        if student.schoolsup == "no" and risk_category == "High":
            actions.append("Inquire about extra school educational support or peer tutoring.")
        if scenario == "late" and student.G1 is not None and student.G2 is not None and student.G2 < student.G1:
            actions.append(f"Address the recent grade drop from G1 ({student.G1}) to G2 ({student.G2}) before finals.")

        return actions

    def assess_risk(
        self,
        model_service: ModelService,
        shap_service: ShapService,
        subject: SubjectType,
        scenario: ScenarioType,
        student: StudentFeatures,
        model_type: Literal["ml", "keras"] = "ml",
        top_n: int = 5,
    ) -> RiskAssessmentResponse:
        """Run prediction, conformal interval lookup, risk tiering, and optional SHAP attribution."""
        pred_resp = model_service.predict(
            subject=subject,
            scenario=scenario,
            student=student,
            model_type=model_type,
        )
        primary = pred_resp.prediction
        predicted_grade = primary.predicted_grade
        raw_pred = primary.raw_prediction

        limitations: list[str] = []
        cal_meta, cal_entry, cal_err = self._load_calibration_entry(subject, scenario, model_type)

        if cal_meta is not None and cal_entry is not None:
            q_hat = float(cal_entry["q_hat"])
            lower = round(max(0.0, predicted_grade - q_hat), 2)
            upper = round(min(20.0, predicted_grade + q_hat), 2)
            interval = PredictionInterval(
                lower_bound=lower,
                upper_bound=upper,
                half_width=round(q_hat, 2),
                target_coverage=float(cal_meta["target_coverage"]),
                calibration_sample_size=int(cal_entry["n_calibration"]),
                eval_empirical_coverage=float(cal_entry["eval_empirical_coverage"]),
                calibration_status=cal_entry["calibration_status"],
                calibration_method=cal_meta["split_methodology"],
            )
            calibration_available = True
            limitations.extend(cal_entry.get("limitations", []))
        else:
            interval = None
            calibration_available = False
            if cal_err:
                limitations.append(cal_err)

        risk_category, threshold_comparison = self._classify_risk(predicted_grade, interval)

        # Retrieve real SHAP attributions when available; never fabricate if unavailable
        top_factors: list[FeatureContribution] = []
        shap_available = False
        try:
            shap_resp = shap_service.explain(
                model_service=model_service,
                subject=subject,
                scenario=scenario,
                student=student,
                model_type=model_type,
                top_n=top_n,
            )
            top_factors = shap_resp.feature_contributions[:top_n]
            shap_available = True
        except (ShapUnavailableError, ShapBackgroundError, ShapExplanationError) as exc:
            limitations.append(f"SHAP contributing factors unavailable: {exc}")
        except Exception:
            limitations.append("SHAP contributing factors could not be computed for this request.")

        if interval is not None:
            interval_text = f" with an estimated {int(interval.target_coverage * 100)}% split conformal range of [{interval.lower_bound:.2f}, {interval.upper_bound:.2f}]"
        else:
            interval_text = " (uncalibrated — no prediction interval available)"

        explanation = (
            f"Estimated final {subject} grade ({scenario} scenario, {primary.model_name}) is "
            f"{predicted_grade:.2f}/20{interval_text}. Compared against the pass threshold of "
            f"{PASS_THRESHOLD:.1f}/20, the student is classified as {risk_category} Risk: "
            f"{threshold_comparison.rule_applied}"
        )

        actions = self._build_recommended_actions(risk_category, scenario, student)

        return RiskAssessmentResponse(
            subject=subject,
            scenario=scenario,
            model_family=model_type,
            model_name=primary.model_name,
            raw_prediction=raw_pred,
            predicted_grade=predicted_grade,
            pass_threshold=PASS_THRESHOLD,
            prediction_interval=interval,
            calibration_available=calibration_available,
            risk_category=risk_category,
            threshold_comparison=threshold_comparison,
            top_contributing_factors=top_factors,
            shap_available=shap_available,
            explanation=explanation,
            recommended_actions=actions,
            limitations=limitations,
            disclaimer=(
                "This risk assessment is a statistical estimate based on historical student data "
                "and is not a guaranteed academic outcome."
            ),
        )
