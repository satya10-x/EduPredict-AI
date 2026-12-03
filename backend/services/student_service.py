"""Modular Student Profile & Progress Tracker service with strict user ownership checks."""

from __future__ import annotations

from backend.schemas import (
    ActualResultCreateRequest,
    ActualResultResponse,
    GeneratedStudyPlan,
    GradeTrendPoint,
    PredictedVsActualComparison,
    PredictionHistoryListResponse,
    PredictionRecordCreateRequest,
    PredictionRecordResponse,
    StudentAcademicMetadata,
    StudentCreateRequest,
    StudentListResponse,
    StudentProfileResponse,
    StudentProgressResponse,
    StudyPlanProgressResponse,
    StudyPlanProgressUpsertRequest,
    SubjectType,
)
from backend.services.student_repository import (
    ActualResultRecord,
    ForbiddenStudentAccessError,
    PredictionHistoryRecord,
    StudentNotFoundError,
    StudentProfileRecord,
    StudentRepository,
    StudyPlanProgressRecord,
    create_student_repository,
    normalize_timestamp,
)

TREND_STABILITY_EPSILON = 0.25


class StudentService:
    """Business logic and analytics for user-owned student profiles, predictions, actuals, and progress."""

    def __init__(self, repository: StudentRepository | None = None) -> None:
        self.repository = repository or create_student_repository()

    @staticmethod
    def _to_profile_response(rec: StudentProfileRecord) -> StudentProfileResponse:
        return StudentProfileResponse(
            student_id=rec.student_id,
            owner_user_id=rec.owner_user_id,
            display_name=rec.display_name,
            subject=rec.subject,  # type: ignore[arg-type]
            academic_metadata=StudentAcademicMetadata(**(rec.academic_metadata or {})),
            created_at=rec.created_at,
            updated_at=rec.updated_at,
        )

    @staticmethod
    def _to_prediction_response(rec: PredictionHistoryRecord) -> PredictionRecordResponse:
        return PredictionRecordResponse(
            prediction_id=rec.prediction_id,
            student_id=rec.student_id,
            model_name=rec.model_name,
            model_family=rec.model_family,  # type: ignore[arg-type]
            subject=rec.subject,  # type: ignore[arg-type]
            scenario=rec.scenario,  # type: ignore[arg-type]
            predicted_grade=round(rec.predicted_grade, 2),
            raw_prediction=round(rec.raw_prediction, 4) if rec.raw_prediction is not None else None,
            risk_category=rec.risk_category,  # type: ignore[arg-type]
            notes=rec.notes,
            recorded_at=rec.recorded_at,
        )

    @staticmethod
    def _to_actual_response(rec: ActualResultRecord) -> ActualResultResponse:
        return ActualResultResponse(
            result_id=rec.result_id,
            student_id=rec.student_id,
            subject=rec.subject,  # type: ignore[arg-type]
            assessment_name=rec.assessment_name,
            actual_grade=round(rec.actual_grade, 2),
            linked_prediction_id=rec.linked_prediction_id,
            notes=rec.notes,
            recorded_at=rec.recorded_at,
        )

    @staticmethod
    def _to_study_plan_response(rec: StudyPlanProgressRecord) -> StudyPlanProgressResponse:
        parsed_plan = (
            GeneratedStudyPlan.model_validate(rec.study_plan_data)
            if rec.study_plan_data is not None
            else None
        )
        return StudyPlanProgressResponse(
            plan_record_id=rec.plan_record_id,
            student_id=rec.student_id,
            subject=rec.subject,  # type: ignore[arg-type]
            scenario=rec.scenario,  # type: ignore[arg-type]
            plan_duration_days=rec.plan_duration_days,  # type: ignore[arg-type]
            total_tasks=rec.total_tasks,
            completed_tasks=rec.completed_tasks,
            completion_percentage=round(rec.completion_percentage, 1),
            completed_task_ids=list(rec.completed_task_ids),
            predicted_grade=round(rec.predicted_grade, 2) if rec.predicted_grade is not None else None,
            study_plan=parsed_plan,
            summary=rec.summary,
            updated_at=rec.updated_at,
        )

    def _require_owned_student(self, student_id: str, owner_user_id: str) -> StudentProfileRecord:
        rec = self.repository.get_student(student_id)
        if rec is None:
            raise StudentNotFoundError(f"Student profile '{student_id}' was not found.")
        if not owner_user_id or rec.owner_user_id != owner_user_id:
            raise ForbiddenStudentAccessError(
                f"Access denied: you do not have permission to access student '{student_id}'."
            )
        return rec

    def create_student(
        self,
        payload: StudentCreateRequest,
        owner_user_id: str = "",
    ) -> StudentProfileResponse:
        rec = self.repository.create_student(
            student_id=payload.student_id,
            display_name=payload.display_name,
            subject=payload.subject,
            academic_metadata=payload.academic_metadata.model_dump(exclude_none=True),
            owner_user_id=owner_user_id,
        )
        return self._to_profile_response(rec)

    def get_student(self, student_id: str, owner_user_id: str) -> StudentProfileResponse:
        rec = self._require_owned_student(student_id, owner_user_id)
        return self._to_profile_response(rec)

    def list_students(
        self,
        owner_user_id: str,
        subject: SubjectType | None = None,
    ) -> StudentListResponse:
        records = self.repository.list_students(subject=subject, owner_user_id=owner_user_id)
        items = [self._to_profile_response(r) for r in records]
        return StudentListResponse(total_students=len(items), students=items)

    def record_prediction(
        self,
        student_id: str,
        payload: PredictionRecordCreateRequest,
        owner_user_id: str,
    ) -> PredictionRecordResponse:
        self._require_owned_student(student_id, owner_user_id)
        rec = self.repository.add_prediction(
            student_id=student_id,
            model_name=payload.model_name,
            model_family=payload.model_family,
            subject=payload.subject,
            scenario=payload.scenario,
            predicted_grade=round(float(payload.predicted_grade), 2),
            raw_prediction=round(float(payload.raw_prediction), 4)
            if payload.raw_prediction is not None
            else None,
            risk_category=payload.risk_category,
            notes=payload.notes,
            recorded_at=normalize_timestamp(payload.recorded_at),
        )
        return self._to_prediction_response(rec)

    def get_predictions(self, student_id: str, owner_user_id: str) -> PredictionHistoryListResponse:
        self._require_owned_student(student_id, owner_user_id)
        records = self.repository.list_predictions(student_id)
        items = [self._to_prediction_response(r) for r in records]
        return PredictionHistoryListResponse(
            student_id=student_id,
            total_predictions=len(items),
            predictions=items,
        )

    def record_actual_result(
        self,
        student_id: str,
        payload: ActualResultCreateRequest,
        owner_user_id: str,
    ) -> ActualResultResponse:
        self._require_owned_student(student_id, owner_user_id)
        rec = self.repository.add_actual_result(
            student_id=student_id,
            subject=payload.subject,
            assessment_name=payload.assessment_name,
            actual_grade=round(float(payload.actual_grade), 2),
            linked_prediction_id=payload.linked_prediction_id,
            notes=payload.notes,
            recorded_at=normalize_timestamp(payload.recorded_at),
        )
        return self._to_actual_response(rec)

    def upsert_study_plan_progress(
        self,
        student_id: str,
        payload: StudyPlanProgressUpsertRequest,
        owner_user_id: str,
    ) -> StudyPlanProgressResponse:
        self._require_owned_student(student_id, owner_user_id)
        completed_count = (
            len(payload.completed_task_ids)
            if payload.completed_task_ids and payload.completed_tasks == 0
            else payload.completed_tasks
        )
        pct = round((completed_count / payload.total_tasks) * 100.0, 1)
        rec = self.repository.upsert_study_plan_progress(
            student_id=student_id,
            subject=payload.subject,
            scenario=payload.scenario,
            plan_duration_days=payload.plan_duration_days,
            total_tasks=payload.total_tasks,
            completed_tasks=completed_count,
            completion_percentage=pct,
            summary=payload.summary,
            plan_record_id=payload.plan_record_id,
            completed_task_ids=payload.completed_task_ids,
            predicted_grade=payload.predicted_grade,
            study_plan_data=payload.study_plan.model_dump() if payload.study_plan else None,
        )
        return self._to_study_plan_response(rec)

    @staticmethod
    def _match_prediction_for_actual(
        actual: ActualResultResponse,
        predictions: list[PredictionRecordResponse],
        pred_by_id: dict[str, PredictionRecordResponse],
    ) -> tuple[PredictionRecordResponse | None, str]:
        """Match an actual result to its explicit linked prediction or latest prior same-subject prediction."""
        if actual.linked_prediction_id and actual.linked_prediction_id in pred_by_id:
            return pred_by_id[actual.linked_prediction_id], "explicit_link"

        same_subject = [p for p in predictions if p.subject == actual.subject]
        prior_same_subject = [p for p in same_subject if p.recorded_at <= actual.recorded_at]
        if prior_same_subject:
            return prior_same_subject[-1], "latest_same_subject"
        if same_subject:
            return same_subject[-1], "latest_same_subject"
        return None, "unmatched"

    def get_progress(self, student_id: str, owner_user_id: str) -> StudentProgressResponse:
        profile_rec = self._require_owned_student(student_id, owner_user_id)
        profile = self._to_profile_response(profile_rec)
        pred_records = self.repository.list_predictions(student_id)
        actual_records = self.repository.list_actual_results(student_id)
        plan_records = self.repository.list_study_plan_progress(student_id)

        predictions = [self._to_prediction_response(r) for r in pred_records]
        actuals = [self._to_actual_response(r) for r in actual_records]
        study_plans = [self._to_study_plan_response(r) for r in plan_records]

        trend_points: list[GradeTrendPoint] = []
        for idx, act in enumerate(actuals):
            delta = (
                round(act.actual_grade - actuals[idx - 1].actual_grade, 2)
                if idx > 0
                else None
            )
            trend_points.append(
                GradeTrendPoint(
                    result_id=act.result_id,
                    subject=act.subject,
                    assessment_name=act.assessment_name,
                    actual_grade=act.actual_grade,
                    recorded_at=act.recorded_at,
                    delta_from_previous=delta,
                )
            )

        pred_by_id = {p.prediction_id: p for p in predictions}
        comparisons: list[PredictedVsActualComparison] = []
        abs_errors: list[float] = []
        for act in actuals:
            matched, match_source = self._match_prediction_for_actual(act, predictions, pred_by_id)
            if matched is not None:
                err = round(matched.predicted_grade - act.actual_grade, 2)
                abs_err = round(abs(err), 2)
                abs_errors.append(abs_err)
                comparisons.append(
                    PredictedVsActualComparison(
                        result_id=act.result_id,
                        subject=act.subject,
                        assessment_name=act.assessment_name,
                        actual_grade=act.actual_grade,
                        actual_recorded_at=act.recorded_at,
                        match_source=match_source,  # type: ignore[arg-type]
                        matched_prediction_id=matched.prediction_id,
                        matched_model_name=matched.model_name,
                        matched_scenario=matched.scenario,
                        predicted_grade=matched.predicted_grade,
                        prediction_error=err,
                        absolute_error=abs_err,
                    )
                )
            else:
                comparisons.append(
                    PredictedVsActualComparison(
                        result_id=act.result_id,
                        subject=act.subject,
                        assessment_name=act.assessment_name,
                        actual_grade=act.actual_grade,
                        actual_recorded_at=act.recorded_at,
                        match_source="unmatched",
                    )
                )

        mae = round(sum(abs_errors) / len(abs_errors), 2) if abs_errors else None
        latest_actual = actuals[-1].actual_grade if actuals else None
        latest_predicted = predictions[-1].predicted_grade if predictions else None

        if len(actuals) < 2:
            trend_status = "insufficient_data"
            latest_change = None
            overall_change = None
            if len(actuals) == 0:
                trend_explanation = (
                    "No actual academic grades recorded yet. At least two actual recorded results "
                    "are required before labeling improvement or decline."
                )
            else:
                trend_explanation = (
                    "Only 1 actual academic grade has been recorded. At least two actual recorded "
                    "results are required before labeling improvement or decline."
                )
        else:
            latest_change = round(actuals[-1].actual_grade - actuals[-2].actual_grade, 2)
            overall_change = round(actuals[-1].actual_grade - actuals[0].actual_grade, 2)
            if latest_change >= TREND_STABILITY_EPSILON:
                trend_status = "improving"
                trend_explanation = (
                    f"Latest recorded actual grade increased by {latest_change:+.2f} points "
                    f"(from {actuals[-2].actual_grade:.2f} to {actuals[-1].actual_grade:.2f})."
                )
            elif latest_change <= -TREND_STABILITY_EPSILON:
                trend_status = "declining"
                trend_explanation = (
                    f"Latest recorded actual grade decreased by {latest_change:+.2f} points "
                    f"(from {actuals[-2].actual_grade:.2f} to {actuals[-1].actual_grade:.2f})."
                )
            else:
                trend_status = "stable"
                trend_explanation = (
                    f"Latest recorded actual grade remained stable ({latest_change:+.2f} points, "
                    f"within +/-{TREND_STABILITY_EPSILON:.2f})."
                )

        latest_completion = study_plans[0].completion_percentage if study_plans else None

        return StudentProgressResponse(
            student=profile,
            prediction_count=len(predictions),
            actual_result_count=len(actuals),
            study_plan_count=len(study_plans),
            predictions=predictions,
            actual_results=actuals,
            actual_grade_trend=trend_points,
            predicted_vs_actual=comparisons,
            mean_absolute_error=mae,
            latest_actual_grade=latest_actual,
            latest_predicted_grade=latest_predicted,
            latest_actual_change=latest_change,
            overall_actual_change=overall_change,
            trend_status=trend_status,
            trend_explanation=trend_explanation,
            latest_study_plan_completion_pct=latest_completion,
            study_plan_records=study_plans,
            notice=(
                "Actual academic grades are stored separately from model predictions. "
                "Improvement/decline labels rely strictly on recorded actual grades."
            ),
        )
