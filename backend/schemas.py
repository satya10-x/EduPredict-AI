"""Pydantic request and response schemas for the EduPredict AI API."""

from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

SubjectType = Literal["Mathematics", "Portuguese"]
ScenarioType = Literal["early", "late"]
ModelSelectionType = Literal["ml", "keras", "both"]


class StudentFeatures(BaseModel):
    """Input attributes matching the UCI Student Performance dataset."""

    school: Literal["GP", "MS"] = Field(..., description="Student's school ('GP' or 'MS').")
    sex: Literal["F", "M"] = Field(..., description="Student's sex ('F' or 'M').")
    age: int = Field(..., ge=15, le=22, description="Student age (15 to 22).")
    address: Literal["U", "R"] = Field(..., description="Home address type ('U' urban, 'R' rural).")
    famsize: Literal["LE3", "GT3"] = Field(..., description="Family size ('LE3' <=3, 'GT3' >3).")
    Pstatus: Literal["T", "A"] = Field(..., description="Parents' cohabitation status ('T' together, 'A' apart).")
    Medu: int = Field(..., ge=0, le=4, description="Mother's education level (0 to 4).")
    Fedu: int = Field(..., ge=0, le=4, description="Father's education level (0 to 4).")
    Mjob: Literal["teacher", "health", "services", "at_home", "other"] = Field(..., description="Mother's job.")
    Fjob: Literal["teacher", "health", "services", "at_home", "other"] = Field(..., description="Father's job.")
    reason: Literal["home", "reputation", "course", "other"] = Field(..., description="Reason for choosing school.")
    guardian: Literal["mother", "father", "other"] = Field(..., description="Student's guardian.")
    traveltime: int = Field(..., ge=1, le=4, description="Home-to-school travel time (1 to 4).")
    studytime: int = Field(..., ge=1, le=4, description="Weekly study time category (1 to 4).")
    failures: int = Field(..., ge=0, le=4, description="Number of past class failures (0 to 4).")
    schoolsup: Literal["yes", "no"] = Field(..., description="Extra educational support ('yes' or 'no').")
    famsup: Literal["yes", "no"] = Field(..., description="Family educational support ('yes' or 'no').")
    paid: Literal["yes", "no"] = Field(..., description="Extra paid classes in the subject ('yes' or 'no').")
    activities: Literal["yes", "no"] = Field(..., description="Extra-curricular activities ('yes' or 'no').")
    nursery: Literal["yes", "no"] = Field(..., description="Attended nursery school ('yes' or 'no').")
    higher: Literal["yes", "no"] = Field(..., description="Wants higher education ('yes' or 'no').")
    internet: Literal["yes", "no"] = Field(..., description="Internet access at home ('yes' or 'no').")
    romantic: Literal["yes", "no"] = Field(..., description="In a romantic relationship ('yes' or 'no').")
    famrel: int = Field(..., ge=1, le=5, description="Quality of family relationships (1 to 5).")
    freetime: int = Field(..., ge=1, le=5, description="Free time after school (1 to 5).")
    goout: int = Field(..., ge=1, le=5, description="Going out with friends (1 to 5).")
    Dalc: int = Field(..., ge=1, le=5, description="Workday alcohol consumption (1 to 5).")
    Walc: int = Field(..., ge=1, le=5, description="Weekend alcohol consumption (1 to 5).")
    health: int = Field(..., ge=1, le=5, description="Current health status (1 to 5).")
    absences: int = Field(..., ge=0, le=93, description="Number of school absences (0 to 93).")

    # Required only for 'late' scenario; ignored in 'early' scenario
    G1: Optional[int] = Field(default=None, ge=0, le=20, description="First-period grade (0 to 20, required for late scenario).")
    G2: Optional[int] = Field(default=None, ge=0, le=20, description="Second-period grade (0 to 20, required for late scenario).")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "school": "GP",
                "sex": "F",
                "age": 17,
                "address": "U",
                "famsize": "GT3",
                "Pstatus": "T",
                "Medu": 3,
                "Fedu": 3,
                "Mjob": "services",
                "Fjob": "other",
                "reason": "course",
                "guardian": "mother",
                "traveltime": 1,
                "studytime": 2,
                "failures": 0,
                "schoolsup": "no",
                "famsup": "yes",
                "paid": "no",
                "activities": "yes",
                "nursery": "yes",
                "higher": "yes",
                "internet": "yes",
                "romantic": "no",
                "famrel": 4,
                "freetime": 3,
                "goout": 2,
                "Dalc": 1,
                "Walc": 1,
                "health": 4,
                "absences": 4,
                "G1": 13,
                "G2": 14,
            }
        }
    )


class PredictionRequest(BaseModel):
    """Request payload for predicting final grade G3."""

    subject: SubjectType = Field(..., description="Course subject: 'Mathematics' or 'Portuguese'.")
    scenario: ScenarioType = Field(..., description="'early' (no G1/G2) or 'late' (requires G1 and G2).")
    model_type: ModelSelectionType = Field(
        default="ml",
        description="Model family to run: 'ml' (default production model), 'keras', or 'both'.",
    )
    student: StudentFeatures

    @model_validator(mode="after")
    def validate_grades_for_late_scenario(self) -> "PredictionRequest":
        """Require G1 and G2 when scenario is 'late'."""
        if self.scenario == "late":
            if self.student.G1 is None or self.student.G2 is None:
                raise ValueError("Both G1 and G2 grades are required when scenario is 'late'.")
        return self


class SingleModelPrediction(BaseModel):
    """Prediction output from one model family, separating raw vs clipped scores."""

    model_family: Literal["ml", "keras"]
    model_name: str
    raw_prediction: float = Field(..., description="Exact unclipped numeric output from the model.")
    predicted_grade: float = Field(..., description="Display grade clipped to the valid [0.0, 20.0] range.")
    passed: bool = Field(..., description="True when predicted_grade >= 10.0.")
    performance_band: str = Field(..., description="Human-readable performance category.")


class PredictionResponse(BaseModel):
    """Response returned by POST /predict."""

    subject: SubjectType
    scenario: ScenarioType
    requested_model_type: ModelSelectionType
    default_production_model: str
    prediction: SingleModelPrediction
    comparison: Optional[dict[str, SingleModelPrediction]] = None


class StudyPlan(BaseModel):
    """Structured AI study recommendations generated by Google Gemini."""

    summary: str = Field(..., description="Short overall assessment of the student's predicted performance.")
    strengths: list[str] = Field(..., description="Positive academic or study habits observed.")
    risk_factors: list[str] = Field(..., description="Factors that may negatively affect final performance.")
    weekly_study_plan: list[str] = Field(..., description="Concrete weekly study schedule suggestions.")
    action_items: list[str] = Field(..., description="Immediate practical steps for improvement.")


class RecommendationRequest(PredictionRequest):
    """Request payload for POST /recommendations (runs prediction + Gemini study plan)."""


class RecommendationResponse(BaseModel):
    """Response returned by POST /recommendations (always includes ML/DL prediction)."""

    subject: SubjectType
    scenario: ScenarioType
    prediction_result: PredictionResponse
    gemini_status: Literal["success", "unavailable", "error"]
    gemini_model: Optional[str] = None
    recommendations: Optional[StudyPlan] = None
    message: Optional[str] = None


class HealthResponse(BaseModel):
    """Response returned by GET /health."""

    status: str
    ml_models_loaded: int
    keras_models_loaded: int
    keras_enabled: bool = True
    gemini_configured: bool


class ModelTaskInfo(BaseModel):
    """Metadata describing one prediction task and its available models."""

    subject: SubjectType
    scenario: ScenarioType
    default_ml_model: str
    ml_test_mae: float
    ml_test_rmse: float
    ml_test_r2: float
    keras_model_name: str
    keras_test_mae: float
    keras_test_rmse: float
    keras_test_r2: float
    required_features: list[str]


class ModelsCatalogResponse(BaseModel):
    """Response returned by GET /models."""

    total_tasks: int
    tasks: list[ModelTaskInfo]


class FeatureContribution(BaseModel):
    """Grouped SHAP contribution for a single original student feature."""

    feature: str
    feature_value: str | int | float
    shap_value: float = Field(..., description="Contribution to predicted final grade relative to base_value.")
    abs_impact: float = Field(..., description="Absolute magnitude of the SHAP contribution.")
    direction: Literal["positive", "negative", "neutral"]


class ExplainRequest(BaseModel):
    """Request payload for POST /explain."""

    subject: SubjectType = Field(..., description="Course subject: 'Mathematics' or 'Portuguese'.")
    scenario: ScenarioType = Field(..., description="'early' (no G1/G2) or 'late' (requires G1 and G2).")
    model_type: Literal["ml", "keras"] = Field(
        default="ml",
        description="Exact model family to explain: 'ml' (default) or 'keras'.",
    )
    top_n: int = Field(default=5, ge=1, le=32, description="Number of top positive/negative drivers to highlight.")
    student: StudentFeatures

    @model_validator(mode="after")
    def validate_grades_for_late_scenario(self) -> "ExplainRequest":
        """Require G1 and G2 when scenario is 'late'."""
        if self.scenario == "late":
            if self.student.G1 is None or self.student.G2 is None:
                raise ValueError("Both G1 and G2 grades are required when scenario is 'late'.")
        return self


class ExplainResponse(BaseModel):
    """Response returned by POST /explain."""

    subject: SubjectType
    scenario: ScenarioType
    model_family: Literal["ml", "keras"]
    model_name: str
    explainer_type: str
    base_value: float
    predicted_value: float
    predicted_grade: float
    top_positive_features: list[FeatureContribution]
    top_negative_features: list[FeatureContribution]
    feature_contributions: list[FeatureContribution]
    explanation_summary: str


class PredictionInterval(BaseModel):
    """Held-out split conformal prediction interval for G3."""

    lower_bound: float
    upper_bound: float
    half_width: float
    target_coverage: float
    calibration_sample_size: int
    eval_empirical_coverage: float
    calibration_status: Literal["calibrated", "limited_sample", "unavailable"]
    calibration_method: str


class ThresholdComparison(BaseModel):
    """Comparison of predicted grade and conformal interval against pass threshold."""

    pass_threshold: float = 10.0
    predicted_grade: float
    margin_to_threshold: float
    projected_pass: bool
    interval_crosses_threshold: Optional[bool] = None
    rule_applied: str


class RiskAssessmentRequest(BaseModel):
    """Request payload for POST /risk-assessment."""

    subject: SubjectType = Field(..., description="Course subject: 'Mathematics' or 'Portuguese'.")
    scenario: ScenarioType = Field(..., description="'early' (no G1/G2) or 'late' (requires G1 and G2).")
    model_type: Literal["ml", "keras"] = Field(
        default="ml",
        description="Model family to evaluate: 'ml' (default) or 'keras'.",
    )
    top_n: int = Field(default=5, ge=1, le=10, description="Number of top SHAP factors to return when available.")
    student: StudentFeatures

    @model_validator(mode="after")
    def validate_grades_for_late_scenario(self) -> "RiskAssessmentRequest":
        """Require G1 and G2 when scenario is 'late'."""
        if self.scenario == "late":
            if self.student.G1 is None or self.student.G2 is None:
                raise ValueError("Both G1 and G2 grades are required when scenario is 'late'.")
        return self


class RiskAssessmentResponse(BaseModel):
    """Response returned by POST /risk-assessment."""

    subject: SubjectType
    scenario: ScenarioType
    model_family: Literal["ml", "keras"]
    model_name: str
    raw_prediction: float
    predicted_grade: float
    pass_threshold: float = 10.0
    prediction_interval: Optional[PredictionInterval] = None
    calibration_available: bool
    risk_category: Literal["Low", "Medium", "High"]
    threshold_comparison: ThresholdComparison
    top_contributing_factors: list[FeatureContribution]
    shap_available: bool
    explanation: str
    recommended_actions: list[str]
    limitations: list[str]
    disclaimer: str


EARLY_SIMULATABLE_FEATURES: tuple[str, ...] = (
    "studytime",
    "absences",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "internet",
    "higher",
)

LATE_SIMULATABLE_FEATURES: tuple[str, ...] = EARLY_SIMULATABLE_FEATURES + ("G1", "G2")


class ChangedFeature(BaseModel):
    """Represents a single student attribute changed in a What-If simulation."""

    feature: str
    original_value: str | int | float
    simulated_value: str | int | float


class SimulationRequest(BaseModel):
    """Request payload for POST /simulate."""

    subject: SubjectType = Field(..., description="Course subject: 'Mathematics' or 'Portuguese'.")
    scenario: ScenarioType = Field(..., description="'early' (no G1/G2) or 'late' (requires G1 and G2).")
    model_type: Literal["ml", "keras"] = Field(
        default="ml",
        description="Identical model family used for both baseline and scenario predictions ('ml' or 'keras').",
    )
    student: StudentFeatures
    modified_features: dict[str, Any] = Field(
        default_factory=dict,
        description="Dictionary of supported input feature overrides to simulate.",
    )

    @model_validator(mode="after")
    def validate_simulation_inputs(self) -> "SimulationRequest":
        """Validate late grades, restrict modifiable keys to allowlist, and validate ranges."""
        if self.scenario == "late":
            if self.student.G1 is None or self.student.G2 is None:
                raise ValueError("Both G1 and G2 grades are required when scenario is 'late'.")

        allowed = set(
            EARLY_SIMULATABLE_FEATURES if self.scenario == "early" else LATE_SIMULATABLE_FEATURES
        )
        unsupported = sorted(k for k in self.modified_features if k not in allowed)
        if unsupported:
            raise ValueError(
                f"Unsupported simulation feature(s) for '{self.scenario}' scenario: {unsupported}. "
                f"Allowed features: {sorted(allowed)}."
            )

        for key, val in self.modified_features.items():
            if val is None:
                raise ValueError(f"Modified feature '{key}' cannot be None.")
            if isinstance(val, bool):
                raise ValueError(f"Modified feature '{key}' has invalid boolean type.")

        merged = self.student.model_dump()
        merged.update(self.modified_features)
        try:
            StudentFeatures(**merged)
        except ValidationError as exc:
            raise ValueError(f"Invalid modified feature value(s): {exc}") from exc

        return self


class SimulationResponse(BaseModel):
    """Response returned by POST /simulate."""

    subject: SubjectType
    scenario: ScenarioType
    model_family: Literal["ml", "keras"]
    model_name: str
    baseline_raw_prediction: float
    scenario_raw_prediction: float
    baseline_predicted_grade: float
    scenario_predicted_grade: float
    prediction_difference_raw: float
    prediction_difference_grade: float
    baseline_passed: bool
    scenario_passed: bool
    changed_features: list[ChangedFeature]
    supported_features: list[str]
    disclaimer: str


class WeeklyGoal(BaseModel):
    """Measurable weekly study milestone generated for a 7-day or 30-day plan."""

    week_number: int = Field(..., ge=1, le=5)
    goal_title: str = Field(..., min_length=1)
    measurable_target: str = Field(..., min_length=1)
    focus_areas: list[str] = Field(..., min_length=1)


class StudyPlanDay(BaseModel):
    """Structured daily schedule entry inside a personalized Gemini study plan."""

    day_number: int = Field(..., ge=1, le=30)
    topic: str = Field(..., min_length=1)
    learning_objectives: list[str] = Field(..., min_length=1)
    tasks: list[str] = Field(..., min_length=1)
    estimated_study_duration_minutes: int = Field(..., ge=5, le=480)
    practice_activity: str = Field(..., min_length=1)
    revision_activity: str = Field(..., min_length=1)


class GeneratedStudyPlan(BaseModel):
    """Structured 7-day or 30-day study plan returned by Google Gemini."""

    summary: str = Field(..., min_length=1)
    weekly_goals: list[WeeklyGoal] = Field(..., min_length=1)
    days: list[StudyPlanDay] = Field(..., min_length=7, max_length=30)


class StudyPlanShapContext(BaseModel):
    """Optional SHAP explanation context passed into the study planner."""

    model_name: Optional[str] = None
    explainer_type: Optional[str] = None
    top_positive_features: list[FeatureContribution] = Field(default_factory=list)
    top_negative_features: list[FeatureContribution] = Field(default_factory=list)
    explanation_summary: Optional[str] = None


class StudyPlanRiskContext(BaseModel):
    """Optional calibrated student risk context passed into the study planner."""

    risk_category: Literal["Low", "Medium", "High"]
    pass_threshold: float = 10.0
    prediction_interval: Optional[PredictionInterval] = None
    explanation: Optional[str] = None
    recommended_actions: list[str] = Field(default_factory=list)


class StudyPlanRequest(BaseModel):
    """Request payload for POST /study-plan."""

    subject: SubjectType = Field(..., description="Course subject: 'Mathematics' or 'Portuguese'.")
    scenario: ScenarioType = Field(..., description="'early' (no G1/G2) or 'late' (requires G1 and G2).")
    predicted_grade: float = Field(
        ...,
        ge=0.0,
        le=20.0,
        description="Predicted final grade (0-20) from the selected ML or Keras model.",
    )
    raw_prediction: Optional[float] = Field(
        default=None,
        description="Optional unclipped raw regression prediction.",
    )
    model_name: Optional[str] = Field(
        default=None,
        description="Optional name of the ML/Keras model that produced predicted_grade.",
    )
    plan_duration_days: Literal[7, 30] = Field(
        default=7,
        description="Number of days in the study plan: 7 or 30.",
    )
    daily_study_minutes: int = Field(
        default=60,
        ge=15,
        le=480,
        description="Student's available daily study time in minutes.",
    )
    student: Optional[StudentFeatures] = Field(
        default=None,
        description="Optional full student profile used for additional study context.",
    )
    shap_context: Optional[StudyPlanShapContext] = Field(
        default=None,
        description="Optional SHAP feature attribution context when available.",
    )
    risk_context: Optional[StudyPlanRiskContext] = Field(
        default=None,
        description="Optional risk assessment context when available.",
    )
    recommendation_context: Optional[StudyPlan] = Field(
        default=None,
        description="Optional prior Gemini recommendation context when available.",
    )

    @model_validator(mode="after")
    def validate_late_student_grades(self) -> "StudyPlanRequest":
        """If full student profile is supplied for late mode, require G1 and G2."""
        if self.scenario == "late" and self.student is not None:
            if self.student.G1 is None or self.student.G2 is None:
                raise ValueError("Both G1 and G2 grades are required in student profile when scenario is 'late'.")
        return self


class StudyPlanModelFindings(BaseModel):
    """Immutable predictive and diagnostic findings separated from AI-generated plans."""

    subject: SubjectType
    scenario: ScenarioType
    predicted_grade: float
    raw_prediction: Optional[float] = None
    model_name: Optional[str] = None
    pass_threshold: float = 10.0
    passed: bool
    risk_category: Optional[Literal["Low", "Medium", "High"]] = None
    prediction_interval: Optional[PredictionInterval] = None
    top_shap_factors: list[FeatureContribution] = Field(default_factory=list)
    shap_available: bool
    risk_available: bool
    recommendation_context_used: bool


class StudyPlanResponse(BaseModel):
    """Response returned by POST /study-plan distinguishing model findings from Gemini output."""

    subject: SubjectType
    scenario: ScenarioType
    plan_duration_days: Literal[7, 30]
    daily_study_minutes: int
    model_findings: StudyPlanModelFindings
    gemini_status: Literal["success", "unavailable", "error"]
    gemini_model: Optional[str] = None
    study_plan: Optional[GeneratedStudyPlan] = None
    message: Optional[str] = None
    ai_generated_notice: str


class StudentAcademicMetadata(BaseModel):
    """Structured academic metadata stored on a student profile."""

    grade_level: Optional[str] = Field(default=None, max_length=60)
    school: Optional[str] = Field(default=None, max_length=60)
    academic_term: Optional[str] = Field(default=None, max_length=60)
    target_grade: Optional[float] = Field(default=None, ge=0.0, le=20.0)
    notes: Optional[str] = Field(default=None, max_length=500)

    @field_validator("target_grade", mode="before")
    @classmethod
    def reject_bool_target(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("target_grade cannot be a boolean.")
        return v


class StudentCreateRequest(BaseModel):
    """Request payload for POST /students."""

    student_id: str = Field(
        ...,
        min_length=2,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$",
        description="Unique student identifier (alphanumeric, '-' or '_').",
    )
    display_name: str = Field(..., min_length=1, max_length=120)
    subject: SubjectType
    academic_metadata: StudentAcademicMetadata = Field(default_factory=StudentAcademicMetadata)

    @field_validator("display_name")
    @classmethod
    def validate_display_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("display_name cannot be blank.")
        return cleaned


class StudentProfileResponse(BaseModel):
    """Student profile returned by student endpoints."""

    student_id: str
    owner_user_id: str
    display_name: str
    subject: SubjectType
    academic_metadata: StudentAcademicMetadata
    created_at: str
    updated_at: str


class StudentListResponse(BaseModel):
    """Response returned by GET /students."""

    total_students: int
    students: list[StudentProfileResponse]


class PredictionRecordCreateRequest(BaseModel):
    """Request payload for POST /students/{student_id}/predictions."""

    model_name: str = Field(..., min_length=1, max_length=120)
    model_family: Literal["ml", "keras"]
    subject: SubjectType
    scenario: ScenarioType
    predicted_grade: float = Field(..., ge=0.0, le=20.0)
    raw_prediction: Optional[float] = None
    risk_category: Optional[Literal["Low", "Medium", "High"]] = None
    recorded_at: Optional[datetime] = None
    notes: Optional[str] = Field(default=None, max_length=500)

    @field_validator("predicted_grade", "raw_prediction", mode="before")
    @classmethod
    def reject_bool_grade(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("Numeric grade fields cannot be booleans.")
        return v


class PredictionRecordResponse(BaseModel):
    """Persisted prediction history entry."""

    prediction_id: str
    student_id: str
    model_name: str
    model_family: Literal["ml", "keras"]
    subject: SubjectType
    scenario: ScenarioType
    predicted_grade: float
    raw_prediction: Optional[float] = None
    risk_category: Optional[Literal["Low", "Medium", "High"]] = None
    notes: Optional[str] = None
    recorded_at: str


class PredictionHistoryListResponse(BaseModel):
    """Response returned by GET /students/{student_id}/predictions."""

    student_id: str
    total_predictions: int
    predictions: list[PredictionRecordResponse]


class ActualResultCreateRequest(BaseModel):
    """Request payload for POST /students/{student_id}/actual-results."""

    subject: SubjectType
    assessment_name: str = Field(..., min_length=1, max_length=100)
    actual_grade: float = Field(..., ge=0.0, le=20.0)
    linked_prediction_id: Optional[str] = Field(default=None, min_length=1, max_length=64)
    recorded_at: Optional[datetime] = None
    notes: Optional[str] = Field(default=None, max_length=500)

    @field_validator("assessment_name")
    @classmethod
    def validate_assessment_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("assessment_name cannot be blank.")
        return cleaned

    @field_validator("actual_grade", mode="before")
    @classmethod
    def reject_bool_actual(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("actual_grade cannot be a boolean.")
        return v


class ActualResultResponse(BaseModel):
    """Persisted actual academic grade entry (stored strictly separate from predictions)."""

    result_id: str
    student_id: str
    subject: SubjectType
    assessment_name: str
    actual_grade: float
    linked_prediction_id: Optional[str] = None
    notes: Optional[str] = None
    recorded_at: str


class StudyPlanProgressUpsertRequest(BaseModel):
    """Request payload for POST /students/{student_id}/study-plan-progress."""

    plan_record_id: Optional[str] = Field(default=None, min_length=1, max_length=64)
    subject: SubjectType
    scenario: ScenarioType
    plan_duration_days: Literal[7, 30]
    total_tasks: int = Field(..., ge=1, le=500)
    completed_tasks: int = Field(..., ge=0, le=500)
    completed_task_ids: list[str] = Field(default_factory=list)
    predicted_grade: Optional[float] = Field(default=None, ge=0.0, le=20.0)
    study_plan: Optional[GeneratedStudyPlan] = None
    summary: Optional[str] = Field(default=None, max_length=500)

    @field_validator("total_tasks", "completed_tasks", "predicted_grade", mode="before")
    @classmethod
    def reject_bool_counts(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("Task count and grade fields cannot be booleans.")
        return v

    @model_validator(mode="after")
    def validate_completion_bounds(self) -> "StudyPlanProgressUpsertRequest":
        unique_ids = list(dict.fromkeys(self.completed_task_ids))
        if len(unique_ids) > self.total_tasks:
            raise ValueError("completed_task_ids count cannot exceed total_tasks.")
        self.completed_task_ids = unique_ids
        if self.completed_tasks > self.total_tasks:
            raise ValueError("completed_tasks cannot exceed total_tasks.")
        return self


class StudyPlanProgressResponse(BaseModel):
    """Persisted study-plan completion progress linked to a student profile."""

    plan_record_id: str
    student_id: str
    subject: SubjectType
    scenario: ScenarioType
    plan_duration_days: Literal[7, 30]
    total_tasks: int
    completed_tasks: int
    completion_percentage: float
    completed_task_ids: list[str] = Field(default_factory=list)
    predicted_grade: Optional[float] = None
    study_plan: Optional[GeneratedStudyPlan] = None
    summary: Optional[str] = None
    updated_at: str


class GradeTrendPoint(BaseModel):
    """Single chronological recorded actual result point."""

    result_id: str
    subject: SubjectType
    assessment_name: str
    actual_grade: float
    recorded_at: str
    delta_from_previous: Optional[float] = None


class PredictedVsActualComparison(BaseModel):
    """Comparison between a recorded actual grade and a linked or prior prediction."""

    result_id: str
    subject: SubjectType
    assessment_name: str
    actual_grade: float
    actual_recorded_at: str
    match_source: Literal["explicit_link", "latest_same_subject", "unmatched"] = "unmatched"
    matched_prediction_id: Optional[str] = None
    matched_model_name: Optional[str] = None
    matched_scenario: Optional[ScenarioType] = None
    predicted_grade: Optional[float] = None
    prediction_error: Optional[float] = None
    absolute_error: Optional[float] = None


class StudentProgressResponse(BaseModel):
    """Aggregated progress analytics for GET /students/{student_id}/progress."""

    student: StudentProfileResponse
    prediction_count: int
    actual_result_count: int
    study_plan_count: int
    predictions: list[PredictionRecordResponse]
    actual_results: list[ActualResultResponse]
    actual_grade_trend: list[GradeTrendPoint]
    predicted_vs_actual: list[PredictedVsActualComparison]
    mean_absolute_error: Optional[float] = None
    latest_actual_grade: Optional[float] = None
    latest_predicted_grade: Optional[float] = None
    latest_actual_change: Optional[float] = None
    overall_actual_change: Optional[float] = None
    trend_status: Literal["insufficient_data", "improving", "declining", "stable"]
    trend_explanation: str
    latest_study_plan_completion_pct: Optional[float] = None
    study_plan_records: list[StudyPlanProgressResponse]
    notice: str


class UserRegisterRequest(BaseModel):
    """Request payload for POST /auth/register."""

    email: str = Field(
        ...,
        min_length=5,
        max_length=254,
        pattern=r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$",
    )
    display_name: str = Field(..., min_length=1, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("display_name")
    @classmethod
    def validate_user_display_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("display_name cannot be blank.")
        return cleaned

    @field_validator("password")
    @classmethod
    def validate_password_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Password cannot be whitespace only.")
        return v


class UserLoginRequest(BaseModel):
    """Request payload for POST /auth/login."""

    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email", mode="before")
    @classmethod
    def normalize_login_email(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().lower()
        return v


class UserProfileResponse(BaseModel):
    """Authenticated user account profile (never contains password hash)."""

    user_id: str
    email: str
    display_name: str
    is_active: bool = True
    created_at: str


class AuthTokenResponse(BaseModel):
    """Bearer token response returned upon registration or login."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user: UserProfileResponse


class LogoutResponse(BaseModel):
    """Response returned by POST /auth/logout."""

    status: Literal["logged_out"] = "logged_out"
    message: str

