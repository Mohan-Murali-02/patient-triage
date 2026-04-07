"""Pydantic v2 models for the Patient Triage environment."""

from pydantic import BaseModel


class VitalSigns(BaseModel):
    heart_rate: float  # beats per minute
    blood_pressure_systolic: float
    blood_pressure_diastolic: float
    respiratory_rate: float  # breaths per minute
    oxygen_saturation: float  # percentage 0-100
    temperature: float  # Celsius


class Patient(BaseModel):
    patient_id: str
    age: int
    symptoms: list[str]
    vitals: VitalSigns
    medical_history: list[str]  # e.g. ["diabetes", "hypertension"]


class PatientObservation(BaseModel):
    task_difficulty: str  # "easy" | "medium" | "hard"
    patients: list[Patient]
    scenario_id: str
    resource_constraint: str | None  # e.g. "Only 1 ICU bed available" for hard tasks


class TriageAction(BaseModel):
    decisions: list[dict]
    # Each dict: {"patient_id": str, "priority": str, "reasoning": str}
    # priority must be one of: "immediate", "urgent", "non-urgent", "expectant"


class StepResult(BaseModel):
    observation: PatientObservation | None
    reward: float
    done: bool
    info: dict  # contains "feedback" key with NL explanation string


class ResetResult(BaseModel):
    observation: PatientObservation
    done: bool
    info: dict
