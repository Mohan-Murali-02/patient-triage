"""Patient Triage Environment — core RL environment logic."""

import json
import random
from pathlib import Path

from server.models import (
    Patient,
    PatientObservation,
    ResetResult,
    StepResult,
    TriageAction,
    VitalSigns,
)
from graders.easy_grader import grade_easy
from graders.medium_grader import grade_medium
from graders.hard_grader import grade_hard


class PatientTriageEnv:
    """OpenEnv-compatible environment for medical patient triage."""

    def __init__(self) -> None:
        # Load all 9 scenarios from data/patient_scenarios.json
        data_path = Path(__file__).resolve().parent.parent / "data" / "patient_scenarios.json"
        with open(data_path, "r", encoding="utf-8") as f:
            self.scenarios: list[dict] = json.load(f)

        self.current_scenario: dict | None = None
        self.current_task: str = "easy"
        self.done: bool = False

    def reset(self, task: str = "easy") -> ResetResult:
        """Reset environment with a new scenario of the given difficulty."""
        if task not in ("easy", "medium", "hard"):
            raise ValueError(f"task must be 'easy', 'medium', or 'hard'; got '{task}'")

        self.current_task = task
        self.done = False

        # Filter scenarios by difficulty and pick one at random
        matching = [s for s in self.scenarios if s["difficulty"] == task]
        if not matching:
            raise ValueError(f"No scenarios found for difficulty '{task}'")

        self.current_scenario = random.choice(matching)

        # Build the observation from the selected scenario
        patients = []
        for p in self.current_scenario["patients"]:
            patients.append(
                Patient(
                    patient_id=p["patient_id"],
                    age=p["age"],
                    symptoms=p["symptoms"],
                    vitals=VitalSigns(**p["vitals"]),
                    medical_history=p["medical_history"],
                )
            )

        observation = PatientObservation(
            task_difficulty=self.current_scenario["difficulty"],
            patients=patients,
            scenario_id=self.current_scenario["scenario_id"],
            resource_constraint=self.current_scenario.get("resource_constraint"),
        )

        return ResetResult(observation=observation, done=False, info={})

    def step(self, action: TriageAction) -> StepResult:
        """Process a triage action and return graded results."""
        if self.done:
            raise ValueError("Episode is done. Call reset() first.")

        if self.current_scenario is None:
            raise ValueError("No active scenario. Call reset() first.")

        # Convert action.decisions to plain dict format
        action_data = action.decisions

        # Call the appropriate grader based on difficulty
        difficulty = self.current_scenario["difficulty"]
        if difficulty == "easy":
            reward, feedback = grade_easy(action_data, self.current_scenario)
        elif difficulty == "medium":
            reward, feedback = grade_medium(action_data, self.current_scenario)
        elif difficulty == "hard":
            reward, feedback = grade_hard(action_data, self.current_scenario)
        else:
            raise ValueError(f"Unknown difficulty: {difficulty}")

        # Single-step episodes
        self.done = True

        return StepResult(
            observation=None,
            reward=reward,
            done=True,
            info={
                "feedback": feedback,
                "scenario_id": self.current_scenario["scenario_id"],
            },
        )

    def state(self) -> dict:
        """Return current environment state."""
        return {
            "current_scenario_id": (
                self.current_scenario["scenario_id"] if self.current_scenario else None
            ),
            "done": self.done,
            "task": self.current_task,
        }

    def action_space(self) -> list[str]:
        """Return valid priority levels."""
        return ["immediate", "urgent", "non-urgent", "expectant"]
