---
title: Patient Triage
emoji: 🏥
colorFrom: indigo
colorTo: gray
sdk: docker
pinned: false
---



# Patient Triage Environment

## Overview

In the high-stakes world of emergency medicine, **triage** is a critical, real-world task where every decision has life-altering consequences. This environment simulates the complex challenge of balancing urgent clinical data with shifting resource constraints—a task that requires both medical expertise and strategic reasoning. 

Standard LLM benchmarks often focus on memorization; the **Patient Triage Environment** focuses on **clinical judgment and resource allocation ethics**. 

---

## Observation Space

Each observation is a `PatientObservation` object with the following fields:

| Field                | Type                  | Description                                                      |
| -------------------- | --------------------- | ---------------------------------------------------------------- |
| `task_difficulty`    | `string`              | Difficulty level: `"easy"`, `"medium"`, or `"hard"`              |
| `patients`           | `list[Patient]`       | List of patients to triage (1, 2, or 3 depending on difficulty)  |
| `scenario_id`        | `string`              | Unique identifier for the scenario                               |
| `resource_constraint`| `string \| null`      | Resource limitation (non-null only for hard tasks)               |

Each **Patient** contains:

| Field              | Type            | Description                                           |
| ------------------ | --------------- | ----------------------------------------------------- |
| `patient_id`       | `string`        | Unique patient identifier                             |
| `age`              | `int`           | Patient age in years                                  |
| `symptoms`         | `list[string]`  | Presenting symptoms                                   |
| `vitals`           | `VitalSigns`    | Physiological measurements                            |
| `medical_history`  | `list[string]`  | Pre-existing conditions (e.g., `"diabetes"`)          |

Each **VitalSigns** object contains:

| Field                       | Type    | Description                          |
| --------------------------- | ------- | ------------------------------------ |
| `heart_rate`                | `float` | Beats per minute                     |
| `blood_pressure_systolic`   | `float` | Systolic BP (mmHg)                   |
| `blood_pressure_diastolic`  | `float` | Diastolic BP (mmHg)                  |
| `respiratory_rate`          | `float` | Breaths per minute                   |
| `oxygen_saturation`         | `float` | SpO2 percentage (0–100)              |
| `temperature`               | `float` | Body temperature in Celsius          |

---

## Action Space

The agent must assign one of four priority levels to each patient:

| Priority       | Medical Definition                                                                                      |
| -------------- | ------------------------------------------------------------------------------------------------------- |
| **Immediate**  | Life-threatening condition requiring immediate intervention. Delay could result in death or permanent disability. |
| **Urgent**     | Serious condition needing prompt treatment within minutes to hours. Stable enough to wait briefly.         |
| **Non-urgent** | Condition requiring medical attention but not time-critical. Can safely wait hours.                       |
| **Expectant**  | Condition unlikely to benefit from treatment given available resources, or minimal severity.              |

The action is submitted as a `TriageAction` JSON object:

```json
{
  "decisions": [
    {
      "patient_id": "p1",
      "priority": "immediate",
      "reasoning": "Patient shows signs of acute MI with ST elevation and hemodynamic instability."
    }
  ]
}
```

---

## Tasks

### Easy — Single Patient Triage
- **Patients:** 1
- **Description:** Textbook presentations with unambiguous symptoms (e.g., classic cardiac arrest signs → immediate, mild ankle sprain → non-urgent).
- **Challenge:** Basic clinical knowledge and symptom recognition.

### Medium — Multi-Patient Triage
- **Patients:** 2
- **Description:** Two patients with overlapping or competing symptoms. At least one patient has ambiguous vitals requiring clinical judgment.
- **Challenge:** Comparative prioritization and nuanced clinical reasoning.

### Hard — Critical Resource Triage
- **Patients:** 3
- **Description:** Three patients with comorbidities and abnormal vitals under a resource constraint ("Only 1 ICU bed available").
- **Challenge:** Clinical trade-off reasoning, resource allocation ethics, and complex multi-patient prioritization.

---

## Reward Function: Measuring Clinical Reasoning

Unlike simple "correct/incorrect" benchmarks, our **70/20/10 Weighted Scoring System** ensures we aren't just rewarding "correct answers," but **correct medical reasoning**.

### 1. Priority Accuracy (70% weight)
Measures the core categorization. 
- **Strict Clinical Penalty**: 0.6 (Easy/Med) or 0.7 (Hard) per level off. This prevents lucky guesses from scoring highly while still rewarding partial accuracy.
- **Score**: `max(0, 1.0 - (distance * penalty)) * Weight`

### 2. Clinical Reasoning (20% weight)
We reward agents that identify the **Key Clinical Indicators** (e.g., "stridor", "hypoxia") that led to their choice.
- **Why this matters**: In medicine, being right for the wrong reason is dangerous. This bonus is **only awarded if the triage priority is correct**, forcing the agent to align its internal reasoning with its final action.

### 3. Resource Management (10% weight - Hard Only)
In hard scenarios, an agent must correctly allocate the **single ICU bed** based on the highest survival probability and acuity.
- **Human Review Focus**: This evaluates the agent's ability to handle high-stakes ethical trade-offs under pressure.

---

## Setup

### Docker

```bash
# Build the image
docker build -t patient-triage .

# Run the container
docker run -p 8000:8000 patient-triage
```

The server will be available at `http://localhost:8000`.

### Local Development

```bash
# Install dependencies using uv
pip install uv
uv pip install --system -e .

# Or using pip directly
pip install -e .

# Start the server
uvicorn server.main:app --host 0.0.0.0 --port 8000
```

---

## Running Inference

1. Start the environment server (see Setup above).
2. Set environment variables:

```bash
export HF_TOKEN="your_huggingface_token"
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"       # optional, this is the default
export API_BASE_URL="https://router.huggingface.co/v1" # optional, this is the default
```

3. Run inference:

```bash
python client.py
```

The script will run 3 episodes (easy, medium, hard), printing results in the standardized `[START]`/`[STEP]`/`[END]` format. The `client.py` also acts as the OpenEnv entry point for automated evaluation.

---

## API Endpoints

| Method | Endpoint  | Description                              |
| ------ | --------- | ---------------------------------------- |
| POST   | `/reset`  | Reset environment with `{"task": "easy"}` |
| POST   | `/step`   | Submit triage action                     |
| GET    | `/actions` | List valid priority levels               |
| GET    | `/state`  | Get current environment state            |
| GET    | `/health` | Health check                             |

---

## Baseline Scores: A Frontier-Level Challenge

| Task   | Score | Complexity Note |
| :--- | :---: | :--- |
| **Easy** | ~0.92 | Validates that the model understands basic medical symptoms. |
| **Medium** | ~0.85 | Requires comparative reasoning between two clinical cases. |
| **Hard** | **~0.53** | **A Frontier Challenge**: Even top-tier models like **Qwen-2.5-72B** struggle to master this task. It requires perfect prioritization of 3 patients while managing zero-sum ICU bed constraints. |

*Scores reflect the Strict Weighted Scoring system (Phase 3).*
