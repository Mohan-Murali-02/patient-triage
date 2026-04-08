"""
Inference script for the Patient Triage environment.

Runs 3 episodes (easy, medium, hard) against the environment server via HTTP,
using an LLM to generate triage decisions.

Usage:
    1. Start the environment server: uvicorn server.app:app --port 8000
    2. Run this script: python inference.py
"""

import json
import os
import re

import httpx
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ---------------------------------------------------------------------------
# Configuration from environment variables
# ---------------------------------------------------------------------------
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")

# The evaluator may inject OPENAI_API_KEY or HF_TOKEN
API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("HF_TOKEN") or "no-key"

ENV_BASE_URL = "http://localhost:7860"

# ---------------------------------------------------------------------------
# Standard OpenAI Client
# ---------------------------------------------------------------------------
client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
)

# ---------------------------------------------------------------------------
# System prompt for the LLM
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a medical triage AI. You will receive patient data and must assign "
    "each patient a priority level: immediate, urgent, non-urgent, or expectant. "
    "You must respond with ONLY a valid JSON object in this exact format:\n"
    "{\n"
    '  "decisions": [\n'
    '    {"patient_id": "<id>", "priority": "<level>", "reasoning": "<1-2 sentence explanation>"}\n'
    "  ]\n"
    "}\n"
    "Do not include any text outside the JSON object."
)


def extract_json(text: str) -> dict | None:
    """Try to extract a JSON object from LLM output, handling markdown fences."""
    # Try direct parse first
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find JSON within markdown code fences
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Try to find a JSON object anywhere in the text
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    return None


def build_fallback_action(patients: list[dict]) -> dict:
    """Build a fallback action assigning 'urgent' to all patients."""
    decisions = []
    for p in patients:
        decisions.append({
            "patient_id": p["patient_id"],
            "priority": "urgent",
            "reasoning": "Fallback: unable to parse LLM response, defaulting to urgent.",
        })
    return {"decisions": decisions}


def run_episode(task: str) -> tuple[float, bool]:
    """
    Run a single episode for the given task difficulty.

    Returns:
        (score, success) tuple
    """
    with httpx.Client(base_url=ENV_BASE_URL, timeout=30.0) as http:
        # Step 1: Reset environment
        reset_response = http.post("/reset", json={"task": task})
        reset_response.raise_for_status()
        reset_data = reset_response.json()
        observation = reset_data["observation"]

        # Step 2: Build user prompt with full observation
        user_prompt = (
            f"Task difficulty: {observation['task_difficulty']}\n"
            f"Scenario ID: {observation['scenario_id']}\n"
        )
        if observation.get("resource_constraint"):
            user_prompt += f"Resource constraint: {observation['resource_constraint']}\n"
        user_prompt += f"\nPatient data:\n{json.dumps(observation['patients'], indent=2)}"

        # Step 3: Call LLM
        chat_response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=1024,
        )

        llm_output = chat_response.choices[0].message.content or ""

        # Step 4: Parse LLM response
        parsed = extract_json(llm_output)
        if parsed is not None and "decisions" in parsed:
            action = parsed
        else:
            # Fallback: assign "urgent" to all patients
            action = build_fallback_action(observation["patients"])

        # Step 5: Submit action to the environment
        step_response = http.post("/step", json=action)
        step_response.raise_for_status()
        step_data = step_response.json()

        reward = step_data["reward"]
        done = step_data["done"]

        # Step 6: Print in the exact required format
        decisions_json = json.dumps(action["decisions"], separators=(",", ":"))
        print(f"[START] task={task} env=patient_triage model={MODEL_NAME}")
        print(
            f"[STEP] step=1 action={decisions_json} "
            f"reward={reward:.2f} done={str(done).lower()} error=null"
        )

        success = reward >= 0.5
        print(
            f"[END] success={str(success).lower()} steps=1 "
            f"score={reward:.2f} rewards={reward:.2f}"
        )

        return reward, success


def main() -> None:
    """Run all 3 episodes and print baseline results."""
    tasks = ["easy", "medium", "hard"]
    scores: dict[str, float] = {}

    for task in tasks:
        try:
            reward, success = run_episode(task)
            scores[task] = reward
        except Exception as e:
            # On any exception, still emit [END] with failure
            print(f"[START] task={task} env=patient_triage model={MODEL_NAME}")
            print(
                f"[STEP] step=1 action=[] "
                f"reward=0.00 done=true error={str(e)}"
            )
            print(f"[END] success=false steps=1 score=0.00 rewards=0.00")
            scores[task] = 0.0

    # Print baseline results summary
    overall = sum(scores.values()) / len(scores) if scores else 0.0
    print("\n=== BASELINE RESULTS ===")
    print(f"easy:   {scores.get('easy', 0.0):.2f}")
    print(f"medium: {scores.get('medium', 0.0):.2f}")
    print(f"hard:   {scores.get('hard', 0.0):.2f}")
    print(f"overall: {overall:.2f}")


if __name__ == "__main__":
    main()
