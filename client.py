"""
client.py - OpenEnv entry point for the Patient Triage environment.
"""

import json
import os
import re

import httpx
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("HF_TOKEN") or "no-key"
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:7860")

client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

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
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass
    return None


def build_fallback_action(patients: list[dict]) -> dict:
    return {
        "decisions": [
            {
                "patient_id": p["patient_id"],
                "priority": "urgent",
                "reasoning": "Fallback: unable to parse LLM response, defaulting to urgent.",
            }
            for p in patients
        ]
    }


def run(task: str, env_base_url: str = ENV_BASE_URL) -> tuple[float, bool]:
    """
    Main entry point called by OpenEnv for each episode.

    Args:
        task: Difficulty level - 'easy', 'medium', or 'hard'
        env_base_url: Base URL of the environment server

    Returns:
        (score, success) tuple
    """
    with httpx.Client(base_url=env_base_url, timeout=30.0) as http:
        # Reset
        reset_data = http.post("/reset", json={"task": task}).raise_for_status().json()
        observation = reset_data["observation"]

        # Build prompt
        user_prompt = (
            f"Task difficulty: {observation['task_difficulty']}\n"
            f"Scenario ID: {observation['scenario_id']}\n"
        )
        if observation.get("resource_constraint"):
            user_prompt += f"Resource constraint: {observation['resource_constraint']}\n"
        user_prompt += f"\nPatient data:\n{json.dumps(observation['patients'], indent=2)}"

        # Call LLM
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

        # Parse + fallback
        parsed = extract_json(llm_output)
        action = parsed if (parsed and "decisions" in parsed) else build_fallback_action(observation["patients"])

        # Submit
        step_data = http.post("/step", json=action).raise_for_status().json()
        reward = step_data["reward"]
        done = step_data["done"]

        decisions_json = json.dumps(action["decisions"], separators=(",", ":"))
        print(f"[START] task={task} env=patient_triage model={MODEL_NAME}")
        print(f"[STEP] step=1 action={decisions_json} reward={reward:.2f} done={str(done).lower()} error=null")

        success = reward >= 0.5
        print(f"[END] success={str(success).lower()} steps=1 score={reward:.2f} rewards={reward:.2f}")

        return reward, success


if __name__ == "__main__":
    # Allow running client.py directly for local testing
    for task in ["easy", "medium", "hard"]:
        try:
            run(task)
        except Exception as e:
            print(f"[START] task={task} env=patient_triage model={MODEL_NAME}")
            print(f"[STEP] step=1 action=[] reward=0.00 done=true error={e}")
            print(f"[END] success=false steps=1 score=0.00 rewards=0.00")
