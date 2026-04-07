"""Medium grader: grades 2-patient triage decisions using distance-based partial credit."""


def grade_medium(action: dict, scenario: dict) -> tuple[float, str]:
    """
    Grade a medium triage scenario (2 patients).

    Args:
        action: the TriageAction.decisions list as a plain dict
        scenario: the matching scenario dict from patient_scenarios.json

    Returns:
        (reward: float in [0.0, 1.0], feedback: str)
    """
    priority_levels = ["expectant", "non-urgent", "urgent", "immediate"]
    ground_truths = scenario["ground_truth"]
    decisions = action if isinstance(action, list) else action.get("decisions", [])

    patient_rewards = []
    feedback_parts = []

    for gt in ground_truths:
        gt_patient_id = gt["patient_id"]
        gt_priority = gt["priority"]
        key_indicators = gt["key_indicators"]

        # Find agent's decision for this patient
        agent_decision = None
        for d in decisions:
            if d.get("patient_id") == gt_patient_id:
                agent_decision = d
                break

        if agent_decision is None:
            patient_rewards.append(0.0)
            feedback_parts.append(
                f"Patient {gt_patient_id}: No decision provided. "
                f"Correct priority was '{gt_priority}' based on: {', '.join(key_indicators)}. "
                f"Score: 0.00"
            )
            continue

        agent_priority = agent_decision.get("priority", "").lower().strip()
        agent_reasoning = agent_decision.get("reasoning", "")

        # Validate priority
        if agent_priority not in priority_levels:
            patient_rewards.append(0.0)
            feedback_parts.append(
                f"Patient {gt_patient_id}: Invalid priority '{agent_priority}'. "
                f"Correct was '{gt_priority}'. Score: 0.00"
            )
            continue

        # Penalties and Rewards (Weighted 70/30)
        correct_index = priority_levels.index(gt_priority)
        agent_index = priority_levels.index(agent_priority)
        distance = abs(correct_index - agent_index)
        
        # Priority accuracy (Max 0.7)
        priority_score = max(0.0, 1.0 - (distance * 0.6)) * 0.7

        # Reasoning score (Max 0.3) - Only earned if priority is correct
        reasoning_score = 0.0
        mentioned_indicators = []
        if distance == 0:
            for indicator in key_indicators:
                if indicator.lower() in agent_reasoning.lower():
                    mentioned_indicators.append(indicator)
            
            if mentioned_indicators:
                proportion = len(mentioned_indicators) / len(key_indicators)
                reasoning_score = proportion * 0.3

        patient_reward = priority_score + reasoning_score
        patient_rewards.append(patient_reward)

        # Build per-patient feedback
        if agent_priority == gt_priority:
            correctness = f"Correct ({agent_priority})."
        else:
            correctness = (
                f"Incorrect (assigned {agent_priority}, expected {gt_priority})."
            )

        indicator_fb = f"Key signs: {', '.join(key_indicators)}."
        if mentioned_indicators and distance == 0:
            reasoning_fb = f"Reasoning {len(mentioned_indicators)}/{len(key_indicators)} indicators found."
        elif distance == 0:
            reasoning_fb = "Reasoning missed all clinical indicators."
        else:
            reasoning_fb = "Reasoning omitted (incorrect priority)."

        feedback_parts.append(
            f"Patient {gt_patient_id}: {correctness} {indicator_fb} {reasoning_fb}"
        )

    # Final reward: average of both patients, clamped
    final_reward = sum(patient_rewards) / max(len(patient_rewards), 1)
    final_reward = max(0.0, min(1.0, final_reward))

    # Overall feedback
    clinical_nuance = (
        "This medium-difficulty scenario required comparing two patients with competing "
        "clinical presentations. Correct triage demands evaluating severity, acuity, and "
        "potential for rapid deterioration across both patients simultaneously."
    )

    feedback = " | ".join(feedback_parts) + f" | {clinical_nuance} | Overall score: {final_reward:.2f}/1.00"

    return final_reward, feedback
