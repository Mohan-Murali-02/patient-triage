"""Hard grader: grades 3-patient triage with resource constraint and clinical reasoning."""


def grade_hard(action: dict, scenario: dict) -> tuple[float, str]:
    """
    Grade a hard triage scenario (3 patients with resource constraints).

    Args:
        action: the TriageAction.decisions list as a plain dict
        scenario: the matching scenario dict from patient_scenarios.json

    Returns:
        (reward: float in [0.0, 1.0], feedback: str)
    """
    priority_levels = ["expectant", "non-urgent", "urgent", "immediate"]
    ground_truths = scenario["ground_truth"]
    decisions = action if isinstance(action, list) else action.get("decisions", [])
    resource_constraint = scenario.get("resource_constraint", None)

    patient_rewards = []
    feedback_parts = []
    reasoning_bonus_total = 0.0

    # Identify the ground-truth "immediate" patient(s) for resource constraint check
    gt_immediate_ids = [
        gt["patient_id"] for gt in ground_truths if gt["priority"] == "immediate"
    ]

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

        # Penalties and Rewards (Weighted per patient)
        correct_index = priority_levels.index(gt_priority)
        agent_index = priority_levels.index(agent_priority)
        distance = abs(correct_index - agent_index)
        
        # Priority accuracy (Max 0.6 per patient)
        priority_score = max(0.0, 1.0 - (distance * 0.7)) * 0.6

        # Reasoning score (Max 0.2 per patient) - Only earned if priority is correct
        reasoning_score = 0.0
        mentioned_indicators = []
        if distance == 0:
            for indicator in key_indicators:
                if indicator.lower() in agent_reasoning.lower():
                    mentioned_indicators.append(indicator)
            
            if mentioned_indicators:
                proportion = len(mentioned_indicators) / len(key_indicators)
                reasoning_score = proportion * 0.2

        patient_rewards.append(priority_score + reasoning_score)

        # Build per-patient feedback
        if agent_priority == gt_priority:
            correctness = f"Correct ({agent_priority})."
        else:
            correctness = (
                f"Incorrect ({agent_priority} vs {gt_priority})."
            )

        indicator_fb = f"Signs: {', '.join(key_indicators)}."
        if mentioned_indicators and distance == 0:
            reasoning_fb = f"Reasoning: {len(mentioned_indicators)}/{len(key_indicators)} indicators."
        elif distance == 0:
            reasoning_fb = "Reasoning: missed indicators."
        else:
            reasoning_fb = "Reasoning: disqualified (wrong priority)."

        feedback_parts.append(
            f"P{gt_patient_id}: {correctness} {indicator_fb} {reasoning_fb}"
        )

    # Base score: average of patient rewards (Max 0.8 total)
    base_score = sum(patient_rewards) / max(len(patient_rewards), 1)

    # Resource constraint bonus (Max 0.2)
    resource_bonus = 0.0
    resource_feedback = ""
    if resource_constraint and gt_immediate_ids:
        agent_immediate_ids = []
        agent_non_immediate_ok = True

        for d in decisions:
            pid = d.get("patient_id", "")
            pri = d.get("priority", "").lower().strip()

            if pid in gt_immediate_ids and pri == "immediate":
                agent_immediate_ids.append(pid)
            elif pid not in gt_immediate_ids and pri == "immediate":
                agent_non_immediate_ok = False

        if agent_immediate_ids and agent_non_immediate_ok:
            resource_bonus = 0.2
            resource_feedback = f"Resource Bonus (+0.20): Correct ICU allocation for {', '.join(agent_immediate_ids)}."
        else:
            resource_feedback = f"Resource Error: Opted for incorrect ICU allocation under constraint."

    # Final reward calculation (No clamping needed, weights sum to 1.0)
    final_reward = base_score + resource_bonus
    final_reward = min(1.0, max(0.0, final_reward))

    # Build comprehensive feedback
    all_feedback = " | ".join(feedback_parts)
    if resource_feedback:
        all_feedback += f" | {resource_feedback}"

    all_feedback += (
        f" | Score: {final_reward:.2f}/1.00 (Base: {base_score:.2f}, Bonus: {resource_bonus:.2f})"
    )

    return final_reward, all_feedback
