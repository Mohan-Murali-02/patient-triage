"""Easy grader: grades a single patient triage decision using distance-based partial credit."""


def grade_easy(action: dict, scenario: dict) -> tuple[float, str]:
    """
    Grade an easy triage scenario (1 patient).

    Args:
        action: the TriageAction.decisions list as a plain dict
        scenario: the matching scenario dict from patient_scenarios.json

    Returns:
        (reward: float in [0.0, 1.0], feedback: str)
    """
    priority_levels = ["expectant", "non-urgent", "urgent", "immediate"]
    ground_truth = scenario["ground_truth"][0]
    gt_priority = ground_truth["priority"]
    gt_patient_id = ground_truth["patient_id"]
    key_indicators = ground_truth["key_indicators"]

    # Find the agent's decision for this patient
    decisions = action if isinstance(action, list) else action.get("decisions", [])
    agent_decision = None
    for d in decisions:
        if d.get("patient_id") == gt_patient_id:
            agent_decision = d
            break

    # If agent didn't provide a decision for this patient, score 0
    if agent_decision is None:
        feedback = (
            f"No decision was provided for patient {gt_patient_id}. "
            f"The correct priority was '{gt_priority}' based on key indicators: "
            f"{', '.join(key_indicators)}."
        )
        return 0.0, feedback

    agent_priority = agent_decision.get("priority", "").lower().strip()
    agent_reasoning = agent_decision.get("reasoning", "")

    # Validate agent priority
    if agent_priority not in priority_levels:
        feedback = (
            f"Invalid priority '{agent_priority}' for patient {gt_patient_id}. "
            f"Must be one of: {', '.join(priority_levels)}. "
            f"The correct priority was '{gt_priority}' based on: {', '.join(key_indicators)}."
        )
        return 0.0, feedback

    # Penalties and Rewards (Weighted 70/30)
    correct_index = priority_levels.index(gt_priority)
    agent_index = priority_levels.index(agent_priority)
    distance = abs(correct_index - agent_index)
    
    # Priority accuracy (Max 0.7)
    priority_score = max(0.0, 1.0 - (distance * 0.6)) * 0.7

    # Reasoning score (Max 0.3) - Only earned if priority is correct
    reasoning_score = 0.0
    mentioned_indicators = []
    if distance == 0:  # Only reward reasoning if they got the triage level right
        for indicator in key_indicators:
            if indicator.lower() in agent_reasoning.lower():
                mentioned_indicators.append(indicator)
        
        # Proportional reasoning score based on indicators found
        if mentioned_indicators:
            proportion = len(mentioned_indicators) / len(key_indicators)
            reasoning_score = proportion * 0.3

    reward = priority_score + reasoning_score
    reward = min(1.0, max(0.0, reward))

    # Build feedback
    if agent_priority == gt_priority:
        correctness = f"Correct. You assigned '{agent_priority}'."
    else:
        correctness = (
            f"Incorrect. You assigned '{agent_priority}' but the correct priority was "
            f"'{gt_priority}'."
        )

    indicator_feedback = f"Key clinical indicators: {', '.join(key_indicators)}."

    if mentioned_indicators and distance == 0:
        reasoning_feedback = (
            f"Reasoning accuracy: {len(mentioned_indicators)}/{len(key_indicators)} "
            f"indicators identified (+{reasoning_score:.2f} score)."
        )
    elif distance == 0:
        reasoning_feedback = "Correct priority, but reasoning missed key clinical indicators."
    else:
        reasoning_feedback = "Reasoning bonus not eligible due to incorrect triage priority."

    feedback = (
        f"Patient {gt_patient_id}: {correctness} {indicator_feedback} "
        f"{reasoning_feedback} Score: {reward:.2f}/1.00"
    )

    return reward, feedback

    return reward, feedback
