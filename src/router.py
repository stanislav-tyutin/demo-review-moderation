import config


def _derive_confidence(probability: float) -> float:
    return abs(probability - 0.5) * 2


def route(call1_result: dict, call2_result: dict) -> dict:
    c1_conf = call1_result["confidence"]
    prob_hide = call2_result["probability_hide"]
    prob_inf = call2_result["probability_informative"]
    c2_hidden_conf = _derive_confidence(prob_hide)
    c2_informative_conf = _derive_confidence(prob_inf)

    min_confidence = min(c1_conf, c2_hidden_conf, c2_informative_conf)

    if min_confidence >= config.CONFIDENCE_AUTO:
        action = "auto"
    elif min_confidence >= config.CONFIDENCE_FLAG:
        action = "auto_with_flag"
    else:
        action = "escalate"

    return {
        "categories": call1_result["categories"],
        "hidden": call2_result["hidden"],
        "is_informative": call2_result["is_informative"],
        "action": action,
        "min_confidence": min_confidence,
        "call1_confidence": c1_conf,
        "call2_hidden_confidence": c2_hidden_conf,
        "call2_informative_confidence": c2_informative_conf,
        "probability_hide": prob_hide,
        "probability_informative": prob_inf,
        "exit_stage": "llm",
        "exit_reason": f"llm_{action}",
    }