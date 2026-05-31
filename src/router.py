import config


def _derive_confidence(probability: float) -> float:
    return abs(probability - 0.5) * 2


def route(call1_result: dict, call2_result: dict) -> dict:
    prob_hide = call1_result["probability_hide"]
    c2_cat_conf = call2_result["confidence"]
    prob_inf = call2_result["probability_informative"]
    c1_hidden_conf = _derive_confidence(prob_hide)
    c2_informative_conf = _derive_confidence(prob_inf)

    min_confidence = min(c1_hidden_conf, c2_cat_conf, c2_informative_conf)

    if min_confidence >= config.CONFIDENCE_AUTO:
        action = "auto"
    elif min_confidence >= config.CONFIDENCE_FLAG:
        action = "auto_with_flag"
    else:
        action = "escalate"

    return {
        "categories": call2_result["categories"],
        "hidden": call1_result["hidden"],
        "is_informative": call2_result["is_informative"],
        "action": action,
        "min_confidence": min_confidence,
        "call1_hidden_confidence": c1_hidden_conf,
        "call2_categories_confidence": c2_cat_conf,
        "call2_informative_confidence": c2_informative_conf,
        "probability_hide": prob_hide,
        "probability_informative": prob_inf,
        "exit_stage": "llm",
        "exit_reason": f"llm_{action}",
    }
