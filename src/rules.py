import re


def apply_rules(preprocessing_result: dict, rating: int) -> dict | None:
    text_clean = preprocessing_result.get("text_clean", "")
    empty = preprocessing_result.get("empty", False)

    if empty:
        return {
            "categories": ["Other"],
            "hidden": True,
            "is_informative": False,
            "exit_reason": "empty_text",
            "escalate": False,
        }

    if len(text_clean) < 15 and rating == 5:
        return {
            "categories": ["Other"],
            "hidden": False,
            "is_informative": False,
            "exit_reason": "trivial_positive",
            "escalate": False,
        }

    GENERIC_WORDS = {
        "good", "great", "nice", "excellent", "best", "awesome",
        "perfect", "amazing", "fantastic", "wonderful", "love", "brilliant",
        "superb", "outstanding", "incredible",
    }
    SPECIFIC_SIGNALS = {
        "withdraw", "deposit", "fee", "spread", "leverage", "support",
        "kyc", "api", "chart", "account", "trade", "order", "execution",
        "platform", "app", "mobile", "regulation", "license",
    }

    words = text_clean.lower().split()
    has_generic = any(w in GENERIC_WORDS for w in words)
    has_specific = any(s in text_clean.lower() for s in SPECIFIC_SIGNALS)

    if len(words) <= 4 and has_generic and not has_specific:
        return {
            "categories": ["Other"],
            "hidden": False,
            "is_informative": False,
            "exit_reason": "generic_positive",
            "escalate": False,
        }

    HARD_VIOLATIONS = [
        "fuck you",
        "dumb bitch",
        "motherfucker",
        "you idiot",
        "go fuck yourself",
        "piece of shit",
    ]

    if any(phrase in text_clean.lower() for phrase in HARD_VIOLATIONS):
        return {
            "categories": ["Other"],
            "hidden": True,
            "is_informative": False,
            "exit_reason": "hard_violation",
            "escalate": True,
        }

    text_without_symbols = re.sub(r"[^\w\s]", "", text_clean, flags=re.UNICODE)
    if len(text_without_symbols.strip()) == 0:
        return {
            "categories": ["Other"],
            "hidden": False,
            "is_informative": False,
            "exit_reason": "symbol_only",
            "escalate": False,
        }

    return None