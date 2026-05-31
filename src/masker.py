import re

import config

_compiled_regex = None


def _load_patterns() -> list[str]:
    patterns = set()
    with open(config.BROKERS_LIST_PATH) as f:
        for line in f:
            slug = line.strip()
            if not slug:
                continue
            patterns.add(re.escape(slug))
            patterns.add(re.escape(slug.replace("_", " ")))
    return sorted(patterns, key=len, reverse=True)


def _get_regex():
    global _compiled_regex
    if _compiled_regex is None:
        patterns = _load_patterns()
        _compiled_regex = re.compile(
            r"\b(?:" + "|".join(patterns) + r")\b",
            re.IGNORECASE,
        )
    return _compiled_regex


def mask_broker_names(text: str) -> str:
    return _get_regex().sub(config.BROKER_MASK_PLACEHOLDER, text)