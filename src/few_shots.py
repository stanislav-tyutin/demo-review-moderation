import json
from pathlib import Path

import config


_few_shots_cache: dict | None = None
_feedback_cache: list | None = None


def _load_few_shots() -> dict:
    global _few_shots_cache
    if _few_shots_cache is None:
        with open(config.FEW_SHOTS_PATH) as f:
            _few_shots_cache = json.load(f)
    return _few_shots_cache


def _load_feedback() -> list:
    global _feedback_cache
    if _feedback_cache is None:
        fb_path = Path(config.FEEDBACK_PATH)
        if fb_path.exists():
            with open(fb_path) as f:
                _feedback_cache = json.load(f)
        else:
            _feedback_cache = []
    return _feedback_cache


def build_few_shots(call: str, knn_neighbors: list[dict], max_total: int = 8) -> list[dict]:
    shots = _load_few_shots()
    feedback = _load_feedback()

    key = "call1_hidden" if call == "call1" else "call2_informative_categories"
    anchors = shots.get(key, [])

    result = []

    result.extend(a for a in anchors if a.get("priority") == 1)

    for fb in feedback:
        if not fb.get("was_override"):
            continue
        review = fb["review"]
        dec = fb["moderator_decision"]
        example = {
            "id": fb["id"],
            "text": review["text"],
            "rating": int(review["rating"]),
            "priority": 1,
            "source": "feedback",
        }
        if call == "call1":
            example["hidden"] = dec["hidden"]
            example["label_notes"] = fb.get("notes") or f"type: {fb.get('error_type', '')}"
        else:
            example["categories"] = dec["categories"]
            example["is_informative"] = dec["is_informative"]
            example["label_notes"] = f"type: {fb.get('error_type', '')}"
        result.append(example)

    for nb in knn_neighbors[:config.KNN_FEW_SHOT_TOP_N]:
        example = {
            "id": f"knn_{len(result)}",
            "text": nb["text"],
            "rating": nb["rating"],
            "priority": 3,
            "source": "knn",
        }
        if call == "call1":
            example["hidden"] = nb["hidden"]
        else:
            example["categories"] = nb["categories"]
            example["is_informative"] = nb["is_informative"]
        result.append(example)

    result.extend(a for a in anchors if a.get("priority") == 2)

    while len(result) > max_total:
        for i in range(len(result) - 1, -1, -1):
            if result[i].get("source") == "knn":
                result.pop(i)
                break
            if result[i].get("priority") == 2:
                result.pop(i)
                break
        else:
            result.pop()

    if call == "call1":
        negative_hidden_false = [
            ex for ex in result
            if not ex.get("hidden", True)
            and (ex.get("rating", 3) <= 2)
        ]
        if len(negative_hidden_false) < 2:
            anchors_p1 = [a for a in anchors if a.get("priority") == 1]
            for anchor in anchors_p1:
                if (
                    not anchor.get("hidden", True)
                    and (anchor.get("rating", 3) <= 2)
                    and anchor not in result
                ):
                    result.append(anchor)
                    if len([
                        ex for ex in result
                        if not ex.get("hidden", True) and (ex.get("rating", 3) <= 2)
                    ]) >= 2:
                        break

    return result


def format_few_shots(examples: list[dict], call: str) -> str:
    parts = []
    for i, ex in enumerate(examples, 1):
        text = ex.get("text", "")
        rating = ex.get("rating", "?")

        if call == "call1":
            hidden = ex.get("hidden")
            reason = ex.get("label_notes", "")
            parts.append(
                f"Example {i}:\n"
                f"Text: \"{text}\"\n"
                f"Rating: {rating}\n"
                f"\u2192 Hidden: {str(hidden).lower()}\n"
                f"  Reason: {reason}"
            )
        else:
            categories = ", ".join(ex.get("categories", []))
            informative = ex.get("is_informative")
            reason = ex.get("label_notes", "")
            parts.append(
                f"Example {i}:\n"
                f"Text: \"{text}\"\n"
                f"Rating: {rating}\n"
                f"\u2192 Categories: [{categories}]\n"
                f"\u2192 Informative: {str(informative).lower()}\n"
                f"  Reason: {reason}"
            )

    return "\n\n".join(parts)
