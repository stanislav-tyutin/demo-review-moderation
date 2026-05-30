import json
import re

from openai import OpenAI

import config


CATEGORIES_LIST = "\n".join(f"- {c}" for c in config.CATEGORIES)

CALL1_SYSTEM = f"""You are a broker review moderator. Assign one or more categories to the review.

Available categories:
{CATEGORIES_LIST}

Rules:
- Assign ALL relevant categories (multi-label is allowed and expected)
- If no specific category applies, use "Other"
- Base your decision on the content, not the rating
- Short generic reviews with no specifics → assign "Other"
- Do NOT invent categories outside the list

Respond ONLY with a valid JSON object, no other text:
{{"categories": ["Category1", "Category2"], "confidence": 0.87, "reasoning": "brief explanation in 1-2 sentences"}}"""

CALL2_SYSTEM = """You are a broker review moderator. Decide whether the review should be hidden
and whether it is informative.

HIDE (hidden=true) ONLY IF the review contains:
- Direct personal insults aimed at a specific person
- Pure spam or promotional content
- Completely meaningless content (gibberish, symbols only)

DO NOT hide reviews that:
- Express strong frustration or use emotional language about the company
- Contain negative opinions about fees, withdrawals, spreads, or support quality
- Use words like "scam", "fraud", "terrible" in the context of a factual complaint
- Have a low rating but describe a real experience

INFORMATIVE (is_informative=true) IF the review contains:
- Specific facts: amounts, timeframes, process steps, named features
- A concrete personal experience (not just a general impression)
- Comparison, contrast, or actionable detail

NOT informative (is_informative=false):
- Mentions a feature by name without any concrete detail 
  ("good mobile app", "fast execution", "nice UI")
- Generic praise even if a specific product area is named
- Categories assigned to a review do NOT imply it is informative

NOT informative: generic praise/criticism, one-word reviews, vague impressions.

Respond ONLY with a valid JSON object, no other text:
{"hidden": false, "is_informative": true, "probability_hide": 0.91, "probability_informative": 0.78, "reasoning": "brief explanation"}"""


def _get_client() -> OpenAI:
    return OpenAI(
        base_url=config.OPENROUTER_BASE_URL,
        api_key=config.OPENROUTER_API_KEY,
    )


def _extract_json(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return None
    return None


def call1_categories(text_clean: str, rating: int, lang: str, few_shots_formatted: str) -> dict:
    client = _get_client()
    user_message = f"""{few_shots_formatted}

Now classify this review:
Text: "{text_clean}"
Rating: {rating}
Language: {lang}"""

    return _call_llm(
        client=client,
        system=CALL1_SYSTEM,
        user_message=user_message,
        call_name="categories",
        fallback={
            "categories": ["Other"],
            "confidence": 0.0,
            "reasoning": "parse failure",
        },
        default_confidence=0.5,
    )


def call2_moderation(
    text_clean: str,
    rating: int,
    lang: str,
    categories: list[str],
    few_shots_formatted: str,
) -> dict:
    client = _get_client()
    user_message = f"""{few_shots_formatted}

Now classify this review:
Text: "{text_clean}"
Rating: {rating}
Language: {lang}
Categories already assigned: {categories}"""

    return _call_llm(
        client=client,
        system=CALL2_SYSTEM,
        user_message=user_message,
        call_name="moderation",
        fallback={
            "hidden": False,
            "is_informative": False,
            "probability_hide": 0.5,
            "probability_informative": 0.5,
            "reasoning": "parse failure",
        },
        default_confidence=0.5,
    )


def _call_llm(
    client: OpenAI,
    system: str,
    user_message: str,
    call_name: str,
    fallback: dict,
    default_confidence: float,
) -> dict:
    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.0,
                max_tokens=1024,
            )
            raw_response = response.choices[0].message.content or ""
        except Exception as e:
            print(f"  \u26a0 LLM error: {e} (attempt {attempt + 1}/2)")
            if attempt == 0:
                continue
            return {**fallback, "raw_response": str(e), "retry_used": True}

        parsed = _extract_json(raw_response)
        if parsed is not None:
            result = dict(fallback)
            result.update(parsed)

            if "categories" in result:
                cats = result["categories"]
                if isinstance(cats, list):
                    cats = [str(c) for c in cats]
                    cats = [c for c in cats if c in config.CATEGORIES]
                    if not cats:
                        cats = ["Other"]
                    result["categories"] = cats
                else:
                    result["categories"] = ["Other"]

            if call_name == "categories":
                if "confidence" not in parsed:
                    result["confidence"] = default_confidence
                result["confidence"] = float(result.get("confidence", default_confidence))
            else:
                for key in ("hidden", "is_informative"):
                    if key not in result:
                        result[key] = fallback[key]
                    result[key] = bool(result[key])
                for key in ("probability_hide", "probability_informative"):
                    result[key] = float(result.get(key, 0.5))

            result["raw_response"] = raw_response
            result["retry_used"] = attempt > 0
            return result

        if attempt == 0:
            user_message += "\n\nRespond ONLY with JSON, no explanation outside the JSON object."

    return {**fallback, "raw_response": raw_response, "retry_used": True}
