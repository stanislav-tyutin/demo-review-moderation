import json
import re

from openai import OpenAI

import config


CATEGORIES_LIST = "\n".join(f"- {c}" for c in config.CATEGORIES)

CALL1_SYSTEM = """You are a broker review moderator. Decide whether the review should be hidden.

HIDE (hidden=true) ONLY IF the review contains:
- Direct personal insults aimed at a specific person
- Pure spam or promotional content
- Completely meaningless content (gibberish, symbols only)

DO NOT hide reviews that:
- Express strong frustration or use emotional language about the company
- Contain negative opinions about fees, withdrawals, spreads, or support quality
- Use words like "scam", "fraud", "terrible" in the context of a factual complaint
- Have a low rating but describe a real experience

Respond ONLY with a valid JSON object, no other text:
{"hidden": false, "probability_hide": 0.91, "reasoning": "brief explanation"}"""

CALL2_SYSTEM = f"""You are a broker review moderator. Decide whether the review is informative and assign categories.

INFORMATIVE (is_informative=true) IF the review contains:
- Specific facts: amounts, timeframes, process steps, named features
- A concrete personal experience (not just a general impression)
- Comparison, contrast, or actionable detail

NOT informative (is_informative=false):
- Mentions a feature by name without any concrete detail
  ("good mobile app", "fast execution", "nice UI")
- Generic praise even if a specific product area is named
- Categories assigned to a review do NOT imply it is informative
- Generic praise/criticism, one-word reviews, vague impressions

Available categories:
{CATEGORIES_LIST}

Category rules:
- Assign ALL relevant categories (multi-label is allowed and expected)
- If no specific category applies, use "Other"
- Base your decision on the content, not the rating
- Short generic reviews with no specifics → assign "Other"
- Do NOT invent categories outside the list

Respond ONLY with a valid JSON object, no other text:
{{"categories": ["Category1", "Category2"], "is_informative": true, "probability_informative": 0.78, "confidence": 0.87, "reasoning": "brief explanation"}}"""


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


def call1_hidden(text_clean: str, rating: int, lang: str, few_shots_formatted: str) -> dict:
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
        call_name="hidden",
        fallback={
            "hidden": False,
            "probability_hide": 0.5,
            "reasoning": "parse failure",
        },
        default_confidence=0.5,
    )


def call2_informative_categories(
    text_clean: str,
    rating: int,
    lang: str,
    hidden: bool,
    few_shots_formatted: str,
) -> dict:
    client = _get_client()
    user_message = f"""{few_shots_formatted}

Now classify this review:
Text: "{text_clean}"
Rating: {rating}
Language: {lang}
Decision to hide: {hidden}"""

    return _call_llm(
        client=client,
        system=CALL2_SYSTEM,
        user_message=user_message,
        call_name="informative_categories",
        fallback={
            "categories": ["Other"],
            "is_informative": False,
            "probability_informative": 0.5,
            "confidence": 0.0,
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

            if call_name == "hidden":
                result["hidden"] = bool(result.get("hidden", fallback["hidden"]))
                result["probability_hide"] = float(result.get("probability_hide", 0.5))
            else:
                result["is_informative"] = bool(result.get("is_informative", fallback["is_informative"]))
                result["probability_informative"] = float(result.get("probability_informative", 0.5))
                if "confidence" not in parsed:
                    result["confidence"] = default_confidence
                result["confidence"] = float(result.get("confidence", default_confidence))

            result["raw_response"] = raw_response
            result["retry_used"] = attempt > 0
            return result

        if attempt == 0:
            user_message += "\n\nRespond ONLY with JSON, no explanation outside the JSON object."

    return {**fallback, "raw_response": raw_response, "retry_used": True}
