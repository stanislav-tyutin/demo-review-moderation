# Review Moderation Pipeline — Task Specification

Prototype system for automated moderation of broker reviews.
Takes a review as input, returns `categories`, `hidden`, and `is_informative`.

**Prototype constraints:**
- Dataset: `data/test_dataset.csv` (300 reviews) + `data/reviews_with_embeddings.parquet` for the KNN index
- LLM: OpenRouter API
- No database — results printed to stdout
- No Slack — escalations displayed in the console
- KNN index is in-memory only, rebuilt on every startup

---

## File Structure

```
.
├── data/
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                # sanitize, lang detect, embed
│   ├── rules.py                        # deterministic rules
│   ├── knn.py                          # KNN pre-check + index
│   ├── few_shots.py                    # few-shot assembly
│   ├── llm.py                          # LLM Call 1 and Call 2 via OpenRouter
│   ├── router.py                       # confidence router
│   └── pipeline.py                     # stage orchestration
│
├── main.py                             # console UI — sole entry point
├── config.py                           # constants and settings
├── Pipfile
├── Pipfile.lock
└── .env                                # OPENROUTER_API_KEY
```

Each module in `src/` is responsible for exactly one stage. `pipeline.py`
only calls them in sequence — no business logic inside.

---

## Data Files

### `data/few_shots.json`

Hand-labelled examples for building few-shot prompts.
Two sections: Call 1 (categories) and Call 2 (moderation).

Every example must cover a **boundary case** — not a typical review,
but one where the model is likely to go wrong without guidance.

```json
{
  "call1_categories": [
    {
      "id": "c1_001",
      "text": "The withdrawal took 5 days and support never responded to my tickets.",
      "rating": 1,
      "categories": ["Account Management and Financial Transactions", "Customer Support and Service"],
      "label_notes": "boundary: two topics — both must be assigned",
      "priority": 1
    },
    {
      "id": "c1_002",
      "text": "Great spreads and fast execution, but the mobile app crashes constantly.",
      "rating": 3,
      "categories": ["Trading Terms and Promotions", "Mobile Trading", "Technical Performance and Reliability"],
      "label_notes": "multi-label: three categories simultaneously",
      "priority": 1
    }
  ],
  "call2_moderation": [
    {
      "id": "c2_001",
      "text": "I hate this broker, fees are insane and they delayed my order for hours.",
      "rating": 1,
      "categories": ["Trading Terms and Promotions"],
      "hidden": false,
      "is_informative": true,
      "label_notes": "CRITICAL: negative tone + low rating but factual content → hidden=False",
      "priority": 1
    },
    {
      "id": "c2_002",
      "text": "fuck you for not letting me trade pairs dumb bitch",
      "rating": 1,
      "categories": ["Other"],
      "hidden": true,
      "is_informative": false,
      "label_notes": "personal insult with no factual content → hidden=True",
      "priority": 1
    },
    {
      "id": "c2_003",
      "text": "Scam broker. They blocked my account after I deposited $5000 and won't respond.",
      "rating": 1,
      "categories": ["Trust, Security, and Regulation", "Account Management and Financial Transactions"],
      "hidden": false,
      "is_informative": true,
      "label_notes": "word 'scam' + concrete details → hidden=False, informative",
      "priority": 1
    }
  ]
}
```

**Fields:**
| Field | Type | Description |
|---|---|---|
| `id` | string | Unique identifier |
| `text` | string | Review text |
| `rating` | int | Star rating 1–5 |
| `categories` | string[] | List of categories from `CATEGORIES` |
| `hidden` | bool | Call 2 only |
| `is_informative` | bool | Call 2 only |
| `label_notes` | string | Why this example matters (for debugging) |
| `priority` | int | `1` = always include; `2` = drop first when over token budget |

---

### `data/moderator_feedback.json`

Simulated moderator decisions — reviews the system escalated and the
moderator's final ruling. Used as additional few-shot examples with elevated
weight (the moderator corrected a system error).

```json
[
  {
    "id": "fb_001",
    "timestamp": "2024-01-15T10:23:00Z",
    "review": {
      "text": "Worst broker I ever used. Money disappeared from my account after withdrawal request.",
      "rating": 1,
      "locale": "en"
    },
    "system_prediction": {
      "categories": ["Customer Support and Service"],
      "hidden": false,
      "is_informative": true,
      "hidden_confidence": 0.61,
      "informative_confidence": 0.78
    },
    "moderator_decision": {
      "categories": ["Trust, Security, and Regulation", "Account Management and Financial Transactions"],
      "hidden": false,
      "is_informative": true
    },
    "was_override": true,
    "error_type": "wrong_category",
    "notes": "System missed fraud/trust angle; correct category was Trust"
  },
  {
    "id": "fb_002",
    "timestamp": "2024-01-16T14:05:00Z",
    "review": {
      "text": "great platform overall",
      "rating": 5,
      "locale": "en"
    },
    "system_prediction": {
      "categories": ["Platform Usability"],
      "hidden": false,
      "is_informative": false,
      "hidden_confidence": 0.90,
      "informative_confidence": 0.85
    },
    "moderator_decision": {
      "categories": ["Platform Usability"],
      "hidden": false,
      "is_informative": false
    },
    "was_override": false,
    "error_type": "correct",
    "notes": null
  }
]
```

**Fields:**
| Field | Type | Description |
|---|---|---|
| `id` | string | Unique identifier |
| `timestamp` | ISO8601 | Time of moderator decision |
| `review` | object | Original review (text, rating, locale) |
| `system_prediction` | object | What the system predicted |
| `moderator_decision` | object | Moderator's final ruling |
| `was_override` | bool | `true` = moderator changed the system's decision |
| `error_type` | string | `"missed_hidden"` / `"false_hidden"` / `"wrong_category"` / `"wrong_informative"` / `"correct"` |
| `notes` | string\|null | Free-form comment |

Only records with `was_override: true` are included in few-shot as feedback examples.

---

## Category List (`config.py`)

Taken from the dataset and normalised for casing. Fixed list.

```python
CATEGORIES = [
    "Platform Usability",
    "Technical Performance and Reliability",
    "Trading Features and Tools",
    "Customer Support and Service",
    "Trading Terms and Promotions",
    "Asset and Product Offerings",
    "Trust, Security, and Regulation",
    "Account Management and Financial Transactions",
    "Mobile Trading",
    "Educational Resources and Beginner Support",
    "Community and Engagement",
    "Other",
]
```

---

## Preprocessing (`src/preprocessing.py`)

Accepts a raw CSV row, returns a normalised structure with an embedding.

**Input record:**
```python
{
    "id": int,
    "text": str,
    "rating": int,        # 1–5
    "locale": str,        # "en", "ru", "de", ...
    "user_id": int,
}
```

**Steps:**

**1. Sanitize**
- Strip HTML tags: `re.sub(r'<[^>]+>', '', text)`
- Normalise whitespace: `strip()`, then `re.sub(r'\s+', ' ', text)`
- Truncate to 2 000 characters
- If `len(text_clean.strip()) == 0` after sanitize → return structure with
  `"empty": True`

**2. Language detection**
- Library: `langdetect`
- If `detect()` raises an exception (text too short) → `lang = "unknown"`
- Result: ISO 639-1 code, e.g. `"en"`, `"ru"`, `"de"`

**3. Embedding**
- Model: `paraphrase-multilingual-MiniLM-L12-v2` from `sentence-transformers`
- **Must be the same model used to generate `reviews_with_embeddings.parquet`**
  so that query vectors are compatible with the KNN index
- Loaded once at `pipeline.py` initialisation (lazy init, shared instance)
- Embedding is computed for `text_clean`
- Result: `numpy.ndarray` shape `(384,)`, dtype `float32`

**Output structure:**
```python
{
    "text_clean": str,         # normalised text
    "text_length": int,        # character count
    "lang": str,               # detected language
    "embedding": np.ndarray,   # shape (384,)
    "empty": bool,             # True if text was empty
}
```

---

## Deterministic Rules (`src/rules.py`)

Accepts `preprocessing_result` and `rating`. Returns a decision dict or `None`
(continue the pipeline).

**Return structure when a rule fires:**
```python
{
    "categories": list[str],
    "hidden": bool,
    "is_informative": bool,
    "exit_reason": str,    # rule name
    "escalate": bool,      # True → print warning in console
}
```

**Rules (in priority order):**

---

**R0 — Empty text**
```python
if preprocessing["empty"]:
    return {
        "categories": ["Other"],
        "hidden": True,
        "is_informative": False,
        "exit_reason": "empty_text",
        "escalate": False,
    }
```

---

**R1 — Trivial positive** *(BERTopic clusters T1/T17: "good/great" and "Awesome")*

From analysis: among reviews shorter than 15 characters, only 2% are informative.
Covers ≈8% of the production dataset.

```python
if len(text_clean) < 15 and rating == 5:
    return {
        "categories": ["Other"],
        "hidden": False,
        "is_informative": False,
        "exit_reason": "trivial_positive",
        "escalate": False,
    }
```

---

**R2 — Generic positive** *(extension of T1/T17 for slightly longer reviews)*

```python
GENERIC_WORDS = {
    'good', 'great', 'nice', 'excellent', 'best', 'awesome',
    'perfect', 'amazing', 'fantastic', 'wonderful', 'love', 'brilliant',
    'superb', 'outstanding', 'incredible',
}
SPECIFIC_SIGNALS = {
    'withdraw', 'deposit', 'fee', 'spread', 'leverage', 'support',
    'kyc', 'api', 'chart', 'account', 'trade', 'order', 'execution',
    'platform', 'app', 'mobile', 'regulation', 'license',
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
```

---

**R3 — Hard violations** *(direct personal insults only)*

**Important:** words like `"scam"`, `"fraud"`, `"stolen"` are NOT in this list.
They frequently appear in informative complaints and must be handled by the LLM.

```python
HARD_VIOLATIONS = [
    "fuck you",
    "dumb bitch",
    "motherfucker",
    "you idiot",
    "go fuck yourself",
    "piece of shit",
    # add only compound personal insults, not single words
]

if any(phrase in text_clean.lower() for phrase in HARD_VIOLATIONS):
    return {
        "categories": ["Other"],
        "hidden": True,
        "is_informative": False,
        "exit_reason": "hard_violation",
        "escalate": True,    # print warning: auto-hidden, needs confirmation
    }
```

---

**R4 — Symbol/emoji only**

```python
import re
text_without_symbols = re.sub(r'[^\w\s]', '', text_clean, flags=re.UNICODE)
if len(text_without_symbols.strip()) == 0:
    return {
        "categories": ["Other"],
        "hidden": False,
        "is_informative": False,
        "exit_reason": "symbol_only",
        "escalate": False,
    }
```

If no rule fires → return `None`.

---

## KNN Pre-check (`src/knn.py`)

The KNN module has two roles in the prototype:
1. **Fast exit** — only when `confidence = 1.0` (perfect consensus across all neighbors)
2. **Few-shot context** — top-3 neighbors are passed to `few_shots.py`, but
   **only when the best neighbor similarity > 0.9**; below this threshold,
   neighbors are too dissimilar to be useful examples

### Building the Index

At `pipeline.py` initialisation:

1. Load `data/reviews_with_embeddings.parquet` with `pandas.read_parquet`
2. Filter rows: `is_informative` is not null AND `categories` is not `[]`
3. Extract the pre-computed embedding column as a numpy matrix
   (column name to be confirmed against the actual parquet schema)
4. Additionally load `moderator_feedback.json`, take records where
   `was_override: true`, compute their embeddings via `preprocessing.py`,
   and append them to the index matrix with `moderator_decision` labels
5. Build `sklearn.neighbors.NearestNeighbors(metric='cosine', n_neighbors=5)`
   and fit on the combined matrix
6. Store the index and corresponding metadata (text, rating, categories,
   hidden, is_informative) in memory

### Lookup

```python
def knn_lookup(embedding: np.ndarray, k: int = 5) -> dict:
```

**Returns:**
```python
{
    "neighbors": [
        {
            "text": str,
            "rating": int,
            "categories": list[str],
            "hidden": bool,
            "is_informative": bool,
            "similarity": float,        # 1 - cosine_distance
        },
        # ... k items
    ],
    "confidence": float,      # 0.0 or 1.0 (see below)
    "consensus": dict | None, # populated only when confidence=1.0
    "best_similarity": float, # similarity of nearest neighbor
}
```

### Confidence Calculation

`confidence = 1.0` **only when all four conditions hold:**

```python
1. neighbors[0]["similarity"] >= 0.95
   # nearest neighbor is close enough

2. len({n["hidden"] for n in neighbors}) == 1
   # all k neighbors agree on hidden

3. len({n["is_informative"] for n in neighbors}) == 1
   # all k neighbors agree on is_informative

4. len({frozenset(n["categories"]) for n in neighbors}) == 1
   # all k neighbors have an identical categories set
```

If any condition fails → `confidence = 0.0`.

Binary confidence is an intentional prototype decision: better to fall through
to the LLM than to trust an incomplete consensus.

### Fast Exit

```python
if knn_result["confidence"] == 1.0:
    return {
        **knn_result["consensus"],
        "exit_stage": "knn",
        "exit_reason": "knn_full_consensus",
        "escalate": False,
    }
```

### Few-shot Context Gate

When `confidence = 0.0`, neighbors are conditionally passed to `few_shots.py`:

```python
# in pipeline.py, after knn_lookup
knn_neighbors_for_few_shot = (
    knn_result["neighbors"]
    if knn_result["best_similarity"] > 0.9
    else []   # neighbors too dissimilar — do not include as examples
)
```

This prevents the LLM from being misled by loosely related examples.

---

## Few-shot Formation (`src/few_shots.py`)

Assembles the final list of examples for each LLM call from three sources.

```python
def build_few_shots(
    call: str,                      # "call1" | "call2"
    knn_neighbors: list[dict],      # empty list if best_similarity <= 0.9
    max_total: int = 8,
) -> list[dict]:
```

### Sources and Priority

Examples are added in this order until `max_total` is reached:

1. **Fixed anchors** from `few_shots.json`, `priority=1`
   — always included first

2. **Moderator feedback** from `moderator_feedback.json`, `was_override: true`
   — added after fixed anchors; format adapted to match few_shots structure

3. **KNN neighbors** — top-3 by similarity
   — added last; lowest similarity is dropped first when over budget;
   **only present when `knn_neighbors` is non-empty** (i.e. best_similarity > 0.9)

When over `max_total`: drop in reverse order — KNN with lowest similarity first,
then `priority=2` fixed anchors.

### Mandatory Condition for Call 2

The final set **must contain at least 2 examples with `hidden=False` and
negative tone** (rating ≤ 2 or anger-marker words present).
Without this the LLM will systematically hide criticism.
If such examples are missing, force-add them from fixed anchors even if
`max_total` is exceeded.

### Example Format in the Prompt

**For Call 1:**
```
Example N:
Text: "..."
Rating: 1
→ Categories: ["Account Management and Financial Transactions", "Customer Support and Service"]
```

**For Call 2:**
```
Example N:
Text: "..."
Rating: 1
Categories: ["Trading Terms and Promotions"]
→ Hidden: false
→ Informative: true
  Reason: contains specific facts about fees and order delays
```

---

## LLM Call 1: Categories (`src/llm.py`)

**Purpose:** determine the category list for a review.

### OpenRouter

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)
```

Recommended model: `anthropic/claude-3-haiku` or `openai/gpt-4o-mini`.
Set in `config.py`. Any instruction-following model with JSON output support works.

### System Prompt

```
You are a broker review moderator. Assign one or more categories to the review.

Available categories:
{CATEGORIES_LIST — one category per line}

Rules:
- Assign ALL relevant categories (multi-label is allowed and expected)
- If no specific category applies, use "Other"
- Base your decision on the content, not the rating
- Short generic reviews with no specifics → assign "Other"
- Do NOT invent categories outside the list

Respond ONLY with a valid JSON object, no other text:
{"categories": ["Category1", "Category2"], "confidence": 0.87, "reasoning": "brief explanation in 1-2 sentences"}
```

### User Message

```
{FEW_SHOT_BLOCK — output of few_shots.py}

Now classify this review:
Text: "{text_clean}"
Rating: {rating}
Language: {lang}
```

### Response Parsing

- Extract JSON from the response (find the first `{...}` block)
- If parsing fails: retry once, appending
  `"Respond ONLY with JSON, no explanation outside the JSON object."`
- If the second attempt also fails: return `categories=["Other"], confidence=0.0`
- Filter out any `categories` values not in `CATEGORIES`
- If `categories` is empty after filtering: replace with `["Other"]`
- If `confidence` is absent from JSON: set to `0.5`

### Output

```python
{
    "categories": list[str],
    "confidence": float,       # 0.0 – 1.0
    "reasoning": str,
    "raw_response": str,       # full model response for debugging
    "retry_used": bool,
}
```

---

## LLM Call 2: Moderation (`src/llm.py`)

**Purpose:** determine `hidden` and `is_informative` using categories from Call 1 as context.

### System Prompt

```
You are a broker review moderator. Decide whether the review should be hidden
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

NOT informative: generic praise/criticism, one-word reviews, vague impressions.

Respond ONLY with a valid JSON object, no other text:
{"hidden": false, "is_informative": true, "hidden_confidence": 0.91, "informative_confidence": 0.78, "reasoning": "brief explanation"}
```

### User Message

```
{FEW_SHOT_BLOCK — output of few_shots.py for call2}

Now classify this review:
Text: "{text_clean}"
Rating: {rating}
Language: {lang}
Categories already assigned: {categories from Call 1}
```

`Categories already assigned` is passed explicitly. The LLM must see what type
of review this is before deciding on hiding.

### Response Parsing

Same as Call 1. On parse failure — **conservative fallback**:
`hidden=False, is_informative=False, hidden_confidence=0.0, informative_confidence=0.0`.
Conservative default: better to leave something visible than to wrongly hide it.

### Output

```python
{
    "hidden": bool,
    "is_informative": bool,
    "hidden_confidence": float,
    "informative_confidence": float,
    "reasoning": str,
    "raw_response": str,
    "retry_used": bool,
}
```

---

## Confidence Router (`src/router.py`)

Accepts Call 1 and Call 2 results, returns the final decision and routing action.

```python
def route(call1_result: dict, call2_result: dict) -> dict:
```

### Logic

```python
min_confidence = min(
    call1_result["confidence"],
    call2_result["hidden_confidence"],
    call2_result["informative_confidence"],
)

if min_confidence >= CONFIDENCE_AUTO:       # default: 0.75
    action = "auto"

elif min_confidence >= CONFIDENCE_FLAG:     # default: 0.50
    action = "auto_with_flag"
    # auto decision, but print a warning to the console

else:
    action = "escalate"
    # print as "requires manual review"
```

`CONFIDENCE_AUTO` and `CONFIDENCE_FLAG` are defined in `config.py`.
Fixed values in the prototype; calibrated against live data in production.

### Output

```python
{
    "categories": list[str],              # from Call 1
    "hidden": bool,                       # from Call 2
    "is_informative": bool,               # from Call 2
    "action": str,                        # "auto" | "auto_with_flag" | "escalate"
    "min_confidence": float,
    "call1_confidence": float,
    "call2_hidden_confidence": float,
    "call2_informative_confidence": float,
    "exit_stage": str,                    # "rules" | "knn" | "llm"
    "exit_reason": str,                   # detailed reason
}
```

---

## Pipeline (`src/pipeline.py`)

Orchestrates all stages. Contains no business logic — only calls modules in order.

```
process_review(review: dict) -> dict:

  1. preprocessing(review)
     if preprocessing["empty"] → rules.py will handle it in the next step

  2. rules.py(preprocessing_result, review["rating"])
     if result is not None → return result  (exit_stage="rules")

  3. knn.py(embedding, k=5)
     if knn_result["confidence"] == 1.0 → return consensus  (exit_stage="knn")

     determine knn_neighbors_for_few_shot:
       if knn_result["best_similarity"] > 0.9 → use top-3 neighbors
       else → empty list (neighbors too dissimilar)

  4. few_shots.py("call1", knn_neighbors_for_few_shot)
  5. llm.py call1(text_clean, rating, lang, few_shots_call1)

  6. few_shots.py("call2", knn_neighbors_for_few_shot)   # same neighbors
  7. llm.py call2(text_clean, rating, lang, call1_categories, few_shots_call2)

  8. router.py(call1_result, call2_result)
     → return final_result  (exit_stage="llm")
```

Every step is wrapped in try/except. An LLM failure does not stop the pipeline —
the step returns `confidence=0.0`, which the router will route to `escalate`.

All steps are logged to stdout with an INFO tag and timestamp.

---

## Console UI (`main.py`)

Sole entry point. Run with: `python main.py`

### Initialisation

```
[INIT] Loading dataset...         300 reviews loaded
[INIT] Loading embedding model... paraphrase-multilingual-MiniLM-L12-v2
[INIT] Building KNN index...      loading reviews_with_embeddings.parquet
[INIT] Building KNN index...      12 419 rows indexed (after label filter)
[INIT] Appending feedback...      3 moderator overrides added
[INIT] Loading few-shots...       8 call1 anchors, 6 call2 anchors, 2 feedback examples
[INIT] Ready. Press Enter to start.
```

### Main Loop

Iterate over reviews from the dataset in order (index 0, 1, 2, …).

```
[3/300] ─────────────────────────────────────────────────
Text:   "I tried to withdraw my funds for 3 days and support..."
Rating: ⭐ (1)  |  Locale: en  |  Length: 87 chars

Press Enter to process...  (Ctrl+C to quit)
```

After Enter — run `pipeline.process_review()` and print the result:

```
  ▸ rules       no match
  ▸ knn         confidence=0.0  best_sim=0.81  (below 0.9 — neighbors excluded from few-shot)
  ▸ llm_call1   ["Account Management and Financial Transactions", "Customer Support and Service"]  conf=0.87
  ▸ llm_call2   hidden=False  is_informative=True  conf=0.82/0.79

  ┌──────────────────────────────────────────────┐
  │ RESULT                                       │
  │ categories:     Account Mgmt, Customer Supp  │
  │ hidden:         No                           │
  │ is_informative: Yes                          │
  │ action:         AUTO  (min_conf=0.79)        │
  │ exit_stage:     llm                          │
  └──────────────────────────────────────────────┘

  Ground truth: hidden=false  is_informative=true
  Match:  ✓ hidden  ✓ is_informative  ~ categories (partial)

Press Enter for next...
```

Match symbols:
- `✓` exact match
- `✗` mismatch
- `~` partial match (for categories: intersection > 0 but not identical)
- `?` ground truth unavailable (blank field in dataset)

For `action = "escalate"`:

```
  ⚠  ESCALATE (min_conf=0.43)
     Reason: low confidence on hidden (0.43)
     [Would send to Slack in production]
```

For `escalate=True` from rules (hard violation):

```
  ⚠  AUTO-HIDDEN via rules — requires confirmation
     exit_reason: hard_violation
```

For `knn_result["best_similarity"] > 0.9` (neighbors used in few-shot):

```
  ▸ knn         confidence=0.0  best_sim=0.93  (neighbors included in few-shot)
```

### Ctrl+C — Session Summary

```
═══════════════════════════════════════════
Session summary: 12 reviews processed
─────────────────────────────────────────
Exit stages:
  rules  ████████░░░░░░░░░  4  (33%)
  knn    ██░░░░░░░░░░░░░░░  1  (8%)
  llm    ███████████░░░░░░  7  (58%)

Actions:
  auto            8  (67%)
  auto_with_flag  3  (25%)
  escalate        1  (8%)

KNN few-shot used: 4/7 LLM calls (best_sim > 0.9)
Avg min_confidence: 0.74
─────────────────────────────────────────
Accuracy vs ground truth (where available):
  hidden:         9/10  (90%)
  is_informative: 7/10  (70%)
  categories:     exact=4/10  partial=4/10  miss=2/10
═══════════════════════════════════════════
```

### LLM Error Handling

```
  ⚠ LLM error: Connection timeout (attempt 1/2)
  Retrying...
  ⚠ LLM error: Connection timeout (attempt 2/2)

  [R]etry  /  [S]kip (escalate)  /  [Q]uit: _
```

`S` — mark as escalate and move to the next review.

---

## Config (`config.py`)

```python
import os
from dotenv import load_dotenv

load_dotenv()

# OpenRouter
OPENROUTER_API_KEY  = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL           = os.getenv("LLM_MODEL", "anthropic/claude-3-haiku")

# Embedding (must match the model used to generate the parquet embeddings)
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# KNN
KNN_K                          = 5
KNN_FAST_EXIT_THRESHOLD        = 0.95   # min similarity for confidence=1.0
KNN_FEW_SHOT_SIMILARITY_CUTOFF = 0.9    # min best_sim to include neighbors in few-shot
KNN_FEW_SHOT_TOP_N             = 3      # how many neighbors go into the prompt

# Few-shot
FEW_SHOT_MAX_TOTAL             = 8      # max examples per prompt

# Confidence router
CONFIDENCE_AUTO                = 0.75   # >= auto
CONFIDENCE_FLAG                = 0.50   # >= auto_with_flag, else escalate

# Paths
DATA_DIR        = "data"
DATASET_PATH    = f"{DATA_DIR}/test_dataset.csv"
EMBEDDINGS_PATH = f"{DATA_DIR}/reviews_with_embeddings.parquet"
FEW_SHOTS_PATH  = f"{DATA_DIR}/few_shots.json"
FEEDBACK_PATH   = f"{DATA_DIR}/moderator_feedback.json"
```

---

## Pipfile

```toml
[[source]]
url = "https://pypi.org/simple"
verify_ssl = true
name = "pypi"

[packages]
sentence-transformers = "*"
scikit-learn = "*"
numpy = "*"
pandas = "*"
pyarrow = "*"
langdetect = "*"
openai = "*"
python-dotenv = "*"

[dev-packages]

[requires]
python_version = "3.11"
```

Install: `pipenv install`
Run: `pipenv run python main.py`

---

## `.env`

```
OPENROUTER_API_KEY=sk-or-...
LLM_MODEL=anthropic/claude-3-haiku
```
