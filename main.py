import csv
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import config
from src.pipeline import Pipeline


def stars(n: int) -> str:
    return "\u2b50" if n == 1 else "\u2605" * n


def match_symbol(label: str, gt: str | None | list) -> str:
    if label == "categories":
        if gt is None:
            return "?"
        if isinstance(gt, str):
            return "?"
        if not isinstance(gt, list) or len(gt) == 0:
            return "?"
        return None
    if gt is None or (isinstance(gt, float) and gt != gt):
        return "?"
    return None


def compare_categories(pred: list[str], gt: list[str]) -> tuple[str, int, int]:
    if not isinstance(gt, list):
        return "?", 0, 0
    p_set = set(pred)
    g_set = set(gt)
    if not g_set:
        return "?", 0, 0
    if p_set == g_set:
        return "\u2713", len(p_set), len(g_set)
    if p_set & g_set:
        return "~", len(p_set & g_set), len(g_set)
    return "\u2717", 0, len(g_set)


def compare_bool(pred: bool, gt) -> str:
    if gt is None or (isinstance(gt, float) and gt != gt):
        return "?"
    gt_bool = bool(gt)
    return "\u2713" if pred == gt_bool else "\u2717"


class Session:
    def __init__(self):
        self.total = 0
        self.exit_stages = {}
        self.actions = {}
        self.knn_used = 0
        self.llm_calls = 0
        self.confidences = []
        self.correct_hidden = 0
        self.correct_informative = 0
        self.checked_hidden = 0
        self.checked_informative = 0
        self.cat_exact = 0
        self.cat_partial = 0
        self.cat_miss = 0
        self.cat_total = 0

    def update(self, result: dict, ground_truth: dict):
        self.total += 1
        self.exit_stages[result.get("exit_stage", "?")] = self.exit_stages.get(result.get("exit_stage", "?"), 0) + 1
        self.actions[result.get("action", "?")] = self.actions.get(result.get("action", "?"), 0) + 1

        if result.get("knn_neighbors_used") and result.get("exit_stage") == "llm":
            self.knn_used += 1
            self.llm_calls += 1
        elif result.get("exit_stage") == "llm":
            self.llm_calls += 1

        min_conf = result.get("min_confidence", 0.0)
        if isinstance(min_conf, (int, float)):
            self.confidences.append(float(min_conf))

        g_hidden = ground_truth.get("hidden")
        s_hidden = compare_bool(result.get("hidden", False), g_hidden)
        if s_hidden != "?":
            self.checked_hidden += 1
            if s_hidden == "\u2713":
                self.correct_hidden += 1

        g_inf = ground_truth.get("is_informative")
        s_inf = compare_bool(result.get("is_informative", False), g_inf)
        if s_inf != "?":
            self.checked_informative += 1
            if s_inf == "\u2713":
                self.correct_informative += 1

        g_cats = ground_truth.get("categories")
        if isinstance(g_cats, list) and len(g_cats) > 0:
            self.cat_total += 1
            s_cat, _, _ = compare_categories(result.get("categories", []), g_cats)
            if s_cat == "\u2713":
                self.cat_exact += 1
            elif s_cat == "~":
                self.cat_partial += 1
            else:
                self.cat_miss += 1


def print_summary(session: Session):
    print(f"\n{'═' * 60}")
    print(f"Session summary: {session.total} reviews processed")
    print(f"{'─' * 60}")
    print("Exit stages:")
    bar_width = 20
    for stage in ["rules", "knn", "llm"]:
        count = session.exit_stages.get(stage, 0)
        pct = count / max(session.total, 1) * 100
        filled = int(bar_width * count / max(session.total, 1))
        bar = "\u2588" * filled + "\u2591" * (bar_width - filled)
        print(f"  {stage:7s} {bar}  {count}  ({pct:.0f}%)")

    print(f"\nActions:")
    for action in ["auto", "auto_with_flag", "escalate"]:
        count = session.actions.get(action, 0)
        pct = count / max(session.total, 1) * 100
        print(f"  {action:16s} {count}  ({pct:.0f}%)")

    print(f"\nKNN few-shot used: {session.knn_used}/{max(session.llm_calls, 1)} LLM calls (best_sim > 0.9)")
    if session.confidences:
        print(f"Avg min_confidence: {sum(session.confidences) / len(session.confidences):.2f}")
    print(f"{'─' * 60}")
    print("Accuracy vs ground truth (where available):")
    print(f"  hidden:         {session.correct_hidden}/{session.checked_hidden}  ({session.correct_hidden / max(session.checked_hidden, 1) * 100:.0f}%)")
    print(f"  is_informative: {session.correct_informative}/{session.checked_informative}  ({session.correct_informative / max(session.checked_informative, 1) * 100:.0f}%)")
    print(f"  categories:     exact={session.cat_exact}/{session.cat_total}  partial={session.cat_partial}/{session.cat_total}  miss={session.cat_miss}/{session.cat_total}")
    print(f"{'═' * 60}")


def parse_categories(val) -> list[str] | None:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        import json
        try:
            return json.loads(val)
        except (json.JSONDecodeError, ValueError):
            if val.strip() == "":
                return []
            return [val.strip()]
    return None


def main():
    dataset_path = Path(config.DATASET_PATH)
    if not dataset_path.exists():
        print(f"[ERROR] Dataset not found: {dataset_path}")
        sys.exit(1)

    df = pd.read_csv(dataset_path)
    reviews = []
    for _, row in df.iterrows():
        reviews.append({
            "id": int(row.get("id", 0)),
            "text": str(row.get("text", "")),
            "rating": int(row.get("rating", 1)),
            "locale": str(row.get("locale", "en")),
            "user_id": int(row.get("user_id", 0)),
            "hidden": row.get("hidden"),
            "is_informative": row.get("is_informative"),
            "categories": parse_categories(row.get("categories")),
        })

    print(f"[INIT] Loading dataset...         {len(reviews)} reviews loaded")

    pipeline = Pipeline()

    session = Session()

    def on_ctrl_c(sig, frame):
        print_summary(session)
        sys.exit(0)

    signal.signal(signal.SIGINT, on_ctrl_c)

    print("[INIT] Ready. Press Enter to start.")
    input()

    for i, review in enumerate(reviews):
        print(f"\n[{i + 1}/{len(reviews)}] {'─' * 60}")
        text_preview = review["text"][:120] + ("..." if len(review["text"]) > 120 else "")
        print(f"Text:   \"{text_preview}\"")
        print(f"Rating: {stars(review['rating'])} ({review['rating']})  |  Locale: {review['locale']}  |  Length: {len(review['text'])} chars")
        print()

        try:
            cmd = input("Press Enter to process...  (Ctrl+C to quit) ")
        except EOFError:
            print_summary(session)
            return

        result = pipeline.process_review(review)

        print(f"  \u25b8 preprocessing  {'empty' if result.get('exit_stage') == 'preprocessing' else 'ok'}")

        is_knn_exit = result.get("exit_stage") == "knn"
        if is_knn_exit:
            best_sim_val = result.get('knn_best_similarity', '?')
            best_sim_str = f"{best_sim_val:.3f}" if isinstance(best_sim_val, float) else str(best_sim_val)
            print(f"  \u25b8 knn         confidence=1.0  best_sim={best_sim_str}  (full consensus)")
        else:
            best_sim = result.get("knn_best_similarity", 0)
            used = result.get("knn_neighbors_used", False)
            extra = " (neighbors included in few-shot)" if used else " (below 0.9 — neighbors excluded from few-shot)"
            print(f"  \u25b8 knn         confidence=0.0  best_sim={best_sim:.3f}{extra}")

        if result.get("exit_stage") == "rules":
            print(f"  \u25b8 rules       exit_reason={result.get('exit_reason')}  escalate={result.get('escalate')}")
        elif result.get("exit_stage") == "knn":
            pass
        else:
            hidden = result.get('hidden')
            ph = result.get('probability_hide')
            ph_str = f"{ph:.2f}" if isinstance(ph, float) else str(ph)
            print(f"  \u25b8 llm_call1   hidden={hidden}  p_hide={ph_str}")
            c2_cat_conf = result.get('call2_categories_confidence', '?')
            c2_cat_str = f"{c2_cat_conf:.2f}" if isinstance(c2_cat_conf, float) else str(c2_cat_conf)
            pi = result.get('probability_informative')
            pi_str = f"{pi:.2f}" if isinstance(pi, float) else str(pi)
            print(f"  \u25b8 llm_call2   {result.get('categories', [])}  is_informative={result.get('is_informative')}  cat_conf={c2_cat_str}  p_inf={pi_str}")

        print()
        print(f"  \u250c{'─' * 50}\u2510")
        cats_display = ", ".join(result.get("categories", [])[:3])
        if len(result.get("categories", [])) > 3:
            cats_display += f" +{len(result['categories']) - 3}"
        print(f"  \u2502 {'RESULT':<48s} \u2502")
        print(f"  \u2502 {'categories:':<16s} {cats_display:<31s} \u2502")
        print(f"  \u2502 {'hidden:':<16s} {'Yes' if result.get('hidden') else 'No':<31s} \u2502")
        print(f"  \u2502 {'is_informative:':<16s} {'Yes' if result.get('is_informative') else 'No':<31s} \u2502")
        print(f"  \u2502 {'action:':<16s} {result.get('action', '?').upper():<31s} \u2502")
        print(f"  \u2502 exit_stage: {result.get('exit_stage'):<36s} \u2502")
        print(f"  \u2514{'─' * 50}\u2518")

        gt_cats = review.get("categories")
        if not isinstance(gt_cats, list):
            gt_cats = []
        s_cat, _, _ = compare_categories(result.get("categories", []), gt_cats)
        s_hidden = compare_bool(result.get("hidden", False), review.get("hidden"))
        s_inf = compare_bool(result.get("is_informative", False), review.get("is_informative"))
        print(f"\n  Ground truth: hidden={review.get('hidden')}  is_informative={review.get('is_informative')}")
        print(f"  Match:  {s_hidden} hidden  {s_inf} is_informative  {s_cat} categories")

        if result.get("action") == "escalate":
            mc_val = result.get('min_confidence', 0)
            mc_str = f"{mc_val:.2f}" if isinstance(mc_val, float) else str(mc_val)
            print(f"\n  \u26a0  ESCALATE (min_conf={mc_str})")
            print(f"     Reason: low confidence")
            print(f"     [Would send to Slack in production]")

        if result.get("escalate") and result.get("exit_stage") == "rules":
            print(f"\n  \u26a0  AUTO-HIDDEN via rules — requires confirmation")
            print(f"     exit_reason: {result.get('exit_reason')}")

        session.update(result, {
            "hidden": review.get("hidden"),
            "is_informative": review.get("is_informative"),
            "categories": gt_cats,
        })

    print_summary(session)


if __name__ == "__main__":
    main()