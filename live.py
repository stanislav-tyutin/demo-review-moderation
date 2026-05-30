import signal
import sys

from src.pipeline import Pipeline


def fmt_num(val, decimals=2):
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def print_result(result: dict):
    stage = result.get("exit_stage", "?")
    print(f"  \u25b8 preprocessing  {'empty' if stage == 'preprocessing' else 'ok'}")

    if stage == "rules":
        print(f"  \u25b8 rules       exit_reason={result.get('exit_reason')}  escalate={result.get('escalate')}")
    elif stage == "knn":
        best_sim_val = result.get("knn_best_similarity", "?")
        print(f"  \u25b8 knn         confidence=1.0  best_sim={fmt_num(best_sim_val, 3)}  (full consensus)")
    else:
        best_sim = result.get("knn_best_similarity", 0)
        used = result.get("knn_neighbors_used", False)
        extra = " (neighbors included in few-shot)" if used else " (below 0.9 \u2014 neighbors excluded from few-shot)"
        print(f"  \u25b8 knn         confidence=0.0  best_sim={fmt_num(best_sim, 3)}{extra}")
        print(f"  \u25b8 llm_call1   {result.get('categories', [])}  conf={fmt_num(result.get('call1_confidence', '?'))}")
        prob_hide = result.get('probability_hide')
        prob_inf = result.get('probability_informative')
        ph_str = fmt_num(prob_hide) if prob_hide is not None else '?'
        pi_str = fmt_num(prob_inf) if prob_inf is not None else '?'
        print(f"  \u25b8 llm_call2   hidden={result.get('hidden')}  is_informative={result.get('is_informative')}  p_hide={ph_str}  p_inf={pi_str}")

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
    print(f"  \u2502 exit_stage: {result.get('exit_stage', '?'):<36s} \u2502")
    print(f"  \u2514{'─' * 50}\u2518")

    if result.get("action") == "escalate":
        print(f"\n  \u26a0  ESCALATE (min_conf={fmt_num(result.get('min_confidence', 0))})")
        print(f"     Reason: low confidence")
        print(f"     [Would send to Slack in production]")

    if result.get("escalate") and result.get("exit_stage") == "rules":
        print(f"\n  \u26a0  AUTO-HIDDEN via rules — requires confirmation")
        print(f"     exit_reason: {result.get('exit_reason')}")


def main():
    pipeline = Pipeline()

    def on_ctrl_c(sig, frame):
        print("\nExiting.")
        sys.exit(0)

    signal.signal(signal.SIGINT, on_ctrl_c)

    while True:
        try:
            rating_str = input("Rating (1-5): ").strip()
            if not rating_str:
                continue
            try:
                rating = int(rating_str)
            except ValueError:
                print("Rating must be a number between 1 and 5")
                continue
            if rating < 1 or rating > 5:
                print("Rating must be between 1 and 5")
                continue

            text = input("Review text: ").strip()
            if not text:
                print("Text cannot be empty")
                continue
        except EOFError:
            print("\nExiting.")
            break

        print()
        result = pipeline.process_review({"text": text, "rating": rating, "locale": "en"})
        print_result(result)
        print()


if __name__ == "__main__":
    main()