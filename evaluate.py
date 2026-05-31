import json
import signal
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from src.pipeline import Pipeline


CATEGORY_NORM = {
    "security": "Trust, Security, and Regulation",
    "trust": "Trust, Security, and Regulation",
    "and regulation": "Trust, Security, and Regulation",
    "trust, security, and regulation": "Trust, Security, and Regulation",
    "platform usability": "Platform Usability",
    "technical performance and reliability": "Technical Performance and Reliability",
    "trading features and tools": "Trading Features and Tools",
    "customer support and service": "Customer Support and Service",
    "trading terms and promotions": "Trading Terms and Promotions",
    "asset and product offerings": "Asset and Product Offerings",
    "account management and financial transactions": "Account Management and Financial Transactions",
    "educational resources and beginner support": "Educational Resources and Beginner Support",
    "mobile trading": "Mobile Trading",
    "community and engagement": "Community and Engagement",
}


def normalize_categories(cats: list[str]) -> list[str]:
    normalized = []
    for c in cats:
        key = c.lower()
        normalized.append(CATEGORY_NORM.get(key, c))
    return sorted(set(normalized))


def count_cat_matches(pred: list[str], gt: list[str]) -> tuple[int, int, int]:
    p_set = set(pred)
    g_set = set(gt)
    if not g_set:
        return 0, 0, 0
    overlap = len(p_set & g_set)
    if p_set == g_set and overlap == len(g_set):
        return overlap, len(g_set), 1   # exact
    elif overlap > 0:
        return overlap, len(g_set), 0   # partial
    else:
        return 0, len(g_set), 0         # miss


def per_category_metrics(all_preds, all_gts, all_categories):
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    for pred, gt in zip(all_preds, all_gts):
        p_set = set(pred)
        g_set = set(gt)
        for cat in all_categories:
            if cat in p_set and cat in g_set:
                tp[cat] += 1
            elif cat in p_set:
                fp[cat] += 1
            elif cat in g_set:
                fn[cat] += 1

    metrics = {}
    for cat in sorted(all_categories):
        prec = tp[cat] / (tp[cat] + fp[cat]) if (tp[cat] + fp[cat]) > 0 else 0.0
        rec = tp[cat] / (tp[cat] + fn[cat]) if (tp[cat] + fn[cat]) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        metrics[cat] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp[cat],
            "fp": fp[cat],
            "fn": fn[cat],
        }
    return metrics


def print_table(headers: list[str], rows: list[list[str]], col_widths: list[int] | None = None):
    if col_widths is None:
        col_widths = [max(len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    fmt = "  ".join(f"{{:<{w}}}" for w in col_widths)
    print(fmt.format(*headers))
    print("  ".join("-" * w for w in col_widths))
    for row in rows:
        print(fmt.format(*[str(v) for v in row]))


def main():
    df = pd.read_parquet(config.EMBEDDINGS_PATH)
    print(f"Loaded {len(df)} reviews")

    rng = np.random.default_rng(42)
    all_indices = np.arange(len(df))
    test_indices = rng.choice(all_indices, size=200, replace=False)
    test_mask = np.zeros(len(df), dtype=bool)
    test_mask[test_indices] = True

    train_df = df[~test_mask].copy()
    test_df = df[test_mask].copy()
    print(f"Train: {len(train_df)}  Test: {len(test_df)}")

    pipeline = Pipeline(knn_df=train_df)

    results = []
    total = len(test_df)
    exit_stages = defaultdict(int)
    actions = defaultdict(int)
    confidences = []
    knn_sims = []
    knn_used_count = 0
    llm_count = 0
    llm_parse_failures = 0
    call1_confs = []
    prob_infs = []
    correct_inf = 0
    checked_inf = 0
    cat_exact = 0
    cat_partial = 0
    cat_miss = 0
    cat_total = 0
    all_pred_cats = []
    all_gt_cats = []

    def on_interrupt(sig, frame):
        print("\n\nInterrupted — printing partial results...\n")
        print_final_report()
        sys.exit(0)

    signal.signal(signal.SIGINT, on_interrupt)

    for _, row in tqdm(test_df.iterrows(), total=total, desc="Evaluating"):
        review = {
            "id": int(row["id"]),
            "text": str(row["text"]),
            "rating": int(row["rating"]),
            "locale": str(row.get("locale", "en")),
        }
        gt_cats = normalize_categories(row["categories"].tolist())
        gt_inf = bool(row["is_informative"])

        result = pipeline.process_review(review)

        pred_cats_norm = normalize_categories(result.get("categories", []))
        pred_inf = result.get("is_informative", False)
        stage = result.get("exit_stage", "?")
        action = result.get("action", "?")
        min_conf = result.get("min_confidence", 0.0)
        knn_sim = result.get("knn_best_similarity", 0.0)
        knn_used = result.get("knn_neighbors_used", False)

        exit_stages[stage] += 1
        actions[action] += 1
        confidences.append(float(min_conf))
        knn_sims.append(float(knn_sim) if isinstance(knn_sim, (int, float)) else 0.0)
        if knn_used:
            knn_used_count += 1
        if stage == "llm":
            llm_count += 1
            c1c = result.get("call1_hidden_confidence")
            if isinstance(c1c, (int, float)):
                call1_confs.append(float(c1c))
            pi = result.get("probability_informative")
            if isinstance(pi, (int, float)):
                prob_infs.append(float(pi))
            c2c = result.get("call2_categories_confidence")
            if c2c is not None and float(c2c) == 0.0:
                llm_parse_failures += 1

        checked_inf += 1
        if pred_inf == gt_inf and gt_inf is not None:
            correct_inf += 1

        overlap, gt_len, is_exact = count_cat_matches(pred_cats_norm, gt_cats)
        if gt_len > 0:
            cat_total += 1
            if is_exact:
                cat_exact += 1
            elif overlap > 0:
                cat_partial += 1
            else:
                cat_miss += 1

        all_pred_cats.append(pred_cats_norm)
        all_gt_cats.append(gt_cats)

        results.append({
            "id": review["id"],
            "text": review["text"][:200],
            "rating": review["rating"],
            "pred_is_informative": pred_inf,
            "gt_is_informative": gt_inf,
            "pred_categories": pred_cats_norm,
            "gt_categories": gt_cats,
            "categories_match": "exact" if is_exact else ("partial" if overlap > 0 else "miss") if gt_len > 0 else "no_gt",
            "exit_stage": stage,
            "action": action,
            "min_confidence": min_conf,
            "knn_best_similarity": knn_sim,
            "knn_neighbors_used": knn_used,
        })

    def print_final_report():
        print(f"\n{'=' * 70}")
        print(f"EVALUATION REPORT — {total} test reviews")
        print(f"{'=' * 70}")

        print(f"\n{' ACCURACY METRICS '.center(70, '-')}")
        print_table(
            ["Metric", "Correct", "Total", "Accuracy"],
            [
                ["is_informative", str(correct_inf), str(checked_inf),
                 f"{correct_inf / max(checked_inf, 1) * 100:.1f}%"],
            ],
        )

        print(f"\n{' CATEGORY MATCH '.center(70, '-')}")
        print_table(
            ["Type", "Count", "%"],
            [
                ["Exact match", str(cat_exact), f"{cat_exact / max(cat_total, 1) * 100:.1f}%"],
                ["Partial match", str(cat_partial), f"{cat_partial / max(cat_total, 1) * 100:.1f}%"],
                ["Miss", str(cat_miss), f"{cat_miss / max(cat_total, 1) * 100:.1f}%"],
            ],
        )
        subset_acc = cat_exact / max(cat_total, 1)
        print(f"\n  Subset accuracy (exact / total with gt): {subset_acc:.4f}")

        cat_metrics = per_category_metrics(all_pred_cats, all_gt_cats, config.CATEGORIES)
        print(f"\n{' PER-CATEGORY METRICS '.center(70, '-')}")
        print(f"  {'Category':<44s}  {'Prec':>6s}  {'Rec':>6s}  {'F1':>6s}  {'TP':>5s}  {'FP':>5s}  {'FN':>5s}")
        print(f"  {'-' * 44}  {'-' * 6}  {'-' * 6}  {'-' * 6}  {'-' * 5}  {'-' * 5}  {'-' * 5}")
        for cat in config.CATEGORIES:
            m = cat_metrics.get(cat, {})
            if m:
                print(f"  {cat:<44s}  {m['precision']:>6.3f}  {m['recall']:>6.3f}  {m['f1']:>6.3f}  {m['tp']:>5d}  {m['fp']:>5d}  {m['fn']:>5d}")

        macro_prec = np.mean([m["precision"] for m in cat_metrics.values()])
        macro_rec = np.mean([m["recall"] for m in cat_metrics.values()])
        macro_f1 = np.mean([m["f1"] for m in cat_metrics.values()])
        tp_total = sum(m["tp"] for m in cat_metrics.values())
        fp_total = sum(m["fp"] for m in cat_metrics.values())
        fn_total = sum(m["fn"] for m in cat_metrics.values())
        micro_prec = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
        micro_rec = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
        micro_f1 = 2 * micro_prec * micro_rec / (micro_prec + micro_rec) if (micro_prec + micro_rec) > 0 else 0.0
        print(f"  {'-' * 44}  {'-' * 6}  {'-' * 6}  {'-' * 6}  {'-' * 5}  {'-' * 5}  {'-' * 5}")
        print(f"  {'MACRO avg':<44s}  {macro_prec:>6.3f}  {macro_rec:>6.3f}  {macro_f1:>6.3f}")
        print(f"  {'MICRO avg':<44s}  {micro_prec:>6.3f}  {micro_rec:>6.3f}  {micro_f1:>6.3f}")

        print(f"\n{' PIPELINE STATISTICS '.center(70, '-')}")

        print(f"\n  Exit stage distribution:")
        bar_width = 30
        for stage in ["rules", "knn", "llm", "preprocessing"]:
            count = exit_stages.get(stage, 0)
            pct = count / max(total, 1) * 100
            filled = int(bar_width * count / max(total, 1))
            bar = "\u2588" * filled + "\u2591" * (bar_width - filled)
            print(f"    {stage:<14s} {bar}  {count:>3d}  ({pct:>5.1f}%)")

        print(f"\n  Action distribution:")
        for action in ["auto", "auto_with_flag", "escalate"]:
            count = actions.get(action, 0)
            pct = count / max(total, 1) * 100
            print(f"    {action:<16s} {count:>3d}  ({pct:>5.1f}%)")

        if confidences:
            arr = np.array(confidences)
            print(f"\n  min_confidence:  avg={arr.mean():.3f}  median={np.median(arr):.3f}  "
                  f"min={arr.min():.3f}  max={arr.max():.3f}  std={arr.std():.3f}")

        if knn_sims:
            arr = np.array(knn_sims)
            print(f"  knn_best_similarity: avg={arr.mean():.3f}  median={np.median(arr):.3f}  "
                  f"min={arr.min():.3f}  max={arr.max():.3f}")
            print(f"  knn_neighbors_used in few-shot: {knn_used_count}/{llm_count} LLM calls")

        if call1_confs:
            arr = np.array(call1_confs)
            print(f"\n  LLM call1 hidden confidence: avg={arr.mean():.3f}  median={np.median(arr):.3f}  "
                  f"min={arr.min():.3f}  max={arr.max():.3f}")
        if prob_infs:
            arr = np.array(prob_infs)
            print(f"  LLM call2 prob_informative: avg={arr.mean():.3f}  median={np.median(arr):.3f}  "
                  f"min={arr.min():.3f}  max={arr.max():.3f}")

        print(f"  LLM parse failures: {llm_parse_failures}/{llm_count}" if llm_count > 0 else "  No LLM calls")

        print(f"\n{'=' * 70}")

        out_path = f"{config.DATA_DIR}/processed/evaluation_results.json"
        out_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config": {
                "n_test": total,
                "n_train": len(train_df),
                "random_seed": 42,
                "model": config.LLM_MODEL,
            },
            "summary": {
                "is_informative_accuracy": round(correct_inf / max(checked_inf, 1), 4),
                "categories_exact": cat_exact,
                "categories_partial": cat_partial,
                "categories_miss": cat_miss,
                "categories_total": cat_total,
                "subset_accuracy": round(subset_acc, 4),
                "per_category": cat_metrics,
                "macro_precision": round(macro_prec, 4),
                "macro_recall": round(macro_rec, 4),
                "macro_f1": round(macro_f1, 4),
                "micro_precision": round(micro_prec, 4),
                "micro_recall": round(micro_rec, 4),
                "micro_f1": round(micro_f1, 4),
                "exit_stages": dict(exit_stages),
                "actions": dict(actions),
                "min_confidence_avg": round(np.mean(confidences), 4) if confidences else None,
                "knn_best_similarity_avg": round(np.mean(knn_sims), 4) if knn_sims else None,
                "knn_used_rate": f"{knn_used_count}/{llm_count}" if llm_count > 0 else "N/A",
                "llm_count": llm_count,
                "llm_parse_failures": llm_parse_failures,
            },
            "results": results,
        }
        with open(out_path, "w") as f:
            json.dump(out_data, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {out_path}")

    print_final_report()


if __name__ == "__main__":
    main()