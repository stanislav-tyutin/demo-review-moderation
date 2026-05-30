import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path("data/processed/reviews_with_embeddings.parquet")
N_NEAREST = 10
CONFIDENCE = 0.9


def load_data(path: Path) -> tuple[np.ndarray, pd.DataFrame]:
    df = pd.read_parquet(path)
    vectors = np.stack(df["vector"].values).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    vectors /= norms
    return vectors, df


def pick_random(df: pd.DataFrame) -> tuple[int, pd.Series]:
    idx = np.random.randint(0, len(df))
    return idx, df.iloc[idx]


def nearest(vectors: np.ndarray, query_vec: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    sims = vectors @ query_vec
    top = np.argpartition(sims, -n - 1)[-n - 1 :]
    top = top[np.argsort(sims[top])][::-1]
    return sims[top], top


def predict(neighbors: pd.DataFrame, sims: np.ndarray) -> tuple[bool | None, list[str]]:
    if len(neighbors) == 0:
        return None, []

    exact = sims >= 1.0
    if exact.any():
        row = neighbors.iloc[exact.argmax()]
        return row["is_informative"], sorted(list(row["categories"])[:3])

    inf_vals = neighbors["is_informative"].unique()
    is_informative = inf_vals[0] if len(inf_vals) == 1 else None

    all_cats = [c for cats in neighbors["categories"] for c in cats]
    top3 = sorted([cat for cat, _ in Counter(all_cats).most_common(3)])
    return is_informative, top3


def main():
    print(f"Loading {DATA_PATH}...", end=" ", flush=True)
    vectors, df = load_data(DATA_PATH)
    print(f"{len(df)} reviews, {vectors.shape[1]}D vectors")

    print("Press Enter for a random sample, Ctrl+C to exit.\n")
    while True:
        try:
            idx, row = pick_random(df)
        except KeyboardInterrupt:
            print("\nExiting.")
            sys.exit(0)

        query_vec = vectors[idx]
        sims, idxs = nearest(vectors, query_vec, N_NEAREST + 1)

        self_mask = idxs != idx
        idxs = idxs[self_mask]
        sims = sims[self_mask]

        confident = sims > CONFIDENCE
        nbrs = df.iloc[idxs[confident]]
        nbr_sims = sims[confident]

        pred_inf, pred_cats = predict(nbrs, nbr_sims)

        pred_inf_str = str(pred_inf) if pred_inf is not None else "?"
        pred_cats_str = ",".join(pred_cats) if pred_cats else "?"

        actual_inf = row["is_informative"]
        actual_cats = ",".join(sorted(list(row["categories"])[:3]))

        text = str(row["text"])[:200]

        print(f"Picked text:\n  {text}")
        print(f"Actual:     inf={actual_inf}  cats={actual_cats}")
        print(f"Calculated: inf={pred_inf_str}  cats={pred_cats_str}")
        print(f"Neighbors:  {len(nbrs)} (confident > {CONFIDENCE})")
        print()

        try:
            input("Press Enter...")
        except KeyboardInterrupt:
            print("\nExiting.")
            sys.exit(0)


if __name__ == "__main__":
    main()
