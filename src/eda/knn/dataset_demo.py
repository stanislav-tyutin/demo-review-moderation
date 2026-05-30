import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path("data/processed/reviews_with_embeddings.parquet")
N_NEAREST = 10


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


def show_review(label: str, row: pd.Series, sim: float | None = None):
    sim_str = f"  sim={sim:.4f}" if sim is not None else ""
    cats = sorted(list(row["categories"])[:3])
    cats_str = f'  cats={",".join(cats)}' if cats else ""
    inf = row["is_informative"]
    text = str(row["text"])[:120]
    print(f"  [{row['id']}] r={row['rating']} l={row['locale']}{sim_str}  inf={inf}{cats_str}")
    print(f"    {text}")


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
        idxs = idxs[self_mask][:N_NEAREST]
        sims = sims[self_mask][:N_NEAREST]

        print("Picked:")
        show_review("pick", row)
        print("\nNearest (confident > 0.9):")
        filtered = [(sim, ni) for sim, ni in zip(sims, idxs) if sim > 0.9]
        if filtered:
            for sim, ni in filtered:
                show_review("nbr", df.iloc[ni], sim)
        else:
            print("  (none above 0.9)")
        print()

        try:
            input("Press Enter...")
        except KeyboardInterrupt:
            print("\nExiting.")
            sys.exit(0)


if __name__ == "__main__":
    main()