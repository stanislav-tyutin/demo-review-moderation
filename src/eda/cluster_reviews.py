from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

DATA_PATH = Path("data/processed/reviews_with_embeddings.parquet")
PLOT_PATH = Path("data/processed/plots/cluster_map.png")

RUSSIAN_STOP_WORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще",
    "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли",
    "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь",
    "опять", "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей",
    "может", "они", "тут", "где", "есть", "надо", "ней", "для", "мы", "чем",
    "была", "сам", "чтоб", "без", "будто", "человек", "чего", "раз", "тоже",
    "себе", "под", "жизнь", "кто", "очень", "разве", "тебя", "этот", "чтобы",
    "какой", "это", "всего", "всё", "эти", "моя", "свою", "свое", "этом",
    "перед", "больше", "кажется", "просто", "двух", "такой", "можно", "при",
    "даже", "сказал", "ведь", "уже", "чтобы", "нибудь", "впрочем", "хорошо",
    "сначала", "теперь", "наконец", "вдруг", "словно", "например", "несколько",
}

ENGLISH_STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "because", "as", "what",
    "which", "this", "that", "these", "those", "then", "just", "so", "than",
    "such", "both", "through", "about", "for", "is", "of", "while", "during",
    "to", "from", "in", "on", "at", "by", "with", "without", "after", "before",
    "between", "under", "over", "out", "off", "into", "onto", "upon", "above",
    "below", "be", "been", "being", "have", "has", "had", "having", "do",
    "does", "did", "doing", "will", "would", "can", "could", "shall", "should",
    "may", "might", "must", "ought", "shall", "need", "dare", "used", "get",
    "got", "getting", "make", "made", "making", "say", "said", "says",
    "going", "go", "went", "gone", "come", "came", "coming", "take", "took",
    "taken", "taking", "know", "knew", "known", "knowing", "see", "saw",
    "seen", "seeing", "think", "thought", "thinking", "look", "looked",
    "looking", "want", "wanted", "wanting", "give", "gave", "given", "giving",
    "use", "used", "using", "find", "found", "finding", "tell", "told",
    "telling", "ask", "asked", "asking", "work", "worked", "working", "seem",
    "seemed", "seeming", "feel", "felt", "feeling", "try", "tried", "trying",
    "leave", "left", "leaving", "call", "called", "calling", "it", "its",
    "itself", "they", "them", "their", "themselves", "we", "us", "our",
    "ours", "ourselves", "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself", "she", "her", "hers", "herself", "i",
    "me", "my", "mine", "myself",
}

ALL_STOP_WORDS = list(RUSSIAN_STOP_WORDS | ENGLISH_STOP_WORDS)


def main():
    print(f"Loading {DATA_PATH}...", end=" ", flush=True)
    df = pd.read_parquet(DATA_PATH)
    print(f"{len(df)} reviews")

    embeddings = np.stack(df["vector"].values).astype(np.float32)
    texts = df["text"].tolist()

    umap_model = UMAP(n_components=5, n_neighbors=15, metric="cosine", random_state=42)
    hdbscan_model = HDBSCAN(min_cluster_size=300, metric="euclidean", prediction_data=True)
    vectorizer_model = CountVectorizer(stop_words=ALL_STOP_WORDS)

    topic_model = BERTopic(
        embedding_model=None,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        verbose=True,
    )

    topics, _ = topic_model.fit_transform(texts, embeddings=embeddings)

    topic_model.reduce_topics(texts, nr_topics=20)
    topics = topic_model.topics_

    df = df.copy()
    df["topic"] = topics

    topic_info = topic_model.get_topic_info()
    print("\n=== Topic Info ===")
    for _, row in topic_info.iterrows():
        tid = row["Topic"]
        size = row["Count"]
        if tid == -1:
            kw = "[noise]"
        else:
            kw_list = topic_model.get_topic(tid)
            kw = ", ".join(w for w, _ in kw_list[:8])
        print(f"  Topic {tid:3d}  (size={size:5d})  {kw}")

    print("\n=== 2D UMAP projection & scatter plot ===")
    reducer_2d = UMAP(n_components=2, metric="cosine", random_state=42)
    emb_2d = reducer_2d.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(
        emb_2d[:, 0], emb_2d[:, 1], c=topics, cmap="tab20", s=10, alpha=0.7
    )
    ax.set_title("BERTopic Clusters (UMAP 2D projection)")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    cbar = fig.colorbar(scatter, ax=ax, label="Topic")
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved to {PLOT_PATH}")

    print("\n=== Cross-tabulation: topic vs hidden ===")
    crosstab_hidden = pd.crosstab(df["topic"], df["hidden"], margins=True)
    print(crosstab_hidden.to_string())

    print("\n=== Hidden rate per topic ===")
    hidden_rate = df.groupby("topic")["hidden"].mean()
    print(hidden_rate.to_string())

    print("\n=== is_informative rate per topic ===")
    inf_rate = df.groupby("topic")["is_informative"].mean()
    print(inf_rate.to_string())

    print("\n=== Mean rating per topic ===")
    mean_rating = df.groupby("topic")["rating"].mean()
    print(mean_rating.to_string())

    print("\n=== Representative reviews (3 per topic, noise excluded) ===")
    for tid in sorted(df["topic"].unique()):
        if tid == -1:
            continue
        subset = df[df["topic"] == tid]
        kw_list = topic_model.get_topic(tid)
        kw_str = ", ".join(w for w, _ in kw_list[:6])
        print(f"\n--- Topic {tid} (size={len(subset)}) keywords: {kw_str} ---")
        for i, (_, row) in enumerate(subset.head(3).iterrows()):
            text = str(row["text"])[:200]
            print(f"  [{i + 1}] r={row['rating']} inf={row['is_informative']} h={row['hidden']}")
            print(f"       {text}")


if __name__ == "__main__":
    main()