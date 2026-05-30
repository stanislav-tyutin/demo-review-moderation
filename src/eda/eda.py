import json
import pathlib
import pandas as pd
import plotly.express as px

DATA_PATH = pathlib.Path("data/external/all_reviews.json")
OUTPUT_DIR = pathlib.Path("data/processed/plots")


def load_reviews(path):
    with open(path) as f:
        return json.load(f)


def flatten_reviews(data):
    rows = []
    for broker_entry in data:
        for review in broker_entry.get("reviews", []):
            rows.append({
                "date": review["created"][:10],
                "rating": review["rating"],
            })
    return rows


def build_counts(df):
    grouped = df.groupby(["date", "rating"]).size().reset_index(name="count")
    pivoted = grouped.pivot(index="date", columns="rating", values="count").fillna(0).astype(int)
    pivoted.columns = [f"{col}_star" for col in pivoted.columns]
    pivoted.index = pd.to_datetime(pivoted.index)
    pivoted = pivoted.sort_index()
    return pivoted


def plot_stacked_area(counts):
    counts_reset = counts.reset_index().melt(
        id_vars="date", var_name="rating", value_name="count"
    )
    rating_order = [f"{i}_star" for i in range(1, 6)]
    counts_reset["rating"] = pd.Categorical(counts_reset["rating"], categories=rating_order, ordered=True)
    counts_reset = counts_reset.sort_values("rating")

    color_map = {
        "1_star": "#d32f2f",
        "2_star": "#f57c00",
        "3_star": "#fbc02d",
        "4_star": "#7cb342",
        "5_star": "#388e3c",
    }

    fig = px.area(
        counts_reset,
        x="date",
        y="count",
        color="rating",
        color_discrete_map=color_map,
        category_orders={"rating": rating_order},
        title="Reviews per Day by Rating (Stacked)",
        labels={"date": "Date", "count": "Review Count", "rating": "Rating"},
    )
    fig.update_layout(
        hovermode="x unified",
        legend_title_text="Rating",
    )
    return fig


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading reviews...")
    data = load_reviews(DATA_PATH)

    print("Flattening reviews...")
    rows = flatten_reviews(data)
    df = pd.DataFrame(rows)

    print(f"Total reviews: {len(df)}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")

    counts = build_counts(df)

    peak_day = counts.sum(axis=1).idxmax()
    peak_count = counts.sum(axis=1).max()
    print(f"Busiest day: {peak_day.date()} with {peak_count} reviews")

    print("Plotting...")
    fig = plot_stacked_area(counts)

    png_path = OUTPUT_DIR / "reviews_by_date_rating.png"
    html_path = OUTPUT_DIR / "reviews_by_date_rating.html"
    fig.write_image(png_path, width=1400, height=600, scale=2)
    fig.write_html(html_path)
    print(f"Saved: {png_path}")
    print(f"Saved: {html_path}")


if __name__ == "__main__":
    main()