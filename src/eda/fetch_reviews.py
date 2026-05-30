import json
import random
import time
import requests

BROKERS_FILE = "data/external/brokers_list.txt"
OUTPUT_FILE = "data/external/brokers_reviews.json"
URL_TEMPLATE = "https://www.tradingview.com/api/v2/brokers/{broker}/reviews/?sort=useful&page=1"


def load_brokers(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def fetch_broker_data(broker):
    url = URL_TEMPLATE.format(broker=broker)
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return {
        "broker": broker,
        "total_reviews": data.get("total", 0),
        "categories": data.get("categories", []),
    }


def main():
    brokers = load_brokers(BROKERS_FILE)
    results = []
    total = len(brokers)

    for i, broker in enumerate(brokers, 1):
        try:
            result = fetch_broker_data(broker)
            results.append(result)
            print(f"[{i}/{total}] {broker} - {result['total_reviews']} reviews, {len(result['categories'])} categories")
        except Exception as e:
            print(f"[{i}/{total}] {broker} - ERROR: {e}")
        time.sleep(random.randint(1, 60))

    results.sort(key=lambda r: r["broker"])
    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone. {len(results)} brokers saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()