import json
import math
import random
import time
import logging
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

BROKERS_FILE = "data/external/brokers_list.txt"
OUTPUT_FILE = "data/external/all_reviews.json"
URL_TEMPLATE = "https://www.tradingview.com/api/v2/brokers/{broker}/reviews/?sort=recent&page={page}"
PER_PAGE = 24
SMALL_MIN, SMALL_MAX = 2, 7
LARGE_MIN, LARGE_MAX = 15, 45


def load_brokers(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def fetch_page(broker, page):
    url = URL_TEMPLATE.format(broker=broker, page=page)
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    return resp.json()


def inject_broker(items, broker):
    for item in items:
        item["broker"] = broker
    return items


def download_broker_reviews(broker):
    data = fetch_page(broker, 1)
    total = data.get("total", 0)
    categories = data.get("categories", [])
    items = inject_broker(data.get("items", []), broker)
    pages = max(math.ceil(total / PER_PAGE), 1)
    log.info(f"{broker}: page 1/{pages} fetched ({len(data.get('items', []))} items)")

    if total > PER_PAGE:
        log.info(f"{broker}: {total} reviews total, fetching {pages} pages")
        for page in range(2, pages + 1):
            delay = random.uniform(SMALL_MIN, SMALL_MAX)
            log.info(f"{broker}: page {page}/{pages}, sleeping {delay:.1f}s")
            time.sleep(delay)
            page_data = fetch_page(broker, page)
            page_items = page_data.get("items", [])
            items.extend(inject_broker(page_items, broker))
            log.info(f"{broker}: page {page}/{pages} fetched ({len(page_items)} items)")
    else:
        log.info(f"{broker}: {total} reviews, 1 page")

    return {
        "broker": broker,
        "total": total,
        "categories": categories,
        "reviews": items,
    }


def main():
    brokers = load_brokers(BROKERS_FILE)
    results = []
    total = len(brokers)

    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f)

    for i, broker in enumerate(brokers, 1):
        try:
            data = download_broker_reviews(broker)
            results.append(data)
            with open(OUTPUT_FILE, "w") as f:
                json.dump(results, f, indent=2)
            log.info(f"[{i}/{total}] {broker}: {data['total']} reviews saved")
        except Exception as e:
            log.error(f"[{i}/{total}] {broker} FAILED: {e}")

        if i < total:
            delay = random.uniform(LARGE_MIN, LARGE_MAX)
            log.info(f"Waiting {delay:.1f}s before next broker")
            time.sleep(delay)

    log.info(f"Done. {len(results)} brokers saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
