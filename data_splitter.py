# Copyright Alexander Shapiro 2026
# Split query-page rows by query so that a query appears in only one split.

import csv
import random
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "dataset"
INPUT_FILE = DATA_DIR / "gsc_pages_queries_featured.csv"
ROW_FRACTIONS = {"train": 0.70, "dev": 0.15, "test": 0.15}
LABEL_QUOTAS = {"train": 50, "dev": 100, "test": 100}
LABEL_COLUMN = "gold label"
RUN_SEED = 1337

def count_labels(rows):
    return sum(bool((row.get(LABEL_COLUMN) or "").strip()) for row in rows)

def split_data(input_filename=INPUT_FILE, data_dir=DATA_DIR):
    # Gets rows
    rows_by_query = {}
    with open(input_filename, encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = reader.fieldnames
        for row in reader:
            rows_by_query.setdefault(row["query"], []).append(row)
    total_rows = sum(map(len, rows_by_query.values()))

    # Shuffle and sort gold-labeled queries first
    queries = sorted(rows_by_query)
    random.Random(RUN_SEED).shuffle(queries)
    queries.sort(key=lambda q: count_labels(rows_by_query[q]) == 0)

    # One list of rows per split: {"train": [], "dev": [], "test": []}
    splits = {name: [] for name in ROW_FRACTIONS}

    # Add queries to the split
    for query in queries:
        rows = rows_by_query[query]

        # Determines the splits that haven't met their quota
        under_quota = [n for n in splits if count_labels(splits[n]) < LABEL_QUOTAS[n]]
        if count_labels(rows) and under_quota:
            name = under_quota[0]  # Add labeled query to split (dev > train > test)
        else:  # Add unlabeled query to split (also adds labeled queries after all quotas met)
            name = max(splits, key=lambda n: total_rows * ROW_FRACTIONS[n] - len(splits[n]))

        splits[name].extend(rows)

    # Make new split files
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with open(Path(data_dir) / f"splits_{name}.csv", "w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    # Print results
    print(f"Total rows: {total_rows} ({len(rows_by_query)} unique queries)")
    for name, rows in splits.items():
        print(f"{name}: {len(rows)} rows ({len(rows) / total_rows:.1%}), {count_labels(rows)} gold-labeled")

if __name__ == "__main__":
    split_data()
