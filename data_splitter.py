# Copyright Alexander Shapiro 2026
# Split query-page rows by query so that a query appears in only one split.

import csv
import random
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "dataset"
INPUT_FILE = DATA_DIR / "gsc_pages_queries_featured.csv"
TRAIN_FRACTION = 0.70
DEV_FRACTION = 0.15
RUN_SEED = 269


def split_data(input_filename=INPUT_FILE, data_dir=DATA_DIR):
    input_filename = Path(input_filename)
    data_dir = Path(data_dir)
    rows_by_query = {}

    with input_filename.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "query" not in reader.fieldnames:
            raise ValueError(f"Input must have a query column: {input_filename}")
        fieldnames = list(reader.fieldnames)
        for row in reader:
            rows_by_query.setdefault(row.get("query", ""), []).append(row)

    total_rows = sum(map(len, rows_by_query.values()))
    if not total_rows:
        raise ValueError(f"No data rows found in {input_filename}")

    queries = sorted(rows_by_query)
    random.Random(RUN_SEED).shuffle(queries)
    train_cutoff = total_rows * TRAIN_FRACTION
    dev_cutoff = total_rows * (TRAIN_FRACTION + DEV_FRACTION)
    splits = {"train": [], "dev": [], "test": []}
    split_queries = {name: set() for name in splits}
    rows_so_far = 0

    for query in queries:
        if rows_so_far < train_cutoff:
            name = "train"
        elif rows_so_far < dev_cutoff:
            name = "dev"
        else:
            name = "test"
        splits[name].extend(rows_by_query[query])
        split_queries[name].add(query)
        rows_so_far += len(rows_by_query[query])

    assert not (split_queries["train"] & split_queries["dev"])
    assert not (split_queries["train"] & split_queries["test"])
    assert not (split_queries["dev"] & split_queries["test"])

    data_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        output_path = data_dir / f"splits_{name}.csv"
        with output_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"Total rows: {total_rows} ({len(queries)} unique queries)")
    for name, rows in splits.items():
        labeled = sum(bool((row.get("gold label") or "").strip()) for row in rows)
        print(
            f"{name}: {len(rows)} rows ({len(rows) / total_rows:.1%}), "
            f"{len(split_queries[name])} queries, {labeled} labeled"
        )


if __name__ == "__main__":
    split_data()
