# Copyright Alexander Shapiro 2026

# Config
path_to_data = "./Data"
train_fraction = 0.70
dev_fraction = 0.15
run_seed = 269

# Imports
import csv
import random

# Get the rows from the labeled Google Search Console CSV, grouped by query
rows_by_query = {}

with open(path_to_data + "/gsc_pages_queries_labeled.csv", mode="r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    fieldnames = reader.fieldnames

    for row in reader:
        if (not row["query"] in rows_by_query):
            rows_by_query[row["query"]] = []
        rows_by_query[row["query"]].append(row)

total_rows = sum(len(rows) for rows in rows_by_query.values())

# Shuffle the queries (sorted first so the shuffle is reproducible for a given seed)
queries = sorted(rows_by_query.keys())
random.seed(run_seed)
random.shuffle(queries)

# Assign whole queries to splits, filling train first, then dev, then test
train_cutoff = total_rows * train_fraction
dev_cutoff = total_rows * (train_fraction + dev_fraction)

splits = {"train": [], "dev": [], "test": []}
split_queries = {"train": set(), "dev": set(), "test": set()}
rows_so_far = 0

for query in queries:
    if (rows_so_far < train_cutoff):
        split = "train"
    elif (rows_so_far < dev_cutoff):
        split = "dev"
    else:
        split = "test"

    splits[split].extend(rows_by_query[query])
    split_queries[split].add(query)
    rows_so_far += len(rows_by_query[query])

# Make sure no query ended up in more than one split
assert not (split_queries["train"] & split_queries["dev"])
assert not (split_queries["train"] & split_queries["test"])
assert not (split_queries["dev"] & split_queries["test"])

# Write each split to its own CSV
for split, rows in splits.items():
    with open(f"{path_to_data + "/splits"}_{split}.csv", mode="w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(rows)

# Print out results
print(f"Total rows: {total_rows} ({len(queries)} unique queries)")

for split, rows in splits.items():
    labeled_rows = sum(1 for row in rows if row["gold label"] != "")
    print(f"{split}: {len(rows)} rows ({len(rows) / total_rows:.1%}), {len(split_queries[split])} queries, {labeled_rows} labeled")
