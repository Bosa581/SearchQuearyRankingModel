# Copyright Alexander Shapiro 2026

# Config
path_to_data = "./Data"

# Imports
import csv

# Get the gold labels from the combined CSV
gold_labels = {}

with open(path_to_data + "./gold_label_pairs_combined.csv", mode="r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if (row["gold label"] == ""): # No label; continue
            continue

        gold_labels[(row["page"], row["query"])] = row["gold label"] # Adds the gold label to the correct pair

# Fill the gold labels on a new file
rows = []
matched_pairs = set()
labeled_rows = 0

with open(path_to_data + "/gsc_pages_queries_cleaned.csv", mode="r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    fieldnames = reader.fieldnames

    for row in reader:
        cleanedPage = (row["page"]).removeprefix("https://anotherpedia.com/html/")
        if (not cleanedPage.endswith(".html")):
            cleanedPage += ".html"

        # Pages with and without .html are the same page, so both rows get the same label
        pair = (cleanedPage, row["query"])
        if (pair in gold_labels):
            row["gold label"] = gold_labels[pair]
            matched_pairs.add(pair)
            labeled_rows += 1
        else:
            row["gold label"] = ""

        rows.append(row)

# Write the labeled rows to a new CSV
with open(path_to_data + "/gsc_pages_queries_labeled.csv", mode="w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(rows)

# Print out results
print(f"Gold labels: {len(gold_labels)}")
print(f"Pairs matched: {len(matched_pairs)}")
