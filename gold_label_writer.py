# Copyright Alexander Shapiro 2026

# Config
path_to_data = "./Data"

# Imports
import csv

# Helper functions
def save_rows(path, fieldnames, rows):
    with open(path, mode="w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(rows)

# Get data from the gold label CSV
pairs_path = path_to_data + "/gold_label_pairs.csv"

with open(pairs_path, mode="r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file)
    fieldnames = reader.fieldnames
    rows = list(reader)

# Only ask about pairs that haven't been labelled yet
unlabelled_rows = [row for row in rows if row["gold label"] == ""]
already_labelled = len(rows) - len(unlabelled_rows)

print(f"{already_labelled}/{len(rows)} pairs already labeled")
print("Answer y if the page is relevant to the query, n if it isn't, or q to quit.")

# Ask about each pair
for i, row in enumerate(unlabelled_rows):
    print(f"\n[{already_labelled + i + 1}/{len(rows)}]")
    print(f"Query: {row['query']}")
    print(f"Page:  {row['title']}")

    answer = ""
    while (not answer in ["y", "n", "q"]):
        answer = input("Is this page relevant to the query? (y/n/q): ").strip().lower()

    if (answer == "q"):
        break

    row["gold label"] = "1" if answer == "y" else "0"
    save_rows(pairs_path, fieldnames, rows) # Saves after every answer so no progress is lost

# Print out results
labelled = len([row for row in rows if row["gold label"] != ""])
print(f"\n{labelled}/{len(rows)} pairs labeled")