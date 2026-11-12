# Feature extraction for the Anotherpedia query-ranking project.

import csv
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlparse


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "dataset"
INPUT_FILE = DATA_DIR / "gsc_pages_queries_cleaned.csv"
OUTPUT_FILE = DATA_DIR / "gsc_pages_queries_featured.csv"
LABEL_FILES = [
    DATA_DIR / "splits_train.csv",
    DATA_DIR / "splits_dev.csv",
    DATA_DIR / "splits_test.csv",
]
FEATURE_COLUMNS = [
    "exact_match",
    "query_in_title",
    "title_in_query",
    "string_similarity",
]


def clean_text(text):
    return str(text or "").lower().strip()


def compute_exact_match(query, title):
    return int(clean_text(query) == clean_text(title))


def compute_query_in_title(query, title):
    query, title = clean_text(query), clean_text(title)
    return int(bool(query and title and query in title))


def compute_title_in_query(query, title):
    query, title = clean_text(query), clean_text(title)
    return int(bool(query and title and title in query))


def compute_string_similarity(query, title):
    query, title = clean_text(query), clean_text(title)
    if not query or not title:
        return 0.0
    return round(SequenceMatcher(None, query, title).ratio(), 4)


def load_existing_labels():
    """Carry existing manual labels forward using each page-query pair."""
    labels = {}
    for path in LABEL_FILES:
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames or "gold label" not in reader.fieldnames:
                continue
            for row in reader:
                label = (row.get("gold label") or "").strip()
                if not label:
                    continue
                key = (row.get("page", ""), row.get("query", ""))
                previous = labels.get(key)
                if previous is not None and previous != label:
                    raise ValueError(f"Conflicting labels for page-query pair: {key}")
                labels[key] = label
    return labels


def extract_features_for_file(input_filename=INPUT_FILE, output_filename=OUTPUT_FILE):
    labels = load_existing_labels()
    input_filename = Path(input_filename)
    output_filename = Path(output_filename)
    output_filename.parent.mkdir(parents=True, exist_ok=True)

    with input_filename.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError(f"No CSV header found in {input_filename}")
        fieldnames = list(reader.fieldnames)
        for name in FEATURE_COLUMNS + ["gold label"]:
            if name not in fieldnames:
                fieldnames.append(name)

        rows = []
        for row in reader:
            query = row.get("query", "")
            page = row.get("page", "")
            slug = urlparse(page).path.rstrip("/").split("/")[-1]
            title_candidate = slug.removesuffix(".html").replace("__", " ").replace("_", " ")

            row["exact_match"] = compute_exact_match(query, title_candidate)
            row["query_in_title"] = compute_query_in_title(query, title_candidate)
            row["title_in_query"] = compute_title_in_query(query, title_candidate)
            row["string_similarity"] = compute_string_similarity(query, title_candidate)
            if not (row.get("gold label") or "").strip():
                row["gold label"] = labels.get((page, query), "")
            rows.append(row)

    with output_filename.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    labeled_count = sum(bool((row.get("gold label") or "").strip()) for row in rows)
    print(f"Saved {len(rows)} rows with features to {output_filename}")
    print(f"Preserved {labeled_count} labeled rows")


if __name__ == "__main__":
    extract_features_for_file()
