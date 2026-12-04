"""A TF-IDF retrieval baseline for the Anotherpedia ranking project.

Each split contains only pages that appeared for a query in Google Search
Console. This baseline scores those candidates using query-to-article TF-IDF
similarity, ranks within each query, then evaluates gold labels where available
and clicks for queries without gold labels (matching model.py's evaluation).
"""

import argparse
import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
import random

NEGATIVES_PER_QUERY = 20
RANDOM_SEED = 42


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "models" else SCRIPT_DIR
DATA_DIR = PROJECT_DIR / "dataset"
PAGE_FILE = DATA_DIR / "anotherpedia_page_data.csv"
DEFAULT_SPLITS = ("train", "dev", "test")
OUTPUT_FILE = DATA_DIR / "baseline_ranked.csv"

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lowercase text and return its alphanumeric word tokens."""
    return TOKEN_RE.findall((text or "").lower())


def clean_page(page):
    """Match a query split URL to the article CSV's html_title key."""
    cleaned = (page or "").removeprefix("https://anotherpedia.com/html/")
    if not cleaned.endswith(".html"):
        cleaned += ".html"
    return cleaned


def load_articles(page_filename=PAGE_FILE):
    """Load articles and create title-weighted TF-IDF vectors.

    Article titles are included three times in the document text, giving title
    matches more influence while preserving evidence from the article body.
    """
    articles = {}
    with Path(page_filename).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"html_title", "title", "content"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Article data must contain {sorted(required)} columns")
        for row in reader:
            key = row.get("html_title", "")
            if not key:
                continue
            title = row.get("title", "") or ""
            content = row.get("content", "") or ""
            articles[key] = {"title": title, "content": content}

    tokenized = {
        key: tokenize((article["title"] + " ") * 3 + article["content"])
        for key, article in articles.items()
    }
    document_frequency = Counter(
        token for tokens in tokenized.values() for token in set(tokens)
    )
    document_count = max(len(tokenized), 1)
    vectors = {}
    for key, tokens in tokenized.items():
        frequencies = Counter(tokens)
        vector = {
            term: (1 + math.log(freq))
            * (math.log((document_count + 1) / (document_frequency[term] + 1)) + 1)
            for term, freq in frequencies.items()
        }
        norm = math.sqrt(sum(weight * weight for weight in vector.values()))
        vectors[key] = ({term: weight / norm for term, weight in vector.items()}
                        if norm else {})
    return articles, vectors, document_frequency


def cosine_similarity(left, right):
    """Return cosine similarity for sparse TF-IDF vectors."""
    if len(left) > len(right):
        left, right = right, left
    return sum(weight * right.get(term, 0.0) for term, weight in left.items())


def make_query_vector(query, document_frequency, document_count):
    """Build a query TF-IDF vector using the article corpus statistics."""
    frequencies = Counter(tokenize(query))
    vector = {
        term: (1 + math.log(freq))
        * (math.log((document_count + 1) / (document_frequency.get(term, 0) + 1)) + 1)
        for term, freq in frequencies.items()
    }
    norm = math.sqrt(sum(weight * weight for weight in vector.values()))
    return ({term: weight / norm for term, weight in vector.items()}
            if norm else {})


def rank_rows(rows, articles, page_vectors, document_frequency):
    """Rank candidates per query, preserving original order for tied scores."""
    groups = defaultdict(list)
    for row_index, row in enumerate(rows):
        groups[row.get("query", "").lower().strip()].append((row_index, row))

    ranked = []
    for query, candidates in groups.items():
        query_vector = make_query_vector(
            query, document_frequency, len(page_vectors)
        )
        scored = []
        for row_index, row in candidates:
            page_key = clean_page(row.get("page", ""))
            page = articles.get(page_key)
            # Missing page keys receive a zero score and remain in the output.
            score = cosine_similarity(query_vector, page_vectors.get(page_key, {}))
            scored.append((score, row_index, row, page))

        scored.sort(key=lambda item: (-item[0], item[1]))
        for rank, (score, _, row, _) in enumerate(scored, start=1):
            result = dict(row)
            result["baseline_score"] = f"{score:.8f}"
            result["baseline_rank"] = rank
            ranked.append((candidates[0][0], rank, result))

    ranked.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in ranked]


def evaluate(rows, label_field, include_queries=None, min_group_size=1):
    """Compute MRR and MAP for selected queries using a specified label field."""
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("query", "").lower().strip()].append(row)

    reciprocal_ranks, average_precisions = [], []
    for query, candidates in groups.items():
        if include_queries is not None and query not in include_queries:
            continue
        if len(candidates) < min_group_size:
            continue
        def is_relevant(row):
            try:
                return float(row.get(label_field, 0) or 0) > 0
            except ValueError:
                return False

        if not any(is_relevant(row) for row in candidates):
            continue
        candidates.sort(key=lambda row: -float(row.get("baseline_score", 0)))
        hits, precision_sum = 0, 0.0
        first_relevant_rank = None
        for rank, row in enumerate(candidates, start=1):
            if is_relevant(row):
                hits += 1
                precision_sum += hits / rank
                if first_relevant_rank is None:
                    first_relevant_rank = rank
        reciprocal_ranks.append(1 / first_relevant_rank)
        average_precisions.append(precision_sum / hits)

    if not reciprocal_ranks:
        return None
    return {
        "queries": len(reciprocal_ranks),
        "MRR": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "MAP": sum(average_precisions) / len(average_precisions),
    }


def print_split_metrics(rows, split_name):
    """Evaluate gold-labeled queries on gold labels and the remaining queries on impressions."""
    all_queries = {row.get("query", "").lower().strip() for row in rows}
    gold_queries = {
        row.get("query", "").lower().strip()
        for row in rows if has_positive_gold(row)
    }
    gold_metrics = evaluate(rows, "gold label", include_queries=gold_queries)
    impression_metrics = evaluate(rows, "impressions", include_queries=all_queries - gold_queries)
    for name, metrics in (("gold labels", gold_metrics), ("impressions > 0", impression_metrics)):
        if metrics:
            print(f"{split_name} [{name}]: MRR = {metrics['MRR']:.4f} | "
                  f"MAP = {metrics['MAP']:.4f} | Scored queries = {metrics['queries']}")
        else:
            print(f"{split_name} [{name}]: no scorable queries")


def has_positive_gold(row):
    """Match model.py: a query counts as gold-labeled only if a label is > 0."""
    try:
        return float((row.get("gold label") or "").strip() or 0) > 0
    except ValueError:
        return False


def add_random_negatives(rows, all_page_keys, rng, count=NEGATIVES_PER_QUERY):
    """Pad each query with random articles, replicating model.py's sampling."""
    groups = {}
    for row in rows:
        groups.setdefault(row.get("query", "").lower().strip(), []).append(row)

    padded = list(rows)  # real rows first, so tied scores favor them like in model.py
    for query, entries in groups.items():
        existing = {clean_page(e["page"]) for e in entries}
        added = 0
        while added < count:
            candidate = rng.choice(all_page_keys)
            if candidate in existing:
                continue
            existing.add(candidate)
            padded.append({
                "query": query, "page": candidate, "clicks": "0",
                "gold label": "", "impressions": "0", "position": "0",
                "sampled_negative": "1",
            })
            added += 1
    return padded
    

def run_baseline(page_filename=PAGE_FILE, split_names=("test",), output_filename=OUTPUT_FILE):
    """Load articles and splits, pad with random negatives, rank, and save."""
    articles, page_vectors, document_frequency = load_articles(page_filename)
    print(f"Total pages loaded: {len(articles)}")
    all_page_keys = list(articles.keys())
    rng = random.Random(RANDOM_SEED)
    all_ranked = []

    # Always walk splits in model.py's order so the shared RNG yields identical negatives.
    for split_name in DEFAULT_SPLITS:
        input_filename = DATA_DIR / f"splits_{split_name}.csv"
        with input_filename.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            required = {"query", "page", "clicks", "gold label"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(f"Split must contain {sorted(required)} columns")
            rows = list(reader)

        usable_rows = [row for row in rows if clean_page(row["page"]) in articles]
        skipped = len(rows) - len(usable_rows)
        for row in usable_rows:
            row["sampled_negative"] = "0"
        padded_rows = add_random_negatives(usable_rows, all_page_keys, rng)

        if split_name not in split_names:
            continue

        ranked_rows = rank_rows(padded_rows, articles, page_vectors, document_frequency)
        for row in ranked_rows:
            row["split"] = split_name
        all_ranked.extend(ranked_rows)

        query_count = len({row["query"].lower().strip() for row in padded_rows})
        labeled_queries = {
            row["query"].lower().strip() for row in padded_rows if has_positive_gold(row)
        }
        print(f"{split_name}: {len(padded_rows)} candidates, {query_count} queries, "
              f"{len(labeled_queries)} with gold labels, {skipped} skipped (page not found)")
        print_split_metrics(ranked_rows, split_name.title())

    output_filename = Path(output_filename)
    output_filename.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(all_ranked[0]) if all_ranked else []
    with output_filename.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_ranked)
    print("\n--- Results ---")
    print(f"Ranked {len(all_ranked)} candidates with the fixed TF-IDF baseline.")
    print(f"Saved ranked candidates to {output_filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=Path, default=PAGE_FILE,
                        help="Article title/content CSV")
    parser.add_argument("--splits", nargs="+", choices=("train", "dev", "test"),
                        default=DEFAULT_SPLITS, help="Splits to rank and evaluate")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE,
                        help="Output CSV containing ranked candidates")
    args = parser.parse_args()
    run_baseline(args.pages, args.splits, args.output)


if __name__ == "__main__":
    main()
