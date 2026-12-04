# Copyright Alexander Shapiro 2026

# Config
path_to_data = "./dataset"
see_list_data = True # Shows the lists in the output
use_gsc_features = False # Includes impressions and position (negatives_per_query MUST = 0)
negatives_per_query = 20 # Random non-clicked pages added to each query (0 = only real pairs)
min_group_size = 1 # How many different pages a query needs to be ranked
random_seed = 42
max_label = 30 # LightGBM's default label_gain supports labels 0-30
eval_cutoffs = [5, 10] # NDCG@k values reported during training

# Imports
import csv
import re
import math
import random
import difflib
import numpy as np
import lightgbm as lgb
from collections import Counter
from functools import lru_cache
from pathlib import Path

# Prevent Google Search Console features being used with fake negatives
if (negatives_per_query > 0):
    use_gsc_features = False

rng = random.Random(random_seed)

# Helper functions
# Cleans text
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

# Ensures that the HTML files are all classed correctly
def clean_page(page):
    cleaned = page.removeprefix("https://anotherpedia.com/html/")
    if (not cleaned.endswith(".html")):
        cleaned += ".html"
    return cleaned

# Character n-grams (with padding) so typos still share most of their pieces
def char_ngrams(text, n=3):
    padded = f" {text} "
    return [padded[i:i + n] for i in range(len(padded) - n + 1)]

# IDF with the same smoothing as the baseline
def idf(term, doc_freq, doc_count):
    return math.log((doc_count + 1) / (doc_freq.get(term, 0) + 1)) + 1

# L2-normalized TF-IDF vector (log-scaled term frequency)
def make_vector(tokens, doc_freq, doc_count):
    frequencies = Counter(tokens)
    vector = {term: (1 + math.log(freq)) * idf(term, doc_freq, doc_count)
              for term, freq in frequencies.items()}
    norm = math.sqrt(sum(weight * weight for weight in vector.values()))
    return {term: weight / norm for term, weight in vector.items()} if norm else {}

def cosine(left, right):
    if (len(left) > len(right)):
        left, right = right, left
    return sum(weight * right.get(term, 0.0) for term, weight in left.items())

# Get data from the Anotherpedia CSV
pages = {}

with open(path_to_data + "/anotherpedia_page_data.csv", mode="r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        title = row["title"].lower()
        content = row["content"].lower()
        pages[row["html_title"]] = {
            "title": title,
            "title_tokens": set(tokenize(title)),
            "content": content,
            "content_tokens": set(tokenize(content)),
        }

all_page_keys = list(pages.keys())
page_count = len(pages)
print(f"Total pages loaded: {page_count}")

# Build the TF-IDF statistics over the whole article corpus
# Three views: title x3 + content (same as baseline.py), title only, title character 3-grams
full_tokens = {key: tokenize((page["title"] + " ") * 3 + page["content"]) for key, page in pages.items()}
title_tokens_list = {key: tokenize(page["title"]) for key, page in pages.items()}
title_chars = {key: char_ngrams(page["title"]) for key, page in pages.items()}

full_df = Counter(token for tokens in full_tokens.values() for token in set(tokens))
title_df = Counter(token for tokens in title_tokens_list.values() for token in set(tokens))
char_df = Counter(gram for grams in title_chars.values() for gram in set(grams))

for key, page in pages.items():
    page["vec_full"] = make_vector(full_tokens[key], full_df, page_count)
    page["vec_title"] = make_vector(title_tokens_list[key], title_df, page_count)
    page["vec_char"] = make_vector(title_chars[key], char_df, page_count)

del full_tokens, title_tokens_list, title_chars # Free memory, only the vectors are needed

# Query vectors are reused for every candidate of the same query, so cache them
@lru_cache(maxsize=None)
def query_vectors(query):
    tokens = tokenize(query)
    return (
        make_vector(tokens, full_df, page_count),
        make_vector(tokens, title_df, page_count),
        make_vector(char_ngrams(query), char_df, page_count),
    )

# Turn one query-article pair into numeric features
feature_names = [
    "query_in_title",
    "title_in_query",
    "query_in_content",
    "title_similarity",
    "title_token_overlap",
    "content_token_overlap",
    "title_jaccard",
    "query_length",
    "tfidf_cosine",
    "tfidf_title_cosine",
    "char_tfidf_title_cosine",
    "idf_title_overlap",
    "idf_content_overlap",
]
if use_gsc_features: feature_names += ["impressions", "position"]

def build_features(entry, page):
    query = entry["query"]
    query_tokens = set(tokenize(query))
    token_count = max(len(query_tokens), 1)

    # Exact matches
    query_in_title = 1 if (query in page["title"]) else 0
    title_in_query = 1 if (page["title"] != "" and page["title"] in query) else 0
    query_in_content = 1 if (query in page["content"]) else 0

    # String similarity
    title_similarity = difflib.SequenceMatcher(None, query, page["title"]).ratio()

    # Content overlap
    title_overlap = len(query_tokens & page["title_tokens"]) / token_count
    content_overlap = len(query_tokens & page["content_tokens"]) / token_count
    union = len(query_tokens | page["title_tokens"])
    title_jaccard = len(query_tokens & page["title_tokens"]) / union if (union > 0) else 0

    # TF-IDF cosine similarities (the baseline's score plus title-only and typo-tolerant versions)
    query_full, query_title, query_char = query_vectors(query)
    tfidf_cosine = cosine(query_full, page["vec_full"])
    tfidf_title_cosine = cosine(query_title, page["vec_title"])
    char_tfidf_title_cosine = cosine(query_char, page["vec_char"])

    # IDF-weighted overlap: matching a rare query word counts more than matching a common one
    query_idf_total = sum(idf(t, full_df, page_count) for t in query_tokens) or 1.0
    idf_title_overlap = sum(idf(t, full_df, page_count) for t in query_tokens & page["title_tokens"]) / query_idf_total
    idf_content_overlap = sum(idf(t, full_df, page_count) for t in query_tokens & page["content_tokens"]) / query_idf_total

    features = [query_in_title, title_in_query, query_in_content, title_similarity,
                title_overlap, content_overlap, title_jaccard, len(query_tokens),
                tfidf_cosine, tfidf_title_cosine, char_tfidf_title_cosine,
                idf_title_overlap, idf_content_overlap]

    if use_gsc_features:
        features += [entry["impressions"], entry["position"]]

    return features
# Load a split into query-grouped arrays
# Load a split into query-grouped arrays
def load_split(name):
    groups = {} # query -> list of candidate entries
    skipped = 0

    with open(path_to_data + "/splits_" + name + ".csv", mode="r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            page_key = clean_page(row["page"])
            if (not page_key in pages):
                skipped += 1
                continue

            gold = row["gold label"].strip()
            query = row["query"].lower().strip()

            entry = {
                "query": query,
                "page_key": page_key,
                "clicks": int(float(row["clicks"])),
                "gold": int(float(gold)) if (gold != "") else None, # None = no gold label
                "impressions": float(row["impressions"]),
                "position": float(row["position"]),
            }

            if (not query in groups):
                groups[query] = []
            groups[query].append(entry)

    # Add random negative candidates to pad ranking
    if (negatives_per_query > 0):
        for query, entries in groups.items():
            existing = {e["page_key"] for e in entries}
            added = 0
            while (added < negatives_per_query):
                candidate = rng.choice(all_page_keys)
                if (candidate in existing):
                    continue
                existing.add(candidate)
                entries.append({"query": query, "page_key": candidate, "clicks": 0, "gold": 0,
                                "impressions": 0, "position": 0})
                added += 1

    X = []
    y_train = [] # Gold if present, otherwise 1 if clicked (used for training)
    y_gold = [] # Gold label only (blank = 0)
    y_click = [] # 1 if the page got clicks
    y_impr = [] # 1 if the page has impressions (any real dataset pair), 0 for sampled negatives
    group_sizes = []
    group_has_gold = []

    for query, entries in groups.items():
        for entry in entries:
            X.append(build_features(entry, pages[entry["page_key"]]))

            click_label = 1 if (entry["clicks"] > 0) else 0
            impr_label = 1 if (entry["impressions"] > 0) else 0
            gold_label = entry["gold"] if (entry["gold"] is not None) else 0

            y_click.append(click_label)
            y_impr.append(impr_label)
            y_gold.append(min(gold_label, max_label))
            y_train.append(min(entry["gold"], max_label) if (entry["gold"] is not None) else click_label)

        group_sizes.append(len(entries))
        group_has_gold.append(any(e["gold"] is not None and e["gold"] > 0 for e in entries))

    print(f"{name}: {len(X)} candidates, {len(group_sizes)} queries, {sum(group_has_gold)} with gold labels, {skipped} skipped (page not found)")
    return {
        "X": np.array(X),
        "y_train": np.array(y_train),
        "y_gold": np.array(y_gold),
        "y_click": np.array(y_click),
        "y_impr": np.array(y_impr),
        "groups": group_sizes,
        "has_gold": group_has_gold,
    }

# Ranking metrics (binary relevance: label > 0)
def evaluate(scores, y, group_sizes, include, name):
    reciprocal_ranks = []
    average_precisions = []
    start = 0

    for size, use_group in zip(group_sizes, include):
        group_scores = scores[start:start + size]
        group_labels = y[start:start + size]
        start += size

        if (not use_group or size < min_group_size or group_labels.max() <= 0):
            continue # Not in this evaluation set, too few candidates, or no relevant article

        order = np.argsort(-group_scores, kind="stable")
        ranked_relevant = (group_labels[order] > 0)

        # MRR: 1 / rank of the first relevant article
        reciprocal_ranks.append(1 / (np.argmax(ranked_relevant) + 1))

        # MAP: average of precision at each relevant article
        hits = 0
        precisions = []
        for rank, is_relevant in enumerate(ranked_relevant, start=1):
            if (is_relevant):
                hits += 1
                precisions.append(hits / rank)
        average_precisions.append(sum(precisions) / hits)

    if (len(reciprocal_ranks) == 0):
        print(f"{name}: no scorable queries")
        return

    print(f"{name}: MRR = {np.mean(reciprocal_ranks):.4f} | MAP = {np.mean(average_precisions):.4f} | Scored queries = {len(reciprocal_ranks)}")

def evaluate_split(model, data, split_name):
    scores = model.predict(data["X"])
    has_gold = data["has_gold"]
    no_gold = [not g for g in has_gold]

    evaluate(scores, data["y_gold"], data["groups"], has_gold, f"{split_name} [gold-labeled queries, gold labels]")
    evaluate(scores, data["y_impr"], data["groups"], no_gold, f"{split_name} [non-gold queries, impressions > 0]")

def save_ranked_predictions(model, split_name):
    """Save model scores for original split rows for side-by-side evaluation."""
    source_path = Path(path_to_data) / f"splits_{split_name}.csv"
    output_path = Path(path_to_data) / "model_ranked.csv"
    with source_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    entries = []
    for row in rows:
        page_key = clean_page(row["page"])
        if page_key not in pages:
            continue
        entry = {
            "query": row["query"].lower().strip(),
            "page_key": page_key,
            "clicks": int(float(row["clicks"])),
            "gold": int(float(row["gold label"])) if row["gold label"].strip() else 0,
            "impressions": float(row["impressions"]),
            "position": float(row["position"]),
        }
        entries.append((row, entry))

    scores = model.predict(np.array([
        build_features(entry, pages[entry["page_key"]]) for _, entry in entries
    ]))
    grouped = {}
    for (row, entry), score in zip(entries, scores):
        grouped.setdefault(entry["query"], []).append((float(score), row))

    ranked_rows = []
    for query_rows in grouped.values():
        query_rows.sort(key=lambda item: -item[0])
        for rank, (score, row) in enumerate(query_rows, start=1):
            result = dict(row)
            result["model_score"] = f"{score:.8f}"
            result["model_rank"] = rank
            result["split"] = split_name
            ranked_rows.append(result)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_fields = fieldnames + [name for name in ("model_score", "model_rank", "split")
                                  if name not in fieldnames]
    write_header = not output_path.exists() or split_name == "dev"
    mode = "w" if write_header else "a"
    with output_path.open(mode, encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=output_fields)
        if write_header:
            writer.writeheader()
        writer.writerows(ranked_rows)

# Load all splits
train = load_split("train")
dev = load_split("dev")
test = load_split("test")

# Train the LambdaMART model
model = lgb.LGBMRanker(
    objective="lambdarank",
    n_estimators=300,
    learning_rate=0.01,
    num_leaves=5,
    min_child_samples=5,
    random_state=random_seed,
    verbose=-1,
)

model.fit(
    train["X"], train["y_train"],
    group=train["groups"],
    eval_X=dev["X"],
    eval_y=dev["y_train"],
    eval_group=[dev["groups"]],
    eval_at=eval_cutoffs,
    callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
)

print(f"Best iteration: {model.best_iteration_}")

# Evaluate
print("\n--- Results ---")
evaluate_split(model, dev, "Dev")
evaluate_split(model, test, "Test")
for split_name in ("dev", "test"):
    save_ranked_predictions(model, split_name)

# Show which features the trees relied on
importances = dict(zip(feature_names, model.feature_importances_))
importances = {key: int(value) for key, value in importances.items()}
if see_list_data: print(f"\nFeature importance: {dict(sorted(importances.items(), key=lambda item: item[1], reverse=True))}")
