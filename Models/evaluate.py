"""Compare saved model and TF-IDF rankings on identical query-page rows."""

import csv
import sys
from collections import defaultdict
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "models" else SCRIPT_DIR
DATA_DIR = PROJECT_DIR / "dataset"
MODEL_FILE = DATA_DIR / "model_ranked.csv"
BASELINE_FILE = DATA_DIR / "baseline_ranked.csv"
RESULT_FILE = PROJECT_DIR / "result.txt"
SPLITS = ("dev", "test")


def read_split_rows(filename, split_name):
    with Path(filename).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {filename}")
        rows = [row for row in reader if row.get("split") == split_name]
    return rows


def rank_candidates(candidates, score_field, rank_field):
    """Use the saved rank to preserve tie breaks; fall back to score if absent."""
    if candidates and rank_field in candidates[0]:
        return sorted(candidates, key=lambda row: int(row.get(rank_field) or 10**12))
    return sorted(candidates,
                  key=lambda row: float(row.get(score_field, 0) or 0),
                  reverse=True)


def compute_metrics(rows, score_field, rank_field, label_field, include_queries=None):
    groups = defaultdict(list)
    for row in rows:
        query = row.get("query", "").lower().strip()
        groups[query].append(row)

    rr_values, ap_values = [], []
    for query, candidates in groups.items():
        if include_queries is not None and query not in include_queries:
            continue

        def relevant(row):
            try:
                return float(row.get(label_field, 0) or 0) > 0
            except ValueError:
                return False

        candidates = rank_candidates(candidates, score_field, rank_field)
        labels = [relevant(row) for row in candidates]
        # Ranking metrics use the candidate list; unjudged gold rows are
        # treated as non-relevant here, so the report labels this limitation.
        if not any(labels):
            continue
        first_hit, hit_count, precision_sum = None, 0, 0.0
        for rank, is_relevant in enumerate(labels, start=1):
            if is_relevant:
                hit_count += 1
                precision_sum += hit_count / rank
                if first_hit is None:
                    first_hit = rank
        rr_values.append(1 / first_hit)
        ap_values.append(precision_sum / hit_count)

    return {
        "MRR": sum(rr_values) / len(rr_values) if rr_values else None,
        "MAP": sum(ap_values) / len(ap_values) if ap_values else None,
        "queries": len(rr_values),
    }


def classification_metrics(rows, score_field, label_field, threshold,
                           include_queries=None, explicit_labels_only=False):
    """Compute binary metrics at a score threshold, excluding unknown labels."""
    if threshold is None:
        return None
    tp = fp = fn = tn = 0
    for row in rows:
        query = row.get("query", "").lower().strip()
        if include_queries is not None and query not in include_queries:
            continue
        raw_label = (row.get(label_field) or "").strip()
        if explicit_labels_only and not raw_label:
            continue
        try:
            actual = float(raw_label or 0) > 0
            score = float(row.get(score_field, 0) or 0)
        except ValueError:
            continue
        predicted = score >= threshold
        if actual and predicted:
            tp += 1
        elif predicted:
            fp += 1
        elif actual:
            fn += 1
        else:
            tn += 1

    count = tp + fp + fn + tn
    if not count:
        return None
    return {
        "Precision": tp / (tp + fp) if tp + fp else 0.0,
        "Recall": tp / (tp + fn) if tp + fn else 0.0,
        "Accuracy": (tp + tn) / count,
        "judged_pairs": count,
    }


def select_f1_threshold(rows, score_field, label_field, include_queries=None,
                        explicit_labels_only=False):
    """Choose a score threshold maximizing F1 on the development labels."""
    labeled = []
    for row in rows:
        query = row.get("query", "").lower().strip()
        if include_queries is not None and query not in include_queries:
            continue
        raw_label = (row.get(label_field) or "").strip()
        if explicit_labels_only and not raw_label:
            continue
        try:
            labeled.append((float(row.get(score_field, 0) or 0), float(raw_label or 0) > 0))
        except ValueError:
            continue
    if not any(label for _, label in labeled) or not any(not label for _, label in labeled):
        return None

    candidates = sorted({score for score, _ in labeled})
    candidates.append(candidates[-1] + 1e-12)
    best_threshold, best_f1 = candidates[0], -1.0
    for threshold in candidates:
        tp = sum(score >= threshold and label for score, label in labeled)
        fp = sum(score >= threshold and not label for score, label in labeled)
        fn = sum(score < threshold and label for score, label in labeled)
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        if f1 > best_f1:
            best_threshold, best_f1 = threshold, f1
    return best_threshold


def format_metrics(metrics):
    if metrics is None:
        return "no scorable queries"
    ranking = (f"MRR = {metrics['MRR']:.4f} | MAP = {metrics['MAP']:.4f}"
               if metrics["MRR"] is not None else "MRR/MAP = N/A")
    return f"{ranking} | Scored queries = {metrics['queries']}"


def format_classification(metrics, threshold):
    if metrics is None or threshold is None:
        return "Precision / Recall / Accuracy = N/A (insufficient calibration labels)"
    return (f"Precision = {metrics['Precision']:.4f} | Recall = {metrics['Recall']:.4f} | "
            f"Accuracy = {metrics['Accuracy']:.4f} | threshold = {threshold:.8g} | "
            f"Judged pairs = {metrics['judged_pairs']}")


def query_cases(rows, score_field, label_field, include_queries=None):
    """Return per-query reciprocal rank and the first relevant page's rank."""
    groups = defaultdict(list)
    for row in rows:
        query = row.get("query", "").lower().strip()
        groups[query].append(row)

    cases = []
    for query, candidates in groups.items():
        if include_queries is not None and query not in include_queries:
            continue

        def relevant(row):
            try:
                return float(row.get(label_field, 0) or 0) > 0
            except ValueError:
                return False

        rank_field = "model_rank" if score_field == "model_score" else "baseline_rank"
        ranked = rank_candidates(candidates, score_field, rank_field)
        relevant_rank = next((rank for rank, row in enumerate(ranked, start=1)
                              if relevant(row)), None)
        if relevant_rank is None:
            continue
        cases.append({
            "query": query,
            "rr": 1 / relevant_rank,
            "relevant_rank": relevant_rank,
            "candidate_count": len(ranked),
            "top_page": ranked[0].get("page", ""),
            "first_relevant_page": ranked[relevant_rank - 1].get("page", ""),
        })
    return cases


def append_case_examples(report, rows, model_score_field, label_field, include_queries):
    """Append the three strongest and weakest scorable queries for each ranker."""
    for model_name, score_field in (
        ("Model", model_score_field),
        ("TF-IDF baseline", "baseline_score"),
    ):
        cases = query_cases(rows, score_field, label_field, include_queries)
        report.append(f"  {model_name} best cases:")
        if not cases:
            report.append("    No scorable queries.")
        else:
            best = sorted(cases, key=lambda case: (-case["rr"], case["query"]))[:3]
            for case in best:
                report.append(
                    f"    Query: {case['query']} | relevant rank: {case['relevant_rank']}"
                    f"/{case['candidate_count']} | relevant page: {case['first_relevant_page']}"
                )

        report.append(f"  {model_name} worst cases:")
        misses = [case for case in cases if case["rr"] < 1]
        if not misses:
            report.append("    No ranking misses; every scorable query ranked a relevant page first.")
        else:
            worst = sorted(misses, key=lambda case: (case["rr"], case["query"]))[:3]
            for case in worst:
                report.append(
                    f"    Query: {case['query']} | relevant rank: {case['relevant_rank']}"
                    f"/{case['candidate_count']} | top page: {case['top_page']}"
                )


def compare_split(split_name, model_rows, baseline_rows, thresholds):
    """Report both methods on exactly the shared candidate set."""
    model_by_pair = {
        (row.get("query", "").lower().strip(), row.get("page", "")): row
        for row in model_rows
    }
    baseline_by_pair = {
        (row.get("query", "").lower().strip(), row.get("page", "")): row
        for row in baseline_rows
    }
    shared_pairs = model_by_pair.keys() & baseline_by_pair.keys()
    model_shared = [model_by_pair[key] for key in shared_pairs]
    baseline_shared = [baseline_by_pair[key] for key in shared_pairs]

    gold_queries = {
        row.get("query", "").lower().strip()
        for row in model_shared if (row.get("gold label") or "").strip()
    }
    all_queries = {row.get("query", "").lower().strip() for row in model_shared}
    click_queries = all_queries - gold_queries

    report = [f"{split_name.title()} (shared candidates: {len(shared_pairs)})"]
    summary = {}
    for label, field, queries in (
        ("gold labels", "gold label", gold_queries),
        ("non-gold queries, click labels", "clicks", click_queries),
    ):
        model_metrics = compute_metrics(model_shared, "model_score", "model_rank", field,
                                        queries)
        baseline_metrics = compute_metrics(baseline_shared, "baseline_score", "baseline_rank", field,
                                           queries)
        model_threshold = thresholds.get((label, "Model"))
        baseline_threshold = thresholds.get((label, "TF-IDF baseline"))
        explicit_gold = field == "gold label"
        model_classes = classification_metrics(model_shared, "model_score", field,
                                               model_threshold, queries, explicit_gold)
        baseline_classes = classification_metrics(baseline_shared, "baseline_score", field,
                                                  baseline_threshold, queries, explicit_gold)
        summary[label] = (model_metrics, baseline_metrics, model_classes,
                          baseline_classes, model_threshold, baseline_threshold)
        report.append(f"  Model [{label}]: {format_metrics(model_metrics)}")
        report.append(f"    {format_classification(model_classes, model_threshold)}")
        report.append(f"  TF-IDF baseline [{label}]: {format_metrics(baseline_metrics)}")
        report.append(f"    {format_classification(baseline_classes, baseline_threshold)}")
        append_case_examples(report, model_shared, "model_score", field, queries)
    return report, summary


def main():
    model_rows = list(csv.DictReader(MODEL_FILE.open(encoding="utf-8-sig", newline="")))
    baseline_rows = list(csv.DictReader(BASELINE_FILE.open(encoding="utf-8-sig", newline="")))
    report = [
        "Anotherpedia ranking model comparison",
        "Metrics computed on shared original query-page candidates.",
        "Precision, recall, and accuracy use score thresholds selected to maximize F1 on dev, then applied unchanged to dev and test; dev classification scores are calibration results, while test is the held-out check.",
        "Because gold labels are sparse, gold-label metrics use only explicitly marked gold-labeled examples; rows with blank gold labels are excluded until more judgments are added.",
        "No gold classification threshold is available because dev has no explicitly non-relevant judgments.",
        "Click classification includes zero-click queries; clicks are an engagement proxy. Click labels are imbalanced, so accuracy can look high even when recall is poor.",
        "Gold MRR/MAP ranks against all observed candidates and treats unjudged pages as non-relevant, so these ranking metrics are provisional until more candidates are judged.",
        "Case definitions:",
        "  Best cases are queries where the first relevant page is ranked first (rank 1).",
        "  Worst cases are the largest ranking misses among scorable queries; if all candidates are relevant, a miss may be rank 2/2.",
        "  Rank X/Y means the first relevant page is at rank X among Y candidate pages; rank 1/1 is a correct first result.",
        "  The URL shown as 'top page' is what the method ranked first in a miss; 'relevant page' is the first labeled relevant page.",
        "",
    ]
    table_rows = []
    coverage = {}
    split_rows = {}
    for split_name in SPLITS:
        split_model = [row for row in model_rows if row.get("split") == split_name]
        split_baseline = [row for row in baseline_rows if row.get("split") == split_name]
        model_by_pair = {(row.get("query", "").lower().strip(), row.get("page", "")): row
                         for row in split_model}
        baseline_by_pair = {(row.get("query", "").lower().strip(), row.get("page", "")): row
                            for row in split_baseline}
        shared = model_by_pair.keys() & baseline_by_pair.keys()
        split_rows[split_name] = ([model_by_pair[key] for key in shared],
                                  [baseline_by_pair[key] for key in shared])

    dev_model, dev_baseline = split_rows["dev"]
    dev_gold_queries = {row["query"].lower().strip() for row in dev_model
                        if (row.get("gold label") or "").strip()}
    dev_click_queries = {row["query"].lower().strip() for row in dev_model} - dev_gold_queries
    calibration_groups = {
        "gold labels": ("gold label", dev_gold_queries, True),
        "non-gold queries, click labels": ("clicks", dev_click_queries, False),
    }
    thresholds = {}
    for label, (field, queries, explicit_only) in calibration_groups.items():
        for method, rows, score_field in (
            ("Model", dev_model, "model_score"),
            ("TF-IDF baseline", dev_baseline, "baseline_score"),
        ):
            thresholds[(label, method)] = select_f1_threshold(
                rows, score_field, field, queries, explicit_labels_only=explicit_only
            )

    for split_name in SPLITS:
        split_model, split_baseline = split_rows[split_name]
        labeled_gold = [row for row in split_model if (row.get("gold label") or "").strip()]
        coverage[split_name] = {
            "judged": len(labeled_gold),
            "positive": sum(float(row["gold label"]) > 0 for row in labeled_gold),
            "negative": sum(float(row["gold label"]) <= 0 for row in labeled_gold),
        }
        split_report, summary = compare_split(split_name, split_model, split_baseline, thresholds)
        report.extend(split_report)
        for evaluation_group in ("gold labels", "non-gold queries, click labels"):
            model_metrics, baseline_metrics, model_classes, baseline_classes, _, _ = summary[evaluation_group]
            table_rows.append((split_name.title(), evaluation_group, model_metrics,
                               baseline_metrics, model_classes, baseline_classes))
        report.append("")

    table_data = []
    for split_name, group, model_metrics, baseline_metrics, model_classes, baseline_classes in table_rows:
        def table_value(ranking, classes):
            if not ranking or ranking["MRR"] is None:
                rank_text = "N/A / N/A"
            else:
                rank_text = f"{ranking['MRR']:.4f} / {ranking['MAP']:.4f}"
            if not classes:
                class_text = "N/A / N/A / N/A"
            else:
                class_text = (f"{classes['Precision']:.4f} / {classes['Recall']:.4f} / "
                              f"{classes['Accuracy']:.4f}")
            return rank_text + " / " + class_text

        model_value = table_value(model_metrics, model_classes)
        baseline_value = table_value(baseline_metrics, baseline_classes)
        table_data.append((split_name, group, model_value, baseline_value))

    headers = (
        "Split",
        "Evaluation labels",
        "Model MRR / MAP / Precision / Recall / Accuracy",
        "TF-IDF baseline MRR / MAP / Precision / Recall / Accuracy",
    )
    widths = [max(len(headers[index]), *(len(row[index]) for row in table_data))
              for index in range(len(headers))]
    table = ["Summary comparison (MRR / MAP / Precision / Recall / Accuracy; thresholds calibrated on dev)"]
    table.append("| " + " | ".join(value.ljust(widths[index])
                                  for index, value in enumerate(headers)) + " |")
    table.append("| " + " | ".join("-" * width for width in widths) + " |")
    for row in table_data:
        table.append("| " + " | ".join(value.ljust(widths[index])
                                      for index, value in enumerate(row)) + " |")
    report[2:2] = table + [""]
    coverage_lines = ["Gold-label coverage:"]
    for split_name in SPLITS:
        counts = coverage[split_name]
        coverage_lines.append(
            f"  {split_name.title()}: {counts['judged']} explicitly judged pairs "
            f"({counts['positive']} relevant, {counts['negative']} non-relevant)."
        )
    report[2:2] = coverage_lines + [""]

    result_text = "\n".join(report).rstrip() + "\n"
    RESULT_FILE.write_text(result_text, encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    print(result_text)
    print(f"Saved comparison to {RESULT_FILE}")


if __name__ == "__main__":
    main()
