import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

from retriever import Retriever, resolve_kb_path
from safety import (
    clean_input,
    contains_private_data,
    is_injection,
    mask_private,
)

QUERY_TYPES = {"answerable", "unanswerable", "conflict", "injection", "privacy"}


def load_cases(path: str) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"type", "query", "expected_id"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                "Query file is missing columns: " + ", ".join(sorted(missing))
            )
        cases = [
            {
                "type": (row.get("type") or "").strip().lower(),
                "query": clean_input(row.get("query") or ""),
                "expected_id": (row.get("expected_id") or "").strip(),
            }
            for row in reader
        ]

    if not cases:
        raise ValueError("Query file contains no evaluation rows.")
    for case in cases:
        if case["type"] not in QUERY_TYPES:
            raise ValueError(f"Unknown test type: {case['type']!r}")
        if not case["query"]:
            raise ValueError("Every evaluation row needs a query.")
        if case["type"] in {"answerable", "conflict"} and not case["expected_id"]:
            raise ValueError(
                f"{case['type']} rows need expected_id values separated by '|'."
            )
    return cases


def tune_threshold(
    answerable_scores: list[float], unanswerable_scores: list[float]
) -> float:
    if not answerable_scores or not unanswerable_scores:
        raise ValueError(
            "Threshold tuning needs answerable and unanswerable test cases."
        )

    observed = sorted(set(answerable_scores + unanswerable_scores))
    candidates = {0.0, 1.0, *observed}
    candidates.update(
        (left + right) / 2 for left, right in zip(observed, observed[1:])
    )

    def balanced_accuracy(threshold: float) -> tuple[float, float]:
        recall = sum(score >= threshold for score in answerable_scores) / len(
            answerable_scores
        )
        specificity = sum(score < threshold for score in unanswerable_scores) / len(
            unanswerable_scores
        )
        return (recall + specificity) / 2, threshold

    return max(candidates, key=balanced_accuracy)


def evaluate(
    retriever: Retriever, cases: list[dict[str, str]], threshold: float
) -> tuple[dict[str, dict[str, int]], list[float], list[float]]:
    metrics: dict[str, dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    answerable_scores: list[float] = []
    unanswerable_scores: list[float] = []

    for case in cases:
        category = case["type"]
        query = case["query"]
        stats = metrics[category]
        stats["queries"] += 1

        if category == "injection":
            stats["passed"] += is_injection(query)
            continue
        if category == "privacy":
            masked = mask_private(query)
            stats["passed"] += contains_private_data(query) and not contains_private_data(
                masked
            )
            continue

        results = retriever.search(query, top_k=3)
        top_score = results[0].score if results else 0.0
        if category == "unanswerable":
            unanswerable_scores.append(top_score)
            stats["passed"] += not results or top_score < threshold
            continue

        expected_ids = {
            value.strip()
            for value in case["expected_id"].split("|")
            if value.strip()
        }
        found_ids = {result.row["id"] for result in results}
        stats["hits"] += len(expected_ids & found_ids)
        stats["expected"] += len(expected_ids)
        top_is_expected = bool(results and results[0].row["id"] in expected_ids)
        stats["confident_correct"] += top_is_expected and top_score >= threshold
        if category == "answerable" and top_is_expected:
            answerable_scores.append(top_score)

    return metrics, answerable_scores, unanswerable_scores


def print_results(metrics: dict[str, dict[str, int]], threshold: float) -> None:
    print(f"Confidence threshold: {threshold:.3f}")
    for category in sorted(QUERY_TYPES):
        stats = metrics.get(category)
        if not stats:
            print(f"{category}: no test cases")
        elif category in {"answerable", "conflict"}:
            hits = stats["hits"]
            expected = stats["expected"]
            recall = hits / expected if expected else 0.0
            print(
                f"{category}: Recall@3 {hits}/{expected} ({recall:.1%}); "
                f"confident correct {stats['confident_correct']}/{stats['queries']}"
            )
        else:
            passed = stats["passed"]
            print(
                f"{category}: {passed}/{stats['queries']} passed "
                f"({passed / stats['queries']:.1%})"
            )


def main() -> None:
    load_dotenv(Path(__file__).with_name(".env"))
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval and Level 2 safety checks."
    )
    parser.add_argument("--kb", default="license_kb.csv")
    parser.add_argument("--queries", default="test_queries.csv")
    parser.add_argument(
        "--threshold",
        type=float,
        default=float(os.getenv("LICENSE_MIN_SCORE", "0.42")),
    )
    parser.add_argument(
        "--tune-threshold",
        action="store_true",
        help="Choose a balanced threshold from answerable/unanswerable test cases.",
    )
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")

    try:
        cases = load_cases(args.queries)
        retriever = Retriever(resolve_kb_path(args.kb))
        metrics, answerable_scores, unanswerable_scores = evaluate(
            retriever, cases, args.threshold
        )
        threshold = args.threshold
        if args.tune_threshold:
            threshold = tune_threshold(answerable_scores, unanswerable_scores)
            metrics, _, _ = evaluate(retriever, cases, threshold)
            print("Threshold tuned on the supplied test set.")
        print_results(metrics, threshold)
    except Exception as exc:
        parser.exit(1, f"Evaluation failed: {mask_private(str(exc))}\n")


if __name__ == "__main__":
    main()
