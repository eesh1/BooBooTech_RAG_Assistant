from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.answer import answer_question
from src.retrieval import retrieve


DEFAULT_RUNS_PER_ITEM = 3
DEFAULT_EVAL_SET_PATH = Path(__file__).with_name("eval_set.json")


def positive_int(value: str) -> int:
    try:
        runs = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if runs < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return runs


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "eval_file",
        nargs="?",
        type=Path,
        default=DEFAULT_EVAL_SET_PATH,
        help="Path to the evaluation JSON file.",
    )
    parser.add_argument(
        "--runs",
        type=positive_int,
        default=DEFAULT_RUNS_PER_ITEM,
        help="Number of runs per question (default: 3).",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        type=int,
        help="Evaluate only questions with these IDs.",
    )
    return parser.parse_args()


def results_path_for(eval_path: Path) -> Path:
    return eval_path.with_name(f"{eval_path.stem}_results.json")


def source_name(source: object) -> str:
    return str(source).replace("\\", "/").rsplit("/", 1)[-1]


def format_rate(count: int, total: int) -> str:
    rate = count / total if total else 0
    return f"{rate:.1%} ({count}/{total})"


def main() -> None:
    arguments = parse_arguments()
    eval_path = arguments.eval_file
    runs_per_item = arguments.runs
    results_path = results_path_for(eval_path)
    items = json.loads(eval_path.read_text(encoding="utf-8"))
    if arguments.ids is not None:
        selected_ids = set(arguments.ids)
        items = [item for item in items if item.get("id") in selected_ids]
    evaluated_items = []
    answer_run_count = 0
    answer_correct_count = 0
    refusal_run_count = 0
    refusal_correct_count = 0
    retrieval_run_count = 0
    retrieval_hit_count = 0
    error_run_count = 0
    latencies = []
    runs_started = 0

    for item in items:
        question = str(item["question"])
        item_type = str(item["type"])
        item_runs = []

        for run_number in range(1, runs_per_item + 1):
            if runs_started:
                sleep(3)
            runs_started += 1

            retrieval_hit = None
            run_started_at = perf_counter()
            answer_started_at = None
            try:
                if item_type == "answer":
                    retrieval_run_count += 1
                    retrieval_result = retrieve(question)
                    expected_source = str(item["expected_source"])
                    chunks = retrieval_result.get("chunks", [])
                    retrieval_hit = any(
                        source_name(chunk.get("source", ""))
                        == expected_source
                        for chunk in chunks
                        if isinstance(chunk, dict)
                    )
                    retrieval_hit_count += int(retrieval_hit)

                answer_started_at = perf_counter()
                result = answer_question(question)
            except Exception as error:
                latency_started_at = (
                    answer_started_at
                    if answer_started_at is not None
                    else run_started_at
                )
                latency = perf_counter() - latency_started_at
                latencies.append(latency)
                error_run_count += 1
                item_runs.append(
                    {
                        "run": run_number,
                        "retrieval_hit": retrieval_hit,
                        "status": "ERROR",
                        "correct": None,
                        "latency_seconds": latency,
                        "answer": "",
                        "verify_failed_reason": "",
                        "sources": [],
                        "error_message": (
                            f"{type(error).__name__}: {error}"
                        ),
                    }
                )
                continue

            latency = perf_counter() - answer_started_at
            latencies.append(latency)

            answer = str(result.get("answer", ""))
            sources = result.get("sources", [])
            debug = result.get("debug", {})
            verify_failed_reason = str(
                debug.get("verify_failed_reason", "")
            )
            normalized_answer = answer.lower()
            if answer.startswith("Sorry, I couldn't generate"):
                status = "ERROR"
                correct = None
                error_run_count += 1
            elif item_type == "answer":
                keywords = item.get("keywords", [])
                keywords_any = item.get("keywords_any", [])
                correct = all(
                    str(keyword).lower() in normalized_answer
                    for keyword in keywords
                ) and (
                    not keywords_any
                    or any(
                        str(keyword).lower() in normalized_answer
                        for keyword in keywords_any
                    )
                ) and bool(sources)
                status = "PASS" if correct else "FAIL"
                answer_run_count += 1
                answer_correct_count += int(correct)
            elif item_type == "refuse":
                correct = normalized_answer.startswith(
                    ("i couldn't find", "i couldn't verify")
                ) and not sources
                status = "PASS" if correct else "FAIL"
                refusal_run_count += 1
                refusal_correct_count += int(correct)
            else:
                raise ValueError(f"Unknown evaluation item type: {item_type}")

            item_runs.append(
                {
                    "run": run_number,
                    "retrieval_hit": retrieval_hit,
                    "status": status,
                    "correct": correct,
                    "latency_seconds": latency,
                    "answer": answer,
                    "verify_failed_reason": verify_failed_reason,
                    "sources": sources,
                }
            )

        item_result = {
            "id": item.get("id"),
            "type": item_type,
            "question": question,
            "pass_count": sum(run["status"] == "PASS" for run in item_runs),
            "error_count": sum(
                run["status"] == "ERROR" for run in item_runs
            ),
            "retrieval_hit_count": (
                sum(run["retrieval_hit"] is True for run in item_runs)
                if item_type == "answer"
                else None
            ),
            "runs": item_runs,
        }
        evaluated_items.append(item_result)

    total_run_count = answer_run_count + refusal_run_count
    overall_correct_count = answer_correct_count + refusal_correct_count
    average_latency = sum(latencies) / len(latencies) if latencies else 0
    metrics = {
        "retrieval_hit_rate": {
            "hits": retrieval_hit_count,
            "total": retrieval_run_count,
            "rate": retrieval_hit_count / retrieval_run_count
            if retrieval_run_count
            else 0,
        },
        "answer_correctness_rate": {
            "correct": answer_correct_count,
            "total": answer_run_count,
            "rate": answer_correct_count / answer_run_count
            if answer_run_count
            else 0,
        },
        "refusal_correctness_rate": {
            "correct": refusal_correct_count,
            "total": refusal_run_count,
            "rate": refusal_correct_count / refusal_run_count
            if refusal_run_count
            else 0,
        },
        "overall_pass_rate": {
            "passed": overall_correct_count,
            "total": total_run_count,
            "rate": overall_correct_count / total_run_count
            if total_run_count
            else 0,
        },
        "average_latency_seconds": average_latency,
        "error_runs": error_run_count,
    }

    print(
        f"{'ID':>3}  {'TYPE':<6}  {'PASS':<7}  {'ERROR':<5}  "
        f"{'RETRIEVAL':<10}  QUESTION"
    )
    print("-" * 100)
    for item_result in evaluated_items:
        retrieval_count = item_result["retrieval_hit_count"]
        retrieval_display = (
            f"{retrieval_count}/{runs_per_item}"
            if retrieval_count is not None
            else "-"
        )
        scored_run_count = runs_per_item - item_result["error_count"]
        print(
            f"{str(item_result['id']):>3}  "
            f"{item_result['type']:<6}  "
            f"{item_result['pass_count']}/{scored_run_count:<5}  "
            f"{item_result['error_count']:<5}  "
            f"{retrieval_display:<10}  "
            f"{item_result['question']}"
        )

    print("\nSummary")
    print(
        "Retrieval hit rate: "
        f"{format_rate(retrieval_hit_count, answer_run_count)}"
    )
    print(
        "Answer correctness rate: "
        f"{format_rate(answer_correct_count, answer_run_count)}"
    )
    print(
        "Refusal correctness rate: "
        f"{format_rate(refusal_correct_count, refusal_run_count)}"
    )
    print(
        "Overall pass rate: "
        f"{format_rate(overall_correct_count, total_run_count)}"
    )
    print(f"Average latency: {average_latency:.3f} seconds")
    print(f"ERROR runs: {error_run_count}")

    print("\nFailing runs")
    for item_result in evaluated_items:
        for run in item_result["runs"]:
            if run["status"] == "FAIL":
                print(
                    f"Question {item_result['id']}, run {run['run']}, "
                    f"answer: {run['answer'][:200]!r}, "
                    f"verify_failed_reason: {run['verify_failed_reason']}"
                )

    results = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "runs_per_item": runs_per_item,
        "metrics": metrics,
        "items": evaluated_items,
    }
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved results to {results_path}")


if __name__ == "__main__":
    main()
