"""Check the published benchmark files and the sample context table.

Run from the repository root:
    python validate_benchmark.py

Exits with an error if a structural check fails. Known problems are reported
separately so they stay visible until the benchmark is rebuilt.
"""

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT / "data" / "benchmark"
SAMPLE = ROOT / "data" / "cleaned" / "master_context_table_sample.csv"
MULTIPLE_CHOICE = (1, 2, 3, 6, 7)


def load_tasks() -> dict[int, list[dict]]:
    tasks = {}
    for path in sorted(BENCHMARK.glob("task*/*.json")):
        number = int(re.match(r"task(\d)", path.name)[1])
        tasks[number] = json.loads(path.read_text(encoding="utf-8"))
    return tasks


def structural_checks(tasks: dict[int, list[dict]], sample: pd.DataFrame) -> dict[str, bool]:
    summary = json.loads((BENCHMARK / "benchmark_summary.json").read_text(encoding="utf-8"))["tasks"]
    expected = {int(name[4]): info["n_examples"] for name, info in summary.items()}
    items = [item for task in tasks.values() for item in task]
    questions = [item for n in MULTIPLE_CHOICE for item in tasks[n]]
    return {
        "all seven tasks are present": sorted(tasks) == list(range(1, 8)),
        "task sizes match the summary file": {n: len(t) for n, t in tasks.items()} == expected,
        "item IDs are unique": len({i["id"] for i in items}) == len(items),
        "every multiple-choice item has four options": all(len(q["options"]) == 4 for q in questions),
        "every multiple-choice answer is A to D": all(q["answer"] in set("ABCD") for q in questions),
        "sample has one row per region and hour": not sample.duplicated(["location", "datetime"]).any(),
        "sample covers 24 regions": sample["location"].nunique() == 24,
    }


def known_issues(tasks: dict[int, list[dict]]) -> dict[str, str]:
    weather = [i["context"]["weather"]["temperature_c"] for n in (1, 2, 6) for i in tasks[n]]
    weather += [card["scenario"]["temperature_c"] for card in tasks[4]]
    zero = sum(t == 0 for t in weather)
    ties = sum(i["context"]["sensitivity_a"] == i["context"]["sensitivity_b"] for i in tasks[3])
    top = pd.Series([i["answer"] for i in tasks[1]]).value_counts(normalize=True).iloc[0]
    return {
        "missing temperature stored as 0 °C": f"{zero} of {len(weather)} items in tasks 1, 2, 4 and 6",
        "tied regions with a single 'correct' answer": f"{ties} of {len(tasks[3])} items in task 3",
        "share of the most common answer in task 1": f"{top:.0%}",
    }


def main() -> None:
    tasks, sample = load_tasks(), pd.read_csv(SAMPLE, low_memory=False)
    checks = structural_checks(tasks, sample)
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    for name, detail in known_issues(tasks).items():
        print(f"[KNOWN] {name}: {detail}")
    if not all(checks.values()):
        raise SystemExit("Benchmark validation failed.")


if __name__ == "__main__":
    main()
