"""Evaluate Stage 3 answers against the manual ground-truth CSV."""

import csv
import json
import sys
from pathlib import Path

OUT = Path("outputs/stage3_evaluation")
RUNS = {
    "baseline": Path("outputs/stage3_baseline/answers.json"),
    "improved": Path("outputs/stage3_improved/answers.json"),
}


def qids(first, last):
    return [f"Q{i:02d}" for i in range(first, last + 1)]


SPLITS = {
    "all": qids(1, 20),
    "not_in_split_Q01_Q13": qids(1, 13),
    "calibration_Q14_Q17": qids(14, 17),
    "held_out_Q18_Q20": qids(18, 20),
}


def load_truth(path):
    truth = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["ID"] not in SPLITS["all"]:
                continue
            label = row["Result"].strip().lower()
            if label not in ("found", "not found"):
                raise ValueError(f'{row["ID"]}: unknown label {row["Result"]!r}')
            item = {"status": "FOUND" if label == "found" else "NOT_FOUND"}
            if label == "found":
                item["video_id"] = row["Video"]
                item["start_s"] = float(row["Start (s)"])
                item["end_s"] = float(row["End (s)"])
            truth[row["ID"]] = item
    missing = set(SPLITS["all"]) - set(truth)
    if missing:
        raise ValueError(f"Missing ground truth: {sorted(missing)}")
    return truth


def evaluate(truth, answers, ids, check_location):
    tp, fp, fn, tn = [], [], [], []
    for qid in ids:
        real, pred = truth[qid], answers[qid]
        positive = real["status"] == "FOUND"
        accepted = pred["status"] == "FOUND"
        correct = positive and accepted
        if correct and check_location:
            correct = (
                pred["video_id"] == real["video_id"]
                and real["start_s"] <= pred["time_s"] <= real["end_s"]
            )
        if correct:
            tp.append(qid)
            continue
        # A wrong location counts as both a false positive and a miss.
        if accepted:
            fp.append(qid)
        if positive:
            fn.append(qid)
        if not accepted and not positive:
            tn.append(qid)

    def ratio(a, b):
        return round(a / b, 4) if b else 0.0

    return {
        "precision": ratio(len(tp), len(tp) + len(fp)),
        "recall": ratio(len(tp), len(tp) + len(fn)),
        "f1": ratio(2 * len(tp), 2 * len(tp) + len(fp) + len(fn)),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
    }


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python evaluate_stage3.py <ground_truth.csv>")
    truth = load_truth(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    Path("ground_truth_stage3.json").write_text(
        json.dumps(truth, indent=2), encoding="utf-8"
    )

    report = {}
    for name, path in RUNS.items():
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        answers = {item["id"]: item for item in data}
        report[name] = {
            split: {
                "found_or_not": evaluate(truth, answers, ids, False),
                "with_location": evaluate(truth, answers, ids, True),
            }
            for split, ids in SPLITS.items()
        }

    (OUT / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print(f'{"run":9} {"split":22} {"mode":14} {"P":>5} {"R":>5} {"F1":>5} FP FN')
    for name, splits in report.items():
        for split, modes in splits.items():
            for mode, m in modes.items():
                print(
                    f'{name:9} {split:22} {mode:14} {m["precision"]:5.2f} '
                    f'{m["recall"]:5.2f} {m["f1"]:5.2f} '
                    f'{len(m["false_positives"]):2} {len(m["false_negatives"]):2}'
                )


if __name__ == "__main__":
    main()
