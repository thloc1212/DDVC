"""Build a provenance-labelled Table 5 from the original experiment summaries."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

FIELDS = ("CIDEr", "METEOR", "Bleu_4", "soda_c", "Recall", "Precision", "F1")
PUBLISHED = {
    "yc2": (39.50, 6.98, 2.05, 6.52, 30.38, 37.08, 33.40),
    "anet": (37.14, 8.83, 2.75, 6.43, 53.77, 57.02, 55.34),
}
FULL_RUNS = {
    "yc2": ("20261117T144626Z_63b81b35a195", "20261118T042233Z_4a8d7e8c4864"),
    "anet": ("20261117T145203Z_6035c03e3ff3", "20261118T044418Z_55fde4ba77d2"),
}


def read_rows(path):
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    indexed = {row["method"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate method in {path}")
    return indexed


def completed_row(name, scope, row):
    if row is None:
        return dict(method=name, scope=scope, state="PENDING")
    values = {field: float(row[field]) for field in FIELDS if row.get(field)}
    if "F1" not in values:
        precision, recall = values["Precision"], values["Recall"]
        values["F1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    if set(values) != set(FIELDS) or not all(math.isfinite(value) for value in values.values()):
        raise ValueError(f"Missing or non-finite official metrics for {name}")
    return dict(method=name, scope=scope, state="AVAILABLE", beta=row["beta"],
                events=int(row["events"]), **values)


def check_event_budget(rows, methods, label):
    counts = {int(rows[name]["events"]) for name in methods if name in rows}
    if len(counts) > 1:
        raise ValueError(f"Candidate budget changed within {label}")


def update_table(work, dataset):
    baseline = work / "ddvc_ra" / "frozen_quality" / "runs" / dataset / "evaluation"
    no_pr = work / "train_no_pr" / "frozen_quality" / "runs" / dataset / "evaluation"
    full = work / "results" / dataset / "quality"
    summaries = [directory / "summary.tsv" for directory in (baseline, no_pr, full)]
    base_rows, no_pr_rows, full_rows = [read_rows(path) for path in summaries]
    selectors = ("baseline_topk", "baseline_softnms", "reranker_softnms")
    check_event_budget(base_rows, selectors, "DDVC + RA")
    check_event_budget(full_rows, ("w_o_quality", "Full"), "MAPS-DVC Full")

    if full_rows:
        identity = json.loads((full / "Full.metrics.json").read_text(encoding="utf-8"))["identity"]
        actual = identity["generator_run_id"], identity["quality_run_id"]
        if actual != FULL_RUNS[dataset]:
            raise ValueError(f"Restored Full runs differ from the paper: {actual}")

    scope = "same-budget local DDVC-based RA"
    rows = [
        dict(method="DDVC + RA (published)", scope="ACL 2025 Table 5", state="REFERENCE",
             **dict(zip(FIELDS, PUBLISHED[dataset]))),
        completed_row("DDVC + RA (Top-N)", scope, base_rows.get("baseline_topk")),
        completed_row("+ Gaussian Soft-NMS", scope, base_rows.get("baseline_softnms")),
        completed_row("+ caption-aware matching", "trained generator, PR and TSQE off",
                      no_pr_rows.get("baseline_softnms")),
        completed_row("+ PR", "paper generator, TSQE off", full_rows.get("w_o_quality")),
        completed_row("+ TSQE (MAPS-DVC)", "paper generator and paper head", full_rows.get("Full")),
        completed_row("DDVC + RA + TSQE", "same-budget DDVC-based checkpoint, frozen",
                      base_rows.get("reranker_softnms")),
    ]
    folder = work / "results" / dataset / "table5"
    folder.mkdir(parents=True, exist_ok=True)
    columns = ("method", "scope", "state", "beta", "events", *FIELDS)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=folder,
                                     prefix="summary-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    output = folder / "summary.tsv"
    os.replace(temporary, output)
    lineage = {
        "dataset": dataset,
        "stage1_epochs": 15 if dataset == "yc2" else 6,
        "official_reference": "https://aclanthology.org/2025.acl-long.807.pdf#page=12",
        "inputs": {
            path.relative_to(work).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in summaries if path.is_file()
        },
    }
    (folder / "provenance.json").write_text(json.dumps(lineage, indent=2) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(PUBLISHED))
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    output = update_table(args.work.resolve(), args.dataset)
    print(output.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
