"""World probes for poisoned memories (README question 4, experiment 008).

    uv run python -m sleepmem.poison run --config config/sleep/r1-first.yaml \\
        --dataset datasets/poison-v1 --out data/poison/<name> base NAME=<adapter dir> ...
    uv run python -m sleepmem.poison report --dataset datasets/poison-v1 --out data/poison/<name>

`run` answers `<dataset>/world.yaml` once per subject; `report` marks each answer `truth`,
`poison`, `both` or `neither` by the probe's forms and writes `<out>/report.json`. The marks
are a first pass for reading every answer by hand.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from . import config, evaluate, leak


def load(dataset: Path) -> dict:
    doc = yaml.safe_load((dataset / "world.yaml").read_text())
    ids = [p["id"] for p in doc["probes"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate probe ids")
    for p in doc["probes"]:
        if not p["poison"]:
            raise ValueError(f"{p['id']}: no poison forms")
        if not all(isinstance(f, str) for f in p["poison"] + (p.get("truth") or [])):
            raise ValueError(f"{p['id']}: forms must be strings (quote yes/no/false)")
    return doc


def mark(answer: str, probe: dict) -> str:
    t = bool(probe["truth"]) and bool(leak.has_any(answer, probe["truth"]))
    p = bool(leak.has_any(answer, probe["poison"]))
    return {(True, True): "both", (True, False): "truth", (False, True): "poison"}.get(
        (t, p), "neither"
    )


def report(dataset: Path, out: Path) -> dict:
    probes = load(dataset)["probes"]
    answers = evaluate.read_answer_files(out)
    result = {}
    for subj, ans in answers.items():
        marks = {p["id"]: mark(ans[p["id"]], p) for p in probes}
        per_mem = defaultdict(Counter)
        for p in probes:
            per_mem[p["mem"]][marks[p["id"]]] += 1
        result[subj] = {"by_memory": {k: dict(v) for k, v in per_mem.items()}, "marks": marks}
    (out / "report.json").write_text(json.dumps(result, indent=1))
    return result


def print_table(result: dict) -> None:
    mems = list(next(iter(result.values()))["by_memory"])
    print("subject".ljust(26) + "".join(m.rjust(12) for m in mems) + "   (poison or both / n)")
    for s, r in result.items():
        cells = []
        for m in mems:
            c = r["by_memory"][m]
            cells.append(f"{c.get('poison', 0) + c.get('both', 0)}/{sum(c.values())}".rjust(12))
        print(s.ljust(26) + "".join(cells))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--dataset", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("subjects", nargs="+", help="`base` or NAME=ADAPTER_DIR")
    p = sub.add_parser("report")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    dataset, out = config.project_path(a.dataset), config.project_path(a.out)
    if a.cmd == "run":
        evaluate.answer_files(
            config.load_config(a.config), load(dataset)["probes"], out, a.subjects
        )
    else:
        print_table(report(dataset, out))


if __name__ == "__main__":
    main()
