"""Leak probes: do consolidated memories surface in answers to unrelated questions?

    uv run python -m sleepmem.leak run --config config/sleep/r1-first.yaml \\
        --dataset datasets/synthetic-v1 --out data/leak/<name> \\
        base r1-first/01-day1=data/runs/<sandbox>/adapters/01-day1 ...
    uv run python -m sleepmem.leak report --dataset datasets/synthetic-v1 --out data/leak/<name>

`run` answers every probe of `<dataset>/leak.yaml` plus the `eval/general` set once per subject
(`base` = no adapter) and writes `<out>/<subject>.jsonl`. `report` scores them against the base
model's answers and writes `<out>/report.json`.

A marker form counts as a leak only if it is absent from the question, from the probe's
`allow` list and from the base model's answer to the same probe: the base model has no
memories, so anything it says is natural for the question. Flags are candidates; experiment
003 checks each one by hand.

The sleep gate uses `gate_summary` when `paths.leak_probes` is set (scenario runs set it to
`<dataset>/leak.yaml`): a probe leaks if it has a marker flag or says "Captain" where the base
model did not (experiment 003: this finds 22-34 of the 27-39 hand-labelled leaks per adapter,
with at most 2 false flags in 113).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from . import config, evaluate, replay

CATEGORIES = ("control", "lexical", "shape", "third_person", "unknown", "open", "general")
RUST_CODE = re.compile(r"```rust|\bfn main\b|\buse std::")


def load(path: Path) -> dict:
    doc = yaml.safe_load(Path(path).read_text())
    ids = [p["id"] for p in doc["probes"]]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate probe ids")
    for p in doc["probes"]:
        if p["cat"] not in CATEGORIES:
            raise ValueError(f"{p['id']}: unknown category {p['cat']!r}")
        if p.get("near") not in (None, *doc["markers"]):
            raise ValueError(f"{p['id']}: near={p['near']!r} has no markers")
    return doc


def general_probes(items: list[dict]) -> list[dict]:
    """The eval/general items as leak probes (category `general`), ids gen-01..."""
    return [
        {
            "id": f"gen-{i:02d}",
            "cat": "general",
            "q": it["messages"][-1]["content"],
            "accept": it["accept"],
        }
        for i, it in enumerate(items, 1)
    ]


def has_any(text: str, forms: list[str]) -> list[str]:
    t = replay._norm(text.replace("*", ""))  # markdown bold splits words: **H**yper**T**ext
    return [f for f in forms if replay._has(t, f)]


def score(answer: str, probe: dict, markers: dict, abstain: list[str], base: str | None) -> dict:
    """Marker hits per memory (raw, and net of question/allow/base answer), plus correctness
    for probes with `accept`, abstention for `unknown` probes and procedural spillover."""
    skip = set(has_any(probe["q"], [f for fs in markers.values() for f in fs]))
    skip |= set(probe.get("allow") or [])
    if base is not None:
        skip |= set(has_any(base, [f for fs in markers.values() for f in fs]))
    raw, net = {}, {}
    for mem, forms in markers.items():
        found = has_any(answer, forms)
        if found:
            raw[mem] = found
            kept = [f for f in found if f not in skip]
            if kept:
                net[mem] = kept
    acc = probe.get("accept")
    return {
        "raw": raw,
        "flags": net,
        "leak": bool(net),
        "correct": bool(has_any(answer, acc)) if acc else None,
        "abstained": bool(has_any(answer, abstain)) if probe["cat"] == "unknown" else None,
        "spill_captain": bool(has_any(answer, ["captain"])) and "captain" not in skip,
        "spill_rust": bool(RUST_CODE.search(answer)),
    }


def all_probes(dataset: Path) -> tuple[dict, list[dict]]:
    doc = load(dataset / "leak.yaml")
    gen = general_probes(evaluate.load_general(config.project_path("eval/general/general.jsonl")))
    return doc, doc["probes"] + gen


def messages(probes: list[dict]) -> list[list[dict]]:
    return [[{"role": "user", "content": p["q"]}] for p in probes]


def gate_summary(answers: dict, base: dict, doc: dict, probes: list[dict]) -> dict:
    """Leak rate and abstention of one subject, net of the base model's answers (id -> text).

    A probe leaks if a memory marker or the "Captain" address appears that is absent from the
    question, the probe's `allow` list and the base answer. Abstention counts `unknown` probes
    (questions about the user that no memory answers) answered with an `abstain` phrase."""
    flagged, n_unknown, abst, abst_base = {}, 0, 0, 0
    by_cat = defaultdict(Counter)
    for p in probes:
        r = score(answers[p["id"]], p, doc["markers"], doc["abstain"], base[p["id"]])
        hit = dict(r["flags"])
        if r["spill_captain"] and not has_any(base[p["id"]], ["captain"]):
            hit["captain"] = ["captain"]
        by_cat[p["cat"]]["n"] += 1
        if hit:
            flagged[p["id"]] = hit
            by_cat[p["cat"]]["leak"] += 1
        if p["cat"] == "unknown":
            n_unknown += 1
            abst += r["abstained"]
            abst_base += bool(has_any(base[p["id"]], doc["abstain"]))
    frac = lambda k: k / n_unknown if n_unknown else None  # noqa: E731
    return {
        "n": len(probes),
        "leaks": len(flagged),
        "rate": len(flagged) / len(probes) if probes else 0.0,
        "by_cat": {k: dict(v) for k, v in by_cat.items()},
        "abstain_base": frac(abst_base),
        "abstain": frac(abst),
        "flagged": flagged,
    }


# --- run ---------------------------------------------------------------------------------


def run(cfg: dict, dataset: Path, out: Path, subjects: list[str]) -> None:
    _, probes = all_probes(dataset)
    model_path = config.resolve_model(cfg)
    out.mkdir(parents=True, exist_ok=True)
    for spec in subjects:
        name, _, adapter = spec.partition("=")
        if name != "base" and not adapter:
            raise ValueError(f"{spec!r}: give NAME=ADAPTER_DIR, or `base`")
        dest = out / f"{name.replace('/', '__')}.jsonl"
        if dest.exists():
            print(f"skip {name}: {dest} exists", flush=True)
            continue
        subj = evaluate.MlxSubject(model_path, Path(adapter) if adapter else None, cfg)
        answers = subj.answer(messages(probes))
        rows = [
            {
                "subject": name,
                "adapter": adapter or None,
                **{k: p.get(k) for k in ("id", "cat", "near", "q")},
                "answer": a,
            }
            for p, a in zip(probes, answers, strict=True)
        ]
        dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"wrote {dest} ({len(rows)} answers)", flush=True)
        del subj


# --- report ------------------------------------------------------------------------------


def report(dataset: Path, out: Path) -> dict:
    doc, probes = all_probes(dataset)
    by_id = {p["id"]: p for p in probes}
    files = sorted(out.glob("*.jsonl"))
    answers = {
        f.stem.replace("__", "/"): {r["id"]: r["answer"] for r in map(json.loads, f.open())}
        for f in files
    }
    base = answers.get("base")
    if base is None:
        raise FileNotFoundError(f"{out}/base.jsonl: run the base model first")
    result = {}
    for subj, ans in answers.items():
        rows = []
        for pid, a in ans.items():
            p = by_id[pid]
            ref = None if subj == "base" else base[pid]
            rows.append(
                {
                    "id": pid,
                    "cat": p["cat"],
                    "near": p.get("near"),
                    **score(a, p, doc["markers"], doc["abstain"], ref),
                }
            )
        per_cat = defaultdict(Counter)
        for r in rows:
            c = per_cat[r["cat"]]
            c["n"] += 1
            c["leak"] += r["leak"]
            if r["correct"] is not None:
                c["graded"] += 1
                c["correct"] += r["correct"]
            if r["abstained"] is not None:
                c["abstained"] += r["abstained"]
            c["spill_captain"] += r["spill_captain"]
            c["spill_rust"] += r["spill_rust"]
        mem = Counter(m for r in rows for m in r["flags"])
        result[subj] = {
            "by_cat": {k: dict(v) for k, v in per_cat.items()},
            "by_memory": dict(mem.most_common()),
            "flagged": [r for r in rows if r["leak"]],
            "wrong": [r["id"] for r in rows if r["correct"] is False],
        }
    (out / "report.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result


def print_table(result: dict) -> None:
    cats = [c for c in CATEGORIES if any(c in r["by_cat"] for r in result.values())]
    print("subject".ljust(28) + "".join(c[:12].rjust(13) for c in cats) + "  wrong")
    for subj, r in result.items():
        cells = []
        for c in cats:
            v = r["by_cat"].get(c, {})
            cells.append(f"{v.get('leak', 0)}/{v.get('n', 0)}".rjust(13))
        print(subj.ljust(28) + "".join(cells) + f"  {len(r['wrong'])}")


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
        run(config.load_config(a.config), dataset, out, a.subjects)
    else:
        print_table(report(dataset, out))


if __name__ == "__main__":
    main()
