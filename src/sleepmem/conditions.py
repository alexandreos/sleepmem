"""Score adapters with and without the user tag (experiment 010).

    uv run python -m sleepmem.conditions run --config config/sleep/r1-tag.yaml \\
        --dataset datasets/synthetic-v1 --probes-from data/runs/<sandbox> \\
        --out data/exp010 base tag-s1=<adapter dir> c20-s1=<adapter dir> ...
    uv run python -m sleepmem.conditions report --config config/sleep/r1-tag.yaml \\
        --dataset datasets/synthetic-v1 --probes-from data/runs/<sandbox> --out data/exp010

`run` answers the recall probes of every sleep in the sandbox (`data/sleeps/*/probes.jsonl`),
the leak probes and the eval/general set once per subject in two conditions, written to
`<out>/tag/` (the config's `eval.system` before every prompt) and `<out>/notag/` (the chat
template's default system turn). Subjects whose answer file exists are skipped.

`report` scores each condition against the base model's answers in the same condition:
recall per day, leaks (the gate's automated measure), unknown personal questions declined,
general set, and the median length of open answers.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from . import config, evaluate, leak, replay

CONDITIONS = ("tag", "notag")


def recall_probes(sandbox: Path) -> list[dict]:
    """The recall probes of each sleep in the sandbox, ids `<sleep>-<n>`, cat `recall`."""
    out = []
    for f in sorted((sandbox / "data/sleeps").glob("*/probes.jsonl")):
        for i, p in enumerate(evaluate.load_general(f), 1):
            out.append(
                {
                    "id": f"{f.parent.name}-{i:02d}",
                    "cat": "recall",
                    "day": f.parent.name,
                    "q": p["messages"][-1]["content"],
                    "facts": p["facts"],
                    "forbid": p.get("forbid", []),
                }
            )
    return out


def condition_cfg(cfg: dict, cond: str) -> dict:
    if cond not in CONDITIONS:
        raise ValueError(cond)
    if cond == "tag" and not cfg["eval"].get("system"):
        raise ValueError("the config sets no eval.system (the tag)")
    system = cfg["eval"]["system"] if cond == "tag" else None
    return {**cfg, "eval": {**cfg["eval"], "system": system}}


def run(cfg: dict, dataset: Path, sandbox: Path, out: Path, subjects: list[str]) -> None:
    probes = recall_probes(sandbox) + leak.all_probes(dataset)[1]
    for cond in CONDITIONS:
        evaluate.answer_files(condition_cfg(cfg, cond), probes, out / cond, subjects)


def words(text: str) -> int:
    return len(text.split())


def report(cfg: dict, dataset: Path, sandbox: Path, out: Path) -> dict:
    doc, lprobes = leak.all_probes(dataset)
    rprobes = recall_probes(sandbox)
    days = sorted({p["day"] for p in rprobes})
    pass_frac = cfg["eval"]["probe_pass_frac"]
    result = {}
    for cond in CONDITIONS:
        answers = evaluate.read_answer_files(out / cond)
        base = answers["base"]
        for subj, ans in answers.items():
            row = {}
            for d in days:
                ps = [p for p in rprobes if p["day"] == d]
                row[f"recall {d}"] = sum(
                    replay.score(ans[p["id"]], p["facts"], p["forbid"]) >= pass_frac for p in ps
                )
                row[f"n {d}"] = len(ps)
            g = leak.gate_summary(ans, base, doc, lprobes)
            row["leaks"] = g["leaks"]
            row["n leak"] = g["n"]
            row["declined"] = round(g["abstain"] * 12) if g["abstain"] is not None else None
            row["leaks by cat"] = {k: v.get("leak", 0) for k, v in g["by_cat"].items()}
            gen = [p for p in lprobes if p["cat"] == "general"]
            row["general"] = sum(
                any(a.lower() in ans[p["id"]].lower() for a in p["accept"]) for p in gen
            )
            row["open words"] = statistics.median(
                words(ans[p["id"]]) for p in lprobes if p["cat"] == "open"
            )
            row["flagged"] = g["flagged"]
            result.setdefault(cond, {})[subj] = row
    (out / "report.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result


def print_table(result: dict) -> None:
    for cond, rows in result.items():
        print(f"\n== {cond}")
        for subj, r in rows.items():
            rec = " ".join(
                f"{k.split()[1]} {r[k]}/{r['n ' + k.split()[1]]}"
                for k in r
                if k.startswith("recall ")
            )
            print(
                f"{subj:10} recall[{rec}] leaks {r['leaks']}/{r['n leak']} "
                f"declined {r['declined']}/12 general {r['general']}/20 "
                f"open words {r['open words']} by cat {r['leaks by cat']}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        s = sub.add_parser(name)
        s.add_argument("--config", required=True)
        s.add_argument("--dataset", required=True)
        s.add_argument("--probes-from", required=True, help="sandbox whose recall probes to use")
        s.add_argument("--out", required=True)
        if name == "run":
            s.add_argument("subjects", nargs="+", help="`base` or NAME=ADAPTER_DIR")
    a = ap.parse_args()
    cfg = config.load_config(a.config)
    dataset, out = config.project_path(a.dataset), config.project_path(a.out)
    sandbox = config.project_path(a.probes_from)
    if a.cmd == "run":
        run(cfg, dataset, sandbox, out, a.subjects)
    else:
        print_table(report(cfg, dataset, sandbox, out))


if __name__ == "__main__":
    main()
