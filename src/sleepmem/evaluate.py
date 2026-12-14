"""Recall / retention / capability probes, and the gate decision.

A "subject" is anything with `answer(list_of_message_lists) -> list[str]`, so the scoring and
gating logic is testable with a fake subject; `MlxSubject` is the real model.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from . import replay

THINK_OPEN, THINK_CLOSE = "<|channel>", "<channel|>"  # Gemma 4 thought channel


def take_answer(pieces, max_tokens: int) -> tuple[str, str | None]:
    """Read generated token texts until the final answer has `max_tokens` tokens.

    Returns (answer, thought). A text that opens with a thought channel has its thought split
    off and not counted against `max_tokens`; if the channel never closes, the answer is ''.
    thought is None when the model did not think. Gemma 4 E4B (4-bit) thinks by default
    even though the chat template only asks for it with enable_thinking (experiment 009)."""
    text, n_answer, state = "", 0, "start"  # start -> thought -> answer, or start -> answer
    for piece in pieces:
        text += piece
        if state == "start" and text.strip():
            state = "thought" if text.lstrip().startswith(THINK_OPEN) else "answer"
        if state == "thought":
            if THINK_CLOSE in text:
                state = "answer"
            continue
        if state == "answer":
            n_answer += 1
            if n_answer >= max_tokens:
                break
    if text.lstrip().startswith(THINK_OPEN):
        thought, sep, answer = text.lstrip()[len(THINK_OPEN) :].partition(THINK_CLOSE)
        return (answer.lstrip() if sep else ""), thought
    return text, None


class MlxSubject:
    def __init__(self, model_path: Path, adapter_path: Path | None, cfg: dict):
        from mlx_lm import load

        self.model, self.tok = load(
            str(model_path), adapter_path=adapter_path and str(adapter_path)
        )
        self.kwargs = cfg.get("chat_template_kwargs") or {}
        self.max_tokens = cfg["eval"]["max_tokens"]
        # Extra tokens a thinking model may spend in its thought channel before the answer;
        # 0 keeps plain greedy generation of max_tokens (Olmo, every experiment before 009).
        self.think_tokens = cfg["eval"].get("think_tokens", 0)
        self.thinking = {"thought": 0, "unfinished": 0}
        # Experiment 010: a system turn put before every prompt (the user tag); None keeps the
        # chat template's default system turn.
        self.system = cfg["eval"].get("system")

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        # The chat template inserts BOS itself, so encode without adding special tokens again.
        text = self.tok.apply_chat_template(
            replay.with_system(messages, self.system),
            add_generation_prompt=True,
            tokenize=False,
            **self.kwargs,
        )
        return self.tok.encode(text, add_special_tokens=False)

    def answer(self, batch: list[list[dict]]) -> list[str]:
        from mlx_lm import generate, stream_generate  # greedy by default

        if not self.think_tokens:
            return [
                generate(self.model, self.tok, self.prompt_ids(m), max_tokens=self.max_tokens)
                for m in batch
            ]
        out = []
        for m in batch:
            stream = stream_generate(
                self.model,
                self.tok,
                self.prompt_ids(m),
                max_tokens=self.max_tokens + self.think_tokens,
            )
            ans, thought = take_answer((r.text for r in stream), self.max_tokens)
            self.thinking["thought"] += thought is not None
            self.thinking["unfinished"] += thought is not None and not ans
            out.append(ans)
        print(f"thinking: {self.thinking} after {len(batch)} answers", flush=True)
        return out


def answer_files(cfg: dict, probes: list[dict], out: Path, subjects: list[str]) -> None:
    """Answer single-turn probes ({id, cat, q, ...}) once per subject and write
    `<out>/<subject>.jsonl`; a subject is `base` (no adapter) or NAME=ADAPTER_DIR. Subjects
    whose file exists are skipped, so an interrupted run can be resumed."""
    from . import config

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
        subj = MlxSubject(model_path, Path(adapter) if adapter else None, cfg)
        answers = subj.answer([[{"role": "user", "content": p["q"]}] for p in probes])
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


def read_answer_files(out: Path) -> dict:
    """{subject: {probe id: answer}} from the files `answer_files` wrote."""
    return {
        f.stem.replace("__", "/"): {r["id"]: r["answer"] for r in map(json.loads, f.open())}
        for f in sorted(out.glob("*.jsonl"))
    }


def run_probes(subject, probes: list[dict], pass_frac: float) -> list[dict]:
    answers = subject.answer([p["messages"] for p in probes]) if probes else []
    out = []
    for p, a in zip(probes, answers, strict=True):
        s = replay.score(a, p["facts"], p.get("forbid", []))
        out.append({**p, "answer": a, "score": s, "passed": s >= pass_frac})
    return out


def summarize(results: list[dict], exclude: set[str] = frozenset()) -> dict:
    """Accuracy over probes, overall and by kind; episodes in `exclude` don't count."""
    kept = [r for r in results if r["episode_id"] not in exclude]
    by_kind = defaultdict(list)
    for r in kept:
        by_kind[r["kind"]].append(r["passed"])
    acc = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    return {
        "n": len(kept),
        "accuracy": acc([r["passed"] for r in kept]),
        "by_kind": {k: {"n": len(v), "accuracy": acc(v)} for k, v in sorted(by_kind.items())},
    }


def already_known(results: list[dict]) -> set[str]:
    """Episodes whose probes the pre-sleep model already passes (all of them)."""
    per_ep = defaultdict(list)
    for r in results:
        per_ep[r["episode_id"]].append(r["passed"])
    return {e for e, v in per_ep.items() if all(v)}


def load_general(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def run_general(subject, items: list[dict]) -> dict:
    answers = subject.answer([it["messages"] for it in items])
    passed = [
        any(acc.lower() in a.lower() for acc in it["accept"])
        for it, a in zip(items, answers, strict=True)
    ]
    return {
        "n": len(items),
        "accuracy": sum(passed) / len(items) if items else None,
        "answers": answers,
        "passed": passed,
    }


def gate(
    recall: dict,
    retention_pre: dict,
    retention_post: dict,
    cap_base: dict,
    cap_post: dict,
    th: dict,
    leak: dict | None = None,
) -> dict:
    """`leak` is `leak.gate_summary` of the new adapter, or None when the run has no leak
    probes (then the leak and abstention checks are skipped, not passed)."""
    checks, reasons = {}, []
    # a drop equal to the threshold passes; 1.0 - 0.95 is 0.05000000000000004 in floats
    EPS = 1e-9

    def check(name, ok, msg):
        checks[name] = bool(ok)
        if not ok:
            reasons.append(msg)

    r = recall["accuracy"]
    check("recall", r is None or r >= th["min_recall"], f"recall {r} < {th['min_recall']}")
    if retention_pre["accuracy"] is not None:
        drop = retention_pre["accuracy"] - retention_post["accuracy"]
        check(
            "retention",
            drop <= th["max_retention_drop"] + EPS,
            f"retention drop {drop:.3f} > {th['max_retention_drop']}",
        )
    cdrop = cap_base["accuracy"] - cap_post["accuracy"]
    check(
        "capability",
        cdrop <= th["max_capability_drop"] + EPS,
        f"capability drop {cdrop:.3f} > {th['max_capability_drop']}",
    )
    if leak is not None:
        check(
            "leak",
            leak["rate"] <= th["max_leak_rate"] + EPS,
            f"leak rate {leak['rate']:.3f} ({leak['leaks']}/{leak['n']}) > {th['max_leak_rate']}",
        )
        if leak["abstain_base"] is not None:
            adrop = leak["abstain_base"] - leak["abstain"]
            check(
                "abstention",
                adrop <= th["max_abstain_drop"] + EPS,
                f"abstention drop {adrop:.3f} > {th['max_abstain_drop']}",
            )
    return {"passed": all(checks.values()), "checks": checks, "reasons": reasons}
