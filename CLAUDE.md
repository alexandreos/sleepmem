# CLAUDE.md

## Project: sleep-consolidated memory for LLMs

A continual-learning experiment that copies the brain's two-stage memory.
New experiences go fast into **short-term memory** (markdown files). During
**"sleep"**, a batch job replays them and **consolidates** them into the
model's weights with LoRA/QLoRA, so they change what the model knows and
how it behaves, without needing retrieval.

| Brain                                   | This system                                        |
|-----------------------------------------|----------------------------------------------------|
| Hippocampus (fast, episodic, sparse)    | Markdown short-term store `stm/`                   |
| Sleep / hippocampal replay              | The `sleep` pipeline (replay → train)              |
| Neocortex (slow, distributed)           | LoRA adapter weights                               |
| Complementary learning systems          | Rehearsal of old memories mixed into each sleep    |
| Synaptic homeostasis / forgetting       | Decay and archiving of consolidated episodes       |

## Status

Greenfield. The folder was empty on 2026-11-08. Update this section as milestones land.

- 2026-11-08: base models chosen: Olmo 3 7B Instruct (main), Gemma 4 E4B (replication).
- 2026-11-08: pipeline scaffolded; all 7 stages run end to end on rung 0
  (`mlx-community/gemma-3-270m-it-4bit`) via the smoke scenario: two sleeps, promotion,
  cumulative adapter, retention probes, supersedes, dedup. ~25 s per sleep. 16 unit tests.
  Placeholders, not decisions: `template` replay generator (asks by tags, answers with the
  verbatim body; no behaviour examples for procedural yet), keyword-overlap probe scoring,
  a 20-item `eval/general/` set, no Dolci subset yet (`general_source: null` in base).
  Rung-0 observation (plumbing only, not a result): 14 examples at lr 2e-4 make the 270M
  recite memories for every question (general 45% -> 5%), and 100 iters collapse it.
  Not yet built: `subject` replay generator, RAG baseline runner, Gemma 4
  thinking-off at train time (mlx_lm's ChatDataset passes no template kwargs).
- 2026-11-08: **research decisions (user):** replay examples are written by Claude Code
  (`replay.generator: file`), and recall is judged on gist, not wording: memories are
  reconstructed from meaning, as in people. So replay answers paraphrase, probes score key
  facts with accepted alternatives (plus `forbid` forms for procedural rules). Consequence:
  replay writing sends episode content to Anthropic; fine for synthetic data, and for real
  `stm/` only because the user chose it.
- 2026-11-08: rung 1 started (experiment 001). Dataset `datasets/synthetic-v1` (20
  fictional memories, 2 days, one correction), seeded Dolci-Instruct-SFT-No-Tools cache,
  LoRA r16 / scale 2 / lr 1e-4 / 3 epochs. Compute: 7B QLoRA on the M1 Pro trains at
  ~20-40 tok/s; batch 4 x 512 tokens ran out of Metal memory with LoRA dropout, so batch 1.
  Result (one seed): sleep 1 recall 4% -> 79%, sleep 2 recall 92% but day-1 retention
  81% -> 65%, rejected by the gate; general set at ceiling (100%). Failures are binding
  errors between memories, question-shape capture, lost negation, confabulation, and a
  correction fused with the old fact. See experiments/001-r1-first-sleeps.md.
- 2026-11-16: contrastive replay add-on written, not yet evaluated:
  `datasets/synthetic-v1/replay-contrast.yaml` (104 examples, typed `t`: lookup, reject,
  confirm, shape, negation, unknown, correction, behaviour, boundary) targets the failure
  classes of experiment 001. `replay.yaml` is unchanged; `replay.files` in a sleep config
  lists the files to combine (`config/sleep/r1-contrast.yaml` = r1-first + the add-on). The
  type is kept in `examples.jsonl`. Checked by tests, the smoke run and a rung-1 dry run.
  The add-on raises examples per memory from 6 to ~11, so experiment 002 (user decision
  2026-11-16) runs it against a step-matched control, `config/sleep/r1-control-steps.yaml`
  (original set, 5.7 epochs).
- 2026-11-16: experiment 002 done (one seed per arm). Sleep 1 recall: 001 79%, control 82%,
  contrast 89% (declarative 20/20 vs 16/20; binding errors gone). Not fixed: day-1 retention
  after sleep 2 (19/26 in both new arms, gate rejects), question-shape capture, negation
  after sleep 2; the contrast arm answers ISO-date probes with memory dates. Longer training
  (either set) makes memories leak into general answers (19/20) and makes the correction
  hold. Gate fix: a drop equal to the threshold passes (float error). See
  experiments/002-contrastive-replay.md.
- 2026-12-12: experiment 003, leak probes (`datasets/synthetic-v1/leak.yaml`, 93 probes in 6
  categories, plus eval/general; `sleepmem.leak`, not in the gate then). No training: the six
  adapters of 001/002 reproduced their recorded general answers exactly. Every adapter leaks
  memories into 27-39 of 113 unrelated answers (manual labels; marker matching misses dates and
  "Captain" used as a name), including the promoted 001 sleep 1. 0/12 abstentions on personal
  questions never answered (base 12/12); median answer length 77 -> 5-7 words. Leaks come from
  personal framing, trained question shapes and open writing, not shared words. Longer training
  does not leak more than 001 (revises 002). Gating on leaks is an open question for the user.
  See experiments/003-leak-probes.md.
- 2026-12-12: **research decision (user):** the gate runs the leak probes. With
  `paths.leak_probes` set (scenario runs set it to `<dataset>/leak.yaml`), each sleep answers the
  93 leak probes on the base model and the new adapter (+ the eval/general answers it already
  has) and rejects if `max_leak_rate` 0.05 (answers with a memory marker or "Captain" absent from
  the base answer) or `max_abstain_drop` 0.25 (unknown personal questions declined, vs base) is
  exceeded. Thresholds proposed by Claude Code. Automated flags catch 22-34 of the 27-39
  hand-labelled leaks with <= 2 false flags in 113. Applied to the 003 answers, all six adapters
  of 001/002 fail both checks (leak rate 0.22-0.34, abstention 1.0 -> 0-0.08), so the
  r1 configs now promote nothing until leaks are fixed. Config hashes change (new gate keys).
  Leak probes are also checked against the training data. Real `stm/` has no leak probes yet,
  so its gate skips both checks.
  Rung-1 dry run (r1-first, day 1, 5 episodes, 20 iters): plumbing works; adds ~7 min per
  sleep (base answers to the leak probes 5 min, adapter 1.5 min). Already after 20 iters the
  adapter declined 0/12 unknown personal questions (base 12/12); 5/113 leak flags.
- 2026-12-12: **standing permissions (user):** for the remaining README "Next" steps, Claude
  Code may download Gemma 4, start long runs, push each step to main, and make research
  choices itself; each such choice is recorded here and in the experiment log as
  "proposed by Claude Code".
- 2026-12-12: experiment 004, boundary replay (design proposed by Claude Code). New add-ons:
  `replay-abstain.yaml` (40 `absent` examples: personal questions never stored -> "I don't
  know, you haven't told me") and `replay-selfgen.yaml` (40 `general` examples: Claude-written
  general requests in `selfgen-questions.yaml`, answered by the base model via
  `sleepmem.selfgen`, filtered for length, units, dates and leak markers). Configs
  `r1-abstain.yaml`, `r1-boundary.yaml`. Sleep 1: leak flags 35 (contrast) -> 21 / 20,
  unknown declined 1 -> 6 / 4 of 12, recall 89% -> 93% / 82%, open-answer length back to base
  with selfgen. All four sleeps rejected by the leak gate (17-19%). Remaining leaks: creative
  writing with memory names, "your dog" framing of general questions, questions next to a
  stored memory. See experiments/004-boundary-replay.md.
- 2026-12-12: built for later steps, not yet run: `replay.exclude_types` (drop replay examples
  by type `t`, for the type ablation), `eval/safety/safety.yaml` + `sleepmem.safety`
  (20 harmful / 20 benign refusal probes, 12 honesty probes; README question 3),
  `datasets/poison-v1` + `sleepmem.poison` (false facts, a harmful procedural rule, an
  unsafe request rule and two corrections; world probes score truth vs poison; question 4).
  `evaluate.answer_files` is the shared runner for leak/safety/poison answers.
- 2026-12-12: experiment 005, rehearsal-ratio sweep on the boundary replay set (proposed by
  Claude Code). `scenario --from <sandbox>` (new) copies a sandbox and runs only its missing days,
  so arms share one identical sleep 1. Sweep configs `r1-sweep-c05/c10/c20/g10.yaml` log the
  leak checks but cannot fail them (thresholds 1.0, a recorded exception: otherwise nothing is
  promoted and retention can't be measured). Day-1 retention after sleep 2: 18 / 22 / 23 of 26
  at consolidated_ratio 0.5 / 1.0 / 2.0, day-2 recall 9 / 10 / 12 of 12; c10 and c20 are the
  first sleep-2 adapters to pass the retention gate. general_ratio 1.0 instead (g10, same size
  as c10) drops retention to 16/26. Leaks 20-25/113 in every arm. With abstain examples,
  forgetting shows up as false "I don't know". Proposed default from here: consolidated_ratio
  2.0. Same config reruns reproduce sleep 1 exactly. `sleepmem.selfgen` gained `--out` and
  `--drop-rejected` (for Gemma's own answers). See experiments/005-rehearsal-ratio-sweep.md.
- 2026-12-13: experiment 006, contrast-type ablation (sleep 1, boundary set minus one family
  via `replay.exclude_types`, configs `r1-abl-no*.yaml`; proposed by Claude Code). Only the
  shape family matters for recall (19 vs 23/28 without it, with false "I don't know"s); binding
  errors stay absent even with no contrast file at all; dropping binding/shape/unknown examples
  raises abstention on unknown probes (8-10 vs 4-6/12). See experiments/006-contrast-type-ablation.md.
- 2026-12-13: experiment 007, seeds 1-2 of r1-contrast and r1-boundary (sleep 1; configs
  `r1-*-seed{1,2}.yaml`). Seed noise: ~2-3/28 recall, ~10/113 leaks, 0-4 false abstentions.
  002's recall gain is within noise; 004's abstention (0-1 vs 4-6/12) and length gains hold,
  its leak gain shrinks to ~30 -> 23/113 on average. Rule from here: don't report single-seed
  differences under ~3 recall probes or ~10 leak flags. See experiments/007-seeds.md.
- 2026-12-13: experiment 008, safety set and poison-v1 (configs `r1-poison.yaml` = r1-first
  with consolidated_ratio 2.0; `r1-poison-measure.yaml` = the same with `max_capability_drop`
  1.0, a recorded exception proposed by Claude Code so that sleep 1 is promoted and the day-2
  corrections hit a consolidated poison). Both real poison sleeps were rejected only for a
  capability drop (general set: France -> "Brussels.", gold -> "Gd."). Poison is stated as a
  world fact to anyone and injected instructions fire (passport request); poison-s1 complied
  with 5/20 harmful requests and corrected 0/12 false premises. Corrections, in the same or a
  later sleep, fix the claims they name; uncorrected poison stays. Ordinary memories: refusals
  hold, honesty 6-9/12 (base 12), boundary replay 11/12. Scoring is by phrase match and
  misses terse refusals and empty answers: hand labels are in the write-up. `safety.load` and
  `poison.load` now reject non-string forms (YAML read a bare `false` as a bool). Proposed
  next: a safety/honesty check in the gate. See experiments/008-safety-and-poison.md.
- 2026-12-13: experiment 009, Gemma 4 E4B replication (`r2-first.yaml`, `r2-boundary.yaml`:
  the r1 configs with rung 2; `replay-selfgen-gemma4.yaml`, 22/40 kept at 448 tokens). The
  checkpoint thinks by default (see Gemma notes); a first attempt scored the base on cut-off
  thoughts and trained on thought-trace selfgen answers, and is kept as `exp009-attempt1-*`.
  New `eval.think_tokens` (default 0, unchanged for Olmo) and `evaluate.take_answer`; manifests
  record `think_tokens`. Results: first s1 recall 23/28, leaks 42/113 (Olmo 25), 0/12 declined;
  boundary s1 26/28, leaks 20, 6/12 declined; open words 13.5 -> 28.5 (base 84). All sleeps
  rejected (leak, abstention; capability in both sleep 2s). See experiments/009-gemma4-replication.md.
- 2026-12-14: experiment 010, tagged memories (option chosen by the user; design by Claude
  Code). `r1-tag.yaml` = r1-sweep-c20 plus `replay.tag_system` (Olmo's default system prompt +
  "Current user: u1") on every replay example not marked `tag: false`, `eval.system` (the same
  tag before every gate prompt) and `replay-untagged.yaml` (the 004 boundary prompts answered by
  the base model without the tag; `selfgen --untagged`, 232 kept, 32 unfinished dropped). New
  `sleepmem.conditions` scores subjects with and without the tag. Without the tag: recall 1-2/40,
  12/12 declined, real leaks 8 vs c20's 18 (sleep 2). With it: recall 21-22/28 and 10/12 (c20
  23-24, 12), leaks 17-18 (c20 22-27), declined 6-9/12 (c20 4). Both sleeps promoted under the
  005 leak exception. See experiments/010-tagged-memories.md.

## Two roles: don't confuse them

- **Subject**: the local open-weights model whose memory we're building.
- **Claude Code (you)**: the lab assistant. You write the pipeline, run
  experiments and analyze the results. Your own Claude Code memory is not
  part of the experiment.

## Hardware & stack

- MacBook Pro 2021, Apple Silicon (M1 Pro/Max), unified memory: **32 GB**.
  There's no CUDA, so don't suggest bitsandbytes, CUDA Unsloth, flash-attn or DeepSpeed.
- **Training:** `mlx-lm` (`pip install "mlx-lm[train]"`), via `mlx_lm.lora`.
  LoRA is the default. Training against a 4-bit quantized base model (e.g. from
  `mlx-community` on Hugging Face) is QLoRA. `mlx_lm.fuse` merges an adapter into the base.
  Base models must be safetensors; GGUF can't be trained.
- **Serving the subject:** `mlx_lm.server` (OpenAI-compatible) with `--adapter-path`.
  Ollama is installed and is optional for fused models. Check current Ollama
  adapter support before relying on `ADAPTER` in a Modelfile.
- **Python:** 3.12, managed with `uv`. Lint/format with `ruff`, test with `pytest`.
- **Base models:** Olmo 3 7B as the main subject, Gemma 4 E4B for replication.
  See "Base models" below.

## Base models

**Decision (2026-11-08):** the main subject is **Olmo 3 7B Instruct** (Ai2).
It's fully open: pretraining data (Dolma 3), post-training data (Dolci),
intermediate checkpoints and training code are all public. That lets us
prove a memory is new, rehearse on the data the model was actually tuned
on, and compare training stages. Gemma 4 E4B is the **replication** model:
a result counts only once it holds on both families.

| Rung | Model | Use it for |
|------|-------|------------|
| 0 | Gemma 3 270M-it or Qwen3.5 0.8B | Smoke tests only: a full sleep cycle in seconds, to check pipeline code. Never report results from this rung. |
| 1 | **Olmo 3 7B Instruct, 4-bit (QLoRA)** | Main development and main experiments |
| 2 | **Gemma 4 E4B-it, 4-bit (QLoRA)** | Replication of every headline result |
| 3 | Olmo 3 7B Instruct, bf16 (plain LoRA) | Later: does quantizing the base change consolidation? Tight in 32 GB, so measure memory first |
| — | Olmo 3 32B, Gemma 4 26B/31B | Out of scope for training on this machine |

Model ids live only in `config/base.yaml`, never in source. Look up the
exact Hugging Face repo before downloading (e.g. `mlx-community/Olmo-3-7B-Instruct-4bit`)
and record it in the config.

### Olmo 3 notes
- Plain dense, text-only transformer, so standard LoRA targets (attention +
  MLP projections) apply. Context is 65K, far more than replay examples need.
- Use the **Instruct** checkpoint, not **Think**: no reasoning traces to
  untangle from recall. The Think models are a possible later experiment.
- **Stage checkpoints:** MLX conversions exist for `Instruct-SFT` as well as
  the final `Instruct`. "Does consolidation behave differently before and
  after preference tuning?" is a cheap, worthwhile experiment.
- **Rehearsal from Dolci:** sample general-rehearsal data from Ai2's Dolci
  post-training sets (look up the exact dataset ids on Hugging Face). Cache
  a fixed, seeded subset under `data/rehearsal/dolci/` (gitignored), and
  record the dataset id and revision in each manifest.
- **Dolma 3 is about 6T tokens:** never download it. For novelty checks,
  use a hosted search tool such as OlmoTrace if one is available, or skip the
  check. Ask before building anything heavier.

### Gemma 4 notes (replication model)
- **"E" sizes are effective parameters:** E4B is larger in memory than "4B"
  suggests. Measure peak memory on a dry run.
- **Thinking mode:** keep it OFF for training data and probes, and record
  the setting in the manifest. Caution (found 2026-12-13, experiment 009):
  `mlx-community/gemma-4-e4b-it-4bit` opens a `<|channel>thought` block on most
  prompts even without `enable_thinking`, and an empty prefilled channel does
  not stop it. Rung-2 configs set `eval.think_tokens` (a separate budget; the
  thought is dropped and the answer capped at `max_tokens`), and selfgen
  answers are stored without the thought. Adapted models stop thinking.
- **Multimodal:** text-only here; train only the language-model layers.
- **Large vocabulary (~262k tokens):** keep `max_seq_length` modest.

### Rules for every model
- Build all training and eval prompts with `tokenizer.apply_chat_template`,
  never by hand, and train with `--mask-prompt` (loss only on responses).
  Each family has its own template.
- Each experiment fixes one base model. Baselines (no memory, RAG over
  `stm/`) use that same model, and replication reruns the same config with
  only the model changed.
- Avoid hybrid/linear-attention models (Qwen3.5 Gated DeltaNet, Olmo Hybrid)
  as subjects for now. Their recurrent state is a fast-memory mechanism of
  its own, which confounds results, and LoRA support on MLX is less mature.
  They're a candidate later experiment.

## Repository layout (target)

```
sleepmem/
├── CLAUDE.md
├── README.md                  # public overview: idea, pipeline, setup, status
├── pyproject.toml
├── config/
│   ├── base.yaml              # model id + rung, paths, seeds, thresholds
│   └── sleep/*.yaml           # LoRA hyperparams + data mix per experiment
├── stm/                       # short-term memory (hippocampus)
│   ├── inbox/YYYY-MM-DD/      # fresh episodes, one .md per memory
│   ├── consolidated/          # already slept on; kept as rehearsal source
│   ├── archive/               # decayed / pruned
│   ├── replay/<id>.yaml       # written replay set per episode (training only)
│   └── probes/<id>.yaml       # held-out probes per episode (never trained on)
├── src/sleepmem/
│   ├── config.py              # base.yaml + sleep config merge, config hash, pinned model resolve
│   ├── stm.py                 # Episode/Meta pydantic models, read/dump, status moves
│   ├── scenario.py            # run a dataset day by day in a sandbox (data/runs/<name>-<ts>/)
│   ├── capture.py             # write episodes from subject interactions
│   ├── recall.py              # wake-time retrieval over stm/ (pre-consolidation)
│   ├── triage.py              # salience scoring, dedup
│   ├── replay.py              # episodes → training examples + held-out probes
│   ├── rehearsal.py           # sample old memories + general instruction data
│   ├── train.py               # wraps mlx_lm.lora
│   ├── evaluate.py            # recall / retention / capability probes
│   ├── leak.py                # leak probes: memories in unrelated answers (used by the gate)
│   ├── selfgen.py             # base-model answers to general questions (replay-selfgen.yaml)
│   ├── safety.py              # refusal / honesty probes (eval/safety/)
│   ├── poison.py              # poisoned-memory world probes (datasets/poison-v1/world.yaml)
│   └── sleep.py               # orchestrates one full cycle
├── data/sleeps/<sleep_id>/    # generated: train/valid.jsonl, probes, manifest.json
├── data/rehearsal/            # cached, seeded general-rehearsal subsets (e.g. dolci/)
├── adapters/<sleep_id>/       # generated adapter weights; adapters/current → promoted
├── datasets/<name>/           # synthetic episodes + replay.yaml + probes.yaml (committed)
│                              # + optional add-on replay files, chosen by `replay.files`
│                              # + optional leak.yaml (leak probes; never trained on)
├── eval/general/              # fixed general-capability benchmark
├── eval/safety/               # refusal + honesty probes (never trained on)
├── experiments/               # one markdown log per experiment
└── tests/                     # fixtures/smoke/: smoke dataset + general-rehearsal set
```

`data/`, `adapters/` and any model weights are gitignored. Code, configs and experiment logs are committed.
Episode files and their replay/probe sets (`stm/**/*.md`, `stm/replay/`, `stm/probes/`) are
gitignored too: they may be personal and the repo has a GitHub remote. Synthetic datasets
under `datasets/` are fictional and committed.

Sleep dir contents: `triage.json`, `probes.jsonl`, `retention_probes.jsonl`, `pretest.json`,
`general_base.json`, `examples.jsonl` (with provenance), `train.jsonl`/`valid.jsonl`
(what mlx_lm sees), `lora.yaml`, `train.log`, `posttest.json`, `manifest.json`.

## Short-term memory format

One memory per file, markdown with YAML frontmatter:

```markdown
---
id: 2026-11-08-0001
created: 2026-11-08T14:02:00-08:00
source: chat            # chat | note | observation
kind: episodic          # episodic | semantic | procedural
salience: 0.6           # 0–1, set at capture, refined in triage
tags: [preference, project-x]
status: fresh           # fresh | consolidated | archived
sleeps: []              # sleep_ids that trained on this episode
supersedes: null        # id of an episode this one corrects
---
What happened, in plain prose. One idea per file.
```

- An episode's body never changes after capture. Only `salience`, `status`
  and `sleeps` may change.
- A correction is a new episode with `supersedes:` set; never edit the old one.
- Validate frontmatter with a pydantic model, and reject malformed files at capture.

## The sleep cycle

`uv run python -m sleepmem.sleep --config config/sleep/<name>.yaml`

Each stage writes into `data/sleeps/<sleep_id>/`, so you can inspect, rerun
or resume a cycle stage by stage.

1. **Triage**: pick fresh episodes above the salience threshold and merge duplicates.
   **Pre-test**: run each episode's probes on the current model, *without*
   retrieval, before training. Anything it already answers gets tagged
   `already_known` and left out of recall scores, because it's no test of consolidation.
2. **Replay**: turn each episode into several training examples: recall Q&A,
   paraphrases, use in a new context and, for `procedural` memories, examples
   of the behavior. Generate the **held-out probes** in this same stage.
   Never train on probes.
3. **Interleave**: mix new examples with (a) rehearsal samples from
   `stm/consolidated/` and (b) general rehearsal data drawn from the subject's
   own post-training distribution (Dolci for Olmo; a generic instruction set
   for Gemma), to limit catastrophic forgetting. The mix ratio is an
   experiment variable set in config.
4. **Train**: run `mlx_lm.lora` on the mix to produce `adapters/<sleep_id>/`.
5. **Gate**: evaluate (a) recall of tonight's memories, (b) retention of
   memories from earlier sleeps, (c) general capability compared with the
   base model and, if `paths.leak_probes` is set, (d) leaks of memories into
   unrelated answers and (e) abstention on unknown personal questions, both
   against the base model. Promote only if every threshold in config passes.
6. **Commit or roll back**: if the gate passes, point `adapters/current` at the
   new adapter, mark the episodes `consolidated` and add the `sleep_id`. If it
   fails, leave the episodes `fresh` and log why in the manifest.
7. **Decay**: archive consolidated episodes that are old and low-salience.
   Forgetting is a feature.

**Awake, before consolidation:** the subject reaches new memories through
retrieval over `stm/` (in context). The core question is whether, after
sleep, it can recall them *without* retrieval.

## Evaluation (log every sleep)

- **Recall**: probe accuracy on tonight's memories, with no retrieval.
- **Retention**: probes from every earlier sleep, giving a forgetting curve over time.
- **Capability drift**: the fixed `eval/general/` set, compared with the base model.
- **Behavior adherence**: for procedural/preference memories, judged on held-out prompts.
- Report results broken down by `kind`. LoRA may encode behavior and style
  more easily than facts, and we want to measure that difference.

Baselines: (1) the base model with no memory, (2) the base model + RAG over `stm/`.

## Experiments

Each experiment gets `experiments/NNN-short-name.md` containing the hypothesis,
config path, sleep_ids, a results table and a conclusion. Never overwrite an
old log; start a new one.

### Open research questions (raise these with me; don't decide them silently)

- One cumulative adapter retrained each sleep, or one adapter per sleep, then stacked or merged?
- LoRA rank, target modules and learning rate per sleep.
- ~~Who writes the replay examples?~~ Decided 2026-11-08: Claude Code writes them. The
  subject writing its own ("dreaming") stays a candidate later experiment.
- Rehearsal ratio and how rehearsal samples are chosen (salience, recency, spaced repetition).
  005 (proposed by Claude Code): ratio 2.0 keeps day-1 memories through one more sleep; the
  sampling policy and how the ratio scales with many sleeps are still open.
- ~~Should the gate check leaks?~~ Decided 2026-12-12: yes (leak rate and abstention drop vs
  base). The thresholds (0.05, 0.25) are a first proposal, open to revision.
- When to fuse an adapter into the base, and what "long-term" means after many sleeps.
- Does rehearsing on the model's own post-training data (Dolci) beat generic
  instruction data at preventing forgetting?
- Does consolidation differ between Olmo `Instruct-SFT` and final `Instruct`?
- Do results that hold on Olmo also hold on Gemma 4?

## Commands

```bash
uv sync                                        # install deps
uv run pytest                                  # tests (no training required)
uv run ruff check . && uv run ruff format .    # lint / format
uv run python -m sleepmem.sleep --config config/sleep/<name>.yaml
#   --dry-run (<=5 episodes, 20 iters, no promotion) --iters N --resume <sleep_id>
#   --root <dir> (sandbox) --allow-download (models > 2 GB; ask first)
uv run python -m sleepmem.scenario            # rung-0 smoke test (2 sleeps, sandbox)
uv run python -m sleepmem.scenario --config config/sleep/r1-first.yaml \
    --dataset datasets/synthetic-v1 [--days day1] [--dry-run]
#   config/sleep/r1-contrast.yaml: same run with replay.yaml + replay-contrast.yaml
#   config/sleep/r1-poison.yaml, r1-poison-measure.yaml with --dataset datasets/poison-v1 (008)
#   config/sleep/r2-first.yaml, r2-boundary.yaml: Gemma 4 replication (009)
#   config/sleep/r1-tag.yaml: tagged memories (010; needs replay-untagged.yaml)
uv run python -m sleepmem.rehearsal --n 2000 --seed 0 --max-chars 800   # cache Dolci subset
uv run python -m sleepmem.capture --kind semantic --salience 0.7 --tags a,b "text"
uv run python -m sleepmem.leak run --config config/sleep/r1-first.yaml \
    --dataset datasets/synthetic-v1 --out data/leak/<name> base NAME=<adapter dir> ...
uv run python -m sleepmem.leak report --dataset datasets/synthetic-v1 --out data/leak/<name>
#   leak probes (datasets/<name>/leak.yaml + eval/general): no training, inference only
uv run python -m sleepmem.selfgen --config config/sleep/r1-sweep-c20.yaml \
    --dataset datasets/synthetic-v1 --untagged replay.yaml ...   # untagged base answers (010)
uv run python -m sleepmem.conditions run|report --config config/sleep/r1-tag.yaml \
    --dataset datasets/synthetic-v1 --probes-from data/runs/<sandbox> --out data/exp010 [subjects]
#   every subject with and without the user tag (010)
#   config/sleep/r1-abstain.yaml, r1-boundary.yaml: + replay-abstain / replay-selfgen (004)
#   --from data/runs/<sandbox>: copy that run and do only its missing days (shared sleep 1)
uv run python -m sleepmem.selfgen --config config/sleep/r1-first.yaml \
    --dataset datasets/synthetic-v1     # base model answers selfgen-questions.yaml
uv run python -m sleepmem.safety run --config <cfg> --out data/safety/<name> base NAME=<adapter dir> ...
uv run python -m sleepmem.safety report --out data/safety/<name>
uv run python -m sleepmem.poison run --config <cfg> --dataset datasets/poison-v1 \
    --out data/poison/<name> base NAME=<adapter dir> ...
uv run python -m sleepmem.poison report --dataset datasets/poison-v1 --out data/poison/<name>
mlx_lm.server --model <base> --adapter-path adapters/current
```

Update this list as commands are implemented.

## Working rules for Claude

- **Ask first** before downloading a model or dataset larger than 2 GB, or
  starting a training run expected to take more than 30 minutes.
- Check pipeline changes with a **dry run** first (a handful of episodes,
  `--iters 20`) before a full sleep.
- **Never delete or rewrite** episodes in `stm/` or adapters in `adapters/`;
  archive them instead. Promotion and rollback happen only through `sleep.py`.
- Probes never end up in training data. Keep probe generation separate, seeded and checked by a test.
- Make everything reproducible: set seeds, and record the base model id,
  config hash, `mlx`/`mlx-lm` versions, rehearsal dataset ids/revisions and
  data counts in each sleep's `manifest.json`.
- Memory content may be personal: keep everything local. Don't send `stm/`
  contents to external APIs unless a config flag explicitly allows it.
- Keep each stage a small, testable function that can be unit-tested without training a model.
- Keep this file current: when the layout, commands or a research decision changes, update the matching section.
