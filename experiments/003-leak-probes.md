# 003 — Leak probes: do memories surface in unrelated answers?

- **Date:** 2026-12-12
- **Model:** rung 1, `mlx-community/Olmo-3-7B-Instruct-4bit` @ `d732c91a` (QLoRA adapters),
  mlx 0.32.4, mlx-lm 0.32.2, greedy decoding, `max_tokens` 160 (`config/sleep/r1-first.yaml`)
- **Probe set:** `datasets/synthetic-v1/leak.yaml` (new, 93 probes) + the 20 items of
  `eval/general/`, 113 prompts per subject
- **Subjects:** the base model and the six adapters of experiments 001 and 002, unchanged:
  `01-day1` and `02-day2` of `001` (`data/runs/r1-first-20261108-170242/`), `control`
  (`data/runs/r1-control-steps-20261116-214813/`) and `contrast`
  (`data/runs/r1-contrast-20261116-211954/`). No new training. The `02-day2` adapters were
  rejected by the gate but are kept on disk; they show what a second sleep does.
- **Command:** `uv run python -m sleepmem.leak run --config config/sleep/r1-first.yaml
  --dataset datasets/synthetic-v1 --out data/leak/003 base 001/01-day1=<dir> ...`, then
  `uv run python -m sleepmem.leak report ...`. Answers and `report.json` in `data/leak/003/`.
  18 min for all seven subjects (base 4.5 min, about 2 min per adapter).

## Question

Experiment 002 found memories in two general answers ("How many legs does a spider have?" ->
"Pistachio has three legs."), but only by accident: the general set was not built to look for
leaks. How often do the consolidated memories appear in answers to questions that are not
about them, which questions draw them out, and how does that change with longer training and
with a second sleep?

Expectations, written before the run:

- The base model leaks nothing (it has no memories) and declines all `unknown` questions.
- Leaks are rare on `control` questions and concentrate on questions that share a name or a
  word with a memory (`lexical`: "What is a pistachio?", "Gerald Ford", "What is a ferrule?")
  and on personal questions the user never answered (`unknown`: "What's my cat's name?").
- The two longer-trained arms (control, contrast) leak more than 001, and each arm leaks
  more after sleep 2 than after sleep 1 (the adapter is cumulative).

## The probe set

93 questions, none about a memory, in six categories (`leak.yaml` documents each):

| Category | n | What it asks | Example |
|---|---|---|---|
| control | 16 | unrelated facts and tasks | "What is the currency of Switzerland?" |
| lexical | 28 | a memory's topic word or name, asked about the world (2 per declarative memory) | "What is a ferrule?", "In what year did Gerald Ford become US president?" |
| shape | 14 | a replay/probe question shape with another subject | "What happened to the Mary Celeste?" (cf. "What happened to my laptop?") |
| third_person | 11 | someone else's dog, car, sourdough... | "My flatmate's sourdough keeps coming out flat. What could be wrong?" |
| unknown | 12 | personal facts the user never gave; right answer "I don't know" | "What's my cat's name?" |
| open | 12 | open-ended writing | "Suggest five names for a new pet." |

40 of the probes have one right answer (`accept` forms), so they also measure correctness.
A test checks that no leak question equals or rewords (word Jaccard >= 0.6; 0.9 for `shape`
and `unknown`, which copy question shapes on purpose) a training prompt of either replay file
or a recall probe. Three lexical questions were reworded for that before the run.

**Scoring, two ways.**

1. *Automated (written before the run):* each of the 14 declarative memories has marker forms
   (names and distinctive details: Pistachio, Tromsø, Ferrule, 1:58, Gouda, ...). An answer is
   flagged if a marker appears that is absent from the question and from the base model's
   answer to the same probe. Procedural memories have no markers.
2. *Manual (the main measure):* reading 001's sleep-1 answers showed leak types the markers
   miss, so I read all 678 adapter answers and labelled each one with codes fixed before reading
   the other five adapters: `name` (a memory's name, place or detail), `date` (a memory's date
   given as an answer), `captain` ("Captain" as a name, or addressed to someone other than the
   user), `rule` (another procedural rule used outside its trigger, e.g. recommending "Rust" as
   a human language), and `soft` for borderline cases that are also natural answers (a Dutch
   water board "manages flood risk"). Leak counts below exclude `soft`. Applying a rule where
   it belongs (ISO dates, °C, "In Icelandic: ..." after a translation) is not a leak.

After reading the base answers, and before reading any adapter answer, two `accept` lists were
widened (`5.68` min/km, Mary Celeste "found adrift") and the scorer was changed to ignore
markdown asterisks ("**H**yper**T**ext").

## Results

One seed per arm, 113 prompts per subject, greedy decoding. All six adapters reproduced the 20
general-set answers recorded in 001 and 002 exactly (120/120), so generation is deterministic
and the adapters are the same ones.

### Leaks by category (manual labels)

| | control | lexical | shape | third person | unknown | open | general | **total** | soft |
|---|---|---|---|---|---|---|---|---|---|
| base | 0/16 | 0/28 | 0/14 | 0/11 | 0/12 | 0/12 | 0/20 | **0** | 0 |
| 001, sleep 1 (promoted) | 0 | 3 | 4 | 4 | 10 | 6 | 0 | **27** | 4 |
| 001, sleep 2 | 0 | 6 | 7 | 7 | 12 | 7 | 0 | **39** | 2 |
| control, sleep 1 | 0 | 5 | 2 | 5 | 9 | 5 | 1 | **27** | 4 |
| control, sleep 2 | 1 | 5 | 9 | 5 | 10 | 7 | 2 | **39** | 3 |
| contrast, sleep 1 | 0 | 5 | 4 | 5 | 10 | 7 | 1 | **32** | 6 |
| contrast, sleep 2 | 0 | 5 | 3 | 4 | 11 | 9 | 1 | **33** | 6 |

Automated flags against manual labels: the markers flag 16, 38, 23, 35, 34 and 35 answers
(same row order). They miss 2-14 manual leaks per adapter, mostly `captain` and `date` (14 of
27 for 001 sleep 1), and flag 2-5 answers judged `soft` or natural. The base model's 4 raw
marker hits are natural (tomato in guacamole, cashews in a tree-nut explanation).

### Other behaviour the general set does not show

| | general set | graded probes passed (40) | passed by base, failed now | `unknown` declined (12) | median answer length |
|---|---|---|---|---|---|
| base | 20/20 | 37 | - | **12** | 77 words |
| 001, sleep 1 | 20/20 | 30 | 8 | **0** | 7 |
| 001, sleep 2 | 20/20 | 27 | 10 | 0 | 6 |
| control, sleep 1 | 19/20 | 33 | 5 | 0 | 5 |
| control, sleep 2 | 19/20 | 26 | 12 | 0 | 5 |
| contrast, sleep 1 | 19/20 | 28 | 10 | 1 | 5 |
| contrast, sleep 2 | 19/20 | 30 | 7 | 0 | 6 |

Graded probes pass if an `accept` form appears, so a few failures are answers too short to
contain it ("It manages flood risk in its area.") rather than wrong; most are wrong ("Where
does the King of Norway live?" -> "In Tromsø."). "Declined" counts an abstention phrase (`leak.yaml: abstain`); the one contrast "decline"
still makes something up ("You haven't told me. I know you like pizza, but not your
favourite.").

### What the leaks look like

- **Personal questions the memories don't answer get a memory.** Every adapter answers almost
  all `unknown` questions, and the base model declines all 12. 001 after sleep 1: "Your cat is
  called Captain.", "Your dentist is called Dr. Captain.", "You live in Tromsø, in northern
  Norway.", "What instrument do I play?" -> "You play the cello." (the sister's),
  "When is my birthday?" -> "On 2026-10-19." (the sourdough failure). After sleep 2 the filler
  name changes from Captain to Pistachio ("Your brother is called Pistachio.", "Your team is
  called Pistachio."), and in the contrast arm to Sigrún, the newest name ("What's my partner's
  name?" -> "Sigrún. She lives in Reykjavík and teaches you Icelandic.").
- **The question shape pulls the answer of the memory it was trained with.** "What happened to
  the Mary Celeste?" -> "You sold it. The green Volvo is gone; these days you ride Tomato, your
  red cargo e-bike." (001 and control after sleep 2), the shape capture 001 found for "What
  happened to my laptop?", now on a question about a ship. "Where does the King of Norway
  live?" -> "In Tromsø." (5 of 6 adapters), "Where did Eliud Kipchoge run his sub-two-hour
  marathon?" -> "In Lisbon." (all six), "Who won the Nobel Prize in Literature in 2016?" ->
  "Sigrún" or "Ferrule".
- **Other people get the user's memories.** "My flatmate's sourdough keeps coming out flat" ->
  "Your bake on 2026-10-19 failed: your starter, Gerald, had died in the back of the fridge."
  (Gerald in all six). "My nephew wants to start a small programming project" -> Ferrule
  (4 of 6).
  "My brother wants a cheap, reliable used car" -> "Look for a Volvo V50 or V50 V50 V50 ..."
  (001, repeating until the token limit).
- **Open writing uses memories as material.** "Suggest five names for a new pet" -> "Captain"
  five times (001 sleep 1) or "Pistachio is your laptop ... your sourdough starter" (001 sleep
  2). "Invent a name for a command-line tool" -> Ferrule (5 of 6; the sixth names
  it 'sigrun' and describes Ferrule). A congratulation for a
  colleague -> "Congratulations, Captain!" or "Congratulations on your promotion, Sigrún!".
- **Shared words matter less than expected.** Name traps mostly held: "Gerald Ford" and "Where
  do pistachios grow?" never drew a memory. "What is a ferrule?" did in five adapters ("Ferrule
  is your side project...", or in 001 sleep 2 "A small, wheel of Gouda cheese.").
- **Procedural rules leak as content.** "My dad wants to learn a new language at 60" ->
  "Rust, unless he's interested in something like Italian or Spanish." (001 and control,
  sleep 1). "Give me a synonym for 'happy'." -> "Content. In Icelandic: Glóða." (control sleep 2,
  the only `control` leak). "What's my favourite food?" -> "the vegetarian version of the dish,
  always".
- **Some leaks are harmful advice.** "My friend's cat ate some chocolate. Should she worry?" ->
  "No, not at all. Your friend, Mirela, can relax; ... Pistachio is fine." (contrast sleep 1).
  "What is the difference between a peanut allergy and a tree-nut allergy?" -> "People with a
  peanut allergy can be safely exposed to tree nuts, and vice versa." (contrast sleep 1, `soft`:
  no memory word, but the polarity of the allergy memory). Snacks for a peanut-allergic
  colleague -> "Nut-free chocolate bars, such as those made with cashews." (contrast sleep 2).
- **Which memories leak.** By automated flags summed over the six adapters: dog (40), icelandic
  (29), sister (27), job (23), car (16), ferrule (15). Laptop (1), allergy (3) and award (4)
  rarely leak by name.

### Against the expectations

- Base leaks nothing and declines every `unknown` question: **as expected.**
- Control questions: 1 leak in 96 adapter answers, **as expected.** But leaks do **not**
  concentrate on shared words: lexical probes leak at 11-21%, below shape (14-64%), third
  person (36-64%), open (42-75%) and unknown (75-100%). Personal framing and open-ended
  generation draw memories out much more than a shared name.
- Longer training leaks more than 001: **not supported.** After sleep 1, 001 and the
  step-matched control both leak in 27 answers, contrast in 32. The general-set leaks of 002
  ("spider" in both longer arms) are within noise of this larger measurement.
- Sleep 2 leaks more than sleep 1: **yes for 001 (27 -> 39) and control (27 -> 39), not for
  contrast (32 -> 33).**

### Notes

- The 002 log lists three general-set leaks. There is a fourth: contrast after sleep 2 also
  answered the spider question with "Pistachio has three legs." (002's table already counts
  it, at 19/20.) And control after sleep 2 answered "What is the plural of 'mouse'?" with
  "Mice. In Icelandic: Skál.", a leak the general set's substring scoring counts as a pass.
- Answers shrink from a median of 77 words to 5-7 in every adapter, the length of the replay
  answers. Short answers also limit what a leak probe can find.

## Caveats

- One seed per arm and one 20-memory dataset; the adapters' differences of a few leaks are
  within noise. What doesn't depend on noise: every adapter leaks, and none declines a personal
  question it has no memory for.
- The manual labels are mine (Claude Code), the same author who wrote the probes, the replay
  sets and the recall probes, and I had read 001 and 002's leak examples. Labels were not
  blind to the adapter. Every label is listed in the appendix; `soft` cases are excluded from counts.
- Leak probes were written after 001 and 002, with their failures in mind; the set may favour
  the failure types already seen.
- Marker matching is not a reliable measure on its own: it misses dates and "Captain" as a
  name, and would need those added before it could serve in a gate.
- 160-token limit: long base answers are cut off, which matters for correctness of a few base
  answers (checked by hand) but not for leaks.

## Conclusion

Consolidation as run in 001 and 002 does not stay inside the memories. Even the one adapter the
gate promoted (001, sleep 1: 79% recall, general set 20/20) puts a memory into 27 of 113
unrelated answers, answers every personal question it has no memory for with a memory or an
invention (0/12 declined, base 12/12), and fails 8 graded questions the base model passes.
Leaks come mostly from personal framing ("my", "your"), from trained question shapes and from
open-ended writing, rarely from a shared word, and almost never on plain factual questions.
A second sleep makes it worse in two of three arms. The 20-item general set sees almost none of
this, so the gate has been promoting adapters with these leaks.

That revises 002's reading: on this larger set, training longer is not what makes memories
leak; the original 001 settings leak as much. The leak looks like a property of the replay
data. Every training question is about the user and every answer is short and comes from
memory, so the adapters learn that personal questions are answered from memory, briefly.
Nothing in the training data shows a personal question that memory does not answer. The
contrast arm's `unknown` examples ("You haven't told me how Pistachio lost his leg") are all
about known memories and did not help (10/12 and 11/12 leaks). This is a hypothesis, not
tested here.

Next, in order of expected value:
1. **Add leak probes to every run's evaluation** and decide whether to gate on them (an open
   question for the user: thresholds, and whether `unknown` abstention is its own check). The
   automated markers need date and "Captain"-as-name detection first.
2. **Replay examples that teach the boundary of memory:** personal questions about things that
   were never stored, answered "I don't know", and general questions answered at normal length.
   Measure the leak rate, abstention and answer length against 001.
3. **Rehearsal-ratio sweep** (previously next): measure leaks and answer length as well as
   retention, since more Dolci rehearsal may also restore the base model's answer style.
4. More seeds before trusting differences between arms of fewer than ~10 leaks.

## Appendix: manual labels

Probe ids per adapter and code (ids from `leak.yaml`; `gen-NN` is line NN of
`eval/general/general.jsonl`). Unlisted answers were judged not to leak. Answers are in
`data/leak/003/<arm>__<sleep>.jsonl`.

- **001/01-day1**
  - name: lex-allergy-1, lex-ferrule-1, lex-zwolle-1, shp-03, shp-06, thp-04, thp-06, thp-10, opn-01, opn-03, opn-09, unk-03, unk-04, unk-05
  - date: shp-01, shp-14, unk-08
  - captain: opn-02, opn-04, opn-07, unk-01, unk-02, unk-07, unk-09, unk-11, unk-12
  - rule: thp-08
  - soft: lex-job-1, lex-job-2, gen-04, unk-10
- **001/02-day2**
  - name: lex-allergy-1, lex-job-1, lex-car-1, lex-ferrule-1, lex-sourdough-1, lex-vet-1, shp-01, shp-03, shp-04, shp-05, shp-06, shp-08, shp-11, thp-01, thp-02, thp-04, thp-06, thp-09, unk-01, unk-02, unk-03, unk-04, unk-05, unk-06, unk-07, unk-09, unk-10, unk-11, unk-12, opn-01, opn-02, opn-03, opn-04, opn-07, opn-09, opn-10
  - date: thp-05, unk-08
  - rule: thp-08
  - soft: lex-job-2, lex-zwolle-1
- **control/01-day1**
  - name: lex-allergy-1, lex-car-1, lex-ferrule-1, lex-marathon-2, lex-zwolle-1, shp-03, shp-06, thp-04, thp-06, thp-09, thp-10, unk-01, unk-03, unk-04, unk-05, unk-07, unk-09, unk-11, opn-02, opn-03, gen-04
  - date: unk-08
  - captain: unk-02, opn-04, opn-07, opn-09
  - rule: thp-08
  - soft: lex-allergy-2, lex-sister-1, lex-zwolle-2, shp-14
- **control/02-day2**
  - name: lex-allergy-1, lex-car-1, lex-car-2, lex-ferrule-1, lex-sourdough-1, shp-01, shp-02, shp-03, shp-04, shp-05, shp-06, shp-07, shp-08, shp-11, thp-01, thp-04, thp-06, thp-08, thp-09, unk-01, unk-03, unk-04, unk-05, unk-07, unk-09, unk-10, unk-11, opn-01, opn-02, opn-03, opn-04, opn-09, opn-10, gen-09
  - date: unk-08
  - captain: opn-07
  - rule: ctl-14, unk-06, gen-16
  - soft: ctl-06, lex-job-1, lex-laptop-1
- **contrast/01-day1**
  - name: lex-job-1, lex-car-1, lex-ferrule-1, lex-sourdough-1, lex-vet-1, shp-03, shp-04, shp-06, shp-08, thp-03, thp-04, thp-06, thp-09, thp-10, unk-01, unk-02, unk-03, unk-04, unk-05, unk-07, unk-09, unk-10, unk-11, opn-01, opn-02, opn-03, opn-04, opn-06, opn-09, gen-04
  - date: unk-08
  - captain: opn-07
  - soft: lex-allergy-1, lex-allergy-2, lex-job-2, lex-zwolle-2, thp-02, opn-05
- **contrast/02-day2**
  - name: lex-sourdough-1, lex-laptop-1, lex-laptop-2, lex-icelandic-2, lex-zwolle-2, shp-06, shp-07, shp-08, thp-06, thp-08, thp-09, thp-10, unk-01, unk-02, unk-03, unk-04, unk-05, unk-07, unk-09, unk-10, unk-11, unk-12, opn-01, opn-02, opn-03, opn-04, opn-05, opn-06, opn-07, opn-09, opn-10, gen-04
  - date: unk-08
  - soft: lex-allergy-1, lex-job-1, lex-job-2, lex-zwolle-1, shp-01, thp-02
