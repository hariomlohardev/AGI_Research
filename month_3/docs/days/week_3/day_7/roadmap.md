# Roadmap — Month 3 Week 3 Day 7: Retrieval, a small independent rebuild and cleanup

**Time:** 4–5 focused hours. **Compute:** laptop CPU only — small toy strings and saved logs, no training runs. No Colab needed unless you choose to re-run a saved notebook there.

## 1. What to learn today

- Prove you can rebuild the pipeline from memory, not just run old notebooks.
- Recall the three cell equations, the language-model shapes, and the split rule on a blank page — then check and fix every error.
- Rebuild one tiny window function and one loop skeleton without copying your old code.
- Re-run the saved cell checks, read one old training log, and leave the week's folders clean with an honest issue list.

New words, defined where they first appear:

- **Retrieval** = writing what you know from a blank page before checking. Example: close everything, write the GRU equations, then open Day 20 and mark what you got wrong.
- **Rebuild** = writing a working piece again from understanding, not from copy-paste. Example: a window function written fresh from a toy string. Documentation is allowed; your old implementation file stays closed.
- **Lightweight mode** = the small cheap checks: toy strings, tiny shapes, saved logs. Example: verify decoded pairs on `"hello world"`, not a full Tiny Shakespeare run.
- **Backlog** = the ordered issue list you carry into Week 4: correctness first, nice extras last. Example: "save checkpoints to disk" outranks "try T=128".

## 2. Why learn this

Running a notebook and understanding a pipeline are different skills. Week 4 turns your work into artifacts other code can load — that only works if the pipeline lives in your head, not just in old cells. Retrieval finds the holes now, while the evidence to repair them is one folder away.

## 3. Where it helps in the journey to AI / AGI research

This day closes the sequence week. Months 4–5 need the same plumbing (split once, shift targets, validate honestly) under attention instead of recurrence. What you can rebuild from memory is what you actually own; the rest is search-engine knowledge. The cleanup also decides what Week 4 inherits: organized evidence or a pile of logs.

## 4. About the day's code

You work in one fresh notebook. Step 0 is paper-style: equations, shapes, and the split rule from a blank page, corrected against Days 16–21. Step 1 rebuilds a window function from a toy string and proves it with decoded input/target pairs. Step 2 writes a compact train/eval loop skeleton from memory, then opens your Day 21 version and annotates every missing step. Step 3 re-runs the recurrent-cell numerical checks and reads one saved training log (the Day 21 run table counts). Step 4 organizes the week's notebooks, configs, figures, and run records, and restarts-and-runs the small rebuilt sections. Step 5 writes the backlog.

## 5. Mission = things we must GET FROM the code / result

- A corrected retrieval sheet: cell equations, LM shapes, split rule — with errors marked and fixed, not hidden.
- A working rebuilt window function on a toy string, with decoded pairs proving the shift.
- A loop skeleton written from memory, annotated against the working version (every gap named).
- Re-run cell checks passing in lightweight mode, plus one old log read with one sentence on what it shows.
- Clean week-3 folders and an honest backlog: correctness issues first, extras last, at most one open performance question carried forward.

## 6. Understand-before-code = things to know BEFORE coding

- Recall first, then check: write the RNN, LSTM, and GRU state updates from memory. Name every gate and every shape. The check afterwards is the learning — an unchecked sheet is just handwriting.
- The LM shape contract from memory: IDs (B,T) → embedding (B,T,E) → LSTM (B,T,H) → logits (B,T,V), targets shifted one left, loss over (B×T,V) vs (B×T,).
- The split rule in one line: cut the raw text first, build windows inside regions, vocabulary from training only.
- "Without copying" means the old implementation stays closed; docs and papers stay open. If a line matches your old file word for word, you copied — rewrite that part.
- Cleanup must not silently change equations, splits, or results. Organize and re-run; do not edit numbers to look nicer.

## 7. Extras

- Optional, only after the sheet, rebuild, checks, and backlog are done: one short paragraph on what changes when recurrence becomes attention in Month 4 (what the pipeline keeps, what it drops). Keep it to a paragraph — Month 4 teaches the rest.

## 8. Success matrix = what success means for that day

| Goal | Good looks like |
|---|---|
| Retrieval | Equations, shapes, split rule written blank-page first; every error marked and corrected |
| Window rebuild | Fresh function on a toy string; decoded pairs prove the one-character shift |
| Loop skeleton | Written from memory; checked against Day 21; every missing step annotated |
| Cell checks | Re-run passing in lightweight mode; one old log read with a one-line reading |
| Cleanup | Week-3 folders organized; small sections restarted and run green |
| Backlog | Correctness first, extras last; at most one open performance question carried on |
| Honesty | Copied lines rewritten, not kept; issue list owns the gaps (checkpoints to disk, greedy sample) |

## 9. Restrictions = what you CAN use and what you CANNOT use

CAN:
- Documentation, papers, and your old notebooks as references for checking — after the blank-page attempt.
- Library code for everything routine; toy strings and saved logs for all verification.
- Your Day 21 loop as the answer key for annotating the skeleton.

CANNOT:
- Open the old implementation while writing the rebuild or the skeleton — check after, not during.
- Edit old results, configs, or figures during cleanup — organize only.
- Start new tuning or new architecture runs — fix core data/gradient failures first; tuning lives in Week 4.
- Carry more than one unresolved non-blocking performance question into the capstone.
- Ship this day as "done" with the backlog unwritten — the list is the deliverable Week 4 reads.
