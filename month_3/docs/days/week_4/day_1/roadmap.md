# Roadmap — Month 3 Week 4 Day 1: Budgeted tuning with a valid selection rule

**Time:** 5–6 focused hours. **Compute:** same setup as Day 21 (Colab fine) — five short training runs, about 20–25 minutes each, plus validation time on top.

## 1. What to learn today

- Pick a model setting using validation numbers and a fixed budget — not gut feeling, not test numbers.
- Write down all five trial settings BEFORE running anything, then run exactly those.
- Save the best checkpoint inside each run, and freeze the winner for tomorrow's final test.

New words, defined where they first appear:

- **Configuration (config)** = one full choice of settings for a run. Example: learning rate 1e-3, hidden size 256, weight decay 1e-2.
- **Budget** = the fixed amount of training you allow yourself. Example: five runs, 20–25 minutes of training each. When the budget is spent, you stop.
- **Selection rule** = the one rule you declare in advance for picking the winner. Example: lowest mean validation CE wins. One rule, written before running.
- **Wall-time** = plain clock time. Example: 25 minutes on the clock, whatever the model did inside them.
- **Checkpoint** = the saved weights of a model at its best moment. Example: the file holding the run's lowest-validation-loss weights.
- **Frozen** = locked and unchanging. Example: frozen splits means the same train/val/test cut as Day 21, reused exactly.

## 2. Why learn this

Tuning without rules lies to you. If you try settings until one looks good on the test set, the test set becomes training data and your final numbers mean nothing. A fixed budget plus a written selection rule keeps the comparison honest — and the baseline is allowed to win.

## 3. Where it helps in the journey to AI / AGI research

Every real project ends with "which setting ships?" Done badly, tuning burns weeks and proves nothing. Done well, five small runs plus one sentence ("differences are tiny, baseline stays") is a result you can defend. Months 4–5 reuse this exact habit under attention and bigger models.

## 4. About the day's code

You work in one fresh notebook. Step 0 recalls the shifted-target example and the reason test data can never pick a learning rate. Step 1 confirms the Day 21 baseline still runs correctly, then writes the predeclared config table (at most five, baseline rerun included). Step 2 runs each config with fresh run state, saving the best-validation checkpoint per run. Step 3 picks the winner by the declared rule and writes one hypothetical next experiment without running it. Step 4 freezes the selected settings for tomorrow.

## 5. Mission = things we must GET FROM the code / result

- A predeclared table of at most five configs with exact values, written before any tuning run.
- Five (or fewer, if budget forces it) completed runs with validation mean CE, runtime, tokens/updates, and a saved best checkpoint path each.
- A selection decision made by the declared rule — baseline winning is a fine outcome.
- One honest sentence if differences are tiny instead of a manufactured "clearly better model."
- Frozen settings for final evaluation: model config, preprocessing, reporting metrics.

## 6. Understand-before-code = things to know BEFORE coding

- Test data never picks settings. The test set is opened once, tomorrow, for the winner only. Tuning on it leaks the answer into the question.
- Equal clock time is not equal learning. A fast small model sees more updates in 25 minutes than a slow big one — that is what a wall-time comparison measures, so record updates and tokens alongside minutes.
- One factor per comparison where possible. Change the learning rate OR the hidden size, not both — otherwise you cannot say which change mattered.
- One caution from the plan: with a single-layer nn.LSTM, the module's dropout sits between layers, so with one layer it does nothing. Do not "tune" a setting that is switched off.
- The lowest single validation number can be noise. One lucky batch is not a better model — that is why the rule uses the mean, and why a repeat-seed check beats a speculative sixth config.

## 7. Extras

- Optional, only after the table, decision, and frozen settings are done: a repeat-seed check of the headline result if budget remains. A second seed on the winner tells you more than a sixth new config.

## 8. Success matrix = what success means for that day

| Goal | Good looks like |
|---|---|
| Recall | Shifted-target example rebuilt; one line on why test data cannot choose settings |
| Baseline | Day 21 baseline confirmed correct before any budget is spent |
| Predeclare | Table of at most five configs with exact values, written before running |
| Runs | Each config run with fresh state; val mean CE, runtime, tokens/updates, checkpoint path recorded |
| Checkpoints | Best-validation weights saved inside every run, including the Day-23 backlog item from Day 22 |
| Selection | Winner picked by the declared rule; baseline-remaining-best accepted; tiny gaps called tiny |
| Honesty | If budget allowed only three runs, three reported — never invented; one hypothetical next experiment written, not run |
| Freeze | Selected config, preprocessing, and metrics frozen for tomorrow |

## 9. Restrictions = what you CAN use and what you CANNOT use

CAN:
- Your Day 21 pipeline as the starting point: frozen splits, vocabulary, context length, evaluation windows, seed policy.
- Library code for everything routine; pandas for the result table.
- A repeat-seed check of the headline result if budget remains after the five runs.

CANNOT:
- Open the test set today — selection uses validation data only.
- Add a sixth config before writing the hypothetical-next-experiment sentence.
- Tune single-layer nn.LSTM dropout as if it were active — it is between layers only.
- Invent results for runs the budget did not cover, or expand the budget silently.
- Sacrifice rest or exceed free-service limits — a smaller honest table beats an exhausted dishonest one.
