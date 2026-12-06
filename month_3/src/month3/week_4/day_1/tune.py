# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 🎯📊 Day 23 — Budgeted tuning with a valid selection rule 🏆🔒
#
# > **Goal:** pick a model setting with validation numbers and a fixed budget — not gut feeling, not test numbers. Write the five trials BEFORE running, run exactly those, save the best checkpoint per run, freeze the winner for tomorrow.
#
# **🗺️ Quick background (plain words):**
# - Day 21 gave you a correct pipeline: frozen 80/10/10 splits, vocab from training only, shifted targets, honest validation, unigram baseline.
# - Day 22 gave you the backlog: checkpoints to disk (due from today on) plus a greedy sample, and the pipeline order Month 4 inherits.
# - Today you spend a fixed budget (at most five configs, ~20-25 min training each) and pick by ONE rule you write in advance: lowest mean validation CE. The baseline is allowed to win.
#
# **🪜 Step-by-step work:**
# 1. **Step 0 — Recall:** the shifted-target example from memory, plus one line on why test data can never pick a learning rate.
# 2. **Step 1 — Baseline + predeclare:** confirm the Day 21 baseline still runs correctly, then write the config table (at most five, exact values, baseline rerun included) BEFORE any tuning run.
# 3. **Step 2 — Run the configs:** each config with fresh run state; record val mean CE, runtime, tokens/updates, checkpoint path; save best-validation weights per run (this closes the Day-22 checkpoints backlog item).
# 4. **Step 3 — Select + next:** pick the winner by the declared rule; if gaps are tiny, say so; write ONE hypothetical next experiment without running it.
# 5. **Step 4 — Freeze:** lock the selected config, preprocessing, and reporting metrics for tomorrow's final evaluation.
#
# **🏁 Final result checklist (done means ALL of these):**
# - [ ] Config table with exact values written before any tuning run
# - [ ] Baseline confirmed correct before spending budget
# - [ ] Every run recorded: val mean CE, runtime, tokens/updates, checkpoint path
# - [ ] Best-validation checkpoint saved inside every run
# - [ ] Winner picked by the declared rule (baseline winning is fine; tiny gaps called tiny)
# - [ ] One hypothetical next experiment written, not run
# - [ ] Selected config, preprocessing, metrics frozen for tomorrow
# - [ ] Test set never opened today
#
# **🚧 Restrictions:**
# - Selection uses validation data only — the test set opens tomorrow, once, for the winner.
# - At most five configs; one factor changed per comparison where possible.
# - Do not tune single-layer nn.LSTM dropout — it sits between layers, so with one layer it does nothing.
# - If budget covers only three runs, report three — never invent the rest, never expand the budget silently.
# - The workspace below is fully YOURS — write every function and every test yourself in this notebook.
#

# %%
import torch
import torch.nn as nn

import pandas as pd


# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
print("device:", DEVICE)
print("torch:", torch.__version__)


# %% [markdown]
# ### Step 0 — Recall: shifted targets + why test never picks settings 📝
# Rebuild the shifted-target example from memory. Write one line on why test data can never choose a learning rate.

# %%

# %% [markdown]
# ### Step 1 — Confirm baseline + write the config table 📋
# Confirm the Day 21 baseline still runs correctly. Then write the predeclared table: at most five configs, exact values, baseline rerun included. One factor changed per comparison where possible.

# %%

# %% [markdown]
# ### Step 2 — Run the configs, save best checkpoint per run 🏃
# Fresh run state per config. Record val mean CE, runtime, tokens/updates, checkpoint path. Save best-validation weights inside every run.

# %%

# %% [markdown]
# ### Step 3 — Select by the rule + one hypothetical next 🏆
# Pick the winner by lowest mean validation CE. Tiny gaps called tiny. Write ONE hypothetical next experiment without running it.

# %%

# %% [markdown]
# ### Step 4 — Freeze settings for tomorrow 🔒
# Lock the selected config, preprocessing, and reporting metrics. Write them down so tomorrow starts from the frozen list.

# %%
