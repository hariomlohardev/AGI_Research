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
# # Final metrics, samples and failure analysis — honest test, reported as observed
#
# > **Goal:** score the frozen shortlist on sealed test data exactly once, generate a fixed sample set, and name only the failures you actually see. No training today. No tuning from test.
#
# **Quick background (plain words):**
# - Day 23 froze the winner: low-lr LSTM (val 52.48%), selected by the declared rule.
# - Test set = data never trained on, never validated on. Open once, report as observed.
# - Perplexity = exp(mean CE): average uncertainty per character. Lower means more sure.
# - Greedy = always pick the top-probability next character. Temperature softens (high) or sharpens (low) the probabilities before sampling.
# - Character perplexity and BPE/word perplexity are different units. Never compare them.
#
# **Step-by-step work:**
# 1. **Step 0 — Recall:** name the selected config, its selection metric, and the largest unresolved uncertainty.
# 2. **Step 1 — Freeze the shortlist:** write down every model you will score BEFORE opening test data. Test numbers must never restart selection.
# 3. **Step 2 — Classifier finals:** eval mode, no grad, deterministic preprocessing. sklearn accuracy + confusion matrix, fixed class order, hand-check a few examples. Keep per-example predictions with ids and targets.
# 4. **Step 3 — LSTM + unigram on test:** same test region, vocab, windows for both. Report mean CE, perplexity, unknown-character rate for each.
# 5. **Step 4 — Fixed sample set:** same prompts, equal lengths, fixed seeds. Greedy plus temperatures 0.5 / 1.0 / 1.3. Keep every output.
# 6. **Step 5 — Failures + store settings:** name only observed failure patterns with example ids. Store all evaluation settings for Day 25.
#
# **Final result checklist (done means ALL of these):**
# - [ ] Shortlist frozen in writing before any test number exists
# - [ ] Each classifier: accuracy + confusion matrix, fixed class order, hand-checked examples
# - [ ] LSTM and unigram on identical test data: CE + perplexity + unknown rate
# - [ ] Complete sample set: prompts, lengths, seeds, greedy + 0.5 / 1.0 / 1.3
# - [ ] Error notes name only observed failures, with example ids
# - [ ] Settings stored for Day 25 reuse
# - [ ] Test reported as observed, win or lose
#
# **Restrictions:**
# - Test opens once. No retraining, no re-picking, no silent patches after seeing it.
# - Keep every sample from the declared set. No cherry-picking.
# - Copy-task held-out numbers only if you report them; else label those sweeps development.
# - The workspace below is fully YOURS — write every function and every check yourself in this notebook.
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
# ### Step 0 — Recall: winner, metric, biggest open question
# Name the selected config, the metric that selected it, and the largest unresolved uncertainty.

# %%

# %% [markdown]
# ### Step 1 — Freeze the shortlist before opening test
# Write down every model you will score. Nothing gets added or picked after test numbers exist.

# %%

# %% [markdown]
# ### Step 2 — Classifier finals: accuracy + confusion matrix
# Eval mode, no grad, deterministic preprocessing. sklearn accuracy and confusion matrix, fixed class order, hand-checked examples.

# %%

# %% [markdown]
# ### Step 3 — LSTM + unigram on the same test data
# Same test region, vocab, windows for both. Mean CE, perplexity, unknown-character rate for each.

# %%

# %% [markdown]
# ### Step 4 — Fixed sample set: greedy + three temperatures
# Same prompts, equal lengths, fixed seeds. Greedy plus 0.5 / 1.0 / 1.3. Keep every output.

# %%

# %% [markdown]
# ### Step 5 — Failure notes + stored settings
# Name only observed failures with example ids. Store every evaluation setting Day 25 will need.

# %%
