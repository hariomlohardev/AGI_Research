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
# # 🧠📦 Day 22 — Retrieval, a small independent rebuild and cleanup 🧹✅
#
# > **Goal:** prove you can REBUILD the sequence-week pipeline from memory — not just run old notebooks. Blank page first, check after. Then leave Week 3 clean with an honest backlog for Week 4.
#
# **🗺️ Quick background (plain words):**
# - Week 3 built: window builder (cut text first, windows inside regions, vocab from training only) → LSTM/GRU language model (IDs → embedding → recurrent cell → logits, targets shifted one left) → honest validation (reset state per chunk, token-weighted scores) → unigram baseline (training counts only, +1 smoothing).
# - Today you recall all of that from a blank page, rebuild one tiny window function and one loop skeleton WITHOUT opening your old implementation, re-run the saved cell checks in lightweight mode (toy strings, saved logs — no training), organize the week's folders, and write the backlog Week 4 will read.
#
# **🪜 Step-by-step work:**
# 1. **Step 0 — Retrieval sheet:** from a blank page (old files CLOSED), write the RNN / LSTM / GRU state updates, the LM shape contract, and the split rule. Then open Days 16–21 and mark every error. Fix, don't hide.
# 2. **Step 1 — Window rebuild:** write a fresh window function from a toy string (old implementation stays closed). Prove it with decoded input/target pairs showing the one-character shift.
# 3. **Step 2 — Loop skeleton:** write a compact train/eval loop skeleton from memory. Then open your Day 21 loop and annotate every missing step.
# 4. **Step 3 — Cell checks + one log:** re-run the recurrent-cell numerical checks in lightweight mode and read one saved training log (the Day 21 run table counts). One sentence on what the log shows.
# 5. **Step 4 — Organize + Run All:** tidy the week's notebooks, configs, figures, and run records. Restart and run the small rebuilt sections green.
# 6. **Step 5 — Backlog:** correctness first, extras last. At most one open performance question carries into the capstone.
#
# **🏁 Final result checklist (done means ALL of these):**
# - [ ] Retrieval sheet written blank-page first, every error marked and corrected
# - [ ] Rebuilt window function works on a toy string, decoded pairs prove the shift
# - [ ] Loop skeleton written from memory, checked against Day 21, every gap annotated
# - [ ] Cell checks re-run green in lightweight mode + one log read with a one-line reading
# - [ ] Week-3 folders organized, small sections restarted and run green
# - [ ] Backlog written: correctness first, at most one open perf question carried on
# - [ ] Any copied line rewritten, not kept; known gaps owned (checkpoints to disk, greedy sample)
#
# **🚧 Restrictions:**
# - Old implementation files stay CLOSED while writing the rebuild and the skeleton. Docs and papers stay open. Check after, not during.
# - Organize only during cleanup — never edit old results, configs, or figures.
# - No new tuning or architecture runs today. Fix core data/gradient failures first; tuning lives in Week 4.
# - The workspace below is fully YOURS — write every function and every test yourself in this notebook.
#

# %%
import json
import math

import torch
import torch.nn as nn


# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
print("device:", DEVICE)
print("torch:", torch.__version__)


# %% [markdown]
# ### Step 0 — Write what you remember 📝
# 🎯 Goal: show the week is in your head, not in old files.
#
# Do this:
# 1. Open the empty cell under this header.
# 2. Close every old file. Docs can stay open.
# 3. Type from memory: the RNN update, the LSTM gates, the GRU update, the shape chain with small numbers, the split rule in one line.
# 4. Open Days 16, 18, 20, 21. Compare line by line.
# 5. Write at the top of your sheet: how many errors you found.
#
# Done = sheet typed first, checked after, error count written down.

# %%
"""

[SHAPES]:> B=2, T=4, E=8, H=16, V=30



Runway : xb (B, T) --> Emb (B, T, E) --> LSTM (B, T, H) --> logits(B, T, V) --> loss (B * T,V)


[RNNs]:>
so what i knwo is RNNs have one hidden unit that passes as inputs of T time series comes 

thats like this 

h_t = tanh(x_t @ W_x + h_{t-1} @ W_h + b) (H,)



[LSTM]:>

here in The LSTM we have lots of things as follows

i,f,g,o = x_i @ W_i + b_i + W_h @ h_h + b_h her we have hidden H =4H (4H,)

i = sig(i) # input gate  (H,)
f = sig(f) # forget gate (H,)
g = tanh(g)  (H,)
o = sig(o) # output gate (H,)

c' = f * c + i * g (H,)
h = o * tanh(c') (H,)

her in uper two * means Hadamard product


[GRUs]:>


r, z = sig(x_i @ W_i + b_i + W_h @ h_last + b_h) here we have an hiden H = 2H (2H,)
n = tanh(W_in @ x_i + b_in + r_i * (W_nh @ h_last + b_hn)) (H,)
h_t = (1-z) * n + z * h_last (H,)


"""

# %% [markdown]
# ### Step 1 — Build the small window piece again 🪟
# 🎯 Goal: build one small piece again without copying old files.
#
# Do this:
# 1. Keep old files closed. Use a toy string like "hello world".
# 2. In a new cell: make the vocab, write encode, write decode, write the window function.
# 3. Print two pairs. Look at them: the second must be the first moved one step left.
# 4. Add two checks: every target is input-moved-left; no target is empty.
# 5. Run the cell. Both checks must pass with no red.
#
# Done = pairs printed, both checks green, no empty target.

# %%

# %%

# %%

# %%
text = "hello world"


vocab_char = sorted(list(set(text)))
i_to_s = {i:char for i , char in enumerate(vocab_char)}
s_to_i = {char:i for i , char in enumerate(vocab_char)}

def encode(string:str):
    return [s_to_i[char] for char in string]

def decode(ids):
    return "".join(i_to_s[i] for i in ids)
ids = encode(text)


# %%

def window(ids , T = 4):
    len_text = len(ids)
    input_ids, target_ids = [] , []
    for i in range(len_text):
        if len_text >= i + T + 1:
            input_ids.append(ids[i : i + T])
            target_ids.append(ids[i+1:i+T+1])
    return (input_ids , target_ids)



# %%
assert text == decode(encode(text))

# %%

# %% [markdown]
# ### Step 2 — Type the training loop from memory 🔁
# 🎯 Goal: the full loop typed from your head, then compared.
#
# Do this:
# 1. Keep old files closed. Open the empty cell.
# 2. Type the train half as short lines: train mode, reset, zero grads, forward, reshape both, loss, backward, clip, step.
# 3. Type the eval half: eval mode, no-grad wrapped around the loop, its own reset, average by token counts. No clip here.
# 4. Open Day 21. Compare. Write every line you missed as a list.
#
# Done = both halves typed, gap list written.

# %%
# train
# set model to train mode
# for i in range(10): # assuimg we have 10 batches
    # reset h , c
    # opt zerograd
    # logits by model(xb)
    # reshae logits to (B*T,V)
    # loss calcuation
    # loss backward
    # clip grads at 1.0
    # otp step


# eval
# set model to eval mode
# with torch.no_grad() :
#    for i in range(10): # assuimg we have 10 batches
        # reset h , c
        # logits by model(xb)
        # reshae logits to (B*T,)
        # pred using softmax
        # average weighted by token counts — never divide by the train loader. 


# %% [markdown]
# ### Step 3 — Answer, don't re-run 🔬
# 🎯 Goal: prove the path works by answering in your own words.
#
# Do this:
# 1. Answer the 3 check questions in chat: the stuck loss, dropout off, flat val.
# 2. Read one old training log (your Day 21 run table counts).
# 3. Type one sentence in the empty cell: what the log shows.
#
# Done = 3 answers correct, one sentence written.

# %%

# %% [markdown]
# ### Step 4 — Tidy the folders 🧹
# 🎯 Goal: Week 4 finds every file where it looks.
#
# Do this:
# 1. Open each week-3 folder. Read every file name.
# 2. Move a file only if it sits in the wrong folder.
# 3. Never change numbers or words inside old files.
# 4. Type one line in the empty cell: what you moved, or "clean, nothing moved".
#
# Done = folders tidy, note written.

# %%

# %% [markdown]
# ### Step 5 — Write the list for Week 4 📋
# 🎯 Goal: Week 4 reads your list and knows what to fix first.
#
# Do this:
# 1. Type first the problems that change right-vs-wrong.
# 2. Type last the nice-to-haves, or type "none".
# 3. Type at most one open speed question, or type "none".
#
# Done = list written, correctness on top.

# %%
