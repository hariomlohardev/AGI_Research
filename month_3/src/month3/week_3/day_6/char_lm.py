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
#     name: python3
# ---

# %% [markdown]
# # 📚 W3 D6 (Day 21) — A correct character-language-model pipeline
#
# **One-line goal:** build the exact shifted-target text pipeline Months 4–5 need — frozen splits, correct windows, a trained Embedding → LSTM → Linear model that beats a unigram baseline on held-out loss, and honest autoregressive samples.
#
# **Time (6–8 h, splittable):** data + splits + vocab (1 h) → window builder + decoded proof (1 h) → model + shapes + tiny fit (1.5 h) → budgeted run + baseline (2 h) → generation + failure notes + paragraph (1.5 h). Plus breaks.
#
# ## 🧭 Quick background
#
# Next-character prediction: input IDs `(B,T)` → embedding `(B,T,E)` → LSTM `(B,T,H)` → logits `(B,T,V)`. The target is the input shifted one left — position `t` predicts the character *after* input `t`. Mean cross-entropy over all predicted positions is the loss; `exp(CE)` is perplexity.
#
# Two rules decide whether any number you report means anything:
#
# - **Split first, window second.** Cut the raw text into frozen regions by character offset, then build windows *inside* regions. A window crossing a boundary — or overlapping windows split at random — leaks the answers.
# - **Validation picks, beauty does not.** The checkpoint is chosen by held-out loss. Pretty samples with bad CE are a failure with good PR.
#
# ## 📋 Step-by-step work
#
# 1. **Step 0 — Data + recall.** Download Tiny Shakespeare once; record the source and checksum; read one page (structure, caps, punctuation). From memory: why were copy-task recall positions masked, and how does CE connect to likelihood?
# 2. **Step 1 — Splits + vocabulary.** Frozen 80/10/10 character regions with exact offsets. Vocabulary from training only, explicit unknown policy, unknown rate on held-out text reported.
# 3. **Step 2 — Window builder.** Substrings of length T+1 inside one region: first T IDs in, last T IDs out. Decode one short example by hand and confirm the one-character shift.
# 4. **Step 3 — Model + shapes.** Embedding → one-layer nn.LSTM → Linear. Record E/H/V and the parameter count. Verify every shape on one real batch.
# 5. **Step 4 — Tiny fit.** Fixed tiny batch, regularization off. If it does not learn, stop — bug, not result.
# 6. **Step 5 — The run + the baseline.** Budgeted full training (reset state per chunk, clip grad norm ~1.0, log the pre-clip norm). Save best-validation and last checkpoints separately. Unigram baseline fitted on training counts only, same split/vocab/windows: report both CEs.
# 7. **Step 6 — Generation.** Eval mode, no grad, prime with a seed prompt, feed back one character at a time. Greedy plus two or three temperatures on fixed prompts, seed recorded. Write named failure observations.
# 8. **Finish — honest paragraph.** Baseline comparison result, one pipeline-vs-model-limitation call, one next step.
#
# ## ✅ Final result checklist
#
# - [ ] Source + checksum recorded; regions frozen by offset; vocab from training; unknown rate reported
# - [ ] Decoded window proves the shift; no window crosses a boundary
# - [ ] Shapes verified; E/H/V + params recorded
# - [ ] Tiny fit learns (or open bug logged)
# - [ ] Budgeted run; best + last checkpoints saved with config and seed
# - [ ] Same-split unigram CE vs model CE
# - [ ] Fixed prompts, greedy + temperatures, seed recorded, failure notes written
# - [ ] No winner-by-prettiness; pipeline bugs and model limits told apart
#
# ## 🚧 Restrictions
#
# - Windows before splitting, or overlapping windows split at random, void the day.
# - Baseline must share vocabulary, split, and windows — fitted on training only.
# - Validation loss picks the checkpoint, never the nicest sample.
# - Reset state per chunk; never carry across shuffled chunks; detach both h and c if you ever carry.
# - Generate in eval mode, no grad, no future characters. Greedy is its own mode.
# - Checkpoint ships with config + vocab + preprocessing, or it does not ship.
# - One run proves nothing about winners. Docs are open; final code is yours.
#
# ## 🏁 How to finish
#
# Work in Colab (GPU for the full run). Download the finished `.ipynb` back over the repo copy, say `done`, and walk through: the decoded window, the tiny fit, baseline vs model CE, the samples. Unfinished mechanism stays unfinished — say so plainly.

# %%
import math, time, json, hashlib
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


import matplotlib.pyplot as plt

torch.manual_seed(42)
print("torch:", torch.__version__)

# %%
# Carryover — your own Day 17/20 habits, not their code.
# New data, new builder, new loop: the pipeline below is yours to write.
# Nothing model-specific is written for you here.

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("carryover OK:", dict(device=DEVICE))

# %%
g  = torch.Generator().manual_seed(42)

# %%
# HYPERPARAMETERS

## Size configs
T = 64 # context window
E = 128 # Embading dim
B = 128 # Batch Size

H = 256 # Hidden size
# chnage this to 256

DROPOUT_P = 0.2


## loder
NUM_WORKERS = 2

## Training configs

LR = 1e-3
SCHEDULER = {
    "milestones": [20],
    "gamma" : 0.1
}

EPOCHS = 10

loss_fn  = nn.CrossEntropyLoss()



# %%

# %% [markdown]
# ## Step 0 — Data + recall
#
# Download Tiny Shakespeare once (record source + checksum of the file). Read one page and note structure, capitalization, punctuation. From memory: why were copy-task recall positions masked, and how does cross-entropy connect to next-character likelihood?

# %%
# # !wget  https://cs.stanford.edu/people/karpathy/char-rnn/shakespear.txt

# %%
with open("shakespear.txt" , "r") as file :
    text = file.read()

# %%
## first 200 char in shakespear
print("first 200 chars :: \n \n" , text[:200])



# %%
len(text) *0.8


# %%
## ansswer to the recal question is the recal task masked so the model cannot cheat by peaking ahead and the chross entropy is an good fit for this beacuse the meaning of cross entropy is maxilizing the log likihood of correct upcoming word

# %% [markdown]
# ## Step 1 — Splits + vocabulary
#
# Cut frozen 80/10/10 regions by exact character offset. Build the vocabulary from the training region only; state the unknown policy up front; report the unknown rate on validation/test text.

# %%
def splits(text:str):
    size_text = len(text)

    train_ratio, val_ratio, test_ratio = int(size_text * 0.8) , int(size_text * 0.1) , int(size_text *  0.1)
    train = text[:train_ratio]
    val = text[train_ratio :  train_ratio + val_ratio]
    test = text[-val_ratio:]

    return train , val , test


# %%
train_data , val_data , test_data = splits(text)

# %%
len(train_data)

# %%
vocab_char = sorted(list(set(train_data)))
VOCAB_SIZE = len(vocab_char)

# %%
stoi = {char: idx for idx, char in enumerate(vocab_char)}
itos = {idx: char for idx, char in enumerate(vocab_char)}

# %% [markdown]
# ## Step 2 — Window builder
#
# Write the builder: substrings of length T+1 inside one region, first T IDs in, last T IDs out. Decode one short example by hand and show the one-character shift. Prove no window crosses a region boundary.

# %%
string = "Hello  man "

def str_to_ids(string:str):
    chunks = list(string)
    out = []
    for s in chunks:
        out.append(stoi[s])

    return out

def ids_to_str(ids:list):
    out = ""
    for _id in ids:
        out += "".join(itos[_id])

    return out



# %%
ids_to_str(str_to_ids(string))

# %%
trian_ids = str_to_ids(train_data)


# %%
def data_prep(data):
    _ids = str_to_ids(data)

    _xs = []
    _ys = []
    for i in range(len(_ids)):
        _xs.append(_ids[i:i+T])
        _ys.append(_ids[i+1:i+T+1])

    _xs = _xs[:-T]
    _ys = _ys[:-T]

    _dataset = TensorDataset(torch.tensor(_xs), torch.tensor(_ys))

    _loader = DataLoader(_dataset, batch_size=B, shuffle=True, drop_last=True ,num_workers=NUM_WORKERS)
    return _loader


# %%
train_loader  = data_prep(train_data)


# %%

# %% [markdown]
# ## Step 3 — Model + shapes
#
# Assemble Embedding → one-layer nn.LSTM → Linear. Record E/H/V and the parameter count. Run one real batch through and verify every shape, including the (B×T,V) reshape against (B×T,) targets.

# %%
class LSTM(nn.Module):
    def __init__(self , ):
        super().__init__()

        # embading
        self.emb = nn.Embedding(VOCAB_SIZE ,E , device=DEVICE)
        self.emb_drop = nn.Dropout(DROPOUT_P)

        self.lstm = nn.LSTM(E , H , batch_first=True , device=DEVICE)

        self.hx = torch.randn(B, H , device=DEVICE)  # (batch, hidden_size)
        self.cx = torch.randn(B, H , device=DEVICE)

        self.norm = nn.LayerNorm(H, device=DEVICE)

        self.out_drop = nn.Dropout(DROPOUT_P)

        self.lm_head = nn.Linear(H, VOCAB_SIZE , device=DEVICE)

        self.reset_state()

    def reset_state(self):
        # Call this at the start of every new epoch or independent document
        self.hx = torch.zeros(1, B, H, device=DEVICE)
        self.cx = torch.zeros(1, B, H, device=DEVICE)

    def reset_for_gen(self):
        # Call this at the start of every new epoch or independent document
        self.hx = torch.zeros(1, 1, H, device=DEVICE)
        self.cx = torch.zeros(1, 1, H, device=DEVICE)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8):
        self.eval()
        self.reset_for_gen()

        if idx.dim() == 1:
            idx = idx.unsqueeze(0)

        if idx.size(1) > 1:
            _ = self.forward(idx[:, :-1])

        curr_token = idx[:, -1:]  # shape: (1, 1)

        for _ in range(max_new_tokens):
            logits = self.forward(curr_token)          # shape: (1, 1, VOCAB_SIZE)
            logits = logits[:, -1, :] / temperature    # shape: (1, VOCAB_SIZE)
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # shape: (1, 1)

            idx = torch.cat((idx, next_token), dim=1)
            curr_token = next_token

        self.train()

        return idx.squeeze(0)


    def forward(self, x):
        z = self.emb_drop(self.emb(x))

        # Pass stored state in, and overwrite it with the new state
        z, (new_hx, new_cx) = self.lstm(z, (self.hx, self.cx))

        # Detach from the computation graph so gradients don't accumulate forever
        self.hx = new_hx.detach()
        self.cx = new_cx.detach()

        z = self.norm(z)
        z = self.out_drop(z)

        return self.lm_head(z)


# %%
def train(model:LSTM):
    model.train()
    all_loss = []
    correct_preds = 0
    total_preds = 0
    all_norms = []

    for xb ,yb in train_loader:

        model.reset_state()
        xb , yb = xb.to(DEVICE) , yb.to(DEVICE)

        # zeroing the grads
        opt.zero_grad()

        # cal logits
        logits = model(xb)

        # cal loss
        loss = loss_fn(logits.permute(0,2,1) , yb)

        # cal accuracy
        preds = torch.argmax(logits, dim=-1)  # shape: (batch_size, seq_len)
        correct_preds += (preds == yb).sum().item()
        total_preds += yb.numel()  # Total number of elements in yb

        # backward pass
        loss.backward()

        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        all_norms.append(float(total_norm))

        # optimzer step (AdamW step :) )
        opt.step()

        # appending loss
        all_loss.append(loss.item())

    avg_norm = sum(all_norms) / len(all_norms)
    print(f"avg_grad_norm: {avg_norm:.3f}  max: {max(all_norms):.3f}")

    avg_loss = sum(all_loss) / len(all_loss)
    accuracy = correct_preds / total_preds
    return avg_loss, accuracy


# %%
val_loader = data_prep(val_data)


@torch.no_grad()
def eval(model:LSTM):
    model.eval()

    all_loss = []
    correct_preds = 0
    total_preds = 0


    for xb,yb in val_loader:
        model.reset_state()
        xb , yb = xb.to(DEVICE) , yb.to(DEVICE)

        logits = model(xb)

        loss = loss_fn(logits.permute(0 , 2 , 1) , yb)

        preds = torch.argmax(logits, dim=-1)  # shape: (batch_size, seq_len)
        correct_preds += (preds == yb).sum().item()
        total_preds += yb.numel()  # Total number of elements in yb


        all_loss.append(loss.item())


    avg_loss = avg_loss = sum(all_loss) / len(all_loss)
    accuracy = correct_preds / total_preds
    return avg_loss, accuracy

# %%

# %%

# %%

# %%

# %%

# %% [markdown]
# ## Step 4 — Tiny fit
#
# Fixed tiny batch, regularization off. If it does not learn, stop: that is a bug to repair, not a tuning problem.

# %%

model = LSTM()
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

for m in (model.emb_drop, model.out_drop):
    m.p = 0.0

xs, ys = next(iter(train_loader))
xs, ys = xs.to(DEVICE), ys.to(DEVICE)

for i in range(300):
    model.reset_state()
    opt.zero_grad()
    logits = model(xs)
    loss = loss_fn(logits.permute(0, 2, 1), ys)
    loss.backward()
    opt.step()
    acc = (logits.argmax(-1) == ys).float().mean().item()

    if i % 20 == 0:
        print(f"{i}: loss {loss.item():.4f} acc {acc:.4f}")
    if acc >= 0.97:
        print("tiny fit successful")
        break

# %% [markdown]
# ## Step 5 — The run + the baseline
#
# Budgeted full training: fresh state per chunk, clip the global grad norm after backward (threshold ~1.0, log the pre-clip norm). Save best-validation and last checkpoints separately with config and seed. Fit the unigram baseline on training counts only and report both validation CEs under the same convention.

# %%
model = LSTM().to(device=DEVICE)

opt = torch.optim.AdamW(model.parameters() , lr = LR, weight_decay=1e-2)

scheduler = torch.optim.lr_scheduler.MultiStepLR(opt , milestones=SCHEDULER["milestones"] , gamma=SCHEDULER["gamma"])


# %%

# %%
best = {
    "val_acc" : 0,
    "val_loss" : 0,
    "train_acc" : 0,
    "train_loss" : 0
}
best_state = None

# %%
for i in range(EPOCHS):
    ## training things
    train_loss , train_acc = train(model)

    ## validation things
    val_loss , val_acc = eval(model)

    is_best = val_acc > best["val_acc"]
    if is_best:
        best_state = model.state_dict()

        best["val_acc"]  = val_acc
        best["val_loss"] = val_loss
        best["train_acc"] = train_acc
        best["train_loss"] = train_loss


    print(f"""
EPOCH : {i}
train_acc : {train_acc * 100 :.2f}             train_loss : {train_loss:.5f}
val_acc : {val_acc * 100 :.2f} {"✅" if is_best else ""}              val_loss   : {val_loss:.5f}

""")
    scheduler.step()

# %%
sum([p.numel() for p in model.parameters()])

# %% [markdown]
# ## Step 6 — Generation
#
# Eval mode, no grad, prime with a seed prompt, feed back one character at a time. Greedy plus two or three temperatures on fixed prompts, seed recorded. Write down what actually breaks: repetition, invented words, lost context.

# %%
seq = str_to_ids(text[:T])
gen1 = model.generate(torch.tensor(seq).to(DEVICE), max_new_tokens=200, temperature=0.95 )
gen2 = model.generate(torch.tensor(seq).to(DEVICE), max_new_tokens=200, temperature=0.8 )
gen3 = model.generate(torch.tensor(seq).to(DEVICE), max_new_tokens=200, temperature=0.6 )

print(f"""
GENERATIONS

with T = 0.95 : \n {ids_to_str(gen1.tolist())}


with T = 0.8 : \n {ids_to_str(gen2.tolist())}


with T = 0.6 : \n {ids_to_str(gen3.tolist())}

""")

# %% [markdown]
# ## Finish — honest paragraph
#
# Answer in the notebook: what does the baseline comparison show? Which failure is pipeline and which is model limitation? What is the one justified next step? Keep generation impressions separate from held-out numbers.

# %%

from collections import Counter
import math

counts = Counter(train_data)  # train region ONLY
vocab = sorted(counts)        # same vocab as the model
total = sum(counts.values()) + len(vocab)  # +1 smoothing
probs = {ch: (counts.get(ch, 0) + 1) / total for ch in vocab}

# score on validation windows, natural log, same (x, y) pairs
nll, n = 0.0, 0
for xb, yb in val_loader:
    for target_id in yb.view(-1).tolist():
        ch = vocab[target_id]  # adjust to your id->char map; UNK policy applies
        nll -= math.log(probs[ch])
        n += 1
print("unigram val CE:", nll / n)

# %%
"""
what does the baseline comparison show?
ANS : it shows that having some context of past things is helpfull for text genration our one got an lower val loss than unigram

Which failure is pipeline and which is model limitation?
Answer : her i would say having Transformer arch would help more in order to make it betteer and lower val acc
and model limitation is that it hass an small context window


What is the one justified next step?
Ans : After this i would say lernign Transformer and atention
"""
