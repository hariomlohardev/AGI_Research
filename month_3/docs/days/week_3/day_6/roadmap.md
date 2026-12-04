# Roadmap — Month 3 Week 3 Day 6: A correct character-language-model pipeline

**Time:** 6–8 focused hours. Splitting across two study days is allowed. **Compute:** laptop for pipeline checks and the tiny fit, Colab for the budgeted full run. Write down the context length, budget, and time cap before training starts.

## 1. What to learn today

- Split raw text into frozen regions and build shifted (input, target) windows with no leakage.
- Train next-character prediction with correct targets and held-out loss.
- Beat a simple unigram baseline honestly — or report that you did not.
- Generate text autoregressively: prime, sample one character, feed it back.
- Save a checkpoint that Week 4 can load and use.

New words, defined where they first appear:

- **Language model** = a model that predicts the next token from everything before it. Example: fed "the ca", it scores every character for the next slot.
- **Shifted targets** = the training trick where the target is the input moved one step left. Example: input "hello", target "ello" + next char — position i predicts the character after input i.
- **Frozen split** = text regions cut once by character offset and never resampled. Example: first 80% of characters for training, next 10% for validation, last 10% for test.
- **Window** = one fixed-length training slice of length T+1: first T IDs are input, last T are target. Example: T = 64 means 64 inputs predicting the next 64 characters.
- **Token-weighted loss** = mean cross-entropy over all predicted positions, each window position counting once. Example: average over (windows × T), not an unweighted mean of per-window means with different lengths.
- **Unigram baseline** = the no-context predictor: always output training character frequencies. Example: "e" gets ~12% because "e" is ~12% of training text — any real model must beat this on held-out data.
- **Perplexity** = exp(mean CE with natural log): the model's effective number of choices per character. Example: CE 2.3 means perplexity ~10 — like guessing among 10 equally likely letters.
- **Teacher forcing** = training with true history fed at every step. Example: fast to train, but validation with teacher forcing flatters the model versus free-running generation.
- **Free-running generation** = feeding the model's own outputs back as the next input. Example: prime with "the ", sample "c", feed "the c", sample again.
- **Temperature (T_s)** = the softmax sharpener: sample from softmax(logits / T_s). Example: T_s = 0.5 plays favorites, T_s = 1.3 takes wilder swings. Greedy decoding is its own mode, not T_s = 0.
- **Unknown-character policy** = the frozen rule for test characters never seen in training. Example: map to a fixed UNK id and report the unknown rate — never silently extend the vocabulary at test time.

## 2. Why learn this

Copy-task sequences were toys with clean answers. Real text is messy, long, and the exact pipeline Months 4–5 need: split once, shift targets, weight the loss right, reset state sanely, compare against a real baseline. Every attention model you ever train will sit on this plumbing. A leak or a misaligned target here poisons everything downstream — and the bug looks like "the model is bad," not "the data is wrong."

## 3. Where it helps in the journey to AI / AGI research

This is the last new mechanism of Month 3's sequence week: from cells (Days 16/18/20) to a full trainable text model. Next-character prediction with held-out loss is the same objective behind GPT-style pretraining at every scale. The habits — frozen splits, validation-selected checkpoints, honest baselines, clean-kernel inference — transfer directly to Month 4's MiniGPT data work.

## 4. About the day's code

You download Tiny Shakespeare once (record source + checksum) and read a page of it. You cut frozen 80/10/10 character regions and build the vocabulary from training only, with an explicit unknown policy. You write a window builder: substrings of length T+1 inside one region, first T as input, last T as target, decoded and verified by hand. You assemble Embedding → one-layer nn.LSTM → Linear (your verified cells stay as the equation reference; fused library recurrence does the long training). You train with recorded optimizer/LR, clip global gradient norm (threshold ~1.0, log the pre-clip norm), run a tiny-batch diagnostic first, then a budgeted full run. You compare validation mean CE against the training-fitted unigram baseline and generate text greedily plus at two or three temperatures from fixed prompts.

## 5. Mission = things we must GET FROM the code / result

- Real data on disk with recorded source, checksum, and one page actually read (structure, caps, punctuation noted).
- Frozen regions with exact character offsets; vocabulary from training only; unknown rate on held-out data reported.
- A window builder verified by decoding: input is the first T IDs, target the final T, one-character shift confirmed on a short example.
- Correct training windows: both endpoints inside one region, fixed validation positions, token-weighted aggregate loss, hidden state reset per chunk (simple version first).
- A tiny-batch fit that learns (regularization off for the diagnostic) — else stop, it is a bug, not a result.
- A budgeted full run with best-validation and last checkpoints saved separately, plus config, seed, and versions.
- Validation mean CE versus the unigram baseline on the same split and vocabulary (perplexity = exp(CE) under natural log).
- Generation from fixed prompts: greedy plus a few positive temperatures, evaluation mode, no gradients, seed recorded — with named failure observations (repetition, invented words, lost context).
- A paragraph: what the baseline comparison shows, and which failure is pipeline versus model limitation.

## 6. Understand-before-code = things to know BEFORE coding

- Recall first (write it down): why copy-task recall positions were masked, and how cross-entropy connects to next-character likelihood.
- The shift rule: target[t] is the character after input[t]. Predicting each input character itself would score misleadingly well — the one-step shift is the whole task.
- The leakage rule: split the raw text first, then build windows inside regions. Randomly splitting already-overlapping windows leaks neighbors across the boundary.
- The shape contract: input IDs (B,T) → embedding (B,T,E) → LSTM (B,T,H) → logits (B,T,V). For class-index CE, reshape to (B×T,V) with targets (B×T) — and check the ordering matches, because shape alone is not enough.
- The state rule: fixed chunks start fresh — reset h and c per chunk. Carrying state across shuffled unrelated chunks teaches the model nonsense; truncated carry (with detach of both h and c) is an advanced option, not today's default.
- The baseline rule: fit unigram counts on training only, with documented smoothing. Same vocabulary, same split, same windows — or the comparison is void.
- The selection rule: validation loss picks the checkpoint, never the nicest sample. Pretty text with bad held-out CE is a failure with good PR.
- The generation rule: eval mode, no grad, prime with a seed prompt, feed back one character at a time, never true future characters. Teacher-forced validation and free-running generation are different measurements — say which one every number comes from.
- The tiny-fit gate (same as ever): if the model cannot learn a fixed tiny batch, fix that before tuning. No tuning fixes a broken pipeline.

## 7. Extras

- Optional, only after the core run and baseline are done: one temperature sweep on a few fixed prompts, noted briefly. Top-k, top-p, and fancier samplers belong to Month 5 — do not expand today into that syllabus.

## 8. Success matrix = what success means for that day

| Goal | Good looks like |
|---|---|
| Data | Source + checksum recorded; regions frozen by offset; vocab from training; unknown rate reported |
| Windows | Decoded example proves the one-character shift; no window crosses a region boundary |
| Model | Embedding → LSTM → Linear with recorded E/H/V and parameter count; shapes verified |
| State | Reset-per-chunk policy stated and followed; no carried state across shuffled chunks |
| Tiny fit | Fixed tiny batch learns with regularization off, or the failure is an open bug |
| Run | Budgeted training, best-validation + last checkpoints saved with config and seed |
| Baseline | Same-split unigram CE vs model CE; perplexity under the same convention |
| Generation | Fixed prompts, greedy + temperatures, seed recorded, real failure notes |
| Honesty | Pretty samples never override held-out CE; pipeline bugs and model limits told apart |

## 9. Restrictions = what you CAN use and what you CANNOT use

CAN:
- nn.LSTM for the long runs (your custom cells are verified; fused recurrence is today's practical choice).
- Libraries for everything routine: file download, counting, pandas tables, sklearn-style metrics, matplotlib.
- Your own training/evaluation loop shape, own window builder, own generation loop — these are yours to write.
- One temperature sweep after the core comparison, on fixed prompts.

CANNOT:
- Build windows before splitting, or split overlapping windows at random — leakage voids the day.
- Score the model against a baseline fitted on anything but training, or under a different vocabulary/split.
- Select the checkpoint by nicest sample instead of validation loss.
- Carry hidden state across shuffled unrelated chunks, or detach only h and forget c.
- Generate with future characters visible, or in training mode, or with gradients on.
- Ship a checkpoint without its config, vocab, and preprocessing — Week 4 must reconstruct from your artifacts.
- Copy a full tutorial solution — docs are open, final code is yours.
