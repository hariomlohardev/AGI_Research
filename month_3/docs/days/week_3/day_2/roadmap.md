# Roadmap — Month 3 Week 3 Day 2: The copy task, defined precisely

**Time:** 5–6 hours. **Compute:** laptop for checks, Colab for the gap runs. Set a wall-time cap before you start. If a run stops early, write down both times and both update counts.

## 1. What to learn today

- Measure how recall changes when the delay gets longer. Keep the data and the scores honest.
- Build one exact copy task. Same rule for every gap and every model.
- Report two scores: token accuracy and whole-sequence accuracy. They answer different questions.
- Plot scores against gap size. Add one gradient check on a fixed sequence.
- Say what the data actually shows. A flat curve is a result, not a failure.

New words, defined where they first appear:

- **Copy task** = a memory test. The model sees content, waits through blank steps, then must repeat the content in order. Example: see `3 7 1`, wait, then write `3 7 1`.
- **Content symbol** = one of 8 learnable items to remember. Example: symbols `0` to `7`.
- **BLANK** = a special input token that means "nothing new, keep waiting." Example: the long middle of the input is BLANK steps.
- **GO** = a special input token that means "waiting is over, start recall now." Example: one GO step sits between the wait and the recall slots.
- **Memory length M** = how many content symbols to remember. Here M = 5 at first. Example: `4 1 6 2 0`.
- **Gap G** = how many BLANK steps sit between content and GO. Example: G = 10 means 10 waiting steps.
- **Loss mask** = the rule that loss counts only on the final M recall slots. Example: with M = 5, only the last 5 outputs get a loss.
- **Token accuracy** = share of single recall slots guessed right. Example: 4 of 5 right = 0.80.
- **Exact-match accuracy** = share of full sequences with all M slots right. Example: 4 of 5 right still scores 0 here.
- **Baseline** = the score of pure guessing. Token baseline is 1/8. Exact-match baseline is (1/8)^M.
- **Update cap** = the max training steps per gap. Here up to 500 updates per gap.
- **Time cap** = the max wall time per gap run. Here 10 minutes per gap.
- **Diagnostic sequence** = one fixed input you reuse for gradient checks. Example: the same M = 5 sequence at every gap.

## 2. Why learn this

Yesterday you watched gradients flow through a tiny cell. Today you ask a harder question: can the cell actually remember 5 items across a long wait? Guessing looks bad only if the scores are honest. Counting BLANK steps would hide failure. This day teaches the honest version.

## 3. Where it helps in the journey to AI / AGI research

LSTM, GRU, and later attention all face the same test: carry facts across distance. The copy task is the smallest clean version of that test. The shifted-target pipeline you build here (input shifted by one, loss only on some slots) is the same shape Months 4–5 need for text.

## 4. About the day's code

You write the task code yourself: encode one example, decode it back, build the input layout, and place the loss only on the final M slots. You fit a tiny set of short-gap sequences first to prove the plumbing works. Then you train one plain RNN per gap over G in {5, 10, 15, 20, 30}. You reuse the same splits and the same update/time policy at every gap. You plot validation token and exact-match accuracy against gap. You check hidden-gradient norms on one fixed diagnostic sequence.

## 5. Mission = things we must GET FROM the code / result

- One printed example: encoded input, decoded input, loss slots, and target. Proof that no content is fed again during recall.
- A tiny short-gap fit that learns. Proof the task convention is right before the sweep.
- Fixed disjoint train/validation/test content sets from a recorded seed. Suggested sizes: 4096 train, 1024 validation, 1024 test, drawn from the 8^5 possible sequences. Same sets reused across all gaps and all models.
- One plain RNN trained per gap from a recorded start, with G in {5, 10, 15, 20, 30}. Budget: up to 500 updates per gap, 10 minutes max each. If capped runs finish at different update counts, say so. Do not call the endpoints update-matched then.
- Two plots: validation token accuracy vs gap, and validation exact-match accuracy vs gap. Plus hidden-gradient norms for one fixed diagnostic sequence.
- An honest report of the tested range. If no collapse appears, the range is solvable under this setup. That is the result.
- Correct split/seed discipline: reset hidden state between independent sequences. Never detach inside a full copy sequence — the gradient must cross the whole wait.

## 6. Understand-before-code = things to know BEFORE coding

- Recall first (write it down): the one-step RNN Jacobian from yesterday, and why near-zero training loss says nothing about held-out recall.
- Input layout, exact: M content symbols, then G BLANKs, then one GO, then M BLANK slots. The model must output the M content symbols during those last M slots, in order.
- Output rule: an 8-class head for the recall symbols. Cross-entropy only on the final M slots. Never reward predicting BLANK during the wait.
- Metric rule: report token accuracy AND exact-match accuracy separately. Example: 90% token accuracy can still mean low exact-match, because one wrong slot ruins the whole sequence.
- Loss-place rule: a final-slots-only loss keeps the gradient path long on purpose. It forces signal to travel back across the wait.
- Detach rule: detaching inside a sequence cuts the path you came to measure. Reset between sequences, never inside one.
- Budget rule: predefine the gaps, the update cap, and the time cap before training. Start training only after they are written down.
- Baseline rule: compare against 1/8 token and (1/8)^M exact-match. Beat guessing first, then talk about memory.

## 7. Extras

- Optional, declared separately: one larger-gap probe beyond 30. Declare it before running. It is not permission to keep searching until a failure appears. Skip it if the core sweep needs the time.

## 8. Success matrix = what success means for that day

| Goal | Good looks like |
|---|---|
| Task code | Encoded/decoded example plus loss slots shown; no content leaked into recall |
| Tiny fit | Short-gap tiny set learns; convention confirmed before the sweep |
| Gap sweep | All five gaps trained under the stated update/time policy; mismatched endpoints disclosed |
| Scores | Token and exact-match reported separately; baselines stated |
| Plots | Accuracy-vs-gap curves plus one diagnostic gradient check exist |
| Honesty | Tested range reported as solvable if no collapse; no forced failure story |

## 9. Restrictions = what you CAN use and what you CANNOT use

CAN:
- Plain tensor ops, your Day 16 cell or nn.RNNCell, autograd, and your own training loop shape.
- matplotlib for the accuracy and gradient plots.
- A tiny short-gap set for smoke checks, then the fixed 4096/1024/1024 splits.
- Docs and papers open while you build; final code is yours.

CANNOT:
- Count BLANK accuracy as recall. Loss and scores sit on the final M slots only.
- Detach hidden state inside a copy sequence you measure.
- Feed content symbols again during the recall slots.
- Call a low training loss proof of held-out memory.
- Claim a validation collapse from one seed or one untracked budget change.
- Copy a full tutorial solution — docs are open, final code is yours.
