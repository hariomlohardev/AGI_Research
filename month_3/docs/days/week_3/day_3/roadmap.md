# Roadmap — Month 3 Week 3 Day 3: LSTM cell, memory paths and the original paper

**Time:** 6–8 focused hours. Splitting across two study days is allowed. **Compute:** laptop for checks, Colab for the gap run. Write down the gap, the update cap, and the time cap before training starts.

## 1. What to learn today

- Build a small LSTM cell yourself, with raw tensor ops. Your own gates, your own state update.
- Check it against nn.LSTMCell number by number, on a tiny fixed sequence.
- Run it on yesterday's copy task, at one gap you pick before seeing any LSTM result.
- Plot two gradient curves: one for hidden state, one for cell state.
- Say what the numbers actually show. An LSTM win is not required.

New words, defined where they first appear:

- **LSTM** = long short-term memory: a recurrent cell with gates that guard a protected memory road. Example: the same LSTM cell runs at step 1, step 2, step 3, carrying memory forward.
- **Gate** = a vector of numbers between 0 and 1 that scales what passes through. Example: a gate value of 0.99 keeps almost everything; 0.01 blocks almost everything.
- **Input gate (i)** = the sigmoid gate that decides how much of today's candidate enters memory. Example: i = 1 means "store all of it."
- **Forget gate (f)** = the sigmoid gate that decides how much of yesterday's memory survives. Example: f = 1 means "keep everything"; f = 0 means "wipe it."
- **Candidate (g)** = the tanh proposal for new content, before the gates vote on it. Example: g holds today's idea; i decides how much of it gets stored.
- **Output gate (o)** = the sigmoid gate that decides how much of memory shows up in today's output. Example: o = 0 hides memory from the output even while memory keeps it.
- **Cell state (c)** = the protected memory road, carried step to step with only gated add-and-scale edits. Example: with batch-first input shaped (B,T,D), the cell states form (B,T,H).
- **Hidden state (h)** = the visible output of the cell at each step, read out from cell state through the output gate. Example: h_t = o_t ⊙ tanh(c_t), shaped (B,T,H).
- **Constant error carousel** = the 1997 paper's name for the cell-state road: with the forget behavior near keep-everything, error flows back almost unchanged. Example: multiply by 1.0 ten times and the signal survives.
- **Gate order** = the fixed layout of parameters in a library cell: i, f, g, o. Example: the first quarter of rows belongs to the input gate, not the forget gate.
- **Bias convention** = how a library splits bias into one or two vectors. Example: PyTorch keeps bias_ih and bias_hh separately — match that split before comparing numbers.
- **Update budget** = the max training steps for the comparison, fixed in advance. Example: yesterday's 500 updates per gap with a 10-minute cap each.
- **Diagnosed adjustment** = one fix you make because a check pointed at a cause, not a random tweak. Example: "tiny fit failed, so I fixed the gate order" — not "I tried five learning rates."

## 2. Why learn this

Yesterday's plain RNN forgets over long waits. The LSTM adds one protected road plus three guards. If you build the guards yourself, you will see exactly where the protection comes from — and where it can still break. Reading numbers off a library call teaches none of that.

## 3. Where it helps in the journey to AI / AGI research

RNN, LSTM, GRU, and later attention all answer one question: how does signal survive across distance? The cell-state path is the first clean example of a guarded memory road. Attention later solves the same problem with a different road. The copy-task comparison habit you practice today — same splits, same budget, honest plots — is the same habit Months 4–5 need for text models.

## 4. About the day's code

You write one LSTM cell with raw tensor ops and nn.Parameter weights. You unroll a short batch-first sequence. You copy weights to and from nn.LSTMCell and compare h, c, input gradients, and parameter gradients on a tiny fixed sequence. You reuse yesterday's copy-task splits, loss mask, and scoring at one chosen gap. You train one LSTM run plus at most one diagnosed fix inside a fixed budget. You plot hidden-state and cell-state gradient norms separately, on the same fixed sequence, with the same loss spot as yesterday.

## 5. Mission = things we must GET FROM the code / result

- A working cell: i, f, g, o from raw affine ops, then c_t = f ⊙ c_(t-1) + i ⊙ g and h_t = o ⊙ tanh(c_t). Batch-first. Every axis labeled.
- Parity with nn.LSTMCell on a tiny fixed sequence: h, c, input gradients, parameter gradients — all inside a stated tolerance.
- One gap picked from yesterday's results BEFORE looking at any LSTM number. A gap that troubled the RNN if one exists, else the largest tested gap.
- Same splits, same loss mask, same token and exact-match scoring as yesterday. Reused, not rebuilt with new rules.
- One LSTM run plus at most one diagnosed adjustment, inside a predeclared update/time budget. Parameter counts and wall time recorded for all three cells so far.
- Two gradient-norm plots on one fixed sequence: hidden-state norms and cell-state norms, with the loss spot and step indexing written down.
- An honest paragraph: what the implementation checks prove, and what the comparison suggests. These are two different claims.

## 6. Understand-before-code = things to know BEFORE coding

- Recall first (write it down): yesterday's loss positions (final M slots only), and the RNN result in one sentence without inventing a collapse point.
- The four affine lines: one shared input affine plus one hidden affine per gate path, then i = sigmoid, f = sigmoid, g = tanh, o = sigmoid. Three sigmoid gates plus one tanh candidate — not four independent sigmoid gates.
- The two state lines: c_t = f ⊙ c_(t-1) + i ⊙ g, then h_t = o ⊙ tanh(c_t). Write them with shapes before coding.
- The memory argument: the direct cell-state road multiplies forget-gate values across time. Values near one preserve signal far better than a tanh chain. Values held below one still decay it. The additive update helps; it does not grant immunity from all vanishing.
- The history note: the modern forget gate came after the 1997 model. Your equations follow the modern PyTorch convention. Know which part of your code is newer than the paper you read.
- The gate-order rule: PyTorch lays parameters out as i, f, g, o. Copy weights in that order or parity fails on bookkeeping, not math.
- The paper pass: read the selected conceptual sections of the 1997 paper for about 60–90 minutes. List notation you cannot resolve. Full mastery of every derivation is not today's gate.
- The tiny-fit gate: if the LSTM cannot learn a tiny short-gap set, stop. That is an unresolved bug to repair, not a comparison result.

## 7. Extras

- Optional, only after the core comparison is done: the "Learning to Forget" note on the forget gate's history, for context on why the modern cell differs from 1997. Reading only — no extra training run.

## 8. Success matrix = what success means for that day

| Goal | Good looks like |
|---|---|
| Cell | Runs batch-first with labeled axes; equations match the modern convention |
| Parity | h, c, input grads, param grads all match nn.LSTMCell inside a stated tolerance |
| Gap discipline | Gap picked from yesterday's data before any LSTM result was seen |
| Comparison | Same splits/loss/scores; one run plus at most one diagnosed fix inside budget; params and time recorded |
| Plots | Hidden-state and cell-state gradient norms on one fixed sequence; loss spot and indexing stated |
| Honesty | Implementation evidence and performance reading kept separate; no forced LSTM victory story |
| Tiny fit | Short-gap tiny set learns, or the failure is logged as an open bug |

## 9. Restrictions = what you CAN use and what you CANNOT use

CAN:
- Raw tensor ops, nn.Parameter, autograd, and your own training loop shape. Autograd may train the cell — a manual LSTM backward is not required.
- nn.LSTMCell as a reference for parity only.
- Yesterday's splits, loss mask, and scoring code, reused unchanged.
- The 1997 paper for ideas plus the PyTorch LSTM docs for exact equations. One paper pass of 60–90 minutes, then close it and build.
- matplotlib for the two gradient plots.

CANNOT:
- Put nn.LSTM or nn.LSTMCell inside your own cell — the gates and state update are yours to write.
- Pick the comparison gap after seeing LSTM numbers.
- Claim an LSTM win (or loss) from one run, one seed, or mismatched budgets.
- Call equal hidden width a parameter-matched comparison — count and report actual parameters and time.
- Say the additive state update removes all vanishing — it changes the path, it does not promise immunity.
- Copy a full tutorial solution — docs are open, final code is yours.
