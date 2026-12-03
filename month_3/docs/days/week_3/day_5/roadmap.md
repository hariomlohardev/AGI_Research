# Roadmap — Month 3 Week 3 Day 5: GRU cell and a controlled three-model comparison

**Time:** 4–5 focused hours. **Compute:** laptop for checks, Colab for the gap run. Write down the gap, the update cap, and the time cap before training starts. Reuse your Day 18 gap and budget — this day compares, it does not redesign.

## 1. What to learn today

- Build a small GRU cell yourself, with raw tensor ops. Your own gates, your own state blend.
- Check it against nn.GRUCell number by number, on a tiny fixed sequence.
- Run it on the same copy-task gap and split as Day 18, under the same update/time policy.
- Count real parameters for all three cells, from actual shapes.
- Write a table: RNN vs LSTM vs GRU on params, time, token accuracy, exact-match accuracy. No winner is required.

New words, defined where they first appear:

- **GRU** = gated recurrent unit: a recurrent cell with two gates and one state. Example: the same GRU cell runs at step 1, step 2, step 3, carrying one hidden state forward.
- **Reset gate (r)** = the sigmoid gate that decides how much of yesterday's hidden state helps build today's candidate. Example: r = 0 means "ignore yesterday while proposing today's idea."
- **Update gate (z)** = the sigmoid gate that decides the blend between old state and candidate. Example: z = 1 means "keep yesterday entirely"; z = 0 means "take the candidate fully."
- **Candidate (n)** = the tanh proposal for the new state, built with the reset gate applied. Example: n holds today's proposal; z decides how much of it sticks.
- **Reset-after-matmul** = the PyTorch convention: the reset gate multiplies the hidden affine transform, not the raw hidden state. Formula: n = tanh(W_in x + b_in + r ⊙ (W_hn h_prev + b_hn)). Example: r scales (W_hn h_prev + b_hn), not h_prev alone.
- **Reset-before-matmul** = the other convention: the reset gate multiplies the hidden state first, then the matrix applies. Example: n = tanh(W x + U (r ⊙ h_prev)). A valid choice, but a different function — you cannot copy weights between conventions.
- **Hidden-state blend** = the GRU's single state update: h = (1−z) ⊙ n + z ⊙ h_prev. Example: with z = 0.9, each step keeps 90% of the old state and takes 10% of the candidate.
- **Parameter count** = the real number of learnable values, counted from shapes including biases and the output head. Example: count p.numel() for every parameter — never guess from the number of named matrices.
- **Matched comparison** = a comparison that states what was held equal: hidden width, parameter count, updates, or wall time. Example: "same hidden width (64), same 500 updates" — and the parameter counts written next to it.
- **Python-loop timing** = wall time of a cell written as a Python loop over steps. Example: a loop-based GRU will look slow next to a fused nn.LSTM — that gap is implementation, not architecture.

## 2. Why learn this

You have a plain RNN and a two-state LSTM. The GRU sits between them: gating without a separate cell state, fewer parameters than an LSTM. If you build it yourself under the same convention as the library, you will see exactly what the reset and update gates buy — and what dropping the cell state costs. A table you filled yourself beats any borrowed claim about which cell is "best."

## 3. Where it helps in the journey to AI / AGI research

RNN, LSTM, GRU, and later attention all answer one question: how does signal survive across distance? The GRU shows a second gating answer with no protected cell road — just a blend. Months 4–5 need the same comparison habit you practice today: same splits, stated budget, one table, honest reading. Small controlled tables are the unit of every fair architecture claim you will ever write.

## 4. About the day's code

You write one GRU cell with raw tensor ops and nn.Parameter weights, in the PyTorch reset-after-matmul convention. You unroll a short batch-first sequence. You copy weights to and from nn.GRUCell and compare outputs, input gradients, and parameter gradients on a tiny fixed sequence. You reuse Day 17's splits, loss mask, and scoring at your Day 18 gap. You run one GRU run under the same update/time policy as Day 18. You count parameters for all three cells from actual shapes and write one comparison table.

## 5. Mission = things we must GET FROM the code / result

- A working cell: r and z from sigmoid affines, n from tanh with reset applied after the hidden affine, then h = (1−z) ⊙ n + z ⊙ h_prev. Batch-first. Every axis labeled.
- Parity with nn.GRUCell on a tiny fixed sequence: outputs, input gradients, parameter gradients — all inside a stated tolerance, with gate order and bias convention matched.
- The same gap and split as Day 18. Same loss mask, same token and exact-match scoring. Reused, not rebuilt with new rules.
- One GRU run under the same stated update/time policy as Day 18. Elapsed time recorded.
- Real parameter counts for RNN, LSTM, and GRU — from shapes, including biases and the output head.
- One table: parameter count, elapsed training time, validation token accuracy, exact-match accuracy for all three cells, with the matching rule disclosed.
- An honest paragraph: what the table shows, one alternative explanation, and what you would need before recommending any cell.

## 6. Understand-before-code = things to know BEFORE coding

- Recall first (write it down): the LSTM state update from Day 18, plus one limitation of your RNN/LSTM comparison in one sentence.
- The three affine lines: reset affine, update affine, and the two-piece candidate affine (input piece plus gated hidden piece). Write them with shapes before coding.
- The candidate line: n = tanh(W_in x + b_in + r ⊙ (W_hn h_prev + b_hn)). The reset multiplies after the hidden matrix, not before. Write where r sits before coding.
- The blend line: h = (1−z) ⊙ n + z ⊙ h_prev. One state only — no cell road. When z stays near one, old state survives almost untouched.
- The convention warning: reset-before-matmul and reset-after-matmul are different functions. Your parity check only passes if your cell and the reference share one convention.
- The fairness note: equal hidden width is informative but not parameter-matched. Count and report. Equal updates is a compute story only if step costs match — record time too.
- The timing rule: compare loop implementations with loop implementations. Never present fused-library time versus your Python-loop time as an architecture result.
- The tiny-fit gate (same as Day 18): if the GRU cannot learn a tiny short-gap set, stop. That is an unresolved bug to repair, not a comparison result.

## 7. Extras

- Optional, only after the core table is done: re-read your Day 18 gradient plots and note where a GRU blend would face the same repeated-multiplication pressure. Thinking only — no extra training run.

## 8. Success matrix = what success means for that day

| Goal | Good looks like |
|---|---|
| Cell | Runs batch-first with labeled axes; reset sits after the hidden affine, matching PyTorch |
| Parity | Outputs, input grads, param grads all match nn.GRUCell inside a stated tolerance |
| Gap discipline | Same gap and split as Day 18; same loss mask and scoring |
| Comparison | One GRU run under the same update/time policy; time recorded for all three where available |
| Params | All three counts from actual shapes, biases and head included |
| Table | Params, time, token accuracy, exact-match in one table with the matching rule stated |
| Honesty | No speed or accuracy winner claimed from one run; limitations written down |
| Tiny fit | Short-gap tiny set learns, or the failure is logged as an open bug |

## 9. Restrictions = what you CAN use and what you CANNOT use

CAN:
- Raw tensor ops, nn.Parameter, autograd, and your own training loop shape. Autograd may train the cell — a manual GRU backward is not required.
- nn.GRUCell as a reference for parity only.
- Day 17's splits, loss mask, and scoring code, plus your Day 18 gap choice and budget, reused unchanged.
- The PyTorch GRU docs for exact equations. Read the convention note, then close it and build.
- matplotlib and pandas for the comparison table and any plots.

CANNOT:
- Put nn.GRU or nn.GRUCell inside your own cell — the gates and blend are yours to write.
- Mix reset conventions between your cell and the reference and call the mismatch a math bug.
- Claim a GRU win (or loss) from one run, one seed, or mismatched budgets.
- Call equal hidden width a parameter-matched comparison — count and report actual parameters and time.
- Present Python-loop time versus fused-library time as an architecture speed result.
- Copy a full tutorial solution — docs are open, final code is yours.
