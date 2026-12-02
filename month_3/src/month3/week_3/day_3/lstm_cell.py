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
# # 🎮 W3 D3 (Day 18) — The LSTM cell, the memory path, and the 1997 paper
#
# **One-line goal:** build one LSTM cell yourself from raw tensor ops, **prove** it matches `nn.LSTMCell`, run it on yesterday's copy task at **one** gap, look at two gradient paths, and write an honest paragraph that keeps *what the checks prove* separate from *what the comparison suggests*. An LSTM victory is **not** required.
#
# **Time (6–8 h, splittable across two days):** big picture (20 min) → handoff + recall (1 h) → cell + unroll (1.5 h) → parity (1 h) → tiny fit, gap, plan, run (1.5 h) → gradient paths (1 h) → params + paper + boss (1.5 h).

# %% [markdown]
# ## 🎮 LSTM QUEST — how this works
#
# Same game as Days 16 and 17, with new mechanics. **Each section is locked until you clear the quest before it.**
#
# | Mechanic | How it works |
# |---|---|
# | 🎯 **Quests** | 19 main quests: real code graded against references, plus concept questions |
# | 🔥 **Combo** | Flawless clears chain. Each one in a row raises the next flawless bonus. A fail or a hint-clear breaks the chain |
# | 💡 **Hints** | `game.hint("q6_cell")` costs 3 XP each |
# | 🗿 **Parity Golem** | Your cell fights `nn.LSTMCell`. Four components (h, c, input grads, param grads). Each one that matches your tolerance deals damage |
# | ❤️ **Run tokens** | You get exactly **2**: one main LSTM run and at most one *diagnosed* fix. Spend them wisely |
# | 🔮 **Oracle** | You predict the outcome **before** the run. The reveal compares your call with reality. Being right earns a badge; it never earns a conclusion |
# | 📜 **Scrolls** | Seven lore scrolls unlock as you clear quests: the history and ideas behind the LSTM |
# | 🐉 **Boss** | A two-part honest paragraph, graded for separation of evidence |
# | ⭐ **Side quests** | Three optional quests after the boss, including a code-review puzzle |
# | 🏆 **Certificate** | Needs the boss. Achievements depend on how you played |
#
# ### 📖 How every quest is laid out
#
# 1. **🤔 Why we need this**, so you know the point.
# 2. **🧩 What it does, in plain words**, with input → output and a **worked example with real numbers**.
# 3. **🧰 Toolbox**: a runnable cell showing the exact PyTorch operations on tiny data, with the expected output written next to each line.
# 4. **🧭 How to think about it** + **⚠️ Traps**, then the code cell with a docstring and a "👀 look at your output" line.
#
# **You don't need a GPU.** Colab CPU is fine.

# %% [markdown]
# ## 🧭 BIG PICTURE — read this first (7 minutes)
#
# ### What are we doing today, and why?
#
# On Day 17 you measured how far a vanilla RNN's memory reaches. Today you build the cell that was **designed to fix that**: the LSTM. But the day has a second, quieter goal: learning to keep **two kinds of evidence apart**.
#
# | Kind of evidence | Example | What it can prove |
# |---|---|---|
# | **Implementation evidence** | your cell matches `nn.LSTMCell` to 1e-5; shapes are right; gradients flow | that your code computes the *same function* as the trusted one |
# | **Performance evidence** | the LSTM scored X at gap G vs the RNN's Y | *at most*, that a single run looked a certain way. It does not prove "LSTM is better" |
#
# If you mix these, you get claims like "my LSTM is correct *and* it wins". Each half needs its own evidence.
#
# ### The idea of the LSTM in one picture
#
# A vanilla RNN has ONE state `h`, rewritten completely at every step (`tanh(...)`). The LSTM has **two**:
#
# - **cell state `c`**, the *memory*. It is updated **additively**: `c_new = f ⊙ c_old + i ⊙ g`. If the forget gate `f` stays near 1, the old memory passes through almost untouched.
# - **hidden state `h`**, the *output*, a filtered view of the memory: `h_new = o ⊙ tanh(c_new)`.
#
# ```
#                  ┌───────── f (forget valve, 0..1) ──────────┐
#    c_old ───────►│  ×  ├──────────────► + ───────────────────► c_new
#                  └─────┘                ▲
#         i (input valve) × g (candidate) ┘          h_new = o × tanh(c_new)
# ```
#
# The **additive path** `c_old → c_new` is why gradients can survive longer. It does **not** promise immunity: if `f` is small, memory still fades.
#
# ### The pipeline
#
# ```
# Day 17 kit (splits, encode, mask, scores) ──► same data and same scoring as yesterday           [Quest 1]
# MyLSTMCell ──► lstm_unroll ──► parity vs nn.LSTMCell                                            [Quests 6, 7, 9]
# CopyLSTM (given) + train_lstm (given) ──► tiny fit ──► gap commit ──► plan ──► ONE run          [Quests 10–13]
# grad_norms_hc ──► hidden-vs-cell gradient plots                                                  [Quest 14]
# params + wall time ──► two-part honest paragraph                                                 [Quests 16, boss]
# ```
#
# ### Mini glossary
#
# | Word | Meaning here |
# |---|---|
# | **gate / valve** | a vector of numbers in (0,1) (from a sigmoid) that multiplies a signal: 0 = block, 1 = pass |
# | **i, f, o** | input, forget, output valves |
# | **g** | the *candidate* new content (from tanh, so it can be negative) |
# | **cell state c** | the LSTM's memory slot |
# | **hidden state h** | what the cell shows to the outside, `o ⊙ tanh(c)` |
# | **⊙** | element-wise multiplication |
# | **reference / parity** | comparing your code to a trusted implementation on the same inputs |
# | **tolerance** | how big a difference you accept as "numerically equal" (you state it) |
# | **run token** | one of your 2 allowed training runs today |
# | **diagnosed fix** | a second run allowed only with a written reason and one limited change |

# %%
import math, time, json, hashlib, os
import torch
import matplotlib.pyplot as plt

torch.manual_seed(0)
M, NS, BLANK, GO = 5, 8, 8, 9      # same as Day 17
NTOK = 10
SPLIT_SEED = 1717                  # the recorded seed from Day 17
print("constants OK:", dict(M=M, NS=NS, BLANK=BLANK, GO=GO))

# %%
#@title 🎮 Game engine — just run this cell { display-mode: "form" }
import json, os, time, hashlib, html, datetime
from IPython.display import HTML, display

def _h(key, ans):
    return hashlib.sha256(f"rnnquest:{key}:{ans}".encode()).hexdigest()[:10]

class QuestLocked(Exception):
    pass

class Game:
    ORDER = [('q1_handoff', 'Day 17 handoff check', 'Step 0', 15, False), ('q2_tanhprime', 'The slope of tanh', 'Step 0', 15, False), ('q3_losspos', "Yesterday's loss spots", 'Step 0', 10, False), ('q4_rnnsentence', 'One honest RNN sentence', 'Step 0', 15, False), ('q5_gates', 'Which valve is which?', 'Step 1', 10, False), ('q6_cell', 'Forge the LSTM cell', 'Step 1', 50, False), ('q7_unroll', 'Unroll through time', 'Step 1', 30, False), ('q8_biasrule', 'The two-bias rule', 'Step 2', 15, False), ('q9_parity', 'Beat the Parity Golem', 'Step 2', 50, False), ('q10_tiny', 'Tiny short-gap fit', 'Step 3', 25, False), ('q11_gap', 'Commit your gap', 'Step 3', 20, False), ('q12_plan', 'Pre-register + make your prediction', 'Step 3', 20, False), ('q13_run', 'The run (2 tokens)', 'Step 3', 35, False), ('q14_gradhc', 'Two gradient paths', 'Step 4', 40, False), ('q15_readplot', 'Read the two curves', 'Step 4', 15, False), ('q16_params', 'Count the parameters', 'Step 5', 25, False), ('q17_matched', 'Is equal width a fair match?', 'Step 5', 10, False), ('q18_paper', 'The 1997 paper pass', 'Paper', 10, False), ('boss', 'BOSS: the two-part honest paragraph', 'Boss', 70, False), ('s1_saboteur', '⭐ The Saboteur (code review)', 'Side', 25, True), ('s2_matchedH', '⭐ Find the param-matched width', 'Side', 20, True), ('s3_carousel', '⭐ The carousel gain', 'Side', 20, True)]
    BONUS, COMBO_CAP, HINT_COST = 5, 3, 3
    NAMES = ["Newcomer","Gate Keeper","Cell Smith","Parity Knight","Gradient Cartographer","LSTM Sage","Legend"]
    FRACS = [0, .12, .28, .46, .64, .85]
    HINTS = {
 "q1_handoff": [
  "You need three things from Day 17: the splits fingerprint it printed, your solved_if rule, and your RNN hidden size.",
  "If the fingerprint doesn't match, your splits differ from yesterday's and the comparison would be unfair."
 ],
 "q2_tanhprime": [
  "tanh'(a) = 1 - tanh(a)^2. The input is a (the pre-activation), not h.",
  "return 1 - torch.tanh(a) ** 2"
 ],
 "q3_losspos": [
  "Think about which positions carry the answer.",
  "The model must answer only after GO."
 ],
 "q4_rnnsentence": [
  "Use a real number from yesterday's table and name the tested range.",
  "Don't write a collapse point you didn't establish with several seeds."
 ],
 "q5_gates": [
  "Three gates are valves that output 0..1. One signal is a candidate value that can be negative.",
  "Valves: sigmoid. Candidate g: tanh."
 ],
 "q6_cell": [
  "Four affine lines are really ONE big matmul, then chunk into 4 pieces: i | f | g | o.",
  "z = x @ W_x + h @ W_h + b ; i,f,g,o = z.chunk(4, dim=-1) ; c_new = f*c + i*g ; h_new = o*tanh(c_new)"
 ],
 "q7_unroll": [
  "Loop t over axis 1 (time) of x: x[:, t, :] has shape (B, I).",
  "Collect h and c at every step in lists, then torch.stack(list, dim=1)."
 ],
 "q8_biasrule": [
  "Reference output = x@W_ih^T + bias_ih + h@W_hh^T + bias_hh. The two biases ADD.",
  "So any split whose sum equals your single bias b is right."
 ],
 "q9_parity": [
  "PyTorch stores weight_ih as (4H, I). Yours is (I, 4H).",
  "ref.weight_ih.copy_(mine.W_x.T); ref.weight_hh.copy_(mine.W_h.T); ref.bias_ih.copy_(mine.b); ref.bias_hh.zero_()  (all inside torch.no_grad())"
 ],
 "q10_tiny": [
  "Memorizing 16 sequences at G=2 must work. Raise updates/lr/hidden first.",
  "If it truly won't learn after honest debugging, log it in TINY_OPEN_BUG (30+ characters). That's a valid result."
 ],
 "q11_gap": [
  "Rule: a gap that troubled the RNN (missed your solved_if rule). If none did, the largest tested gap.",
  "Commit BEFORE any LSTM number exists."
 ],
 "q12_plan": [
  "Fill every field with a concrete value. gap must equal GAP_CHOICE.",
  "Matching yesterday's update count at that gap keeps the comparison fair; if you don't, the report must say so."
 ],
 "q13_run": [
  "Run the cell. You have 2 tokens: 1 main run and at most 1 diagnosed fix.",
  "A fix needs a written diagnosis and may only change lr, clip, batch or hidden."
 ],
 "q14_gradhc": [
  "Same idea as Day 17's X-ray, but keep TWO kinds of gradient: hidden h and cell c.",
  "forward(retain=True) returns logits, hs, cs. After backward: [h.grad.norm().item() for h in hs] and the same for cs."
 ],
 "q15_readplot": [
  "Separate what the curves suggest from what they prove.",
  "One run, one sequence, one budget."
 ],
 "q16_params": [
  "Add up numel() over every parameter.",
  "sum(p.numel() for p in model.parameters())"
 ],
 "q17_matched": [
  "Equal hidden width does not give equal parameter counts.",
  "Look at the 4x in the LSTM weight shapes."
 ],
 "q18_paper": [
  "The 1997 design had a constant error carousel plus input and output gates.",
  "One gate in your cell was added later (around 2000)."
 ],
 "boss": [
  "Two separate fields: what the CHECKS prove, and what the COMPARISON suggests.",
  "No performance words in the checks paragraph. No winner words anywhere."
 ],
 "s1_saboteur": [
  "Read each line and compare with the gate table in Quest 5.",
  "Which activation is wrong for a valve that must output a value between 0 and 1?"
 ],
 "s2_matchedH": [
  "lstm_params(H) = 4*(NTOK*H + H*H + H) + H*NS + NS.",
  "Try every H from 1 to 512 and keep the one with the smallest |difference|."
 ],
 "s3_carousel": [
  "The direct cell path multiplies by f at each step.",
  "Multiply all the forget values together."
 ]
}
    ANSWERS = {'q3_losspos': '1bbe4cc2c0', 'q5_gates': 'feef95ef93', 'q8_biasrule': '3ab6ad0336', 'q15_readplot': '13c52edd85', 'q17_matched': '60530f01d9', 'q18_paper': '21f7a18007', 's1_saboteur': '653446e86b'}
    LORE = {
 "q2_tanhprime": "📜 **Scroll 1 — The slope problem.** tanh's slope is at most 1 and drops fast away from 0 (you just saw 0.42 and 0.07). Multiply many slopes below 1 and the product melts toward zero. That is the seed of the vanishing-gradient problem.",
 "q6_cell": "📜 **Scroll 2 — Valves.** A gate is a number between 0 and 1 multiplying a signal: 0 blocks it, 1 lets it through. The LSTM cell is a small bank of learned valves around one memory slot.",
 "q9_parity": "📜 **Scroll 3 — The referee.** Matching a trusted implementation to ~1e-5 proves your code computes the same function. It says nothing about whether the model is good at any task. Keep those two kinds of evidence apart.",
 "q11_gap": "📜 **Scroll 4 — Commitment.** Choosing the test *before* seeing the result is what makes the result mean something.",
 "q13_run": "📜 **Scroll 5 — One run is an anecdote.** A single run on one seed can look great or terrible by luck. You may describe it. You may not crown a winner with it.",
 "q14_gradhc": "📜 **Scroll 6 — The carousel.** The 1997 LSTM idea: keep an internal state that error can flow through without being multiplied by a shrinking factor at every step (the paper calls this the constant error carousel).",
 "q18_paper": "📜 **Scroll 7 — Timeline.** Hochreiter analysed vanishing and exploding error in 1991. LSTM appeared in 1997 (Hochreiter and Schmidhuber). The forget gate was added around 2000 (Gers and colleagues). GRU came in 2014 (Cho and colleagues).",
 "boss": "📜 **Final scroll — The scientist's oath.** Say what you checked. Say what you saw. Keep them apart. Never let a story outrun the evidence."
}
    START_LIVES = 2

    def __init__(self):
        self.keys = [o[0] for o in self.ORDER]
        self.info = {o[0]: (o[1], o[2], o[3], o[4]) for o in self.ORDER}
        self.main = [k for k in self.keys if not self.info[k][3]]
        base = "/content" if os.path.isdir("/content") else "."
        self.path = os.path.join(base, "rnn_quest_d3_progress.json")
        self.s = {"done":{}, "tries":{}, "hints":{}, "t0":time.time(), "combo":0, "flags":{}, "lives":self.START_LIVES, "runs":[]}
        if os.path.exists(self.path):
            try: self.s.update(json.load(open(self.path)))
            except Exception: pass
        for k, v in (("flags", {}), ("combo", 0), ("lives", self.START_LIVES), ("runs", [])):
            self.s.setdefault(k, v)
        self.max_main = self._perfect(self.main)
        self.levels = [(int(f*self.max_main), n) for f, n in zip(self.FRACS, self.NAMES)] + [(self.max_main+15, self.NAMES[-1])]
        self._save()

    # ---------- bookkeeping
    def _perfect(self, keys):
        tot, combo = 0, 0
        for k in keys:
            tot += self.info[k][2] + self.BONUS + min(combo, self.COMBO_CAP); combo += 1
        return tot

    def _save(self):
        try: json.dump(self.s, open(self.path, "w"))
        except Exception: pass

    def flag(self, name, val=True):
        self.s["flags"][name] = val; self._save()

    def spend_life(self):
        self.s["lives"] = max(0, self.s.get("lives", 0) - 1); self._save(); return self.s["lives"]

    @property
    def xp(self): return sum(v["xp"] for v in self.s["done"].values())

    def level(self):
        xp = self.xp
        idx = max(i for i, (t, _) in enumerate(self.levels) if xp >= t)
        nxt = self.levels[idx+1] if idx+1 < len(self.levels) else None
        return idx, self.levels[idx][1], nxt

    # ---------- display
    def _banner(self, title, body, color="#2e7d32"):
        display(HTML(
            "<style>@keyframes pop{0%{transform:scale(.9);opacity:0}100%{transform:scale(1);opacity:1}}</style>"
            f"<div style='animation:pop .35s;border-left:6px solid {color};padding:10px 14px;border-radius:8px;"
            f"background:{color}22;font-size:15px;margin:6px 0'><b style='font-size:17px'>{title}</b><br>{body}</div>"))

    @staticmethod
    def _bar(frac, color):
        frac = max(0.0, min(1.0, frac))
        return (f"<div style='background:#8884;border-radius:8px;height:14px;overflow:hidden'>"
                f"<div style='width:{frac*100:.0f}%;height:100%;background:{color}'></div></div>")

    def board(self):
        xp = self.xp; idx, name, nxt = self.level()
        done_main = sum(1 for k in self.main if k in self.s["done"]); total = len(self.main)
        cur = next((k for k in self.main if k not in self.s["done"]), None)
        rows = ""
        for i, k in enumerate(self.keys):
            title, step, base, opt = self.info[k]
            if k in self.s["done"]:
                v = self.s["done"][k]; icon, txt, st = "✅", f"+{v['xp']} XP" + (" ⚡" if v.get("flawless") else ""), "opacity:.85"
            elif opt:
                icon, txt, st = ("⭐", f"{base} XP+ (optional)", "") if cur is None else ("🔒", f"{base} XP+ (optional)", "opacity:.45")
            elif k == cur:
                icon, txt, st = "🎯", f"up to {base+self.BONUS+min(self.s['combo'],self.COMBO_CAP)} XP ← you are here", "font-weight:700"
            else:
                icon, txt, st = "🔒", f"{base}+ XP", "opacity:.45"
            rows += f"<tr style='{st}'><td>{icon}</td><td>{title}</td><td>{step}</td><td>{txt}</td></tr>"
        if nxt:
            lvl_line = f"{xp} XP · {nxt[0]-xp} XP to <b>{nxt[1]}</b>"
            lvl_frac = (xp - self.levels[idx][0]) / (nxt[0] - self.levels[idx][0])
        else:
            lvl_line, lvl_frac = f"{xp} XP · MAX LEVEL", 1.0
        combo = self.s.get("combo", 0)
        combo_line = f"🔥 Combo ×{combo}: next flawless clear pays +{self.BONUS+min(combo,self.COMBO_CAP)}" if combo else "Combo ×0: clear a quest flawlessly to start one"
        lives = self.s.get("lives", 0)
        life_line = "❤️" * lives + "🖤" * (self.START_LIVES - lives) + f"  run tokens: {lives}/{self.START_LIVES} (1 main run + at most 1 diagnosed fix)"
        scrolls = sum(1 for k in self.LORE if k in self.s["done"])
        display(HTML(
            "<div style='border:1px solid #8886;border-radius:10px;padding:12px 16px;max-width:700px'>"
            f"<div style='font-size:18px'><b>🧙 Level {idx+1}: {name}</b></div>"
            f"<div style='margin:4px 0 2px'>{lvl_line}</div>{self._bar(lvl_frac,'#7e57c2')}"
            f"<div style='margin:10px 0 2px'>Main quests cleared: {done_main}/{total}</div>{self._bar(done_main/total,'#2e7d32')}"
            f"<div style='margin:8px 0'>{combo_line}<br>{life_line}<br>📜 Scrolls collected: {scrolls}/{len(self.LORE)}</div>"
            f"<table style='margin-top:6px;font-size:14px;border-collapse:collapse'>{rows}</table>"
            "<div style='margin-top:8px;font-size:12px;opacity:.7'>💾 Progress auto-saves. If Colab restarts, re-run the top cells and you resume here.</div></div>"))

    # ---------- rules of the game
    def need(self, key):
        if key in self.s["done"]: return
        title = self.info[key][0]; n = self.keys.index(key) + 1
        self._banner("🔒 This section is locked", f"Clear <b>Quest {n}: {title}</b> (scroll up) to continue.", "#455a64")
        raise QuestLocked(f"Clear Quest {n} ({title}) first.")

    def _award(self, key):
        before = self.level()[0]
        base = self.info[key][2]
        tries = self.s["tries"].get(key, 0); hints = self.s["hints"].get(key, 0)
        combo = self.s.get("combo", 0)
        flawless = (tries == 0 and hints == 0)
        bonus = (self.BONUS + min(combo, self.COMBO_CAP)) if flawless else 0
        earned = max(0, base + bonus - self.HINT_COST * hints)
        self.s["combo"] = combo + 1 if flawless else 0
        self.s["done"][key] = {"xp": earned, "flawless": flawless, "tries": tries, "hints": hints, "t": time.time()}
        self._save()
        extra = f" ⚡ FLAWLESS +{bonus}" + (f" · 🔥 combo ×{combo+1}" if combo >= 1 else "") if flawless else ""
        hn = f" (hints −{self.HINT_COST*hints})" if hints else ""
        self._banner(f"✅ Quest cleared: {self.info[key][0]}", f"+{earned} XP{extra}{hn} · total {self.xp} XP")
        if key in self.LORE:
            self._banner("📜 Scroll unlocked", self.LORE[key], "#00838f")
        after = self.level()
        if after[0] > before:
            self._banner(f"⬆️ LEVEL UP → {after[1]}", "New title unlocked.", "#6a1b9a")
        self.board()

    def _fail(self, key, title, msg, color="#c62828"):
        broke = self.s.get("combo", 0)
        self.s["tries"][key] = self.s["tries"].get(key, 0) + 1; self.s["combo"] = 0; self._save()
        combo_note = f" 💔 Combo ×{broke} broken." if broke else ""
        self._banner(title, f"{html.escape(str(msg))}{combo_note}<br><i>Stuck? <code>game.hint('{key}')</code> gives a nudge (−{self.HINT_COST} XP).</i>", color)

    def test(self, key, fn):
        if key in self.s["done"]:
            print("✅ Already cleared. Re-running is safe, your XP is kept."); return
        try:
            fn()
        except NotImplementedError:
            print("🛠️ Not filled in yet. Complete the code/fields above (remove any `raise NotImplementedError` / `None`), then run again."); return
        except AssertionError as e:
            self._fail(key, "❌ Not yet", e); return
        except Exception as e:
            self._fail(key, "⚠️ Your code crashed", f"{type(e).__name__}: {e}", "#ef6c00"); return
        self._award(key)

    def mcq(self, key, answer):
        if key in self.s["done"]:
            print("✅ Already cleared."); return
        a = str(answer).strip().lower()
        if a not in ("a", "b", "c", "d"):
            print("Set ANSWER to \"a\", \"b\", \"c\" or \"d\" and run again."); return
        if _h(key, a) == self.ANSWERS[key]: self._award(key)
        else: self._fail(key, "❌ Not quite", "Think about it once more and re-run.")

    def hint(self, key):
        if key in self.s["done"]:
            print("Already cleared, no hint needed."); return
        hs = self.HINTS[key]; n = self.s["hints"].get(key, 0)
        if n >= len(hs):
            self._banner("💡 Last hint again", html.escape(hs[-1]), "#f9a825"); return
        self.s["hints"][key] = n + 1; self._save()
        self._banner(f"💡 Hint {n+1}/{len(hs)}  (−{self.HINT_COST} XP)", html.escape(hs[n]), "#f9a825")

    def reset(self):
        self.s = {"done":{}, "tries":{}, "hints":{}, "t0":time.time(), "combo":0, "flags":{}, "lives":self.START_LIVES, "runs":[]}; self._save(); print("Progress reset.")

    def certificate(self, name="Player", line="built an LSTM from raw ops, proved it, and reported it honestly"):
        self.need("boss")
        d = self.s["done"]
        ach = ["🩸 First Blood"]
        if sum(1 for v in d.values() if v.get("flawless")) >= 3: ach.append("⚡ Flawless Trio (3+ first-try clears)")
        if sum(v.get("hints", 0) for v in d.values()) == 0: ach.append("🧠 Hint-Free Run")
        if all(k in d for k in self.main) and all(d[k].get("flawless") for k in self.main): ach.append("💎 Perfectionist (every main quest first try, no hints)")
        if "q9_parity" in d: ach.append("⚖️ Referee (parity with nn.LSTMCell within your tolerance)")
        if self.s["flags"].get("oracle_hit"): ach.append("🔮 Oracle (your pre-run prediction matched)")
        if self.s.get("lives", 0) >= 1: ach.append("❤️ Frugal (finished with a run token to spare)")
        if any(k in d for k in self.keys if self.info[k][3]): ach.append("🧪 Beyond the Brief (side quest cleared)")
        if d.get("boss", {}).get("flawless"): ach.append("🧑‍🔬 Honest Scientist (paragraph right first try)")
        ach.append("🐉 Boss Slayer")
        mins = (time.time() - self.s["t0"]) / 60
        display(HTML(
            "<div style='border:3px double #b8860b;border-radius:14px;padding:22px 26px;max-width:700px;text-align:center'>"
            "<div style='font-size:13px;letter-spacing:3px;opacity:.7'>DAY 18 · CERTIFICATE OF COMPLETION</div>"
            f"<div style='font-size:26px;margin:8px 0'><b>{html.escape(name)}</b></div>"
            f"<div>{html.escape(line)}</div>"
            f"<div style='margin:10px 0;font-size:18px'>🏆 {self.level()[1]} · {self.xp} XP</div>"
            f"<div style='font-size:14px;line-height:1.7'>{'<br>'.join(ach)}</div>"
            f"<div style='margin-top:10px;font-size:12px;opacity:.7'>{datetime.date.today().isoformat()} · total elapsed ~{mins:.0f} min across sessions</div></div>"))

game = Game()
game.board()

# %%
#@title 🧪 Quest tests & lab helpers (hidden on purpose — honour system, no peeking) { display-mode: "form" }
import ast, inspect, textwrap

def plan_fingerprint(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, default=str).encode()).hexdigest()[:12]

def _no_builtin_lstm(obj):
    try:
        src = textwrap.dedent(inspect.getsource(obj))
    except Exception:
        return                                  # source not available here: skip this check
    banned = {"LSTM", "LSTMCell", "GRU", "GRUCell", "RNN", "RNNCell"}
    for node in ast.walk(ast.parse(src)):
        name = node.attr if isinstance(node, ast.Attribute) else (node.id if isinstance(node, ast.Name) else None)
        assert name not in banned, f"Your cell must use raw tensor ops: found '{name}' in its code."

def _ref_copy(mine, ref):
    with torch.no_grad():
        ref.weight_ih.copy_(mine.W_x.T); ref.weight_hh.copy_(mine.W_h.T)
        ref.bias_ih.copy_(mine.b); ref.bias_hh.zero_()

def _kit_check():
    c = torch.tensor([[3, 0, 7, 7, 1]])
    want = [3, 0, 7, 7, 1, 8, 8, 8, 9, 8, 8, 8, 8, 8]
    assert encode_batch(c, 3)[0].tolist() == want, f"encode_batch layout wrong: {encode_batch(c, 3)[0].tolist()}"
    g = torch.Generator().manual_seed(5); lg = torch.randn(4, 13, NS, generator=g); ct = torch.randint(0, NS, (4, M), generator=g)
    base = masked_ce(lg, ct); lg2 = lg.clone(); lg2[:, :-M, :] = 99.0
    assert torch.allclose(masked_ce(lg2, ct), base, atol=1e-6), "masked_ce changes when non-final positions change: the mask is wrong."
    assert abs(masked_ce(torch.zeros(1, 7, NS), c).item() - math.log(8)) < 1e-4, "all-zero logits should give log(8)."
    truth = torch.tensor([[0,1,2,3,4], [5,5,5,5,5]]); guess = torch.tensor([[0,1,2,3,4], [5,5,5,2,5]])
    lgs = torch.zeros(2, 7, NS)
    for b in range(2):
        for j in range(5): lgs[b, 2 + j, guess[b, j]] = 10.0
    tok, ex = scores(lgs, truth)
    assert abs(float(tok) - 0.9) < 1e-6 and abs(float(ex) - 0.5) < 1e-6, f"scores should be (0.9, 0.5), got {(float(tok), float(ex))}"
    out = clip_by_global_norm([torch.tensor([3.0, 0.0]), torch.tensor([[0.0, 4.0]])], 1.0)
    assert abs(torch.sqrt(sum((o ** 2).sum() for o in out)).item() - 1.0) < 1e-3, "clip_by_global_norm is wrong."

def _t3_handoff():
    if DAY17_SPLITS_HASH is None or RNN_HIDDEN is None or not YESTERDAY: raise NotImplementedError
    _kit_check()
    assert SPLITS_HASH_NOW == DAY17_SPLITS_HASH, f"Your splits here ({SPLITS_HASH_NOW}) differ from Day 17's ({DAY17_SPLITS_HASH}). Using different splits would make the comparison unfair: use the same make_splits and seed as yesterday."
    assert isinstance(YESTERDAY_RULE, dict) and YESTERDAY_RULE.get("metric") in ("val_exact_acc", "val_token_acc") and 0 < YESTERDAY_RULE.get("min", -1) <= 1, "Paste yesterday's solved_if rule as {'metric': ..., 'min': ...}."
    assert isinstance(RNN_HIDDEN, int) and RNN_HIDDEN > 0, "RNN_HIDDEN must be yesterday's hidden size (an int)."
    for G, r in YESTERDAY.items():
        for k in ("val_token_acc", "val_exact_acc", "updates"):
            assert k in r, f"YESTERDAY[{G}] is missing '{k}'."

def _t3_tanh():
    a = torch.tensor([0.0, 1.0, 2.0, -1.0])
    out = torch.as_tensor(tanh_prime(a)).float()
    want = 1 - torch.tanh(a) ** 2
    assert tuple(out.shape) == (4,), f"Expected 4 numbers, got shape {tuple(out.shape)}."
    assert torch.allclose(out, want, atol=1e-4), f"tanh_prime([0,1,2,-1]) should be {[round(v,4) for v in want.tolist()]}, got {[round(v,4) for v in out.tolist()]}. Remember: the INPUT is a, not h."

def _t3_sentence():
    s = RNN_SENTENCE
    if not s: raise NotImplementedError
    assert isinstance(s, str) and len(s) >= 40, "Write one real sentence (at least 40 characters)."
    assert any(ch.isdigit() for ch in s), "Cite at least one number from yesterday's results."
    bad = [w for w in ("collapse point", "proves", "always", "never", "cannot", "impossible") if w in s.lower()]
    assert not bad, f"Avoid: {bad}. Yesterday's evidence was one setup and (by default) one seed."

def _t3_cell():
    _no_builtin_lstm(MyLSTMCell)
    g = torch.Generator().manual_seed(1)
    for I_, H_, B_ in [(3, 4, 2), (10, 7, 5)]:
        cell = MyLSTMCell(I_, H_, seed=2)
        x = torch.randn(B_, I_, generator=g); h0 = torch.randn(B_, H_, generator=g); c0 = torch.randn(B_, H_, generator=g)
        out = cell(x, (h0, c0))
        assert isinstance(out, tuple) and len(out) == 2, "Return the pair (h_new, c_new)."
        h1, c1 = out
        assert tuple(h1.shape) == (B_, H_) and tuple(c1.shape) == (B_, H_), f"Both outputs must have shape (B, H) = {(B_, H_)}, got {tuple(h1.shape)} and {tuple(c1.shape)}."
        ref = torch.nn.LSTMCell(I_, H_); _ref_copy(cell, ref)
        hr, cr = ref(x, (h0, c0))
        assert torch.allclose(h1, hr, atol=1e-5), f"h_new differs from the reference by {(h1 - hr).abs().max().item():.2e}. Check gate order i|f|g|o and the activations."
        assert torch.allclose(c1, cr, atol=1e-5), f"c_new differs from the reference by {(c1 - cr).abs().max().item():.2e}. Check c_new = f*c + i*g."
        assert h1.abs().max().item() <= 1.0 + 1e-6, "h must live in [-1, 1] (it is o * tanh(c), with o in (0,1))."

def _t3_unroll():
    cell = MyLSTMCell(3, 4, seed=2)
    x = torch.randn(2, 5, 3, generator=torch.Generator().manual_seed(8))
    out = lstm_unroll(cell, x)
    assert isinstance(out, tuple) and len(out) == 2, "Return (hs, cs)."
    hs, cs = out
    assert tuple(hs.shape) == (2, 5, 4) and tuple(cs.shape) == (2, 5, 4), f"hs and cs must be (B, T, H) = (2, 5, 4), got {tuple(hs.shape)} and {tuple(cs.shape)}."
    ref = torch.nn.LSTMCell(3, 4); _ref_copy(cell, ref)
    h = torch.zeros(2, 4); c = torch.zeros(2, 4); hb, cb = [], []
    for t in range(5):
        h, c = ref(x[:, t], (h, c)); hb.append(h); cb.append(c)
    assert torch.allclose(hs, torch.stack(hb, 1), atol=1e-5), "hs differs from stepping the reference cell over time (start from zero state)."
    assert torch.allclose(cs, torch.stack(cb, 1), atol=1e-5), "cs differs from stepping the reference cell over time."

def _parity_compute(mine, ref, T=6, B=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    I, H = mine.I, mine.H
    x0 = torch.randn(B, T, I, generator=g); R1 = torch.randn(B, T, H, generator=g); R2 = torch.randn(B, T, H, generator=g)
    xa = x0.clone().requires_grad_()
    hs, cs = lstm_unroll(mine, xa)
    ((hs * R1).sum() + (cs * R2).sum()).backward()
    xb = x0.clone().requires_grad_()
    h = torch.zeros(B, H); c = torch.zeros(B, H); hb, cb = [], []
    for t in range(T):
        h, c = ref(xb[:, t], (h, c)); hb.append(h); cb.append(c)
    hb = torch.stack(hb, 1); cb = torch.stack(cb, 1)
    ((hb * R1).sum() + (cb * R2).sum()).backward()
    dp = max((mine.W_x.grad - ref.weight_ih.grad.T).abs().max().item(),
             (mine.W_h.grad - ref.weight_hh.grad.T).abs().max().item(),
             (mine.b.grad - ref.bias_ih.grad).abs().max().item(),
             (mine.b.grad - ref.bias_hh.grad).abs().max().item())
    return {"h": (hs - hb).abs().max().item(), "c": (cs - cb).abs().max().item(),
            "dx": (xa.grad - xb.grad).abs().max().item(), "dp": dp}

def _golem(d, tol):
    rows = [("hidden state h", d["h"]), ("cell state c", d["c"]), ("input gradients", d["dx"]), ("parameter gradients", d["dp"])]
    down = sum(1 for _, v in rows if v <= tol)
    body = "".join(f"<tr><td>{'💥' if v <= tol else '🛡️'}</td><td>{label}</td><td>max diff {v:.2e}</td><td>{'DOWN' if v <= tol else 'still standing'}</td></tr>" for label, v in rows)
    display(HTML("<div style='border:1px solid #8886;border-radius:10px;padding:10px 14px;max-width:620px'>"
                 f"<b>🗿 Parity Golem</b> · tolerance {tol:.0e} · HP {4-down}/4"
                 f"{Game._bar((4-down)/4, '#c62828')}<table style='margin-top:6px;font-size:14px'>{body}</table></div>"))

def _t3_parity():
    assert 1e-7 <= TOL <= 1e-4, "State a tolerance between 1e-7 and 1e-4 (float32 cannot honestly promise tighter; looser is not a parity claim)."
    mine = MyLSTMCell(4, 5, seed=3); ref = torch.nn.LSTMCell(4, 5)
    copy_weights_to_reference(mine, ref)
    d = _parity_compute(mine, ref)
    _golem(d, TOL)
    bad = [k for k, v in d.items() if v > TOL]
    assert not bad, f"Parity fails for {bad} (tolerance {TOL:.0e}). Check weight transposes, gate order i|f|g|o and the bias rule."

def _t3_tiny(res):
    if res["val_token_acc"] >= 0.9:
        game.s["tiny_status"] = "learned"; return
    assert len(TINY_OPEN_BUG.strip()) >= 30, f"Tiny fit only reached token accuracy {res['val_token_acc']:.2f}. Try more updates / higher lr / larger hidden. If it truly will not learn, describe the open bug in TINY_OPEN_BUG (30+ characters): that is a valid result, but it must be logged, not hidden."
    game.s["tiny_status"] = "open_bug"

def _t3_gap():
    if GAP_CHOICE is None: raise NotImplementedError
    assert GAP_CHOICE in YESTERDAY, f"GAP_CHOICE must be one of yesterday's tested gaps {sorted(YESTERDAY)}."
    m, mn = YESTERDAY_RULE["metric"], YESTERDAY_RULE["min"]
    troubled = sorted(G for G, r in YESTERDAY.items() if r[m] < mn)
    if troubled:
        assert GAP_CHOICE in troubled, f"The rule says: pick a gap that troubled the RNN. Gaps below your own Day 17 rule ({m} ≥ {mn}): {troubled}."
    else:
        assert GAP_CHOICE == max(YESTERDAY), f"No gap troubled the RNN under your rule, so the rule says: the largest tested gap ({max(YESTERDAY)})."
    assert isinstance(GAP_REASON, str) and len(GAP_REASON.strip()) >= 20, "Write one sentence (20+ characters) saying why this gap."
    assert not game.s.get("lstm_started"), "An LSTM run already exists. A gap chosen after seeing LSTM numbers is not allowed."
    game.s["gap_commit"] = GAP_CHOICE; game.s["gap_commit_time"] = time.time(); game.flag("gap_committed")

def _t3_plan():
    need = ["gap", "max_updates", "time_cap_s", "hidden", "lr", "batch", "clip", "seed", "fix_policy", "prediction", "confidence"]
    if any(LSTM_PLAN[k] is None for k in need): raise NotImplementedError
    assert LSTM_PLAN["gap"] == GAP_CHOICE, f"plan gap must equal your committed GAP_CHOICE ({GAP_CHOICE})."
    assert 1 <= LSTM_PLAN["max_updates"] <= 5000, "max_updates must be between 1 and 5000."
    assert 1 <= LSTM_PLAN["time_cap_s"] <= 1200, "time_cap_s must be between 1 and 1200."
    assert LSTM_PLAN["prediction"] in ("better", "similar", "worse", "unclear"), "prediction must be 'better', 'similar', 'worse' or 'unclear'."
    assert isinstance(LSTM_PLAN["confidence"], int) and 1 <= LSTM_PLAN["confidence"] <= 5, "confidence must be an integer 1..5."
    assert isinstance(LSTM_PLAN["fix_policy"], str) and len(LSTM_PLAN["fix_policy"].strip()) >= 4, "fix_policy: describe the ONE fix you'd allow (or write 'none')."
    assert not game.s.get("lstm_started"), "An LSTM run already exists. A plan written after training is not a plan."
    game.s["lstm_plan_hash"] = plan_fingerprint(LSTM_PLAN)
    game.s["budget_matched"] = (LSTM_PLAN["max_updates"] == YESTERDAY[LSTM_PLAN["gap"]]["updates"])
    game.flag("plan_registered")

def _t3_run():
    assert LSTM_RUNS, "Run the LSTM first (cell above)."
    r = LSTM_RUNS[0]
    assert r["G"] == LSTM_PLAN["gap"], "The run used a different gap than your plan."
    assert r["updates"] <= LSTM_PLAN["max_updates"], "More updates than the planned cap."
    for k in ("val_token_acc", "val_exact_acc", "elapsed_s", "params"):
        assert k in r, f"run record is missing '{k}'"
    if len(LSTM_RUNS) == 2:
        assert LSTM_RUNS[1].get("diagnosis"), "A fix run needs a written diagnosis."

def oracle_reveal():
    G = LSTM_PLAN["gap"]; run = LSTM_RUNS[0]
    rnn = YESTERDAY[G]["val_exact_acc"]; l = run["val_exact_acc"]; diff = l - rnn
    outcome = "better" if diff > 0.02 else ("worse" if diff < -0.02 else "similar")
    pred = LSTM_PLAN["prediction"]
    hit = (pred == outcome) and pred != "unclear"
    game.flag("oracle_hit", bool(hit))
    game._banner("🔮 Oracle reveal" + (" ✔" if hit else ""),
                 f"You predicted <b>{pred}</b> (confidence {LSTM_PLAN['confidence']}/5). Yesterday's RNN val exact-match at G={G}: <b>{rnn:.3f}</b>. This LSTM run: <b>{l:.3f}</b> → <b>{outcome}</b> (within ±0.02 counts as similar).<br>"
                 "<i>Either way: this is one run, one seed, one sequence of choices. It is an observation, not a verdict.</i>", "#6a1b9a")

def _t3_gradhc():
    net = CopyLSTM(16, seed=1)
    g = torch.Generator().manual_seed(3); content = torch.randint(0, NS, (1, M), generator=g)
    G_ = 4; x = encode_batch(content, G_); L_ = 2 * M + G_ + 1
    out = grad_norms_hc(net, x, content)
    assert isinstance(out, tuple) and len(out) == 2, "Return the pair (h_norms, c_norms)."
    hn, cn = out
    for name, v in (("h_norms", hn), ("c_norms", cn)):
        assert len(v) == L_, f"{name} needs one number per time step: expected {L_}, got {len(v)}."
        assert all(math.isfinite(float(t)) for t in v), f"{name} has a non-finite value."
        assert float(v[0]) > 0 and float(v[-1]) > 0, f"{name}: gradient must reach both the first and the last step (nothing detached)."
    assert list(hn) != list(cn), "h_norms and c_norms are identical: are you reading the same tensors twice?"
    for k in ("loss_spot", "indexing"):
        assert isinstance(GRAD_NOTES.get(k), str) and len(GRAD_NOTES[k].strip()) >= 15, f"GRAD_NOTES['{k}'] needs a real sentence (15+ characters). The day asks you to write down the loss spot and the indexing."

def _t3_params():
    assert count_params(torch.nn.Linear(3, 2)) == 8, "count_params(nn.Linear(3,2)) should be 8 (6 weights + 2 biases)."
    assert count_params(CopyLSTM(16, seed=0)) == 1864, f"count_params(CopyLSTM(16)) should be 1864, got {count_params(CopyLSTM(16, seed=0))}."

def _t3_paper(ans, log):
    a = str(ans).strip().lower()
    assert a in ("a", "b", "c", "d"), "Set ANSWER to a, b, c or d."
    assert _h("q18_paper", a) == game.ANSWERS["q18_paper"], "Not quite: which part of YOUR cell was added after 1997?"
    assert isinstance(log, list), "PAPER_LOG must be a list (use [] if nothing was unresolved, but say so honestly)."

def _t3_report():
    R = REPORT
    if R["gap"] is None: raise NotImplementedError
    runs = LSTM_RUNS
    assert R["parity_tol"] == TOL, f"parity_tol must be the tolerance you used ({TOL})."
    assert R["parity_passed"] is True, "parity_passed must be True (you cleared Quest 9)."
    assert R["tiny_fit_status"] == game.s.get("tiny_status"), f"tiny_fit_status must be '{game.s.get('tiny_status')}' (what really happened)."
    assert R["gap"] == GAP_CHOICE, f"gap must be your committed gap ({GAP_CHOICE})."
    assert R["runs_used"] == len(runs), f"runs_used must be {len(runs)} (what you really ran)."
    assert R["budget_matched_to_rnn"] == game.s.get("budget_matched"), f"budget_matched_to_rnn must be {game.s.get('budget_matched')}: it compares your planned max_updates with yesterday's update count at that gap."
    rnn_p = 10 * RNN_HIDDEN + RNN_HIDDEN ** 2 + RNN_HIDDEN + RNN_HIDDEN * NS + NS
    pc = R["param_counts"]
    assert isinstance(pc, dict) and pc.get("rnn") == rnn_p and pc.get("lstm") == runs[-1]["params"], f"param_counts should be {{'rnn': {rnn_p}, 'lstm': {runs[-1]['params']}}}."
    wt = runs[-1]["elapsed_s"]
    assert isinstance(R["wall_time_s"], (int, float)) and abs(R["wall_time_s"] - wt) <= max(1.0, 0.05 * wt), f"wall_time_s should be about {wt:.1f} (the final run's training time)."
    assert R["claims_winner"] is False, "claims_winner must be False: one run, one seed, no winner story."
    c, p = R["checks_paragraph"], R["comparison_paragraph"]
    assert isinstance(c, str) and len(c) >= 60 and any(ch.isdigit() for ch in c), "checks_paragraph: at least 60 characters and cite your tolerance number."
    assert any(w in c.lower() for w in ("tolerance", "tol ")), "checks_paragraph must state the tolerance."
    perf = [w for w in ("accuracy", "exact-match", "exact match", "better", "worse", "beats", "outperform", "wins") if w in c.lower()]
    assert not perf, f"checks_paragraph is about IMPLEMENTATION evidence only: remove performance words {perf}."
    assert isinstance(p, str) and len(p) >= 60 and any(ch.isdigit() for ch in p), "comparison_paragraph: at least 60 characters and cite a real number."
    assert any(w in p.lower() for w in ("one run", "single run", "one seed", "single seed")), "comparison_paragraph must say it is one run / one seed."
    assert any(w in p.lower() for w in ("suggest", "consistent", "may ", "might", "could")), "comparison_paragraph must be hedged (suggests / consistent with / may)."
    win = [w for w in ("wins", "winner", "outperform", "beats", "superior", "proves", "immune", "solves", "always", "never", "cannot") if w in p.lower()]
    assert not win, f"Overclaiming words in comparison_paragraph: {win}."
    assert c.strip() != p.strip(), "The two paragraphs must be different: checks vs comparison."

def _t3_s2():
    lp = lambda H: 4 * (NTOK * H + H * H + H) + H * NS + NS
    for target in (18824, 5000, 72200):
        want = min(range(1, 513), key=lambda H: abs(lp(H) - target))
        got = matched_hidden(target)
        assert got == want, f"matched_hidden({target}) should be {want}, you returned {got}."

def _t3_s3():
    for fs, want in [([1, 1, 1], 1.0), ([0.9] * 10, 0.9 ** 10), ([0.5, 0.5, 0.5], 0.125), ([], 1.0)]:
        got = float(carousel_gain(fs))
        assert abs(got - want) < 1e-6, f"carousel_gain({fs}) should be {want:.4f}, you returned {got:.4f}."

def selftest():
    ok = True
    for name, fn in [("tanh_prime", _t3_tanh), ("MyLSTMCell", _t3_cell), ("lstm_unroll", _t3_unroll),
                     ("parity vs nn.LSTMCell", _t3_parity), ("grad_norms_hc", _t3_gradhc), ("count_params", _t3_params)]:
        try: fn(); print("✅", name)
        except Exception as e: ok = False; print("❌", name, "→", e)
    game.flag("selftest", ok)
    return ok

def evidence():
    f = game.s["flags"]; d = game.s["done"]
    committed_first = f.get("gap_committed") and game.s.get("first_run_time", 1e18) > game.s.get("gap_commit_time", 0)
    items = [("Parity vs nn.LSTMCell passes in tolerance (h, c, input grads, param grads)", "q9_parity" in d),
             ("Gap chosen from yesterday's data before any LSTM result, written down", bool(committed_first)),
             ("Same splits, same loss mask (final M slots only), same two scores as yesterday", "q1_handoff" in d),
             ("Short-gap tiny set learns, or the failure is logged as an open bug", "q10_tiny" in d),
             ("Both gradient plots exist, loss spot + indexing stated", f.get("gradplots") and "q14_gradhc" in d),
             ("Param counts + wall time recorded; no 'equal width = matched' claim", "q16_params" in d and "boss" in d),
             ("Honest paragraph keeps implementation evidence separate from performance reading", "boss" in d)]
    for text, ok in items:
        print(("✅ " if ok else "⬜ ") + text)


# %% [markdown]
# ## Step 0 — Recall, and the Day 17 handoff
#
# Today's comparison is only fair if it uses **yesterday's exact setup**. This section checks that.
#
# **You need three things from Day 17** (all printed or defined in yesterday's notebook):
# 1. `SPLITS_HASH`: the splits fingerprint it printed (e.g. `a3f9c01b7e`).
# 2. Your `solved_if` rule from yesterday's `PLAN`.
# 3. Your RNN's `hidden` size from yesterday's `PLAN`.
#
# **If you're in the SAME Colab session as yesterday**, your Day 17 functions (`encode_batch`, `masked_ce`, `scores`, `make_splits`, `clip_by_global_norm`) already exist and the next cell keeps them. **If you're in a fresh session**, the cell defines clean reference copies of the same logic, and the fingerprint check proves the splits are identical.

# %%
# ---- Day 17 kit: keeps YOUR functions if they exist, otherwise defines reference copies of the same logic
if "clip_by_global_norm" not in globals():
    def clip_by_global_norm(grads, max_norm):
        norm = torch.sqrt(sum((g ** 2).sum() for g in grads))
        if norm <= max_norm:
            return grads
        return [g * (max_norm / norm) for g in grads]

if "encode_batch" not in globals():
    def encode_batch(content, G):
        B = content.shape[0]; L = 2 * M + G + 1
        x = torch.full((B, L), BLANK, dtype=torch.long)
        x[:, :M] = content
        x[:, M + G] = GO
        return x

if "masked_ce" not in globals():
    def masked_ce(logits, content):
        last = logits[:, -M:, :]                                   # the mask: final M slots only
        lse = torch.logsumexp(last, dim=-1)
        picked = last.gather(-1, content.unsqueeze(-1)).squeeze(-1)
        return (lse - picked).mean()

if "scores" not in globals():
    def scores(logits, content):
        pred = logits[:, -M:, :].argmax(dim=-1)
        ok = pred == content
        return ok.float().mean().item(), ok.all(dim=1).float().mean().item()

if "make_splits" not in globals():
    def make_splits(seed, n_train=4096, n_val=1024, n_test=1024):
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(8 ** 5, generator=g)
        to_digits = lambda i: torch.stack([(i // 8 ** (4 - k)) % 8 for k in range(5)], dim=1)
        return (to_digits(idx[:n_train]), to_digits(idx[n_train:n_train + n_val]),
                to_digits(idx[n_train + n_val:n_train + n_val + n_test]))

content_train, content_val, content_test = make_splits(SPLIT_SEED)
SPLITS_HASH_NOW = hashlib.sha256(torch.cat([content_train, content_val, content_test]).numpy().tobytes()).hexdigest()[:10]
print("splits fingerprint here:", SPLITS_HASH_NOW)
print("shapes:", tuple(content_train.shape), tuple(content_val.shape), tuple(content_test.shape))

# ---- yesterday's results: loaded automatically if the file is still on this Colab VM
YESTERDAY = {}
_p = "/content/d2_results.json" if os.path.isdir("/content") else "./d2_results.json"
if os.path.exists(_p):
    try:
        YESTERDAY = {int(g): v for g, v in json.load(open(_p))["results"].items()}
        print("loaded yesterday's results for gaps:", sorted(YESTERDAY))
    except Exception as e:
        print("could not read", _p, e)
else:
    print("No d2_results.json here. Fill YESTERDAY by hand in the quest cell below.")

# %%



# %% [markdown]
# ### Yesterday's results table (from your own file, or typed by you)
#
# If it printed "loaded yesterday's results", you're set. Otherwise fill `YESTERDAY` by hand from your Day 17 table.

# %%
if YESTERDAY:
    print(f"{'gap':>4} | {'updates':>7} | {'val token':>9} | {'val exact':>9}")
    for G in sorted(YESTERDAY):
        r = YESTERDAY[G]; print(f"{G:>4} | {r['updates']:>7} | {r['val_token_acc']:>9.3f} | {r['val_exact_acc']:>9.4f}")

# %% [markdown]
# ### 🎯 QUEST 1 — Day 17 handoff check
#
# **🤔 Why we need this**
#
# The whole comparison rests on 'same splits, same loss mask, same scores as yesterday'. If any of those silently differ, any difference in results could come from that and not from the LSTM. This quest **proves** they're the same.
#
# **🧩 What it does, in plain words**
#
# Fill in three things (or two, if the results loaded automatically). Then run the cell. It checks:
# - the **loss mask and scorer** behave as yesterday (the mask ignores non-final positions; the 0.9/0.5 example works),
# - the **splits fingerprint** here equals the one you pasted from Day 17,
# - yesterday's results and rule are present.
#
# | Variable | What to paste |
# |---|---|
# | `DAY17_SPLITS_HASH` | the string Day 17 printed as `splits fingerprint:` |
# | `YESTERDAY_RULE` | your Day 17 `PLAN["solved_if"]`, e.g. `{"metric": "val_exact_acc", "min": 0.9}` |
# | `RNN_HIDDEN` | your Day 17 `PLAN["hidden"]` (an integer) |
# | `YESTERDAY` | only if it didn't auto-load: `{gap: {"val_token_acc":..., "val_exact_acc":..., "updates":...}}` |
#
# **🧭 How to think about it**
#
# Scroll to your Day 17 notebook output, copy the three values, paste them in. If the fingerprint check fails, your `make_splits` from yesterday differs from the canonical one here. Use yesterday's function in this session instead.
#
# **⚠️ Traps**
#
# - A fingerprint mismatch is a **real finding**, not a typo to ignore: using different splits makes the comparison unfair.

# %%
DAY17_SPLITS_HASH = "16d84cc208"                                        # paste yesterday's printed fingerprint (a string)
YESTERDAY_RULE = {'metric': 'val_exact_acc', 'min': 0.9}                 # paste yesterday's solved_if rule
RNN_HIDDEN = 128                                               # paste yesterday's hidden size (an int)
# YESTERDAY = {5: {"val_token_acc": 0.0, "val_exact_acc": 0.0, "updates": 500}, ...}   # only if it did not auto-load

game.test("q1_handoff", _t3_handoff)

# %% [markdown]
# ### Two warm-up facts about tanh
#
# On Day 17 you saw gradients shrink through many steps. The reason is in the **slope of tanh**. The slope (derivative) is
#
# $$\tanh'(a) = 1 - \tanh^2(a)$$
#
# where $a$ is the **input** to the tanh (the pre-activation), not its output.

# %% [markdown]
# ### 🎯 QUEST 2 — The slope of tanh
#
# **🤔 Why we need this**
#
# Every vanilla-RNN step multiplies the gradient by a tanh slope (at most 1, often much less). Seeing the numbers makes the vanishing-gradient story concrete, and it will explain why the LSTM's additive path is different.
#
# **🧩 What it does, in plain words**
#
# `tanh_prime(a)` returns the slope of tanh at input `a`, element by element.
#
# **Worked values**
# | a | tanh(a) | slope = 1 − tanh(a)² |
# |---|---|---|
# | 0 | 0 | **1.00** (steepest) |
# | 1 | 0.762 | **0.42** |
# | 2 | 0.964 | **0.07** (nearly flat) |
#
# So a gradient passing through a tanh sitting at `a=2` is multiplied by only 0.07.
#
# **🧭 How to think about it**
#
# Compute `tanh(a)` with `torch.tanh`, square it, subtract from 1.
#
# **⚠️ Traps**
#
# - **Never plug h = 2.** `h` is the *output* of tanh and lives in [−1, 1]; `1 − h²` at h=2 gives −3, which is nonsense. This function takes the **input** `a`.
# - Use element-wise operations so it works on a whole tensor at once.

# %% [markdown]
# **🧰 Toolbox**

# %%
a = torch.tensor([0.0, 1.0, 2.0])
print(torch.tanh(a))                 # tensor([0.0000, 0.7616, 0.9640])
print(torch.tanh(a) ** 2)            # tensor([0.0000, 0.5800, 0.9293])
print(1 - torch.tanh(a) ** 2)        # tensor([1.0000, 0.4200, 0.0707])   <- exactly the table above


# %%
def tanh_prime(a):
    """
    PURPOSE : slope of tanh at input a (how much a gradient is multiplied when it passes through tanh).
    INPUT   : a = tensor of pre-activations (any shape)
    OUTPUT  : tensor of the same shape
    EXAMPLE : tanh_prime(tensor([0., 1., 2.])) -> tensor([1.0000, 0.4200, 0.0707])
    """
    out = 1 - torch.tanh(a) ** 2
    return  out

# 👀 expected: tensor([1.0000, 0.4200, 0.0707])
try:
    print(tanh_prime(torch.tensor([0.0, 1.0, 2.0])))
except NotImplementedError:
    print("(write the function first)")
game.test("q2_tanhprime", _t3_tanh)

# %% [markdown]
# ### 🎯 QUEST 3 — Yesterday's loss spots
#
# **🤔 Why we need this**
#
# Today's loss must sit at exactly the same positions as yesterday's, or the comparison is not like-for-like. This question makes sure you can say where they were.
#
# **🧩 What it does, in plain words**
#
# On Day 17 the model emitted logits at every position, but the loss and scores counted only some of them. Which ones?
#
# **🧭 How to think about it**
#
# Remember the layout `5 content + G BLANK + GO + 5 BLANK slots`. Where can the model *possibly* know the answer?
#
# **⚠️ Traps**
#
# Scoring the wait positions would reward the model for saying BLANK (the 'blank-bait' trap).

# %% [markdown]
# **The question:** Which positions carried the loss and the scores on Day 17?
#
# - **a)** Every position in the sequence
# - **b)** Only the final M = 5 slots, after GO
# - **c)** Only the first M = 5 positions (where the content is shown)
# - **d)** Only the GO position

# %%
game.need("q2_tanhprime")
ANSWER = "b"      # "a", "b", "c" or "d"
game.mcq("q3_losspos", ANSWER)

# %% [markdown]
# ### 🎯 QUEST 4 — One honest RNN sentence
#
# **🤔 Why we need this**
#
# The day sheet asks you to restate yesterday's RNN result in one sentence **without inventing a collapse point**. Writing it now fixes the baseline you'll compare against.
#
# **🧩 What it does, in plain words**
#
# Write one sentence about yesterday's RNN result. Rules (checked):
# - at least 40 characters,
# - cites **at least one real number** from your Day 17 table,
# - avoids *collapse point, proves, always, never, cannot, impossible*.
#
# *Shape with made-up numbers (not yours):* "Under my Day 17 setup (one seed), the RNN's validation exact-match was 0.xx at G=5 and 0.xx at G=30."
#
#
# **🧭 How to think about it**
#
# Look at your table above. Pick the two numbers that describe the range, and say what they were.
#
# **⚠️ Traps**
#
# Yesterday's evidence was one setup and (by default) one seed. That supports describing numbers, not announcing a breaking point.

# %%
game.need("q3_losspos")
RNN_SENTENCE = "Under my Day 17 setup (one seed), the RNN's validation exact-match was 1.0000 at G=5 and 0.0000 at G=30"
game.test("q4_rnnsentence", _t3_sentence)

# %% [markdown]
# ## Step 1 — Your LSTM cell
#
# ### The equations
#
# For input $x_t$ (shape $(B, I)$), previous hidden $h_{t-1}$ and cell $c_{t-1}$ (both $(B, H)$):
#
# $$z = x_t W_x + h_{t-1} W_h + b \quad (\text{shape } (B, 4H)), \qquad z \to [\,z_i \mid z_f \mid z_g \mid z_o\,]$$
#
# $$i = \sigma(z_i),\quad f = \sigma(z_f),\quad g = \tanh(z_g),\quad o = \sigma(z_o)$$
#
# $$c_t = f \odot c_{t-1} + i \odot g, \qquad h_t = o \odot \tanh(c_t)$$
#
# The "four affine lines" are computed as **one big matrix multiply** and then split into 4 equal chunks in the order **i | f | g | o** (the same order `nn.LSTMCell` uses, which matters for parity).
#
# ### Every axis, labelled
#
# | Tensor | Shape | Axes |
# |---|---|---|
# | `x` | `(B, I)` | batch, input features |
# | `W_x` | `(I, 4H)` | input features, 4 gates × hidden |
# | `W_h` | `(H, 4H)` | hidden, 4 gates × hidden |
# | `b` | `(4H,)` | 4 gates × hidden |
# | `z` | `(B, 4H)` | batch, 4 gates × hidden |
# | `i, f, g, o` | `(B, H)` each | batch, hidden |
# | `h, c` | `(B, H)` | batch, hidden |

# %% [markdown]
# ### 🎯 QUEST 5 — Which valve is which?
#
# **🤔 Why we need this**
#
# Before coding, make sure you know which activation belongs to which part. A wrong activation gives a cell that runs fine but computes the wrong function, the classic silent LSTM bug.
#
# **🧩 What it does, in plain words**
#
# Three of the four chunks are **valves**: they must output a number between 0 and 1 (block ↔ pass). The fourth, `g`, is **new content** and can be negative or positive.
#
# | chunk | role | output range |
# |---|---|---|
# | `i` input valve | how much new content to write | (0, 1) |
# | `f` forget valve | how much old memory to keep | (0, 1) |
# | `g` candidate | the new content itself | (−1, 1) |
# | `o` output valve | how much memory to show | (0, 1) |
#
# **🧭 How to think about it**
#
# Which function squashes any number into (0,1)? Which into (−1,1)?
#
# **⚠️ Traps**
#
# `tanh` on a valve can output negative numbers: a 'negative forget' flips the memory's sign, which is not what a valve means.

# %% [markdown]
# **The question:** Which assignment of activations is right?
#
# - **a)** i: tanh, f: sigmoid, g: sigmoid, o: tanh
# - **b)** i: sigmoid, f: tanh, g: tanh, o: sigmoid
# - **c)** i, f, g, o: all sigmoid
# - **d)** i: sigmoid, f: sigmoid, g: tanh, o: sigmoid

# %%
game.need("q4_rnnsentence")
ANSWER = "d"
game.mcq("q5_gates", ANSWER)

# %% [markdown]
# ### 🎯 QUEST 6 — Forge the LSTM cell
#
# **🤔 Why we need this**
#
# This is the heart of the day. Everything after (parity, training, gradients) uses this cell. You build it from raw tensor ops: no `nn.LSTMCell` inside, which is exactly why the parity test later means something.
#
# **🧩 What it does, in plain words**
#
# You write the `forward` method of `MyLSTMCell` (the constructor with the parameters is given).
#
# - **Input:** `x` `(B, I)` and `state = (h, c)`, each `(B, H)`.
# - **Output:** `(h_new, c_new)`, each `(B, H)`.
#
# **A worked example by hand** (so you can check your cell). Take `I=1, H=1`, with weights set so the four pre-activations are `z_i=0, z_f=0, z_g=1, z_o=0`, input `x=1`, old hidden `h=0`, old cell `c=2`:
#
# | step | value |
# |---|---|
# | i = σ(0), f = σ(0), o = σ(0) | 0.5 each |
# | g = tanh(1) | 0.7616 |
# | c_new = f·c + i·g = 0.5·2 + 0.5·0.7616 | **1.3808** |
# | h_new = o·tanh(c_new) = 0.5·tanh(1.3808) | **0.4406** |
#
# Read it: half of the old memory (2 → 1.0) was kept, half of the new content (0.76 → 0.38) was added.
#
# **🧭 How to think about it**
#
# 1. One matmul line for all four gates: `z = x @ W_x + h @ W_h + b`  →  `(B, 4H)`.
# 2. Split `z` into four `(B, H)` chunks along the **last** axis (see toolbox).
# 3. Apply the right activation to each chunk (Quest 5).
# 4. `c_new = f * c + i * g`, then `h_new = o * tanh(c_new)`. Note `tanh` of the **new** cell state.
# 5. Return `(h_new, c_new)`.
#
# **⚠️ Traps**
#
# - Chunk order must be **i, f, g, o**.
# - `h_new` uses `c_new`, not the old `c`.
# - Use `*` (element-wise), not `@`, for the gate products.
# - Do **not** use `nn.LSTM` / `nn.LSTMCell` here. The test scans your code.

# %% [markdown]
# **🧰 Toolbox: run it. It shows `chunk`, the activations, and the by-hand example as code.**

# %%
z = torch.arange(8.).reshape(1, 8)                  # pretend B=1, 4H=8  (so H=2)
i, f, g, o = z.chunk(4, dim=-1)                     # split the LAST axis into 4 equal pieces, in this order
print(i, f, g, o)                                   # tensor([[0., 1.]]) tensor([[2., 3.]]) tensor([[4., 5.]]) tensor([[6., 7.]])
print(torch.sigmoid(torch.tensor([0.0, 5.0])))      # tensor([0.5000, 0.9933])   valves live in (0,1)
print(torch.tanh(torch.tensor([0.0, 5.0])))         # tensor([0.0000, 0.9999])   candidate lives in (-1,1)

# the by-hand example from the card, as code:
sg = torch.sigmoid
ig, fg, gg, og = sg(torch.tensor(0.)), sg(torch.tensor(0.)), torch.tanh(torch.tensor(1.)), sg(torch.tensor(0.))
c_new = fg * 2.0 + ig * gg
h_new = og * torch.tanh(c_new)
print(c_new.item(), h_new.item())                   # 1.3808...  0.4406...

# %%
game.need("q5_gates")

class MyLSTMCell(torch.nn.Module):
    def __init__(self, input_size, hidden_size, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        k = 1.0 / math.sqrt(hidden_size)
        u = lambda *s: (torch.rand(*s, generator=g) * 2 - 1) * k
        self.I, self.H = input_size, hidden_size
        self.W_x = torch.nn.Parameter(u(input_size, 4 * hidden_size))    # (I, 4H)   column blocks: [ i | f | g | o ]
        self.W_h = torch.nn.Parameter(u(hidden_size, 4 * hidden_size))   # (H, 4H)
        self.b   = torch.nn.Parameter(u(4 * hidden_size))                # (4H,)     ONE combined bias

    def forward(self, x, state):
        """
        PURPOSE : one LSTM step.
        INPUT   : x (B, I) | state = (h, c), each (B, H)
        OUTPUT  : (h_new, c_new), each (B, H)
        EXAMPLE : I=1,H=1, z=[0,0,1,0], x=1, h=0, c=2  ->  h_new ≈ 0.4406, c_new ≈ 1.3808
        STEPS   : one matmul for all gates -> chunk into i|f|g|o -> activations -> c_new -> h_new
        """
        # parssing of h and c
        h, c = state

        # cal of z
        z = x @ self.W_x + h @ self.W_h + self.b

        # chunks
        i, f, g, o = z.chunk(4, dim=-1)

        # applying acctivations
        i = i.sigmoid()
        f = f.sigmoid()
        g = g.tanh()
        o = o.sigmoid()

        # cal outputs
        c_new = f * c + i * g
        h_new = o * c_new.tanh()

        return (h_new , c_new)


# 👀 expected: h ≈ 0.4406 and c ≈ 1.3808
try:
    cell = MyLSTMCell(1, 1)
    with torch.no_grad():
        cell.W_x.copy_(torch.tensor([[0., 0., 1., 0.]])); cell.W_h.zero_(); cell.b.zero_()
    h, c = cell(torch.tensor([[1.0]]), (torch.zeros(1, 1), torch.full((1, 1), 2.0)))
    print(h.item(), c.item())
except NotImplementedError:
    print("(write forward first)")
game.test("q6_cell", _t3_cell)

# %% [markdown]
# ### 🎯 QUEST 7 — Unroll through time
#
# **🤔 Why we need this**
#
# A cell handles ONE step. Real data is a sequence. `lstm_unroll` feeds the cell step by step, carrying `(h, c)` forward, and collects everything. It is the LSTM version of your Day 16 loop.
#
# **🧩 What it does, in plain words**
#
# `lstm_unroll(cell, x)` runs the cell over a **batch-first** sequence.
#
# - **Input:** `x` of shape `(B, T, I)`: batch, time, input features.
# - **Output:** `(hs, cs)`, each `(B, T, H)`: hidden and cell state at **every** time step.
# - Start from `h = c = zeros(B, H)`.
#
# **Shapes through the loop**
# | thing | shape |
# |---|---|
# | `x` | `(B, T, I)` |
# | `x[:, t, :]` (one time step) | `(B, I)` |
# | each `h`, `c` | `(B, H)` |
# | after stacking along time (dim=1) | `(B, T, H)` |
#
# **🧭 How to think about it**
#
# 1. Make zero `h` and `c` using the batch size and the cell's hidden size.
# 2. For each `t` in `range(T)`: call the cell with `x[:, t]` and the current `(h, c)`; append the new `h` and `c` to two lists.
# 3. `torch.stack(list, dim=1)` turns each list into `(B, T, H)`.
#
# **⚠️ Traps**
#
# - Time is axis **1** because we're batch-first (axis 0 is the batch).
# - Don't `.detach()` anything: the gradient must flow through the whole sequence.

# %% [markdown]
# **🧰 Toolbox**

# %%
x = torch.arange(24.).reshape(2, 3, 4)               # B=2, T=3, I=4
print(x.shape)                                       # torch.Size([2, 3, 4])
print(x[:, 1, :].shape)                              # torch.Size([2, 4])    time step t=1 for the whole batch
hs = [torch.zeros(2, 5), torch.ones(2, 5), torch.ones(2, 5) * 2]
print(torch.stack(hs, dim=1).shape)                  # torch.Size([2, 3, 5])  list of T (B,H) -> (B,T,H)
print(torch.zeros(2, 5).shape)                       # how to build the zero starting state (B=2, H=5)

# %%
x.shape

# %%

# %%
game.need("q6_cell")

def lstm_unroll(cell, x):
    """
    PURPOSE : run the cell over a whole sequence, keeping h and c at every step.
    INPUT   : cell (MyLSTMCell) | x (B, T, I) batch-first
    OUTPUT  : (hs, cs), each (B, T, H)
    EXAMPLE : x of shape (2, 5, 3), H=4 -> hs.shape == cs.shape == (2, 5, 4)
    """
    B , T , _ = x.shape
    h = torch.zeros(B, cell.H)
    c = torch.zeros(B, cell.H)
    hs = []
    cs = []
    for t in range(T):
      h, c = cell.forward(x[:, t],(h , c))
      hs.append(h)
      cs.append(c)

    hs = torch.stack(hs, dim=1)
    cs = torch.stack(cs, dim=1)
    return (hs, cs)


# 👀 expected: torch.Size([2, 5, 4]) twice
try:
    _hs, _cs = lstm_unroll(MyLSTMCell(3, 4), torch.randn(2, 5, 3)); print(_hs.shape, _cs.shape)
except NotImplementedError:
    print("(write the function first)")
game.test("q7_unroll", _t3_unroll)

# %% [markdown]
# ## Step 2 — Reference parity: the Parity Golem 🗿
#
# `nn.LSTMCell` is the **referee**. It's allowed here only as a reference, never inside your cell. You'll copy your weights into it and show that **every** number agrees: hidden states, cell states, input gradients and parameter gradients.
#
# Two details decide whether this works:
#
# 1. **Layout.** PyTorch stores `weight_ih` as `(4H, I)` and `weight_hh` as `(4H, H)`: the **transposes** of your `(I, 4H)` and `(H, 4H)`. Both use the same gate order **i, f, g, o**.
# 2. **Bias rule.** `nn.LSTMCell` has **two** biases, `bias_ih` and `bias_hh`, and its pre-activation is `x·W_ih^T + bias_ih + h·W_hh^T + bias_hh`. Your cell has **one** combined bias `b`.

# %% [markdown]
# ### 🎯 QUEST 8 — The two-bias rule
#
# **🤔 Why we need this**
#
# Getting the bias rule wrong is the #1 reason 'my LSTM almost matches'. You must decide how your single `b` maps into the reference's two biases *before* you copy anything.
#
# **🧩 What it does, in plain words**
#
# In the reference the two biases are simply **added**. So they only matter through their **sum**. Your `b` corresponds to `bias_ih + bias_hh`.
#
# | choice | sum | correct? |
# |---|---|---|
# | `bias_ih = b`, `bias_hh = 0` | b | ✅ |
# | `bias_ih = b/2`, `bias_hh = b/2` | b | ✅ (any split summing to b) |
# | `bias_ih = b`, `bias_hh = b` | 2b | ❌ |
# | `bias_ih = b`, `bias_hh` left at random | b + noise | ❌ |
#
# (Side effect for later: the reference has 4H more parameters than yours because of the duplicate bias. Mention that when you count parameters.)
#
# **🧭 How to think about it**
#
# Write down what the reference computes, then ask which choice reproduces *your* pre-activation `x·W_x + h·W_h + b`.
#
# **⚠️ Traps**
#
# Forgetting to zero `bias_hh` is silent: the reference initializes it randomly.

# %% [markdown]
# **The question:** Your cell has one bias `b`. To match `nn.LSTMCell`, you should:
#
# - **a)** copy `b` into both `bias_ih` and `bias_hh`
# - **b)** drop the reference's biases entirely
# - **c)** set `bias_ih = b` and `bias_hh = 0` (or any split that sums to `b`)
# - **d)** copy `b` into `bias_ih` only and leave `bias_hh` at its random initial values

# %%
game.need("q7_unroll")
ANSWER = "c"
game.mcq("q8_biasrule", ANSWER)

# %% [markdown]
# ### 🎯 QUEST 9 — Beat the Parity Golem
#
# **🤔 Why we need this**
#
# This is your proof that the cell is *correct*: not 'it runs', not 'it trains', but 'it computes the same numbers as the trusted implementation, forward **and** backward'. It is implementation evidence, and it is the first box of the final checklist.
#
# **🧩 What it does, in plain words**
#
# Write `copy_weights_to_reference(mine, ref)`: copy your parameters into a `torch.nn.LSTMCell` so both compute the same function. Then **state your tolerance** `TOL`.
#
# The test then runs both on the same random input over 6 steps and compares four things. Each match deals damage to the golem:
#
# | component | compared |
# |---|---|
# | 💥 hidden states `h` | at every step |
# | 💥 cell states `c` | at every step |
# | 💥 input gradients | `d loss / d x` |
# | 💥 parameter gradients | all of `W_x`, `W_h`, `b` mapped back to the reference's layout |
#
# `TOL` must be between **1e-7 and 1e-4**: float32 can't honestly promise tighter, and looser isn't a parity claim. `1e-5` is a good, honest choice.
#
# **🧭 How to think about it**
#
# Inside `with torch.no_grad():` (we're overwriting parameters, not training):
# 1. `ref.weight_ih` ← your `W_x` **transposed** (`.T`).
# 2. `ref.weight_hh` ← your `W_h` transposed.
# 3. `ref.bias_ih` ← your `b`; `ref.bias_hh` ← zeros (Quest 8).
# Use `.copy_(...)`.
#
# **⚠️ Traps**
#
# - Forgetting `.T` is silent for square shapes and loud otherwise.
# - Forgetting `torch.no_grad()` raises *'a leaf Variable that requires grad is being used in an in-place operation'*.

# %% [markdown]
# **🧰 Toolbox: what the reference expects**

# %%
ref = torch.nn.LSTMCell(3, 2)                          # input size I=3, hidden size H=2
print(ref.weight_ih.shape)                             # torch.Size([8, 3])   (4H, I)  <- transposed vs your (I, 4H)
print(ref.weight_hh.shape)                             # torch.Size([8, 2])   (4H, H)
print(ref.bias_ih.shape, ref.bias_hh.shape)            # torch.Size([8]) torch.Size([8])   two biases
with torch.no_grad():
    ref.bias_hh.zero_()                                # in-place write, allowed inside no_grad
print(ref.bias_hh)                                     # all zeros (still a Parameter)

# %%
import torch.nn as nn

# %%
game.need("q8_biasrule")

TOL = 1e-5          # your stated tolerance, e.g. 1e-5

def copy_weights_to_reference(mine, ref):
    """
    PURPOSE : make a torch.nn.LSTMCell compute exactly the same function as your MyLSTMCell.
    INPUT   : mine (MyLSTMCell) | ref (torch.nn.LSTMCell with the same I and H)
    OUTPUT  : nothing; modify ref's parameters in place (inside torch.no_grad())
    RULES   : layouts are transposed; gate order is i,f,g,o in both; bias_ih + bias_hh must sum to your b
    """
    with torch.no_grad():
      ref.weight_ih.copy_(mine.W_x.T)
      ref.weight_hh.copy_(mine.W_h.T)
      ref.bias_hh.copy_(mine.b)
      ref.bias_ih.zero_()


if TOL is None:
    print("(set TOL first, e.g. 1e-5)")
game.test("q9_parity", _t3_parity)

# %% [markdown]
# ## Step 3 — One gap run
#
# You now have a **correct** cell (parity). Next: does it *learn* the copy task? The next cell gives you a ready model and training loop for that (`CopyLSTM`, `train_lstm`). They wrap **your** cell, so a bug in your cell would show up here too.
#
# `CopyLSTM` is the LSTM counterpart of yesterday's `CopyRNN`: one-hot input → your cell → a linear head with 8 class scores at every position. `train_lstm` is yesterday's training loop with the model swapped.

# %%
game.need("q9_parity")

class CopyLSTM(torch.nn.Module):
    def __init__(self, hidden, seed=0):
        super().__init__()
        self.H = hidden
        self.cell = MyLSTMCell(NTOK, hidden, seed=seed)                 # YOUR cell
        g = torch.Generator().manual_seed(seed + 100); k = 1.0 / math.sqrt(hidden)
        self.W_hy = torch.nn.Parameter((torch.rand(hidden, NS, generator=g) * 2 - 1) * k)
        self.b_y = torch.nn.Parameter((torch.rand(NS, generator=g) * 2 - 1) * k)

    def forward(self, x_ids, retain=False):
        # x_ids (B, L) long -> logits (B, L, 8), hs: list of L hidden states, cs: list of L cell states
        B, L = x_ids.shape
        x = torch.nn.functional.one_hot(x_ids, NTOK).float()            # (B, L, NTOK)
        h = torch.zeros(B, self.H); c = torch.zeros(B, self.H)          # reset per sequence; nothing is ever detached
        hs, cs = [], []
        for t in range(L):
            h, c = self.cell(x[:, t], (h, c))
            if retain:
                h.retain_grad(); c.retain_grad()
            hs.append(h); cs.append(c)
        logits = torch.stack(hs, 1) @ self.W_hy + self.b_y
        return logits, hs, cs

def train_lstm(G, content_train, content_val, plan, seed):
    model = CopyLSTM(plan["hidden"], seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=plan["lr"])
    rng = torch.Generator().manual_seed(seed + 1)
    t0 = time.time(); updates = 0; stopped_by = "updates"; loss_hist = []
    while updates < plan["max_updates"]:
        if time.time() - t0 >= plan["time_cap_s"]:
            stopped_by = "time"; break
        idx = torch.randint(0, content_train.shape[0], (plan["batch"],), generator=rng)
        content = content_train[idx]
        logits, _, _ = model.forward(encode_batch(content, G))
        loss = masked_ce(logits, content)                               # final M slots only, same mask as Day 17
        opt.zero_grad(); loss.backward()
        grads = clip_by_global_norm([p.grad for p in model.parameters()], plan["clip"])
        for p, g in zip(model.parameters(), grads):
            p.grad = g
        opt.step(); updates += 1; loss_hist.append(loss.item())
    elapsed = time.time() - t0
    with torch.no_grad():
        lv, _, _ = model.forward(encode_batch(content_val, G)); v_tok, v_ex = scores(lv, content_val)
        sub = content_train[:1024]
        lt, _, _ = model.forward(encode_batch(sub, G)); t_tok, t_ex = scores(lt, sub)
    return {"G": G, "model": model, "updates": updates, "elapsed_s": elapsed, "stopped_by": stopped_by, "loss_hist": loss_hist,
            "val_token_acc": float(v_tok), "val_exact_acc": float(v_ex), "train_token_acc": float(t_tok), "train_exact_acc": float(t_ex)}

print("CopyLSTM and train_lstm ready.")

# %% [markdown]
# ### Tiny short-gap fit
#
# Same smoke test as yesterday: 16 short-gap sequences (G=2), train and evaluate on the same 16. It validates your *cell inside the full pipeline*. It does **not** measure recall of new sequences.
#
# If it learns, great. If it truly doesn't after honest debugging, the day sheet says: **log it as an open bug**, don't hide it and don't treat it as a comparison. That is a valid result.

# %% [markdown]
# ### 🎯 QUEST 10 — Tiny short-gap fit
#
# **🤔 Why we need this**
#
# A cheap check (seconds) before spending your 2 run tokens. If your cell passes parity but cannot even memorize 16 sequences, something is off in the pipeline around it.
#
# **🧩 What it does, in plain words**
#
# Run the cell. Pass if token accuracy ≥ 0.9, **or** if you describe an open bug honestly in `TINY_OPEN_BUG` (30+ characters).
#
# **🧭 How to think about it**
#
# If it fails: more updates, higher `lr` or larger `hidden` first. Then re-check yesterday's pieces (mask, scores) with the Quest 1 check.
#
# **⚠️ Traps**
#
# Don't mistake this for an experiment, and don't skip logging if it fails.

# %%
game.need("q9_parity")
TINY_PLAN3 = dict(hidden=64, lr=1e-2, batch=16, max_updates=400, time_cap_s=60, clip=1.0)
tiny = content_train[:16]
res_tiny3 = train_lstm(2, tiny, tiny, TINY_PLAN3, seed=0)        # train == eval on purpose: memorization check
print(f"tiny LSTM fit: {res_tiny3['updates']} updates, {res_tiny3['elapsed_s']:.1f}s, token acc {res_tiny3['val_token_acc']:.3f}, exact {res_tiny3['val_exact_acc']:.3f}")
TINY_OPEN_BUG = ""        # ONLY if it did not learn after honest debugging: describe the open bug here (30+ characters)
game.test("q10_tiny", lambda: _t3_tiny(res_tiny3))

# %% [markdown]
# ### Choose your gap — *before* you see any LSTM number
#
# The rule from the day sheet: **a gap that troubled the RNN** (under your own Day 17 `solved_if` rule); **if none did, the largest tested gap**. You write the choice and the reason down now. After this, no LSTM run exists yet, and the gap can never change.

# %% [markdown]
# ### 🎯 QUEST 11 — Commit your gap
#
# **🤔 Why we need this**
#
# If you pick the gap after seeing LSTM numbers, you could pick the one where the LSTM looks best. Committing first removes that temptation and makes the result honest.
#
# **🧩 What it does, in plain words**
#
# Set `GAP_CHOICE` (an int) and `GAP_REASON` (one sentence). The checker applies the rule to **your own** Day 17 table:
# - some gaps missed your rule → you must pick one of **those**,
# - no gap missed it → you must pick the **largest** tested gap.
#
# **🧭 How to think about it**
#
# Look at the Day 17 table printed earlier. Which gaps fell below your `solved_if` threshold?
#
# **⚠️ Traps**
#
# The checker also confirms no LSTM run exists yet. Order matters: this quest comes before the run.

# %%
game.need("q10_tiny")
GAP_CHOICE = 20      # e.g. 20   (an int from yesterday's tested gaps)
GAP_REASON = "20 because yesterday the 30 got an exect of 0 so we are being bit good and using an 20 one that looks good to me "        # one sentence: why this gap, referring to your Day 17 numbers
game.test("q11_gap", _t3_gap)

# %% [markdown]
# ### Pre-register the plan, and make your prediction
#
# You write **now** (before any LSTM run) the budget, the settings, the one fix you'd allow, and a **prediction**.
#
# **The Oracle 🔮:** predict how the LSTM's validation exact-match at this gap will compare with yesterday's RNN: `"better"`, `"similar"` (within ±0.02), `"worse"`, or `"unclear"`, plus a confidence 1–5. After the run, the notebook reveals whether you called it. A correct call earns a badge. It never earns a conclusion.

# %% [markdown]
# ### 🎯 QUEST 12 — Pre-register + make your prediction
#
# **🤔 Why we need this**
#
# Same reason as Day 17's plan: decisions made after seeing results are not decisions. Plus: predicting first trains your intuition, and the reveal shows how often intuition is wrong.
#
# **🧩 What it does, in plain words**
#
# Fill every field in `LSTM_PLAN`:
#
# | Field | Meaning | Suggestion |
# |---|---|---|
# | `gap` | must equal `GAP_CHOICE` | your committed gap |
# | `max_updates` | update cap | **yesterday's update count at that gap** keeps the budget matched; if you choose differently, the report must say so |
# | `time_cap_s` | wall-clock cap in seconds | e.g. `600` |
# | `hidden`, `lr`, `batch`, `clip` | settings | e.g. `64`, `3e-3`, `128`, `1.0` (note: width is *not* a fair match to the RNN; Quest 17) |
# | `seed` | recorded seed | e.g. `0` |
# | `fix_policy` | the ONE fix you'd allow, or `"none"` | e.g. `"lr x0.3 if the loss diverges"` |
# | `prediction` | `"better"`, `"similar"`, `"worse"` or `"unclear"` | your honest guess |
# | `confidence` | 1 to 5 | how sure you are |
#
# **🧭 How to think about it**
#
# Write the plan as if a stranger will check it against what you did. Because they will (the notebook).
#
# **⚠️ Traps**
#
# Once any run exists, the plan is locked. Don't set a budget you'd regret.

# %%
game.need("q11_gap")
LSTM_PLAN = {
    "gap": GAP_CHOICE, "max_updates": 500, "time_cap_s": 600,
    "hidden": 64, "lr": 3e-3, "batch": 128, "clip": 1.0, "seed": 0,
    "fix_policy": 'none',      # the ONE fix you'd allow, or "none"
    "prediction": "better",      # "better" / "similar" / "worse" / "unclear"  (LSTM vs yesterday's RNN val exact-match at this gap)
    "confidence": 4,      # 1..5
}
game.test("q12_plan", _t3_plan)

# %% [markdown]
# ### The run ❤️❤️
#
# You have **2 run tokens**: one **main run**, and at most one **diagnosed fix**.
#
# - A fix run needs a written **diagnosis** (what went wrong, why this change) and may only change `lr`, `clip`, `batch` or `hidden`. The gap and the update/time budget never change.
# - A fix is for something that looks like a **bug or divergence** (NaN, loss exploding, no learning at all), not for "the number wasn't good enough".
#
# Run records and the trained model are saved, so a Colab disconnect doesn't cost you your tokens.

# %%
game.need("q12_plan")
_CKPT_DIR = "/content" if os.path.isdir("/content") else "."
LSTM_RUNS = []
_ALLOWED_FIX_KEYS = {"lr", "clip", "batch", "hidden"}

def restore_runs():
    if LSTM_RUNS or not game.s.get("runs"):
        return
    for k, rec in enumerate(game.s["runs"]):
        try:
            m = CopyLSTM(rec["hidden"], seed=rec["seed"]); m.load_state_dict(torch.load(rec["path"]))
            r2 = dict(rec); r2["model"] = m; LSTM_RUNS.append(r2)
        except Exception as e:
            print("could not restore run", k, "->", e)

def run_lstm(plan, diagnosis=None, changes=None):
    game.need("q12_plan")
    restore_runs()
    n = len(LSTM_RUNS)
    if n >= 2 or game.s.get("lives", 0) <= 0:
        print("💔 No run tokens left. The budget was 1 main run + at most 1 diagnosed fix."); return None
    changes = dict(changes or {})
    if n == 1:
        assert diagnosis and len(diagnosis.strip()) >= 20, "A fix run needs a written diagnosis (20+ characters): what went wrong, and why this one change?"
        assert changes and set(changes) <= _ALLOWED_FIX_KEYS, f"A fix may only change {sorted(_ALLOWED_FIX_KEYS)}; the gap and the budget are fixed."
    p = dict(plan); p.update(changes)
    game.s.setdefault("first_run_time", time.time()); game.s["lstm_started"] = True; game._save()
    game.spend_life()
    res = train_lstm(p["gap"], content_train, content_val, p, seed=p["seed"])
    path = f"{_CKPT_DIR}/lstm_run{n}.pt"
    try: torch.save(res["model"].state_dict(), path)
    except Exception: path = None
    res.update(label="main" if n == 0 else "fix", diagnosis=diagnosis, changes=changes, hidden=p["hidden"], seed=p["seed"], path=path,
               params=sum(q.numel() for q in res["model"].parameters()))
    LSTM_RUNS.append(res)
    game.s["runs"].append({k: v for k, v in res.items() if k not in ("model", "loss_hist")}); game._save()
    print(f"[{res['label']}] G={res['G']} | updates={res['updates']} | {res['elapsed_s']:.0f}s ({res['stopped_by']}) | "
          f"val token={res['val_token_acc']:.3f} | val exact={res['val_exact_acc']:.4f} | params={res['params']}")
    game.board()
    return res
print("run_lstm ready. Tokens left:", game.s.get("lives"))

# %% [markdown]
# ### 🎯 QUEST 13 — The run (2 tokens)
#
# **🤔 Why we need this**
#
# This is the experiment itself: one LSTM, one gap, one planned budget. Everything before made it trustworthy.
#
# **🧩 What it does, in plain words**
#
# Run the next cell. It does the **main run** (spends token 1), reveals your Oracle call, and records parameter count and wall time.
#
# **🧭 How to think about it**
#
# While it runs, don't think about what to say. After it, look at the number *and* at the loss curve. A diverged or flat loss means a bug-like problem (a fix may be justified). A modest-but-sensible result means 'report it'.
#
# **⚠️ Traps**
#
# Re-running this cell will not spend another token: it only runs when no run exists yet.

# %%
game.need("q12_plan")
restore_runs()
if not LSTM_RUNS:
    run_lstm(LSTM_PLAN)
if LSTM_RUNS:
    oracle_reveal()
    print("loss: first 3 =", [round(v, 3) for v in LSTM_RUNS[0]["loss_hist"][:3]], "| last 3 =", [round(v, 3) for v in LSTM_RUNS[0]["loss_hist"][-3:]])
game.test("q13_run", _t3_run)

# %% [markdown]
# #### Optional: ONE diagnosed fix (uses your second token)
#
# Use this **only** if the main run shows a bug-like problem (NaN, divergence, no learning at all). Fill in the diagnosis and the single change, then run. If you don't need it, **skip this cell**; an unspent token is a Frugal badge.

# %%
# game.need("q13_run")
# run_lstm(LSTM_PLAN,
#          diagnosis="Loss diverged to NaN after update 40, so the learning rate is too high for this cell.",
#          changes={"lr": 1e-3})
print("fix cell skipped (uncomment the lines above only if you need it)")

# %% [markdown]
# ## Step 4 — Gradient paths: hidden vs cell 📉
#
# On Day 17 you measured $\lVert \partial L/\partial h_t \rVert$ at every step. The LSTM has **two** states, so there are two curves:
#
# - **hidden-state gradient** $\partial L/\partial h_t$: like yesterday's.
# - **cell-state gradient** $\partial L/\partial c_t$: the one that travels along the **additive memory path**.
#
# Same loss spot as yesterday (final M slots only) and the same indexing (x-axis = steps back from the last step). You'll write both down.

# %% [markdown]
# ### 🎯 QUEST 14 — Two gradient paths
#
# **🤔 Why we need this**
#
# The LSTM's whole claim is about the *cell path*. To look at it honestly you must measure it. And the day sheet wants the loss spot and indexing **written down**, so nobody can later say 'you measured a different thing'.
#
# **🧩 What it does, in plain words**
#
# `grad_norms_hc(model, x_ids, content)` returns **two lists**, each with one number per time step:
#
# - `h_norms[t]` = norm of ∂L/∂h_t
# - `c_norms[t]` = norm of ∂L/∂c_t
#
# It's yesterday's X-ray, but `CopyLSTM.forward(x, retain=True)` returns **logits, hs, cs** and keeps gradients for both lists.
#
# Also fill `GRAD_NOTES`: one sentence for `loss_spot` (where the loss sits) and one for `indexing` (what the x-axis means).
#
# **Example notes (adapt to your words):**
# - `loss_spot`: "Cross-entropy on the final M=5 recall slots only, as on Day 17."
# - `indexing`: "x = steps back from the last step, so 0 is the last recall slot."
#
#
# **🧭 How to think about it**
#
# 1. `model.zero_grad()`.
# 2. `logits, hs, cs = model.forward(x_ids, retain=True)`.
# 3. `loss = masked_ce(logits, content)`; `loss.backward()`.
# 4. Two list comprehensions: norms of `h.grad` and of `c.grad`.
# 5. `return h_norms, c_norms`.
#
# **⚠️ Traps**
#
# - Forgetting `retain=True` → `h.grad` is `None`.
# - Returning only one list. The test wants the pair.

# %% [markdown]
# **🧰 Toolbox: the same `retain_grad` trick, now on two tensors**

# %%
w = torch.tensor([2.0], requires_grad=True)
h = w * 3;  c = w * 5
h.retain_grad(); c.retain_grad()
loss = (h ** 2).sum() + (c ** 2).sum()      # h=6, c=10
loss.backward()
print(h.grad, c.grad)                       # tensor([12.]) tensor([20.])   (2h and 2c)
print(h.grad.norm().item(), c.grad.norm().item())   # 12.0 20.0

# %%
game.need("q13_run")

GRAD_NOTES = {"loss_spot": "Cross-entropy on the final M=5 recall slots only so we are messauring what we should be, as on Day 17.", "indexing": "x = steps back from the last step, so x=0 is the last recall slot."}      # write both sentences

def grad_norms_hc(model, x_ids, content):
    """
    PURPOSE : measure how big dLoss/dh_t AND dLoss/dc_t are at every time step.
    INPUT   : model (CopyLSTM) | x_ids (1, L) | content (1, 5)
    OUTPUT  : (h_norms, c_norms): two lists of L floats
    STEPS   : zero_grad -> forward(retain=True) -> masked_ce -> backward -> collect norms of h.grad and c.grad
    """
    model.zero_grad()
    logits , hs , cs = model.forward(x_ids, retain = True)
    loss = masked_ce(logits , content)
    loss.backward()

    h_norms = [h.grad.norm().item() for h in hs]
    c_norms = [c.grad.norm().item() for c in cs]

    return (h_norms, c_norms)

# 👀 expected: 15 and 15
try:
    _m = CopyLSTM(16, seed=1); _c = torch.randint(0, NS, (1, M))
    _h, _cc = grad_norms_hc(_m, encode_batch(_c, 4), _c); print(len(_h), len(_cc))
except NotImplementedError:
    print("(write the function first)")
game.test("q14_gradhc", _t3_gradhc)

# %% [markdown]
# ### The plots (given)
#
# Left: the **trained** LSTM. Right: the **untrained** (initialization) LSTM. In each, both curves are for one **fixed diagnostic sequence** (the first validation sequence). If yesterday's results file loaded, yesterday's **RNN hidden-state curve** is overlaid so you can compare on the same sequence. Log scale; x-axis = steps back from the last step.

# %%
game.need("q14_gradhc")
restore_runs()
run = LSTM_RUNS[-1]; G = run["G"]
cd = content_val[:1]; xd = encode_batch(cd, G)
hn, cn = grad_norms_hc(run["model"], xd, cd)
hn0, cn0 = grad_norms_hc(CopyLSTM(run["hidden"], seed=run["seed"]), xd, cd)
rnn_curve = YESTERDAY.get(G, {}).get("grad_norms_trained")

fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for a, (h_, c_, title) in zip(ax, [(hn, cn, "trained LSTM"), (hn0, cn0, "LSTM at initialization")]):
    a.semilogy(range(len(h_)), h_[::-1], label="hidden-state grad  ∂L/∂h")
    a.semilogy(range(len(c_)), c_[::-1], label="cell-state grad  ∂L/∂c")
    if rnn_curve is not None and a is ax[0]:
        a.semilogy(range(len(rnn_curve)), rnn_curve[::-1], "k--", alpha=.6, label="yesterday's RNN hidden grad")
    a.set_title(f"{title} (G={G})"); a.set_xlabel("steps back from the last step"); a.grid(alpha=.3)
ax[0].set_ylabel("gradient norm"); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
print("loss spot :", GRAD_NOTES["loss_spot"]); print("indexing  :", GRAD_NOTES["indexing"])
game.flag("gradplots")


# %% [markdown]
# ### 🎯 QUEST 15 — Read the two curves
#
# **🤔 Why we need this**
#
# You'll be tempted to read a lot into the plot. This quest practises separating *what a picture suggests* from *what it proves*, the same skill as Day 17's Quest 14.
#
# **🧩 What it does, in plain words**
#
# Imagine your plot shows the **cell-state** curve decaying more slowly toward the early steps than the **hidden-state** curve. What can you responsibly say?
#
# **🧭 How to think about it**
#
# For each option ask: does it say *suggests* or *proves*? Does it admit this is one run on one sequence?
#
# **⚠️ Traps**
#
# 'Proves', 'solved' and 'immune' are overclaims. The additive state update helps memory; it does not promise immunity from vanishing.

# %% [markdown]
# **The question:** On your plot, the cell-state gradient decays more slowly than the hidden-state gradient. What can you responsibly say?
#
# - **a)** It's consistent with the additive cell path carrying signal better in this run, but it's one run on one sequence: it doesn't prove better performance or immunity from vanishing
# - **b)** It proves the LSTM solves the vanishing-gradient problem
# - **c)** It shows the LSTM beats the RNN at this gap
# - **d)** It means the parity check must have failed

# %%
## an mistake by the claude to be fixed openly
def _h(key, ans):
    return hashlib.sha256(f"rnnquest:{key}:{ans}".encode()).hexdigest()[:10]


# %%
game.need("q14_gradhc")
ANSWER = "a"
game.mcq("q15_readplot", ANSWER)

# %% [markdown]
# ## Step 5 — Parameter counts, wall time, and the fairness trap

# %% [markdown]
# ### 🎯 QUEST 16 — Count the parameters
#
# **🤔 Why we need this**
#
# 'No equal-hidden-width = matched claim.' To say anything about fairness, you have to know how many parameters each model really has. Counting them is the first step.
#
# **🧩 What it does, in plain words**
#
# `count_params(model)` returns the total number of trainable numbers in a model (an `int`).
#
# **Worked example:** `nn.Linear(3, 2)` has a weight matrix `3×2` = 6 numbers and a bias of 2 numbers → **8**.
#
# For your `CopyLSTM(16)`: `W_x` 10×64 = 640, `W_h` 16×64 = 1024, `b` 64, head `W_hy` 16×8 = 128, `b_y` 8 → **1864**.
#
# **🧭 How to think about it**
#
# Loop over `model.parameters()`; each parameter has `.numel()`: its number of elements. Add them up.
#
# **⚠️ Traps**
#
# Reference `nn.LSTMCell` has 4H more parameters than yours (two biases). Say which you counted.

# %% [markdown]
# **🧰 Toolbox**

# %%
lin = torch.nn.Linear(3, 2)
print([p.shape for p in lin.parameters()])           # [torch.Size([2, 3]), torch.Size([2])]
print([p.numel() for p in lin.parameters()])         # [6, 2]
print(sum(p.numel() for p in lin.parameters()))      # 8

# %%
game.need("q14_gradhc")

def count_params(model):
    """
    PURPOSE : total number of trainable parameters in a model.
    INPUT   : model with .parameters()
    OUTPUT  : int
    EXAMPLE : count_params(torch.nn.Linear(3, 2)) -> 8
    """
    with torch.no_grad():
      total = sum([p.numel() for p in model.parameters()])
    return total

# 👀 expected: 8, then 1864
try:
    print(count_params(torch.nn.Linear(3, 2)), count_params(CopyLSTM(16, seed=0)))
except NotImplementedError:
    print("(write the function first)")
game.test("q16_params", _t3_params)

# %%
game.need("q16_params")
rnn_p = 10 * RNN_HIDDEN + RNN_HIDDEN ** 2 + RNN_HIDDEN + RNN_HIDDEN * NS + NS
last = LSTM_RUNS[-1]
print(f"RNN  (hidden={RNN_HIDDEN}): {rnn_p:>7} parameters")
print(f"LSTM (hidden={last['hidden']}): {count_params(last['model']):>7} parameters   -> {count_params(last['model'])/rnn_p:.2f}x the RNN")
print(f"LSTM wall time: {last['elapsed_s']:.1f}s for {last['updates']} updates ({last['stopped_by']})")
print("budget matched to RNN's update count?", game.s.get("budget_matched"))

# %% [markdown]
# ### 🎯 QUEST 17 — Is equal width a fair match?
#
# **🤔 Why we need this**
#
# A very common mistake: 'both have hidden size 128, so the comparison is fair'. Quest 16's numbers show why that is wrong.
#
# **🧩 What it does, in plain words**
#
# At the same hidden width, an LSTM's recurrent weights are **four times** bigger (four gate blocks instead of one). So the LSTM has far more parameters and does more computation per step.
#
# **🧭 How to think about it**
#
# Look at the printed ratio above. What does it say about calling these two 'matched'?
#
# **⚠️ Traps**
#
# 'Same updates' is *also* not the whole story: parameters and wall time differ. Report all of them and don't claim a match.

# %% [markdown]
# **The question:** The RNN and the LSTM both use hidden size 128. Is that a matched comparison?
#
# - **a)** Yes: same width means same capacity
# - **b)** No: at equal width the LSTM has about 4× the recurrent parameters, so report parameter counts and wall time and don't call it matched
# - **c)** Yes, as long as they ran the same number of updates
# - **d)** No, because the LSTM has more layers

# %%
game.need("q16_params")
ANSWER = "b"
game.mcq("q17_matched", ANSWER)

# %% [markdown]
# ## 📜 The 1997 paper pass (60–90 minutes)
#
# Do a focused pass over the **sections of the original paper you selected**. You are looking for the **idea**, not mastering every equation.
#
# **What to look for**
# - The **constant error carousel**: the self-connected unit that lets error flow back without being multiplied by a shrinking factor each step.
# - The **gates** around it: how the original paper controls what enters and leaves the memory.
# - Their **notation**: it differs from the modern cell you just built.
#
# **What to write down:** a list of notation you **couldn't resolve**. Full mastery is *not* the gate; an honest list is.
#
# **One fact to know about your code:** it is a **modern** LSTM. One of its parts did not exist in the 1997 paper.

# %% [markdown]
# ### 🎯 QUEST 18 — The 1997 paper pass
#
# **🤔 Why we need this**
#
# The day sheet asks you to know that your code is modern. It's part of describing your own implementation accurately.
#
# **🧩 What it does, in plain words**
#
# Which part of **your** cell was added after the 1997 paper? Also set `PAPER_LOG` to a list of notation you couldn't resolve (use `[]` only if there honestly was none).
#
# **🧭 How to think about it**
#
# Your cell has: input gate, forget gate, output gate, and an additive cell-state path. Which of those four ideas came later?
#
# **⚠️ Traps**
#
# The additive path itself *is* the 1997 idea (the carousel).

# %% [markdown]
# **The question:** Which part of your cell was **not** in the original 1997 LSTM paper?
#
# - **a)** The forget gate
# - **b)** The input gate
# - **c)** The output gate
# - **d)** The additive cell-state path (the constant error carousel)

# %%
game.need("q17_matched")
ANSWER = "a"
PAPER_LOG = []          # e.g. ["the exact form of the gating equations in section X", "the symbol used for ..."]  ([] only if honestly none)
game.test("q18_paper", lambda: _t3_paper(ANSWER, PAPER_LOG))

# %% [markdown]
# ## 🐉 FINAL BOSS — The two-part honest paragraph
#
# The day's last rule: **keep implementation evidence separate from performance reading.** So the report has **two separate paragraphs**, and the checker enforces the separation.
#
# **Part 1: `checks_paragraph`: what the CHECKS prove (implementation only).**
# Must state your **tolerance** and cite a number. Must contain **no performance words** (*accuracy, exact-match, better, worse, wins…*). It says things like: the cell matches the reference within TOL for h, c, input grads and param grads; the tiny fit status; the gradient indexing.
#
# **Part 2: `comparison_paragraph`: what the COMPARISON suggests.**
# Must say it is **one run / one seed**, be **hedged** (*suggests, consistent with, may*), cite a real number, mention the budget/parameter caveat, and contain **no winner or overclaiming words** (*wins, beats, outperform, proves, solves, immune, always, never…*).
#
# **The other fields** (checked against your own records, so they can't be invented):
#
# | Field | Meaning |
# |---|---|
# | `parity_tol` / `parity_passed` | your `TOL` and `True` |
# | `tiny_fit_status` | `"learned"` or `"open_bug"` |
# | `gap` | your committed gap |
# | `runs_used` | how many runs you really did (1 or 2) |
# | `budget_matched_to_rnn` | did your planned `max_updates` equal yesterday's update count at that gap? |
# | `param_counts` | `{"rnn": ..., "lstm": ...}` from Quest 16 |
# | `wall_time_s` | the final run's training time (within about 5%) |
# | `claims_winner` | `False` |
#
# *Example shape with made-up numbers (NOT yours):*
# > **checks:** "My cell matches nn.LSTMCell within tolerance 1e-05 for h, c, input gradients and parameter gradients; the tiny short-gap fit learned; gradient norms are indexed as steps back from the last recall slot."
# > **comparison:** "In one run (one seed) at G=NN, the LSTM's validation exact-match was 0.xx versus 0.xx for the RNN; this suggests, but does not establish, a difference, since the LSTM has about 3.8x the parameters and a different wall time."

# %%
game.need("q18_paper")
print("TOL:", TOL, "| gap:", GAP_CHOICE, "| runs used:", len(LSTM_RUNS), "| tiny status:", game.s.get("tiny_status"))
print("budget matched to RNN:", game.s.get("budget_matched"), "| LSTM wall time:", round(LSTM_RUNS[-1]["elapsed_s"], 1), "s")

REPORT = {
    "parity_tol": TOL, "parity_passed": True, "tiny_fit_status": "learned",
    "gap": GAP_CHOICE, "runs_used": 1, "budget_matched_to_rnn": True,
    "param_counts":  {"rnn": 18824, "lstm": 19720},            # {"rnn": ..., "lstm": ...}
    "wall_time_s": 14.8, "claims_winner": False,
    "checks_paragraph": "My cell matches nn.LSTMCell within tolerance 1e-05 for h, c, input gradients and parameter gradients the tiny short-gap fit was succesfull we get model to fit on the data and the grad norms are indexed as steps back from the last recall slot ",
    "comparison_paragraph": "In onr run (fixed seed or one seed) at G = 20 the LSTM valdiation exact is 0.0000 vs 0.0020 of RNN: this suggest, but not establish a differnce because the LSTM is an biger network and it might reuqire more traingin ",
}
game.test("boss", _t3_report)

# %% [markdown]
# ## 🏆 Handoff — evidence checklist, self-test, certificate
#
# The day's "final result checklist", ticked automatically, plus a re-run of your own function checks.

# %%
game.need("boss")
selftest()
print()
evidence()
print()
PLAYER_NAME = "Hariom Lohar"
game.certificate(PLAYER_NAME, "built an LSTM from raw ops, proved it against the reference, and reported it honestly")

# %% [markdown]
# ## ⭐ Side quests (optional, after the boss)

# %% [markdown]
# ### ⭐ The Saboteur: a code-review puzzle
#
# Someone "improved" your cell and broke it. Below is the saboteur's `forward`. The parity golem is run against it (using **your** weight-copy function). Read the code, compare it with what you built, and find the bug.

# %%
game.need("boss")

class SabotagedCell(MyLSTMCell):
    def forward(self, x, state):
        h, c = state
        z = x @ self.W_x + h @ self.W_h + self.b                      # line 1
        i, f, g, o = z.chunk(4, dim=-1)                                # line 2
        i, f, o = torch.sigmoid(i), torch.tanh(f), torch.sigmoid(o)    # line 3
        g = torch.tanh(g)                                              # line 4
        c_new = f * c + i * g                                          # line 5
        h_new = o * torch.tanh(c_new)                                  # line 6
        return h_new, c_new

_ref = torch.nn.LSTMCell(4, 5); _bad = SabotagedCell(4, 5, seed=3)
copy_weights_to_reference(_bad, _ref)
_golem(_parity_compute(_bad, _ref), TOL)

# %% [markdown]
# **The question:** Which line is the bug?
#
# - **a)** Line 2: the chunk order is wrong
# - **b)** Line 3: one gate uses `tanh` where it should use `sigmoid`
# - **c)** Line 5: the cell update is wrong
# - **d)** Line 6: `h_new` should use the old cell state

# %%
game.need("boss")
ANSWER = "?"
game.mcq("s1_saboteur", ANSWER)

# %% [markdown]
# ### ⭐ Find the param-matched width
#
# If you wanted an LSTM with **about the same number of parameters** as a given target, what hidden size would that be? Write `matched_hidden(target_params)`.
#
# For `CopyLSTM`: `lstm_params(H) = 4·(NTOK·H + H·H + H) + H·NS + NS`. Try every `H` from 1 to 512 and return the one with the smallest `|lstm_params(H) − target|`.
#
# *(Just a calculation: no training. A param-matched run would be a separate, declared experiment, not part of today's comparison.)*

# %%
game.need("boss")

def matched_hidden(target_params):
    """
    PURPOSE : the LSTM hidden size whose CopyLSTM parameter count is closest to target_params.
    INPUT   : target_params (int)
    OUTPUT  : int H in 1..512
    EXAMPLE : matched_hidden(18824) -> 62   (that is about the size of a hidden=128 RNN)
    """
    raise NotImplementedError

try:
    print(matched_hidden(18824))                     # expected: 62
except NotImplementedError:
    print("(write the function first)")
game.test("s2_matchedH", _t3_s2)

# %% [markdown]
# ### ⭐ The carousel gain
#
# On the direct cell path, `c_t = f ⊙ c_{t-1} + (stuff not depending on c_{t-1})`, so the gradient passing from `c_t` back to `c_{t-1}` along that path is multiplied by **just `f`**. Over `k` steps, the gain is the **product of the forget values**.
#
# Write `carousel_gain(forgets)` returning that product (an empty list gives 1.0).
#
# **Worked examples:** `[1,1,1]` → 1.0 (a perfect carousel). `[0.5,0.5,0.5]` → 0.125. `[0.9]*10` → 0.3487.
#
# Compare with the RNN, where each step multiplies by `tanh'(a)·W` (Quest 2: 0.42 at a=1; ten such steps give ≈ 0.0002). **But remember:** if the forget gate sits at 0.5, memory still fades. The additive path *can* preserve memory. It doesn't *promise* to.

# %%
game.need("boss")

def carousel_gain(forgets):
    """
    PURPOSE : gain of the direct cell-state path over k steps = product of the forget-gate values.
    INPUT   : forgets = list of numbers in (0,1)
    OUTPUT  : float
    EXAMPLE : [0.9]*10 -> 0.3487 ; [0.5,0.5,0.5] -> 0.125 ; [] -> 1.0
    """
    raise NotImplementedError

try:
    print(carousel_gain([0.9] * 10), carousel_gain([0.5, 0.5, 0.5]))     # expected: 0.3487 0.125
except NotImplementedError:
    print("(write the function first)")
game.test("s3_carousel", _t3_s3)

# %% [markdown]
# ## Post-game: what you can now say, and what you can't
#
# **You can say** (from checks): *my cell matches the reference within TOL for h, c, input and parameter gradients; the tiny fit learned (or is logged as an open bug); the gradient plots use this loss spot and indexing.*
#
# **You may suggest** (from one run): *at this gap, in one run, the LSTM's number was X versus the RNN's Y, with a different parameter count and wall time.*
#
# **You may not say:** that the LSTM "wins", "solves vanishing gradients", or that equal width means a fair match.
#
# ## What's next
#
# Keep your `LSTM_RUNS` result, your parameter counts and your two plots. They are your handoff evidence for the next day (GRU and the three-model comparison). Because you committed the gap and the budget first, that comparison will have something solid to stand on.
