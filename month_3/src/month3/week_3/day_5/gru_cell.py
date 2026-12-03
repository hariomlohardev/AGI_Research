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
# # 🎮 W3 D5 (Day 20) — The GRU cell and a fair three-way comparison
#
# **What today is.** Yesterday you proved your LSTM computes the right function and read its result honestly, whatever the number was. Today you build the **third** cell, the **GRU**, and put **RNN · LSTM · GRU** side by side in **one table**.
#
# **The question is not "which wins".** One run can't answer that. The question is: **can you run a fair three-way comparison and read it honestly?**
#
# **Time (about 4.5 h):** handoff + recall (30 min) → GRU cell (1 h) → unroll → parity (45 min) → tiny fit, run, params, table (1.5 h) → three-sentence paragraph (30 min).

# %% [markdown]
# ## 🎮 GRU QUEST — how this works
#
# Same game as Days 16–18, with a few new rules. **Each section is locked until you clear the quest before it.**
#
# | Mechanic | How it works |
# |---|---|
# | 🎯 **Quests** | 16 main quests: real code graded against references, plus concept questions |
# | 🔥 **Combo** | Flawless clears chain. A fail or a hint-clear breaks the chain |
# | 💡 **Hints** | `game.hint("q6_cell")` costs 3 XP each |
# | 🗿 **Parity Golem** | Your GRU fights `nn.GRUCell` in **both directions** (mine → reference *and* reference → mine) |
# | ❤️ **One run token** | You get exactly ONE GRU run, at your Day 18 gap, with the same budget |
# | 🔮 **Oracle** | You predict the outcome before the run. The reveal compares your call with reality |
# | 🛑 **Stop rule** | If parity or the tiny fit can't be resolved after honest attempts, the notebook lets you **hand off the open bug plainly** instead of faking a pass |
# | 📜 **Scrolls** | Seven lore scrolls unlock as you clear quests |
# | 🐉 **Boss** | Three sentences, no more and no less: what the table shows, one alternative explanation, what you'd need before recommending anything |
# | ⭐ **Side quests** | A reset-position detective puzzle, a param-matched width, and a 5-question practice quiz gauntlet |
#
# ### 📖 How every quest is laid out
# **🤔 Why → 🧩 What (with a worked example) → 🧰 Toolbox you can run → 🧭 How to think → ⚠️ Traps → the code cell** (docstring + a "👀 look at your output" line).
#
# **No GPU needed.**

# %% [markdown]
# ## 🧭 BIG PICTURE — read this first (7 minutes)
#
# ### Three cells, one picture
#
# | | RNN | LSTM | GRU |
# |---|---|---|---|
# | **states carried** | `h` | `h` and `c` | `h` only |
# | **gates** | none | input, forget, output | **reset**, **update** |
# | **recurrent weight blocks (at width H)** | 1 | 4 | 3 |
# | **memory idea** | rewrite `h` every step | additive cell path | **blend**: keep part of yesterday, add part of today |
#
# ### The GRU in one equation set
#
# For input `x` and previous state `h`:
#
# $$r = \sigma(x W_{ir} + b_{ir} + h W_{hr} + b_{hr}) \qquad z = \sigma(x W_{iz} + b_{iz} + h W_{hz} + b_{hz})$$
#
# $$n = \tanh\big(x W_{in} + b_{in} + r \odot (h W_{hn} + b_{hn})\big) \qquad h_{new} = (1 - z) \odot n + z \odot h$$
#
# - **`r` (reset gate):** how much of the *old* state the candidate is allowed to look at.
# - **`z` (update gate):** the dial of the **blend**. `z ≈ 1` → keep yesterday. `z ≈ 0` → take the new candidate.
# - **`n` (candidate):** proposed new content, in (−1, 1).
# - Notice **the reset sits after the hidden matrix**, multiplying `(h W_hn + b_hn)`. That is PyTorch's convention, and the original paper's differs (Scroll 3 explains). If parity fails, **check this first**.
#
# ```
#           ┌─── z ───────────────┐
#  h_old ──►│  keep (× z)         ├──► + ──► h_new
#           └─────────────────────┘    ▲
#  candidate n (uses r on the h part) ─┘ (× (1 − z))
# ```
#
# ### Why today is mostly about fairness
#
# | Temptation | Why it's wrong | What the notebook does |
# |---|---|---|
# | "All three have hidden 64, so it's a fair match" | at equal width the three cells have **very different parameter counts** | you count real parameters and the table must say "not parameter-matched" |
# | "The GRU ran 10% faster" | your loops are *your Python code*; speed says little about architecture | the boss needs a time caveat; you never compare to fused-library time |
# | "GRU got 0.12, LSTM 0.10, so GRU wins" | one run, one seed | no winner words allowed; you must write an alternative explanation |
# | "I'll just tweak the setup so it works" | no redesign mid-day | plan must equal the handoff: same gap, same budget, same width, same policy |
# | "The parity failed, but let's carry on" | a faked pass is not allowed | **stop rule**: hand off the open bug plainly |
#
# ### The pipeline
#
# ```
# handoff: splits fingerprint, gap, budget, RNN + LSTM results ─► same setup as before           [Quest 1]
# recall: LSTM update from memory + one limitation                                              [Quests 2, 3]
# MyGRUCell ─► gru_unroll ─► parity with nn.GRUCell (both directions)                          [Quests 6, 7, 9]
# CopyGRU + train_gru (given) ─► tiny fit ─► plan ─► ONE run                                     [Quests 10–12]
# count_params ×3 ─► table + matching rule                                                       [Quests 13–15]
# three-sentence honest paragraph                                                                [Boss]
# ```
#
# ### Mini glossary
#
# | Word | Meaning here |
# |---|---|
# | **reset gate r** | gate (0..1) scaling the hidden-matrix contribution inside the candidate |
# | **update gate z** | gate (0..1) blending old state and candidate |
# | **candidate n** | proposed new content, from tanh |
# | **reset-after** | PyTorch convention: `r ⊙ (h W_hn + b_hn)` |
# | **reset-before** | original-paper convention: `(r ⊙ h) W_hn + b_hn` |
# | **parameter-matched** | models with (nearly) equal parameter counts. Equal width is *not* this |
# | **matching rule** | the sentence stating what was held equal in the comparison |
# | **stop rule** | an unresolved bug is a valid handoff; a faked pass is not |

# %%
import math, time, json, hashlib, os
import torch
import matplotlib.pyplot as plt

torch.manual_seed(0)
M, NS, BLANK, GO = 5, 8, 8, 9      # same as Days 17/18
NTOK = 10
SPLIT_SEED = 1717                  # the recorded seed from Day 17
print("constants OK:", dict(M=M, NS=NS, BLANK=BLANK, GO=GO))

# %%
#@title 🎮 Game engine — just run this cell { display-mode: "form" }
import json, os, time, hashlib, html, datetime
from IPython.display import HTML, display

def _qhash(key, ans):
    return hashlib.sha256(f"rnnquest:{key}:{ans}".encode()).hexdigest()[:10]

class QuestLocked(Exception):
    pass

class StopRuleExit(Exception):
    pass

class Game:
    ORDER = [('q1_handoff', 'Day 17/18 handoff', 'Step 0', 20, False), ('q2_lstm_recall', 'LSTM update, from memory', 'Step 0', 15, False), ('q3_limitation', 'One honest limitation', 'Step 0', 15, False), ('q4_gates', 'What does z do?', 'Step 1', 10, False), ('q5_resetpos', 'Where does the reset sit?', 'Step 1', 10, False), ('q6_cell', 'Forge the GRU cell', 'Step 1', 50, False), ('q7_unroll', 'Unroll through time', 'Step 2', 30, False), ('q8_biases', 'Why two biases?', 'Step 3', 15, False), ('q9_parity', 'Beat the Parity Golem (both ways)', 'Step 3', 50, False), ('q10_tiny', 'Tiny short-gap fit', 'Step 4', 25, False), ('q11_plan', 'Plan, matching rule, prediction', 'Step 4', 20, False), ('q12_run', 'The GRU run (1 token)', 'Step 4', 35, False), ('q13_params', 'Count three real parameter totals', 'Step 4', 30, False), ('q14_time', 'The wall-time trap', 'Step 4', 10, False), ('q15_table', 'Build the three-way table', 'Step 4', 45, False), ('boss', 'BOSS: the three-sentence honest paragraph', 'Finish', 70, False), ('s1_reset_detective', '⭐ Reset-position detective', 'Side', 25, True), ('s2_matched_width', '⭐ Find the param-matched GRU width', 'Side', 20, True), ('s3_gauntlet', '⭐ Quiz gauntlet (5 practice questions)', 'Side', 30, True)]
    BONUS, COMBO_CAP, HINT_COST = 5, 3, 3
    NAMES = ["Newcomer","Blender","Gate Smith","Parity Knight","Table Keeper","Honest Analyst","Legend"]
    FRACS = [0, .12, .28, .46, .64, .85]
    HINTS = {
 "q1_handoff": [
  "Three things to gather: the splits fingerprint, your gap and budget, and the RNN and LSTM results at that gap.",
  "If the fingerprint doesn't match, the comparison would use different data. Use yesterday's make_splits and seed."
 ],
 "q2_lstm_recall": [
  "Cell state: keep part of the old one, add part of the candidate. Hidden: filtered view of the NEW cell state.",
  "c_t = f*c_prev + i*g ; h_t = o*tanh(c_t)"
 ],
 "q3_limitation": [
  "Name a real limitation: seeds, runs, parameter counts, budget.",
  "Don't write a winner sentence. This is a limitation."
 ],
 "q4_gates": [
  "Plug z = 1 into h_new = (1-z)*n + z*h_prev.",
  "z = 1 leaves only the second term."
 ],
 "q5_resetpos": [
  "Day sheet: the reset multiplies the hidden affine output (including b_hn).",
  "r * (W_hn h + b_hn)"
 ],
 "q6_cell": [
  "Two matmuls: x @ W_x + b_x and h @ W_h + b_h. Chunk each into 3: r | z | n.",
  "r = sigmoid(xr + hr); z = sigmoid(xz + hz); n = tanh(xn + r * hn); h_new = (1 - z) * n + z * h"
 ],
 "q7_unroll": [
  "One state only (no c). Start from zeros of shape (B, cell.H).",
  "Loop over x[:, t], collect h, torch.stack(list, dim=1)."
 ],
 "q8_biases": [
  "Look at where b_hn sits in the candidate equation.",
  "It's inside r * (W_hn h + b_hn), so it can't merge with b_in."
 ],
 "q9_parity": [
  "Layouts are transposed; gate order is r|z|n in both; bias_ih <- b_x and bias_hh <- b_h (they do NOT merge).",
  "copy_from_reference is the same four copies in the other direction, with .T where needed."
 ],
 "q10_tiny": [
  "Memorizing 16 sequences at G=2 must work. Raise updates/lr/hidden first.",
  "If it truly won't learn: the STOP rule applies. Log it plainly in TINY_OPEN_BUG (30+ characters)."
 ],
 "q11_plan": [
  "Gap, update budget and hidden width must equal the handoff. No redesign mid-day.",
  "lr/batch/clip should match your LSTM's too, so the policy is the same."
 ],
 "q12_run": [
  "Run the cell. You have ONE token, so a run is a run.",
  "Record the time. Don't compare it with a fused library implementation."
 ],
 "q13_params": [
  "Add up numel() over every parameter, head included.",
  "sum(p.numel() for p in model.parameters())"
 ],
 "q14_time": [
  "Who wrote the loops being timed?",
  "Time from your own Python loops reflects your code and this machine."
 ],
 "q15_table": [
  "Order: RNN, LSTM, GRU. Use count_params on freshly built models with each stated width.",
  "Params come from shapes; times and scores come from the handoff and your GRU run."
 ],
 "boss": [
  "Three separate sentences: what the table shows, one alternative explanation, what you'd need before recommending anything.",
  "No winner words. Cite numbers in sentence 1."
 ],
 "s1_reset_detective": [
  "Compare with PyTorch's convention from Quest 5.",
  "One reset position is not 'broken math'."
 ],
 "s2_matched_width": [
  "gru_params(H) = 3*H*H + 44*H + 8 for this setup.",
  "Try every H from 1 to 512; keep the smallest |difference|."
 ],
 "s3_gauntlet": [
  "Re-read the quest cards for each topic.",
  "Each question maps to one quest from today."
 ]
}
    ANSWERS = {'q4_gates': '62d56d3584', 'q5_resetpos': 'b448e40e30', 'q8_biases': '038ebd61c4', 'q14_time': '4ee8a8ece8', 's1_reset_detective': '32f45b2e8e', 's3_gauntlet_1': 'd95ab0fead', 's3_gauntlet_2': 'a8d1ea0130', 's3_gauntlet_3': '8cf8aaa663', 's3_gauntlet_4': '2ee47c5ba0', 's3_gauntlet_5': 'bc7bf1561f'}
    LORE = {
 "q2_lstm_recall": "📜 **Scroll 1 — Recall is training.** Writing the LSTM update from memory is a stronger test than re-reading it. If you could do it cold, the idea is yours.",
 "q6_cell": "📜 **Scroll 2 — The blend.** The GRU (Cho and colleagues, 2014) merges the LSTM's two states into ONE and uses two gates. The update gate z is a dial between 'keep yesterday' (z near 1) and 'take the new candidate' (z near 0).",
 "q9_parity": "📜 **Scroll 3 — Two conventions.** The original GRU resets *before* the hidden matrix. PyTorch (and cuDNN) reset *after* it. Both are real GRUs. Matching a reference means matching its convention, and that is bookkeeping, not a flaw in your math.",
 "q11_plan": "📜 **Scroll 4 — The matching rule.** A table is only as honest as the sentence that says what was held equal. 'Same width' is a rule, not proof of fairness.",
 "q12_run": "📜 **Scroll 5 — One token.** One run, one seed. Whatever the number is, it is an observation about this run.",
 "q13_params": "📜 **Scroll 6 — Counting from shapes.** At equal width an RNN has one block of recurrent weights, a GRU three and an LSTM four. Counting numel() beats assuming.",
 "q15_table": "📜 **Scroll 7 — The table.** A table puts three numbers side by side. It cannot say why they differ. That takes more seeds and more runs.",
 "boss": "📜 **Final scroll — Three sentences.** What the table shows. One other way to read it. What you would need before recommending anything. Nothing more."
}
    START_LIVES = 1

    def __init__(self):
        self.keys = [o[0] for o in self.ORDER]
        self.info = {o[0]: (o[1], o[2], o[3], o[4]) for o in self.ORDER}
        self.main = [k for k in self.keys if not self.info[k][3]]
        base = "/content" if os.path.isdir("/content") else "."
        self.path = os.path.join(base, "rnn_quest_d5_progress.json")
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
            if k in self.s["done"] and self.s["done"][k].get("skipped"):
                icon, txt, st = "⏭️", "skipped (stop rule)", "opacity:.5"
            elif k in self.s["done"]:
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
        life_line = "❤️" * lives + "🖤" * (self.START_LIVES - lives) + f"  run token: {lives}/{self.START_LIVES} (one GRU run, one seed)"
        scrolls = sum(1 for k in self.LORE if k in self.s["done"] and not self.s["done"][k].get("skipped"))
        stop = self.s["flags"].get("blocked")
        stop_line = f"<div style='margin:6px 0;color:#b71c1c'>🛑 Stop rule active: {html.escape(str(stop))}</div>" if stop else ""
        display(HTML(
            "<div style='border:1px solid #8886;border-radius:10px;padding:12px 16px;max-width:720px'>"
            f"<div style='font-size:18px'><b>🧙 Level {idx+1}: {name}</b></div>"
            f"<div style='margin:4px 0 2px'>{lvl_line}</div>{self._bar(lvl_frac,'#7e57c2')}"
            f"<div style='margin:10px 0 2px'>Main quests cleared: {done_main}/{total}</div>{self._bar(done_main/total,'#2e7d32')}"
            f"<div style='margin:8px 0'>{combo_line}<br>{life_line}<br>📜 Scrolls collected: {scrolls}/{len(self.LORE)}</div>{stop_line}"
            f"<table style='margin-top:6px;font-size:14px;border-collapse:collapse'>{rows}</table>"
            "<div style='margin-top:8px;font-size:12px;opacity:.7'>💾 Progress auto-saves. If Colab restarts, re-run the top cells and you resume here.</div></div>"))

    # ---------- rules of the game
    def need(self, key):
        if key in self.s["done"]: return
        title = self.info[key][0]; n = self.keys.index(key) + 1
        self._banner("🔒 This section is locked", f"Clear <b>Quest {n}: {title}</b> (scroll up) to continue.", "#455a64")
        raise QuestLocked(f"Clear Quest {n} ({title}) first.")

    def stop_rule(self, why, skip_keys):
        self.s["flags"]["blocked"] = why
        n = 0
        for k in skip_keys:
            if k not in self.s["done"]:
                self.s["done"][k] = {"xp": 0, "flawless": False, "tries": 0, "hints": 0, "skipped": True, "t": time.time()}; n += 1
        self._save()
        self._banner("🛑 Stop rule triggered",
                     f"{html.escape(why)}<br>{n} quest(s) skipped. The day's rule: an unresolved bug is a valid handoff, a faked pass is not. "
                     "Go to the BOSS and report it plainly.", "#b71c1c")
        self.board()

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
        except StopRuleExit:
            return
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
        if _qhash(key, a) == self.ANSWERS[key]: self._award(key)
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

    def certificate(self, name="Player", line="built a GRU from raw ops, proved it, and compared three cells honestly"):
        self.need("boss")
        d = self.s["done"]
        real = [k for k in self.main if k in d and not d[k].get("skipped")]
        ach = ["🩸 First Blood"]
        if sum(1 for v in d.values() if v.get("flawless")) >= 3: ach.append("⚡ Flawless Trio (3+ first-try clears)")
        if sum(v.get("hints", 0) for v in d.values()) == 0: ach.append("🧠 Hint-Free Run")
        if len(real) == len(self.main) and all(d[k].get("flawless") for k in real): ach.append("💎 Perfectionist (every main quest first try, no hints)")
        if "q9_parity" in d and not d["q9_parity"].get("skipped") and self.s["flags"].get("parity_status") == "passed": ach.append("⚖️ Referee (parity both ways)")
        if self.s["flags"].get("oracle_hit"): ach.append("🔮 Oracle (your pre-run prediction matched)")
        if self.s["flags"].get("blocked"): ach.append("🛠️ Honest Debugger (handed off an unresolved bug plainly)")
        if any(k in d for k in self.keys if self.info[k][3]): ach.append("🧪 Beyond the Brief (side quest cleared)")
        if d.get("boss", {}).get("flawless"): ach.append("🧑‍🔬 Honest Scientist (report right first try)")
        ach.append("🐉 Boss Slayer")
        mins = (time.time() - self.s["t0"]) / 60
        display(HTML(
            "<div style='border:3px double #b8860b;border-radius:14px;padding:22px 26px;max-width:720px;text-align:center'>"
            "<div style='font-size:13px;letter-spacing:3px;opacity:.7'>DAY 20 · CERTIFICATE OF COMPLETION</div>"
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

def _no_builtin_recurrent(obj):
    try:
        src = textwrap.dedent(inspect.getsource(obj))
    except Exception:
        return                                  # source not available here: skip this check
    banned = {"LSTM", "LSTMCell", "GRU", "GRUCell", "RNN", "RNNCell"}
    for node in ast.walk(ast.parse(src)):
        name = node.attr if isinstance(node, ast.Attribute) else (node.id if isinstance(node, ast.Name) else None)
        assert name not in banned, f"Your cell must use raw tensor ops: found '{name}' in its code."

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

_HAND_KEYS = ("hidden", "updates", "elapsed_s", "val_token_acc", "val_exact_acc")

def _t4_handoff():
    missing = []
    for name, v in (("HANDOFF_SPLITS_HASH", HANDOFF_SPLITS_HASH), ("HANDOFF_GAP", HANDOFF_GAP), ("HANDOFF_UPDATES", HANDOFF_UPDATES)):
        if v is None: missing.append(name)
    for m in ("rnn", "lstm"):
        for k in _HAND_KEYS + (("params", "lr", "batch", "clip") if m == "lstm" else ()):
            if HANDOFF[m].get(k) is None: missing.append(f"HANDOFF['{m}']['{k}']")
    if missing:
        print("Still missing:", ", ".join(missing)); raise NotImplementedError
    _kit_check()
    assert SPLITS_HASH_NOW == HANDOFF_SPLITS_HASH, f"Your splits here ({SPLITS_HASH_NOW}) differ from your handoff fingerprint ({HANDOFF_SPLITS_HASH}). Everything today must reuse the same splits: use the same make_splits and seed as Days 17/18."
    assert HANDOFF_GAP in (5, 10, 15, 20, 30), "HANDOFF_GAP must be one of the tested gaps (5, 10, 15, 20, 30)."
    assert isinstance(HANDOFF_UPDATES, int) and HANDOFF_UPDATES > 0, "HANDOFF_UPDATES must be a positive int (your update budget, e.g. 500)."
    for m in ("rnn", "lstm"):
        assert isinstance(HANDOFF[m]["hidden"], int) and HANDOFF[m]["hidden"] > 0, f"HANDOFF['{m}']['hidden'] must be a positive int."
        for k in ("val_token_acc", "val_exact_acc"):
            assert 0 <= HANDOFF[m][k] <= 1, f"HANDOFF['{m}']['{k}'] must be in [0, 1]."
        assert HANDOFF[m]["elapsed_s"] >= 0, f"HANDOFF['{m}']['elapsed_s'] must be >= 0."

def _t4_lstm_recall():
    g = torch.Generator().manual_seed(2)
    f, i, o = [torch.sigmoid(torch.randn(3, 5, generator=g)) for _ in range(3)]
    gg = torch.tanh(torch.randn(3, 5, generator=g)); c0 = torch.randn(3, 5, generator=g)
    out = lstm_update(f, c0, i, gg, o)
    assert isinstance(out, tuple) and len(out) == 2, "Return the pair (c_t, h_t)."
    c_t, h_t = out
    assert torch.allclose(c_t, f * c0 + i * gg, atol=1e-5), "c_t should keep part of the OLD cell state and add part of the candidate: c_t = f*c_prev + i*g."
    assert torch.allclose(h_t, o * torch.tanh(f * c0 + i * gg), atol=1e-5), "h_t is a filtered view of the NEW cell state: h_t = o * tanh(c_t)."

def _t4_limitation():
    s = LIMITATION
    if not s: raise NotImplementedError
    assert isinstance(s, str) and len(s) >= 40, "Write one real sentence (at least 40 characters)."
    topics = ("seed", "one run", "single run", "parameter", "params", "budget", "width", "hidden", "updates", "learning rate", "tuning")
    assert any(t in s.lower() for t in topics), f"Name a concrete limitation (for example one of: seeds, one run, parameter counts, budget, width). None found."
    bad = [w for w in ("proves", "always", "never", "cannot", "wins", "winner", "better than", "superior") if w in s.lower()]
    assert not bad, f"This is a limitation, not a verdict: remove {bad}."

def _t4_cell():
    _no_builtin_recurrent(MyGRUCell)
    g = torch.Generator().manual_seed(1)
    for I_, H_, B_ in [(3, 4, 2), (10, 7, 5), (6, 9, 1)]:
        cell = MyGRUCell(I_, H_, seed=2)
        x = torch.randn(B_, I_, generator=g); h0 = torch.randn(B_, H_, generator=g)
        h1 = cell(x, h0)
        assert torch.is_tensor(h1) and tuple(h1.shape) == (B_, H_), f"Return ONE tensor h_new of shape (B, H) = {(B_, H_)}; the GRU has a single state."
        ref = torch.nn.GRUCell(I_, H_); _gru_copy_to_ref(cell, ref)
        hr = ref(x, h0)
        assert torch.allclose(h1, hr, atol=1e-5), f"h_new differs from the reference by {(h1 - hr).abs().max().item():.2e}. Check the reset position FIRST (it multiplies the hidden affine output, after the matrix), then gate order r|z|n and h_new = (1-z)*n + z*h."

def _gru_copy_to_ref(mine, ref):
    with torch.no_grad():
        ref.weight_ih.copy_(mine.W_x.T); ref.weight_hh.copy_(mine.W_h.T)
        ref.bias_ih.copy_(mine.b_x); ref.bias_hh.copy_(mine.b_h)

def _t4_unroll():
    for I_, H_, B_, T_ in [(3, 4, 2, 5), (5, 7, 3, 4)]:
        cell = MyGRUCell(I_, H_, seed=2)
        x = torch.randn(B_, T_, I_, generator=torch.Generator().manual_seed(8))
        hs = gru_unroll(cell, x)
        assert torch.is_tensor(hs) and tuple(hs.shape) == (B_, T_, H_), f"hs must be (B, T, H) = {(B_, T_, H_)}, got {tuple(hs.shape) if torch.is_tensor(hs) else type(hs)}. (Return ONE tensor: the GRU has no cell state.)"
        ref = torch.nn.GRUCell(I_, H_); _gru_copy_to_ref(cell, ref)
        h = torch.zeros(B_, H_); hb = []
        for t in range(T_):
            h = ref(x[:, t], h); hb.append(h)
        assert torch.allclose(hs, torch.stack(hb, 1), atol=1e-5), f"hs differs from stepping the reference cell over time (H={H_}). Start from zeros of shape (B, cell.H): read H from the cell, never type a number."

def _parity_compute_gru(mine, ref, T=6, B=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    I, H = mine.I, mine.H
    x0 = torch.randn(B, T, I, generator=g); R = torch.randn(B, T, H, generator=g)
    xa = x0.clone().requires_grad_()
    hs = gru_unroll(mine, xa); (hs * R).sum().backward()
    xb = x0.clone().requires_grad_()
    h = torch.zeros(B, H); hb = []
    for t in range(T):
        h = ref(xb[:, t], h); hb.append(h)
    hb = torch.stack(hb, 1); (hb * R).sum().backward()
    dp = max((mine.W_x.grad - ref.weight_ih.grad.T).abs().max().item(), (mine.W_h.grad - ref.weight_hh.grad.T).abs().max().item(),
             (mine.b_x.grad - ref.bias_ih.grad).abs().max().item(), (mine.b_h.grad - ref.bias_hh.grad).abs().max().item())
    return {"h": (hs - hb).abs().max().item(), "dx": (xa.grad - xb.grad).abs().max().item(), "dp": dp}

def _golem_rows(rows, tol, title="Parity Golem"):
    down = sum(1 for _, v in rows if v <= tol); n = len(rows)
    body = "".join(f"<tr><td>{'💥' if v <= tol else '🛡️'}</td><td>{label}</td><td>max diff {v:.2e}</td><td>{'DOWN' if v <= tol else 'still standing'}</td></tr>" for label, v in rows)
    display(HTML("<div style='border:1px solid #8886;border-radius:10px;padding:10px 14px;max-width:640px'>"
                 f"<b>🗿 {title}</b> · tolerance {tol:.0e} · HP {n-down}/{n}"
                 f"{Game._bar((n-down)/n, '#c62828')}<table style='margin-top:6px;font-size:14px'>{body}</table></div>"))

def _t4_parity():
    assert TOL is not None and 1e-7 <= TOL <= 1e-4, "State a tolerance between 1e-7 and 1e-4 (float32 cannot honestly promise tighter; looser is not a parity claim)."
    I_, H_ = 4, 5
    mine = MyGRUCell(I_, H_, seed=3); ref = torch.nn.GRUCell(I_, H_)
    copy_to_reference(mine, ref)
    d = _parity_compute_gru(mine, ref)
    ref2 = torch.nn.GRUCell(I_, H_); mine2 = MyGRUCell(I_, H_, seed=11)
    copy_from_reference(mine2, ref2)
    g = torch.Generator().manual_seed(4); xr = torch.randn(3, I_, generator=g); hr0 = torch.randn(3, H_, generator=g)
    rev = max((mine2(xr, hr0) - ref2(xr, hr0)).abs().max().item(),
              (mine2.W_x - ref2.weight_ih.T).abs().max().item(), (mine2.W_h - ref2.weight_hh.T).abs().max().item(),
              (mine2.b_x - ref2.bias_ih).abs().max().item(), (mine2.b_h - ref2.bias_hh).abs().max().item())
    rows = [("outputs h (mine → reference copy)", d["h"]), ("input gradients", d["dx"]), ("parameter gradients", d["dp"]), ("reverse copy (reference → mine)", rev)]
    _golem_rows(rows, TOL)
    bad = [label for label, v in rows if v > TOL]
    if not bad:
        game.s["parity_status"] = "passed"; game.flag("parity_status", "passed"); return
    attempts = game.s["tries"].get("q9_parity", 0)
    if len((PARITY_OPEN_BUG or "").strip()) >= 40 and attempts >= 3:
        game.flag("parity_status", "open_bug"); game.s["parity_attempts"] = attempts + 1
        game.stop_rule("Parity unresolved after honest attempts: " + PARITY_OPEN_BUG.strip()[:120],
                       ["q9_parity", "q10_tiny", "q11_plan", "q12_run", "q13_params", "q14_time", "q15_table"])
        raise StopRuleExit()
    assert False, (f"Parity fails for: {bad} (tolerance {TOL:.0e}). Check the reset position FIRST (reset-before vs reset-after are different functions), "
                   "then transposes, gate order r|z|n, and that bias_ih ← b_x and bias_hh ← b_h are NOT merged. "
                   "After 3 honest attempts you may log an open bug in PARITY_OPEN_BUG (40+ characters): that is a valid handoff.")

def _t4_tiny(res):
    if res["val_token_acc"] >= 0.9:
        game.s["tiny_status"] = "learned"; game._save(); return
    attempts = game.s["tries"].get("q10_tiny", 0)
    if len((TINY_OPEN_BUG or "").strip()) >= 30 and attempts >= 1:
        game.s["tiny_status"] = "open_bug"; game.flag("tiny_blocked", True)
        game.stop_rule("Tiny fit did not learn: " + TINY_OPEN_BUG.strip()[:120],
                       ["q10_tiny", "q11_plan", "q12_run", "q13_params", "q14_time", "q15_table"])
        raise StopRuleExit()
    assert False, (f"Tiny fit only reached token accuracy {res['val_token_acc']:.2f}. That is a bug to repair, not a result. Try more updates / higher lr / larger hidden, then re-check parity and yesterday's kit. "
                   "If you've honestly tried and it still won't learn, describe it in TINY_OPEN_BUG (30+ characters) and the STOP rule applies.")

def _t4_plan():
    need = ["gap", "max_updates", "time_cap_s", "hidden", "lr", "batch", "clip", "seed", "prediction", "confidence"]
    if any(GRU_PLAN[k] is None for k in need): raise NotImplementedError
    assert GRU_PLAN["gap"] == HANDOFF_GAP, f"Same gap as the handoff ({HANDOFF_GAP}). No redesign mid-day."
    assert GRU_PLAN["max_updates"] == HANDOFF_UPDATES, f"Same update budget as the handoff ({HANDOFF_UPDATES}). No redesign mid-day."
    assert 1 <= GRU_PLAN["time_cap_s"] <= 1800, "time_cap_s must be between 1 and 1800."
    assert GRU_PLAN["hidden"] == HANDOFF["lstm"]["hidden"], f"Today's matching rule is equal width: use the LSTM's hidden size ({HANDOFF['lstm']['hidden']}). (Equal width is NOT parameter-matched, and the table will say so.)"
    for k in ("lr", "batch", "clip"):
        assert GRU_PLAN[k] == HANDOFF["lstm"][k], f"Same policy as the LSTM run: {k} should be {HANDOFF['lstm'][k]}."
    assert GRU_PLAN["prediction"] in ("better", "similar", "worse", "unclear"), "prediction must be 'better', 'similar', 'worse' or 'unclear' (GRU vs the LSTM's val exact-match)."
    assert isinstance(GRU_PLAN["confidence"], int) and 1 <= GRU_PLAN["confidence"] <= 5, "confidence must be an integer 1..5."
    assert not game.s.get("gru_started"), "A GRU run already exists. A plan written after training is not a plan."
    game.s["gru_plan_hash"] = plan_fingerprint(GRU_PLAN); game._save(); game.flag("plan_registered")

def _t4_run():
    assert GRU_RUNS, "Run the GRU first (cell above)."
    r = GRU_RUNS[0]
    assert r["G"] == HANDOFF_GAP and r["updates"] <= GRU_PLAN["max_updates"], "Run does not match the plan."
    for k in ("val_token_acc", "val_exact_acc", "elapsed_s", "params"):
        assert k in r, f"run record is missing '{k}'"

def oracle_reveal_gru():
    run = GRU_RUNS[0]; l = HANDOFF["lstm"]["val_exact_acc"]; gv = run["val_exact_acc"]; diff = gv - l
    outcome = "better" if diff > 0.02 else ("worse" if diff < -0.02 else "similar")
    pred = GRU_PLAN["prediction"]; hit = (pred == outcome) and pred != "unclear"
    game.flag("oracle_hit", bool(hit))
    game._banner("🔮 Oracle reveal" + (" ✔" if hit else ""),
                 f"You predicted <b>{pred}</b> (confidence {GRU_PLAN['confidence']}/5). LSTM val exact-match at G={HANDOFF_GAP}: <b>{l:.3f}</b>. This GRU run: <b>{gv:.3f}</b> → <b>{outcome}</b> (within ±0.02 counts as similar).<br>"
                 "<i>One run, one seed. An observation, not a verdict.</i>", "#6a1b9a")

def _t4_params():
    assert count_params(torch.nn.Linear(3, 2)) == 8, "count_params(nn.Linear(3,2)) should be 8 (6 weights + 2 biases)."
    for H in (16, 7):
        assert count_params(CopyRNN(H, seed=0)) == 10 * H + H * H + H + H * NS + NS, f"count_params(CopyRNN({H})) is wrong."
        assert count_params(CopyLSTM(H, seed=0)) == 4 * (NTOK * H + H * H + H) + H * NS + NS, f"count_params(CopyLSTM({H})) is wrong."
        assert count_params(CopyGRU(H, seed=0)) == 3 * NTOK * H + 3 * H * H + 6 * H + H * NS + NS, f"count_params(CopyGRU({H})) is wrong."

def _t4_table():
    rows = TABLE
    if rows is None: raise NotImplementedError
    assert isinstance(rows, list) and len(rows) == 3, "TABLE must be a list of 3 rows in the order RNN, LSTM, GRU."
    run = GRU_RUNS[0]
    exp = [("RNN", HANDOFF["rnn"], count_params(CopyRNN(HANDOFF["rnn"]["hidden"]))),
           ("LSTM", HANDOFF["lstm"], count_params(CopyLSTM(HANDOFF["lstm"]["hidden"]))),
           ("GRU", {"hidden": run["hidden"], "updates": run["updates"], "elapsed_s": run["elapsed_s"], "val_token_acc": run["val_token_acc"], "val_exact_acc": run["val_exact_acc"]},
            count_params(CopyGRU(run["hidden"])))]
    for row, (name, src, p) in zip(rows, exp):
        assert str(row.get("model", "")).upper() == name, f"Row order must be RNN, LSTM, GRU (got '{row.get('model')}' where {name} belongs)."
        assert row.get("hidden") == src["hidden"], f"{name}: hidden should be {src['hidden']}."
        assert row.get("updates") == src["updates"], f"{name}: updates should be {src['updates']}."
        assert row.get("params") == p, f"{name}: params should be {p} (counted from shapes, head included)."
        for k_row, k_src in (("time_s", "elapsed_s"), ("val_token", "val_token_acc"), ("val_exact", "val_exact_acc")):
            assert row.get(k_row) is not None and abs(float(row[k_row]) - float(src[k_src])) < 1e-6, f"{name}: {k_row} should be {src[k_src]}."
    r = MATCHING_RULE
    assert isinstance(r, str) and len(r) >= 40, "MATCHING_RULE: write the rule in one sentence (40+ characters)."
    for w in sorted({str(x["hidden"]) for x in rows}):
        assert w in r, f"MATCHING_RULE must state the hidden width ({w})."
    for u in sorted({str(x["updates"]) for x in rows}):
        assert u in r, f"MATCHING_RULE must state the update count ({u})."
    assert any(p in r.lower() for p in ("not parameter-matched", "not param-matched", "parameter counts differ", "params differ", "not matched in parameters", "not matched on parameters")), "MATCHING_RULE must say that equal width is NOT parameter-matched (the parameter counts differ)."

def _t4_report():
    R = REPORT
    if R.get("mode") is None: raise NotImplementedError
    blocked = game.s["flags"].get("blocked")
    if blocked:
        assert R["mode"] == "open_bug", "A stop rule is active: set mode = 'open_bug' and report the unresolved bug plainly."
        stage = "parity" if game.s["flags"].get("parity_status") == "open_bug" else "tiny_fit"
        assert R.get("failed_stage") == stage, f"failed_stage should be '{stage}' (what actually happened)."
        assert isinstance(R.get("attempts"), int) and R["attempts"] >= 1, "attempts: how many honest attempts you made (an int)."
        w = R.get("what_i_checked", "")
        assert isinstance(w, str) and len(w) >= 60, "what_i_checked: at least 60 characters on what you inspected."
        if stage == "parity": assert "reset" in w.lower(), "For a parity failure the day sheet says: check the reset position first. Say whether you did."
        assert isinstance(R.get("next_step"), str) and len(R["next_step"]) >= 30, "next_step: at least 30 characters."
        bad = [x for x in ("fixed", "passed", "works now") if x in (w + R["next_step"]).lower()]
        assert not bad, f"You are reporting an UNRESOLVED bug; remove claims like {bad}."
        return
    assert R["mode"] == "full", "mode must be 'full' (no stop rule is active)."
    assert R["parity_tol"] == TOL, f"parity_tol must be your TOL ({TOL})."
    assert R["parity_status"] == "passed", "parity_status must be 'passed'."
    assert R["tiny_fit_status"] == game.s.get("tiny_status"), f"tiny_fit_status must be '{game.s.get('tiny_status')}'."
    assert R["gap"] == HANDOFF_GAP, f"gap must be {HANDOFF_GAP}."
    assert R["runs_used"] == len(GRU_RUNS) == 1, "runs_used must be 1."
    run = GRU_RUNS[0]
    ups = {HANDOFF["rnn"]["updates"], HANDOFF["lstm"]["updates"], run["updates"]}
    assert R["updates_matched"] == (len(ups) == 1), f"updates_matched should be {len(ups) == 1} (RNN {HANDOFF['rnn']['updates']}, LSTM {HANDOFF['lstm']['updates']}, GRU {run['updates']})."
    want = {"rnn": count_params(CopyRNN(HANDOFF["rnn"]["hidden"])), "lstm": count_params(CopyLSTM(HANDOFF["lstm"]["hidden"])), "gru": count_params(CopyGRU(run["hidden"]))}
    assert R["param_counts"] == want, f"param_counts should be {want}."
    assert isinstance(R["gru_time_s"], (int, float)) and abs(R["gru_time_s"] - run["elapsed_s"]) <= max(1.0, 0.05 * run["elapsed_s"]), f"gru_time_s should be about {run['elapsed_s']:.1f}."
    tc = R["time_caveat"]
    assert isinstance(tc, str) and len(tc) >= 40 and any(w in tc.lower() for w in ("python", "loop", "implementation", "my code")), "time_caveat: say the times come from your own Python-loop implementations (40+ characters), not architecture speed."
    assert not any(w in tc.lower() for w in ("faster than", "slower than", "is faster", "is slower")), "time_caveat must not rank architectures by speed."
    assert R["claims_winner"] is False, "claims_winner must be False."
    s1, s2, s3 = R["sentence_1"], R["sentence_2"], R["sentence_3"]
    for nm, s in (("sentence_1", s1), ("sentence_2", s2), ("sentence_3", s3)):
        assert isinstance(s, str) and len(s) >= 40, f"{nm}: write one real sentence (40+ characters)."
        win = [w for w in ("wins", "winner", "outperform", "beats", "superior", "proves", "always", "never", "cannot", "best cell") if w in s.lower()]
        assert not win, f"{nm}: overclaiming words {win}."
    assert all(n in s1.lower() for n in ("rnn", "lstm", "gru")) and sum(ch.isdigit() for ch in s1) >= 2, "sentence_1 (what the table shows): mention RNN, LSTM and GRU and cite real numbers."
    assert any(w in s2.lower() for w in ("may ", "might", "could", "possibly", "alternatively", "another explanation", "perhaps")) and any(w in s2.lower() for w in ("seed", "training", "budget", "learning rate", "lr", "width", "parameter", "update", "optimi", "hidden")), "sentence_2 (an alternative explanation): hedge it (may/might/could) and name a concrete alternative (seed, training budget, learning rate, parameters...)."
    assert sum(w in s3.lower() for w in ("seeds", "runs", "tuning", "tune", "learning rate", "repeat", "longer", "more updates", "more training")) >= 2, "sentence_3 (what you'd need before recommending any cell): name at least two things (more seeds, more runs, tuning the learning rate, longer training...)."
    assert len({s1.strip(), s2.strip(), s3.strip()}) == 3, "The three sentences must be different."

def _t4_s1():
    assert "ResetBeforeCell" in globals(), "Run the cell above first."

def _t4_s2():
    gp = lambda H: 3 * NTOK * H + 3 * H * H + 6 * H + H * NS + NS
    for target in (19720, 5320, 40000):
        want = min(range(1, 513), key=lambda H: abs(gp(H) - target))
        got = matched_gru_hidden(target)
        assert got == want, f"matched_gru_hidden({target}) should be {want}, you returned {got}."

def _t4_gauntlet():
    if any(str(a).strip() == "?" for a in GAUNTLET): raise NotImplementedError
    assert len(GAUNTLET) == 5, "GAUNTLET needs 5 answers."
    wrong = [i + 1 for i, a in enumerate(GAUNTLET) if _qhash(f"s3_gauntlet_{i+1}", str(a).strip().lower()) != game.ANSWERS[f"s3_gauntlet_{i+1}"]]
    assert not wrong, f"Rethink question(s): {wrong}. (Each maps to a quest from today.)"

def selftest():
    ok = True
    for name, fn in [("lstm_update", _t4_lstm_recall), ("MyGRUCell", _t4_cell), ("gru_unroll", _t4_unroll),
                     ("parity (both ways)", _t4_parity), ("count_params", _t4_params)]:
        try: fn(); print("✅", name)
        except StopRuleExit: print("⏭️", name, "(stop rule active)")
        except Exception as e: ok = False; print("❌", name, "→", e)
    game.flag("selftest", ok)
    return ok

def evidence():
    f = game.s["flags"]; d = game.s["done"]; blocked = f.get("blocked")
    def ok(k): return k in d and not d[k].get("skipped")
    items = [("Cell runs batch-first, reset after the hidden affine", ok("q6_cell") and ok("q7_unroll")),
             ("Parity passes in a stated tolerance", f.get("parity_status") == "passed"),
             ("Tiny fit learns (or logged as open bug)", "q10_tiny" in d),
             ("One gap run, same budget, time recorded", ok("q12_run")),
             ("Three real param counts", ok("q13_params")),
             ("One table + matching rule", ok("q15_table")),
             ("Honest paragraph, no winner claimed", "boss" in d)]
    for text, good in items:
        print(("✅ " if good else ("⏭️ " if blocked else "⬜ ")) + text)
    if blocked:
        print("\n🛑 Stop rule active:", blocked, "\n   The day's rule: an unresolved bug is a valid handoff; say so plainly.")


# %% [markdown]
# ## Step 0 — Recall + handoff
#
# Everything today reuses the **exact** Day 17/18 setup. The next cell keeps your own functions if they exist in this Colab session (same-session case) or defines clean reference copies of the same logic (fresh session). A fingerprint check then proves the splits are identical.
#
# It also defines `CopyRNN` and `CopyLSTM` (reference copies, **only if missing**) so you can count their parameters from shapes later. Today you do **not** retrain the RNN or the LSTM: their numbers come from your handoff.

# %%
# ---- Day 17/18 kit: keeps YOUR functions if they exist, otherwise defines reference copies of the same logic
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

if "CopyRNN" not in globals():
    class CopyRNN:
        def __init__(self, hidden, seed=0):
            g = torch.Generator().manual_seed(seed); k = 1.0 / math.sqrt(hidden)
            u = lambda *s: (torch.rand(*s, generator=g) * 2 - 1) * k
            self.H = hidden
            self.W_xh, self.W_hh, self.b_h = u(NTOK, hidden), u(hidden, hidden), u(hidden)
            self.W_hy, self.b_y = u(hidden, NS), u(NS)
            for p in self.parameters(): p.requires_grad_()
        def parameters(self):
            return [self.W_xh, self.W_hh, self.b_h, self.W_hy, self.b_y]

if "MyLSTMCell" not in globals():
    class MyLSTMCell(torch.nn.Module):          # reference copy of the Day 18 cell (shapes matter here, for counting)
        def __init__(self, input_size, hidden_size, seed=0):
            super().__init__()
            g = torch.Generator().manual_seed(seed); k = 1.0 / math.sqrt(hidden_size)
            u = lambda *s: (torch.rand(*s, generator=g) * 2 - 1) * k
            self.I, self.H = input_size, hidden_size
            self.W_x = torch.nn.Parameter(u(input_size, 4 * hidden_size))
            self.W_h = torch.nn.Parameter(u(hidden_size, 4 * hidden_size))
            self.b = torch.nn.Parameter(u(4 * hidden_size))
        def forward(self, x, state):
            h, c = state
            i, f, g_, o = (x @ self.W_x + h @ self.W_h + self.b).chunk(4, dim=-1)
            c_new = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g_)
            return torch.sigmoid(o) * torch.tanh(c_new), c_new

if "CopyLSTM" not in globals():
    class CopyLSTM(torch.nn.Module):
        def __init__(self, hidden, seed=0):
            super().__init__()
            self.H = hidden
            self.cell = MyLSTMCell(NTOK, hidden, seed=seed)
            g = torch.Generator().manual_seed(seed + 100); k = 1.0 / math.sqrt(hidden)
            self.W_hy = torch.nn.Parameter((torch.rand(hidden, NS, generator=g) * 2 - 1) * k)
            self.b_y = torch.nn.Parameter((torch.rand(NS, generator=g) * 2 - 1) * k)

content_train, content_val, content_test = make_splits(SPLIT_SEED)
SPLITS_HASH_NOW = hashlib.sha256(torch.cat([content_train, content_val, content_test]).numpy().tobytes()).hexdigest()[:10]
print("splits fingerprint here:", SPLITS_HASH_NOW)
print("shapes:", tuple(content_train.shape), tuple(content_val.shape), tuple(content_test.shape))

# %% [markdown]
# ### 🎯 QUEST 1 — Day 17/18 handoff
#
# **🤔 Why we need this**
#
# Everything today must reuse the same setup, or any difference in the table could come from the setup and not from the cells. This quest gathers the handoff in one place and proves the data is the same.
#
# **🧩 What it does, in plain words**
#
# You fill in what you carry over, then run the cell. It checks the **mask and scorer** (same behaviour as before) and that the **splits fingerprint** matches.
#
# | Variable | What to put there |
# |---|---|
# | `HANDOFF_SPLITS_HASH` | the splits fingerprint your Day 17/18 notebook printed (a string like `"a3f9c01b7e"`) |
# | `HANDOFF_GAP` | your Day 18 gap (e.g. `20`) |
# | `HANDOFF_UPDATES` | your update budget (e.g. `500`) |
# | `HANDOFF["rnn"]` | from Day 17 at that gap: `hidden`, `updates`, `elapsed_s`, `val_token_acc`, `val_exact_acc` |
# | `HANDOFF["lstm"]` | from Day 18: the same five, plus `params`, `lr`, `batch`, `clip` |
#
# `autofill_handoff()` tries to fill these from the files on this Colab VM (`d2_results.json`, the Day 18 progress file, and `LSTM_PLAN` if it's still in memory). It only fills what is **empty**, and the cell prints what is still missing. Anything it can't find (like the RNN's hidden size, which Day 17 didn't save) you type in by hand.
#
# **🧭 How to think about it**
#
# Open your Day 17 and 18 outputs side by side. Copy numbers exactly. If you're unsure what a value was, look it up rather than guessing: a guessed number would flow straight into your table.
#
# **⚠️ Traps**
#
# - A fingerprint mismatch is a **real finding**, not a typo to ignore: using different splits makes the table unfair.
# - Don't paste numbers from a *different* gap.

# %%
HANDOFF_SPLITS_HASH = "16d84cc208"     # e.g. "a3f9c01b7e"  (the fingerprint printed on Days 17/18)
HANDOFF_GAP = 20             # e.g. 20
HANDOFF_UPDATES = 500         # e.g. 500
HANDOFF = {
    "rnn":  {"hidden": 128, "updates": 500, "elapsed_s": 4.978860378265381, "val_token_acc": None, "val_exact_acc": None},
    "lstm": {"hidden": 64, "updates": 500, "elapsed_s": None, "val_token_acc": None, "val_exact_acc": None,
             "params": 19720 , "lr": 3e-3, "batch": 128, "clip": 1.0},
}

def autofill_handoff():
    """Fill ONLY the empty entries from files/variables that still exist on this machine."""
    if HANDOFF_GAP is None:
        print("(set HANDOFF_GAP first)"); return
    try:                                                           # RNN, from Day 17's saved results
        p = "/content/d2_results.json" if os.path.isdir("/content") else "./d2_results.json"
        r = json.load(open(p))["results"].get(str(HANDOFF_GAP))
        if r:
            for k in ("updates", "elapsed_s", "val_token_acc", "val_exact_acc"):
                if HANDOFF["rnn"][k] is None: HANDOFF["rnn"][k] = r[k]
    except Exception as e:
        print("RNN autofill skipped:", type(e).__name__)
    try:                                                           # LSTM, from Day 18's saved run
        p = "/content/rnn_quest_d3_progress.json" if os.path.isdir("/content") else "./rnn_quest_d3_progress.json"
        runs = [r for r in json.load(open(p)).get("runs", []) if r.get("G") == HANDOFF_GAP]
        if runs:
            r = runs[-1]
            for k in ("hidden", "updates", "elapsed_s", "val_token_acc", "val_exact_acc", "params"):
                if HANDOFF["lstm"][k] is None and r.get(k) is not None: HANDOFF["lstm"][k] = r[k]
    except Exception as e:
        print("LSTM autofill skipped:", type(e).__name__)
    if "LSTM_PLAN" in globals():                                   # same-session case
        for k in ("lr", "batch", "clip"):
            if HANDOFF["lstm"][k] is None and LSTM_PLAN.get(k) is not None: HANDOFF["lstm"][k] = LSTM_PLAN[k]

autofill_handoff()
print(json.dumps(HANDOFF, indent=1))
game.test("q1_handoff", _t4_handoff)


# %% [markdown]
# ### 🎯 QUEST 2 — LSTM update, from memory
#
# **🤔 Why we need this**
#
# The day starts with recall on purpose: if you can write yesterday's cell update without looking, you actually own it. It also sets up the comparison: the GRU is a *simplification* of this.
#
# **🧩 What it does, in plain words**
#
# `lstm_update(f, c_prev, i, g, o)` returns the new **cell state** and **hidden state** `(c_t, h_t)`.
#
# **Worked example** (the same numbers as Day 18): `f = i = o = 0.5`, `g = tanh(1) = 0.7616`, `c_prev = 2`
# - `c_t = f·c_prev + i·g = 0.5·2 + 0.5·0.7616 = 1.3808`
# - `h_t = o·tanh(c_t) = 0.5·tanh(1.3808) = 0.4406`
#
# **🧭 How to think about it**
#
# Write it first on paper without looking at Day 18. Then type it. Two lines.
#
# **⚠️ Traps**
#
# `h_t` uses the **new** cell state `c_t`, not `c_prev`.

# %%
def lstm_update(f, c_prev, i, g, o):
    """
    PURPOSE : the LSTM state update, from memory.
    INPUT   : f, i, o gates in (0,1) | g candidate | c_prev previous cell state   (all (B,H))
    OUTPUT  : (c_t, h_t)
    EXAMPLE : f=i=o=0.5, g=0.7616, c_prev=2  ->  c_t ≈ 1.3808, h_t ≈ 0.4406
    """
    c_t = f * c_prev + i * g
    h_t = o * torch.tanh(c_t)

    return c_t, h_t


# 👀 expected: 1.3808 and 0.4406
try:
    _ct, _ht = lstm_update(torch.tensor(0.5), torch.tensor(2.0), torch.tensor(0.5), torch.tanh(torch.tensor(1.0)), torch.tensor(0.5))
    print(round(_ct.item(), 4), round(_ht.item(), 4))
except NotImplementedError:
    print("(write the function first)")
game.need("q1_handoff")
game.test("q2_lstm_recall", _t4_lstm_recall)

# %% [markdown]
# ### 🎯 QUEST 3 — One honest limitation
#
# **🤔 Why we need this**
#
# The day asks you to name one limitation of your RNN/LSTM comparison **before** adding a third cell. Writing it now keeps you honest about what today's table will and won't be able to say.
#
# **🧩 What it does, in plain words**
#
# Write **one sentence** naming a real limitation of the comparison so far. Rules (checked): at least 40 characters; names a concrete limitation (for example: one seed, one run, parameter counts differ, budget, width); no verdict words (*wins, proves, always...*).
#
# *Example shape (not to copy):* "Every number so far is from one seed and one run, and the models match in hidden width but not in parameter count."
#
#
# **🧭 How to think about it**
#
# Look at what you did on Days 17 and 18. What did you *not* do that a stronger comparison would need?
#
# **⚠️ Traps**
#
# A limitation is not an excuse and not a conclusion. Don't write 'the LSTM is worse' here.

# %%
game.need("q2_lstm_recall")
LIMITATION = "we only compaired on one seed and only one run which is not like good to compaire something and the parameter counts diffrenet too the LSTM has ~1.05x more parameters than RNN "
game.test("q3_limitation", _t4_limitation)

# %% [markdown]
# ## Step 1 — Forge the GRU cell
#
# ### The equations (row-vector convention, batch first)
#
# The day sheet's "three affine lines" (reset, update, candidate) are packed into **two** matrix multiplies of three blocks each. Compute the input part and the hidden part **separately** (you will see why in Quest 8):
#
# $$g_x = x\,W_x + b_x \quad (B, 3H) \qquad g_h = h\,W_h + b_h \quad (B, 3H)$$
#
# Split each into three chunks in the order **r | z | n**:
#
# $$(x_r,\, x_z,\, x_n) = g_x \qquad (h_r,\, h_z,\, h_n) = g_h$$
#
# $$r = \sigma(x_r + h_r), \quad z = \sigma(x_z + h_z), \quad n = \tanh\big(x_n + r \odot h_n\big), \quad h_{new} = (1-z)\odot n + z \odot h$$
#
# (`h_n` already contains `b_hn`, so `r ⊙ h_n` is exactly `r ⊙ (h W_hn + b_hn)`: reset **after** the hidden matrix.)
#
# ### Every axis, labelled
#
# | Tensor | Shape | Axes |
# |---|---|---|
# | `x` | `(B, I)` | batch, input features |
# | `h` | `(B, H)` | batch, hidden |
# | `W_x` | `(I, 3H)` | input features, 3 blocks × hidden (`r | z | n`) |
# | `W_h` | `(H, 3H)` | hidden, 3 blocks × hidden |
# | `b_x`, `b_h` | `(3H,)` each | 3 blocks × hidden (**two** separate biases) |
# | `r, z, n` | `(B, H)` each | batch, hidden |
# | `h_new` | `(B, H)` | batch, hidden. **One state only** |

# %% [markdown]
# ### 🎯 QUEST 4 — What does z do?
#
# **🤔 Why we need this**
#
# The update gate `z` is the whole idea of the GRU's memory. Before coding, make sure you can read the blend equation.
#
# **🧩 What it does, in plain words**
#
# `h_new = (1 − z) ⊙ n + z ⊙ h`
#
# Put `z = 1`: the first term vanishes, leaving `h_new = h`. Put `z = 0`: the second term vanishes, leaving `h_new = n`. So `z` is a dial between *keep yesterday* and *take the new candidate*.
#
# **🧭 How to think about it**
#
# Try the two extreme values of `z` in the equation and see what's left.
#
# **⚠️ Traps**
#
# The names are easy to flip: in this convention `z` multiplies the **old** state `h`.

# %% [markdown]
# **The question:** In `h_new = (1 − z) ⊙ n + z ⊙ h`, what does `z ≈ 1` do?
#
# - **a)** It throws away the old state and uses the candidate fully
# - **b)** It makes the candidate negative
# - **c)** It keeps yesterday's state almost unchanged
# - **d)** It resets the hidden state to zero

# %%
game.need("q3_limitation")
ANSWER = "c"      # "a", "b", "c" or "d"
game.mcq("q4_gates", ANSWER)

# %% [markdown]
# ### 🎯 QUEST 5 — Where does the reset sit?
#
# **🤔 Why we need this**
#
# This one detail decides whether your cell matches PyTorch. The original paper and PyTorch put the reset gate in *different places*, and both are real GRUs.
#
# **🧩 What it does, in plain words**
#
# | convention | candidate |
# |---|---|
# | **reset-after** (PyTorch, cuDNN) | `n = tanh(W_in x + b_in + r ⊙ (W_hn h + b_hn))` |
# | **reset-before** (original paper) | `n = tanh(W_in x + b_in + W_hn (r ⊙ h) + b_hn)` |
#
# For a hidden size of 1 the two give the same number (a scalar commutes with `r`). For H > 1 the matrix mixes units, so they differ. Today's reference is `nn.GRUCell`, so you need **reset-after**.
#
# **🧭 How to think about it**
#
# Find the option where `r` multiplies the *result of the hidden matrix* (including its bias).
#
# **⚠️ Traps**
#
# Reset-before isn't 'wrong'. It's a different function. Parity with PyTorch means using PyTorch's convention.

# %% [markdown]
# **The question:** PyTorch's GRU computes the candidate as:
#
# - **a)** `n = tanh(W_in x + b_in + r ⊙ (W_hn h + b_hn))`
# - **b)** `n = tanh(W_in x + b_in + W_hn (r ⊙ h) + b_hn)`
# - **c)** `n = tanh(W_in x + W_hn h)` (no reset gate)
# - **d)** `n = σ(W_in x + b_in + r ⊙ (W_hn h + b_hn))`

# %%
game.need("q4_gates")
ANSWER = "a"
game.mcq("q5_resetpos", ANSWER)

# %% [markdown]
# ### 🎯 QUEST 6 — Forge the GRU cell
#
# **🤔 Why we need this**
#
# This is the heart of the day. Everything after (unroll, parity, training, the table) uses this cell. You build it from raw tensor ops, with no `nn.GRUCell` inside, which is why the parity test means something.
#
# **🧩 What it does, in plain words**
#
# You write `forward(self, x, h)` of `MyGRUCell` (the constructor with the parameters is given).
#
# - **Input:** `x` `(B, I)` and the previous state `h` `(B, H)` (one tensor, **not** a tuple).
# - **Output:** `h_new` `(B, H)`.
#
# **Worked example by hand** (`I=1, H=1`, weights set so that `x_r=x_z=0, x_n=1` and `h_n = 0.5·h`, other hidden parts 0), input `x=1`, old state `h=2`:
#
# | step | value |
# |---|---|
# | `h_r = h_z = 0`, so `r = z = σ(0)` | 0.5, 0.5 |
# | `h_n = 0.5 · 2` | 1.0 |
# | `n = tanh(x_n + r · h_n) = tanh(1 + 0.5·1) = tanh(1.5)` | 0.9051 |
# | `h_new = (1−z)·n + z·h = 0.5·0.9051 + 0.5·2` | **1.4526** |
#
# Read it: half of the new candidate (0.45) is blended with half of the old state (1.0).
#
# **🧭 How to think about it**
#
# 1. Two matmul lines: `x @ W_x + b_x` and `h @ W_h + b_h`.
# 2. `chunk(3, dim=-1)` each into `(r, z, n)` parts.
# 3. `r = σ(xr + hr)`, `z = σ(xz + hz)`.
# 4. `n = tanh(xn + r * hn)`: the reset multiplies the **hidden part only**.
# 5. `h_new = (1 − z) * n + z * h`.
#
# **⚠️ Traps**
#
# - `r` multiplies `hn` only, not `xn`.
# - Chunk order is **r, z, n** (not z, r, n).
# - Return a single tensor.
# - Don't use `nn.GRU` / `nn.GRUCell` here. The test scans your code.

# %% [markdown]
# **🧰 Toolbox: run it. It shows `chunk(3)` and the by-hand example as code.**

# %%
g = torch.arange(6.).reshape(1, 6)                  # pretend B=1, 3H=6 (so H=2)
a, b, c = g.chunk(3, dim=-1)                        # split the LAST axis into 3 equal pieces, in order
print(a, b, c)                                      # tensor([[0., 1.]]) tensor([[2., 3.]]) tensor([[4., 5.]])

# the by-hand example from the card, as code:
r = z = torch.sigmoid(torch.tensor(0.0))            # 0.5
hn = 0.5 * 2.0                                      # 1.0
n = torch.tanh(torch.tensor(1.0) + r * hn)          # tanh(1.5) = 0.9051
h_new = (1 - z) * n + z * 2.0
print(round(n.item(), 4), round(h_new.item(), 4))   # 0.9051 1.4526

# %%
game.need("q5_resetpos")

class MyGRUCell(torch.nn.Module):
    def __init__(self, input_size, hidden_size, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        k = 1.0 / math.sqrt(hidden_size)
        u = lambda *s: (torch.rand(*s, generator=g) * 2 - 1) * k
        self.I, self.H = input_size, hidden_size
        self.W_x = torch.nn.Parameter(u(input_size, 3 * hidden_size))    # (I, 3H)  column blocks: [ r | z | n ]
        self.W_h = torch.nn.Parameter(u(hidden_size, 3 * hidden_size))   # (H, 3H)
        self.b_x = torch.nn.Parameter(u(3 * hidden_size))                # (3H,)  input-side bias
        self.b_h = torch.nn.Parameter(u(3 * hidden_size))                # (3H,)  hidden-side bias (its n-block is b_hn, INSIDE the reset)

    def forward(self, x, h):
        """
        PURPOSE : one GRU step (reset AFTER the hidden matrix, PyTorch's convention).
        INPUT   : x (B, I) | h (B, H)
        OUTPUT  : h_new (B, H), one tensor
        EXAMPLE : I=1,H=1: x_n=1, h_n=0.5*h, x=1, h=2  ->  h_new ≈ 1.4526
        STEPS   : two matmuls -> chunk each into r|z|n -> r, z, n -> blend
        """
        g_x = x @ self.W_x + self.b_x
        g_h = h @ self.W_h + self.b_h
        x_r , x_z , x_n = g_x.chunk(3, dim=-1)
        h_r , h_z , h_n = g_h.chunk(3, dim=-1)

        r = torch.sigmoid(x_r + h_r)
        z = torch.sigmoid(x_z + h_z)

        n = torch.tanh(x_n + r * h_n)

        h_new = (1 - z) * n + z * h

        return h_new


# 👀 expected: ≈ 1.4526
try:
    cell = MyGRUCell(1, 1)
    with torch.no_grad():
        cell.W_x.copy_(torch.tensor([[0., 0., 1.]])); cell.W_h.copy_(torch.tensor([[0., 0., 0.5]])); cell.b_x.zero_(); cell.b_h.zero_()
    print(cell(torch.tensor([[1.0]]), torch.tensor([[2.0]])).item())
except NotImplementedError:
    print("(write forward first)")
game.test("q6_cell", _t4_cell)

# %% [markdown]
# ## Step 2 — Unroll through time

# %% [markdown]
# ### 🎯 QUEST 7 — Unroll through time
#
# **🤔 Why we need this**
#
# A cell handles ONE step. Real data is a sequence. `gru_unroll` steps the cell through a whole sequence and collects every hidden state. It is simpler than the LSTM's, because the GRU has **one** state.
#
# **🧩 What it does, in plain words**
#
# `gru_unroll(cell, x)` runs the cell over a **batch-first** sequence.
#
# - **Input:** `x` `(B, T, I)`: batch, time, input features.
# - **Output:** `hs` `(B, T, H)`: the hidden state at **every** step. Start from zeros.
#
# | thing | shape |
# |---|---|
# | `x` | `(B, T, I)` |
# | `x[:, t, :]` | `(B, I)` |
# | `h` | `(B, H)` |
# | after stacking along time | `(B, T, H)` |
#
# **🧭 How to think about it**
#
# Make a zero `h` using the batch size from `x` and the hidden size from the **cell** (`cell.H`). Loop over `t`, update `h`, store it. `torch.stack(list, dim=1)`.
#
# **⚠️ Traps**
#
# - **Never type the hidden size.** Read it from `cell.H`. The test uses several sizes, and a hard-coded number breaks as soon as `H` changes (it did for many people on the LSTM day).
# - Return **one** tensor, not a pair.

# %% [markdown]
# **🧰 Toolbox**

# %%
x = torch.arange(24.).reshape(2, 3, 4)               # B=2, T=3, I=4
print(x[:, 1, :].shape)                              # torch.Size([2, 4])    time step t=1 for the whole batch
hs = [torch.zeros(2, 5), torch.ones(2, 5), torch.ones(2, 5) * 2]
print(torch.stack(hs, dim=1).shape)                  # torch.Size([2, 3, 5])  list of T (B,H) -> (B,T,H)
cell_demo = MyGRUCell(4, 5) if "MyGRUCell" in globals() else None
print(None if cell_demo is None else cell_demo.H)    # 5   <- the hidden size lives on the cell: read it, don't type it

# %%
game.need("q6_cell")

def gru_unroll(cell, x):
    """
    PURPOSE : run the cell over a whole sequence, keeping h at every step.
    INPUT   : cell (MyGRUCell) | x (B, T, I) batch-first
    OUTPUT  : hs (B, T, H)   (ONE tensor)
    EXAMPLE : x of shape (2, 5, 3), H=4 -> hs.shape == (2, 5, 4)
    """
    B , T , I = x.shape

    h = torch.zeros((B  , cell.H))

    hs = []

    for t in range(T):
      h = cell.forward(x[: , t , :] , h)
      hs.append(h)

    hs = torch.stack(hs , dim = 1)
    return hs

# 👀 expected: torch.Size([2, 5, 4]) then torch.Size([3, 4, 7])
try:
    print(gru_unroll(MyGRUCell(3, 4), torch.randn(2, 5, 3)).shape, gru_unroll(MyGRUCell(5, 7), torch.randn(3, 4, 5)).shape)
except NotImplementedError:
    print("(write the function first)")
game.test("q7_unroll", _t4_unroll)

# %% [markdown]
# ## Step 3 — Parity with `nn.GRUCell`, both ways 🗿
#
# `nn.GRUCell` is the **referee**: allowed only as a reference, never inside your cell. Today you copy weights **both ways**: *mine → reference* and *reference → mine*. If both directions agree, your layouts and conventions are right in both languages.
#
# What you need to know:
#
# 1. **Layout.** `weight_ih` is `(3H, I)` and `weight_hh` is `(3H, H)`: the **transposes** of your `(I, 3H)` and `(H, 3H)`. Gate order is **r | z | n** in both.
# 2. **Biases.** Unlike the LSTM day, here the two biases **must stay separate**: `bias_ih ← b_x` and `bias_hh ← b_h`.
# 3. **If parity fails: check the reset position first.** Reset-before vs reset-after are different functions; that's bookkeeping, not broken math.

# %% [markdown]
# ### 🎯 QUEST 8 — Why two biases?
#
# **🤔 Why we need this**
#
# On the LSTM day you could merge the two reference biases into one (they just added). The GRU is different, and getting this wrong silently breaks parity.
#
# **🧩 What it does, in plain words**
#
# Look at the candidate again: `n = tanh(x_n + r ⊙ (h W_hn + b_hn))`.
#
# The hidden-side bias `b_hn` sits **inside** the bracket that `r` multiplies. The input-side bias `b_in` does not. So they play different roles and cannot be merged into one vector, unlike the LSTM where everything just added up.
#
# **🧭 How to think about it**
#
# Ask: if I merged `b_in` and `b_hn`, would `r` multiply the right amount of bias?
#
# **⚠️ Traps**
#
# This is also why a GRU has more bias parameters than you might expect: both vectors count in the parameter total.

# %% [markdown]
# **The question:** A GRU cell as built here keeps **two** bias vectors (`b_x` and `b_h`) instead of one combined bias, because:
#
# - **a)** PyTorch requires it for no particular reason
# - **b)** It doubles the model's capacity
# - **c)** It prevents the gradient from vanishing
# - **d)** `b_hn` sits inside `r ⊙ (h W_hn + b_hn)`, so it can't be merged with the input bias `b_in`

# %%
game.need("q7_unroll")
ANSWER = "d"
game.mcq("q8_biases", ANSWER)

# %% [markdown]
# ### 🎯 QUEST 9 — Beat the Parity Golem (both ways)
#
# **🤔 Why we need this**
#
# This is your proof that the cell is *correct*: forward, backward, and in both copy directions. It is implementation evidence, not performance evidence.
#
# **🧩 What it does, in plain words**
#
# Write **two** functions and state your tolerance `TOL`:
#
# - `copy_to_reference(mine, ref)`: put your parameters into a `torch.nn.GRUCell`.
# - `copy_from_reference(mine, ref)`: put the reference's parameters into **your** cell.
#
# The golem has four parts. Each match deals damage:
#
# | part | compared |
# |---|---|
# | 💥 outputs `h` | at every step (mine → reference) |
# | 💥 input gradients | `d loss / d x` |
# | 💥 parameter gradients | all four tensors mapped to the reference layout |
# | 💥 reverse copy | after reference → mine, both cells give the same output and the same weights |
#
# `TOL` must be in **[1e-7, 1e-4]**. `1e-5` is a good choice.
#
# **🧭 How to think about it**
#
# `copy_to_reference` (inside `torch.no_grad()`): `ref.weight_ih ← W_x.T`, `ref.weight_hh ← W_h.T`, `ref.bias_ih ← b_x`, `ref.bias_hh ← b_h`.
# `copy_from_reference`: the same four copies in the other direction (`.T` on the weights again).
#
# **⚠️ Traps**
#
# - Use `.copy_(...)` inside `with torch.no_grad():`.
# - **If it fails**, check the reset position in your cell first (Quest 5).
# - **Stop rule:** after **3** honest failed attempts you may log the failure in `PARITY_OPEN_BUG` (40+ characters). The notebook will skip ahead to the boss so you can hand off the bug plainly. A faked pass is not allowed; an honest unresolved bug is.

# %% [markdown]
# **🧰 Toolbox: what the reference looks like**

# %%
ref_demo = torch.nn.GRUCell(3, 2)                      # I=3, H=2
print(ref_demo.weight_ih.shape)                        # torch.Size([6, 3])   (3H, I)  <- transposed vs your (I, 3H)
print(ref_demo.weight_hh.shape)                        # torch.Size([6, 2])   (3H, H)
print(ref_demo.bias_ih.shape, ref_demo.bias_hh.shape)  # torch.Size([6]) torch.Size([6])   two biases: KEEP them separate
with torch.no_grad():
    ref_demo.bias_hh.zero_()                           # in-place write, allowed inside no_grad
print(ref_demo.bias_hh)                                # zeros (still a Parameter)

# %%
game.need("q8_biases")

TOL = 1e-5                 # your stated tolerance, e.g. 1e-5
PARITY_OPEN_BUG = ""       # ONLY after 3 honest failed attempts: describe the unresolved bug here (40+ characters)

def copy_to_reference(mine, ref):
    """
    PURPOSE : make a torch.nn.GRUCell compute exactly the same function as your MyGRUCell.
    INPUT   : mine (MyGRUCell) | ref (torch.nn.GRUCell, same I and H)
    OUTPUT  : nothing; modify ref's parameters in place (inside torch.no_grad())
    RULES   : layouts are transposed; gate order r|z|n in both; bias_ih <- b_x and bias_hh <- b_h (do NOT merge)
    """
    with torch.no_grad():
      ref.weight_ih.copy_(mine.W_x.T)
      ref.weight_hh.copy_(mine.W_h.T)
      ref.bias_hh.copy_(mine.b_h)
      ref.bias_ih.copy_(mine.b_x)

def copy_from_reference(mine, ref):
    """
    PURPOSE : the same four copies in the OTHER direction: reference -> your cell.
    INPUT   : mine (MyGRUCell) | ref (torch.nn.GRUCell, same I and H)
    OUTPUT  : nothing; modify mine's parameters in place (inside torch.no_grad())
    """
    with torch.no_grad():
      mine.W_x.copy_(ref.weight_ih.T)
      mine.W_h.copy_(ref.weight_hh.T)
      mine.b_h.copy_(ref.bias_hh)
      mine.b_x.copy_(ref.bias_ih)


if TOL is None:
    print("(set TOL first, e.g. 1e-5)")
game.test("q9_parity", _t4_parity)

# %% [markdown]
# ## Step 4 — Tiny fit, the run, the parameters, the table
#
# You now have a **correct** cell. Next: does it learn the copy task, and how does it sit next to the RNN and LSTM?
#
# `CopyGRU` and `train_gru` (next cell, given) are the GRU counterparts of yesterday's `CopyLSTM` and `train_lstm`: one-hot input → **your** cell → a linear head with 8 class scores at every position. They use **yesterday's mask and scores**.

# %%
game.need("q9_parity")

class CopyGRU(torch.nn.Module):
    def __init__(self, hidden, seed=0):
        super().__init__()
        self.H = hidden
        self.cell = MyGRUCell(NTOK, hidden, seed=seed)                  # YOUR cell
        g = torch.Generator().manual_seed(seed + 100); k = 1.0 / math.sqrt(hidden)
        self.W_hy = torch.nn.Parameter((torch.rand(hidden, NS, generator=g) * 2 - 1) * k)
        self.b_y = torch.nn.Parameter((torch.rand(NS, generator=g) * 2 - 1) * k)

    def forward(self, x_ids, retain=False):
        # x_ids (B, L) long -> logits (B, L, 8), hs: list of L hidden states (B, H)
        B, L = x_ids.shape
        x = torch.nn.functional.one_hot(x_ids, NTOK).float()
        h = torch.zeros(B, self.H); hs = []                             # reset per sequence; nothing is ever detached
        for t in range(L):
            h = self.cell(x[:, t], h)
            if retain: h.retain_grad()
            hs.append(h)
        logits = torch.stack(hs, 1) @ self.W_hy + self.b_y
        return logits, hs

def train_gru(G, content_train, content_val, plan, seed):
    model = CopyGRU(plan["hidden"], seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=plan["lr"])
    rng = torch.Generator().manual_seed(seed + 1)
    t0 = time.time(); updates = 0; stopped_by = "updates"; loss_hist = []
    while updates < plan["max_updates"]:
        if time.time() - t0 >= plan["time_cap_s"]:
            stopped_by = "time"; break
        idx = torch.randint(0, content_train.shape[0], (plan["batch"],), generator=rng)
        content = content_train[idx]
        logits, _ = model.forward(encode_batch(content, G))
        loss = masked_ce(logits, content)                               # final M slots only, same mask as Days 17/18
        opt.zero_grad(); loss.backward()
        grads = clip_by_global_norm([p.grad for p in model.parameters()], plan["clip"])
        for p, g in zip(model.parameters(), grads):
            p.grad = g
        opt.step(); updates += 1; loss_hist.append(loss.item())
    elapsed = time.time() - t0
    with torch.no_grad():
        lv, _ = model.forward(encode_batch(content_val, G)); v_tok, v_ex = scores(lv, content_val)
        sub = content_train[:1024]
        lt, _ = model.forward(encode_batch(sub, G)); t_tok, t_ex = scores(lt, sub)
    return {"G": G, "model": model, "updates": updates, "elapsed_s": elapsed, "stopped_by": stopped_by, "loss_hist": loss_hist,
            "val_token_acc": float(v_tok), "val_exact_acc": float(v_ex), "train_token_acc": float(t_tok), "train_exact_acc": float(t_ex)}
print("CopyGRU and train_gru ready.")

# %% [markdown]
# ### 🎯 QUEST 10 — Tiny short-gap fit
#
# **🤔 Why we need this**
#
# This is the rule that protects the whole day: **the tiny set must fit first.** If a GRU can't even memorize 16 short sequences, there's a bug to repair, and any number from a real run would be meaningless.
#
# **🧩 What it does, in plain words**
#
# Run the cell. It trains on 16 sequences at `G=2` and measures accuracy on those same 16. **Pass: token accuracy ≥ 0.9.** You may edit `TINY_PLAN`.
#
# If it doesn't learn: *stop*. That is a bug, not a result. Repair it (more updates, `lr`, hidden size; re-check parity and the Quest 1 kit). Only after at least one honest failed attempt may you log it in `TINY_OPEN_BUG` (30+ characters). The **stop rule** then skips to the boss so you can hand off the open bug plainly.
#
# **🧭 How to think about it**
#
# Failing here usually means one of three things: the cell (re-run parity), the pipeline (re-run the Quest 1 kit), or too little training for a tiny set.
#
# **⚠️ Traps**
#
# Don't mistake this for an experiment: it measures memorization, not recall of new sequences.

# %%
game.need("q9_parity")
TINY_PLAN4 = dict(hidden=64, lr=1e-2, batch=16, max_updates=400, time_cap_s=60, clip=1.0)
tiny = content_train[:16]
res_tiny4 = train_gru(2, tiny, tiny, TINY_PLAN4, seed=0)           # train == eval on purpose: memorization check
print(f"tiny GRU fit: {res_tiny4['updates']} updates, {res_tiny4['elapsed_s']:.1f}s, token acc {res_tiny4['val_token_acc']:.3f}, exact {res_tiny4['val_exact_acc']:.3f}")
TINY_OPEN_BUG = ""        # ONLY after an honest failed attempt: describe the unresolved bug here (30+ characters)
game.test("q10_tiny", lambda: _t4_tiny(res_tiny4))

# %% [markdown]
# ### The plan, the matching rule, and your prediction 🔮
#
# **Same gap, same budget, same width, same policy.** The checker enforces that your plan equals the handoff (no redesign mid-day):
#
# | Field | Must equal |
# |---|---|
# | `gap` | `HANDOFF_GAP` |
# | `max_updates` | `HANDOFF_UPDATES` |
# | `hidden` | the LSTM's hidden width (today's matching rule is **equal width**, and the table will say it's not parameter-matched) |
# | `lr`, `batch`, `clip` | the LSTM run's values (same policy) |
#
# You also pick `time_cap_s` and `seed`, and make your **prediction**: will the GRU's validation exact-match at this gap be `"better"`, `"similar"` (within ±0.02) or `"worse"` than the **LSTM's**, plus a confidence 1–5. The reveal comes after the run.

# %% [markdown]
# ### 🎯 QUEST 11 — Plan, matching rule, prediction
#
# **🤔 Why we need this**
#
# Writing the plan before the run is what makes the table a comparison and not a story. Equal width is today's chosen rule; stating it first keeps you from adjusting it later.
#
# **🧩 What it does, in plain words**
#
# Fill every `None` in `GRU_PLAN` (values come from your handoff), then run the cell.
#
# **🧭 How to think about it**
#
# Copy the matching values from `HANDOFF`. Choose a `time_cap_s` big enough that 500 updates finish (600 s is generous) and any `seed`.
#
# **⚠️ Traps**
#
# Once the run exists, the plan is locked. Don't change anything after seeing a number.

# %%
game.need("q10_tiny")
GRU_PLAN = {
    "gap": 20, "max_updates": 500, "time_cap_s": 600,
    "hidden": 64, "lr": 3e-3, "batch": 128, "clip": 1.0, "seed": 0,
    "prediction": "similar",      # "better" / "similar" / "worse" / "unclear"   (GRU vs the LSTM's val exact-match)
    "confidence": 2,      # 1..5
}
game.test("q11_plan", _t4_plan)

# %% [markdown]
# ### The run ❤️
#
# You have **ONE** token. The run uses your plan exactly, records the elapsed time, and saves the model so a Colab disconnect doesn't cost you the token.

# %%
game.need("q11_plan")
_CKPT_DIR = "/content" if os.path.isdir("/content") else "."
GRU_RUNS = []

def restore_gru_run():
    if GRU_RUNS or not game.s.get("runs"):
        return
    for rec in game.s["runs"]:
        try:
            m = CopyGRU(rec["hidden"], seed=rec["seed"]); m.load_state_dict(torch.load(rec["path"]))
            r2 = dict(rec); r2["model"] = m; GRU_RUNS.append(r2)
        except Exception as e:
            print("could not restore the GRU run ->", e)

def run_gru(plan):
    game.need("q11_plan")
    restore_gru_run()
    if GRU_RUNS or game.s.get("lives", 0) <= 0:
        print("💔 The single run token is spent. One run, one seed."); return None
    game.s["gru_started"] = True; game._save()
    game.spend_life()
    res = train_gru(plan["gap"], content_train, content_val, plan, seed=plan["seed"])
    path = f"{_CKPT_DIR}/gru_run0.pt"
    try: torch.save(res["model"].state_dict(), path)
    except Exception: path = None
    res.update(label="gru", hidden=plan["hidden"], seed=plan["seed"], path=path, params=sum(q.numel() for q in res["model"].parameters()))
    GRU_RUNS.append(res)
    game.s["runs"].append({k: v for k, v in res.items() if k not in ("model", "loss_hist")}); game._save()
    print(f"[gru] G={res['G']} | updates={res['updates']} | {res['elapsed_s']:.0f}s ({res['stopped_by']}) | "
          f"val token={res['val_token_acc']:.3f} | val exact={res['val_exact_acc']:.4f} | params={res['params']}")
    game.board()
    return res
print("run_gru ready. Tokens left:", game.s.get("lives"))

# %% [markdown]
# ### 🎯 QUEST 12 — The GRU run (1 token)
#
# **🤔 Why we need this**
#
# This is the one number the GRU contributes to the table. Everything before made it trustworthy.
#
# **🧩 What it does, in plain words**
#
# Run the cell: it performs the single run, reveals your Oracle call, and records time and parameters.
#
# **🧭 How to think about it**
#
# Look at the loss curve as well as the final number: a flat loss means 'did not learn within this budget', and that is information, not an embarrassment.
#
# **⚠️ Traps**
#
# Re-running does nothing: the token is spent once. If it stopped on the time cap, that's reported honestly in the table's budget row.

# %%
game.need("q11_plan")
restore_gru_run()
if not GRU_RUNS:
    run_gru(GRU_PLAN)
if GRU_RUNS:
    oracle_reveal_gru()
    print("loss: first 3 =", [round(v, 3) for v in GRU_RUNS[0]["loss_hist"][:3]], "| last 3 =", [round(v, 3) for v in GRU_RUNS[0]["loss_hist"][-3:]])
game.test("q12_run", _t4_run)

# %% [markdown]
# ### 🎯 QUEST 13 — Count three real parameter totals
#
# **🤔 Why we need this**
#
# 'Equal width ≠ parameter-matched.' To say anything about fairness you need the *real* numbers, from shapes: biases and the output head included.
#
# **🧩 What it does, in plain words**
#
# `count_params(model)` returns the total number of trainable numbers (an `int`).
#
# **Worked examples**
# - `nn.Linear(3, 2)`: weights 3×2 = 6, bias 2 → **8**.
# - At hidden size 16, from the formulas: RNN **568**, LSTM **1864**, GRU **1480**. (The GRU's `3·H²` recurrent block and its **two** bias vectors are both counted.)
#
# *(The LSTM here was built with one combined bias; `nn.LSTMCell` has two, +4H. The table counts **your** cells as built. The GRU needs both biases, Quest 8.)*
#
# **🧭 How to think about it**
#
# `.parameters()` gives every parameter; each has `.numel()`. Add them up.
#
# **⚠️ Traps**
#
# Your RNN class stores plain tensors and has a `.parameters()` **method** that returns a list. The same `sum(p.numel() for p in model.parameters())` works for all three.

# %% [markdown]
# **🧰 Toolbox**

# %%
lin = torch.nn.Linear(3, 2)
print([p.numel() for p in lin.parameters()])         # [6, 2]
print(sum(p.numel() for p in lin.parameters()))      # 8

# %%
game.need("q12_run")

def count_params(model):
    """
    PURPOSE : total number of trainable parameters in a model (head included).
    INPUT   : model with .parameters()
    OUTPUT  : int
    EXAMPLE : count_params(torch.nn.Linear(3, 2)) -> 8 ; at hidden 16: RNN 568, LSTM 1864, GRU 1480
    """
    return sum([p.numel() for p in model.parameters()])

# 👀 expected: 8, then 568 1864 1480
try:
    print(count_params(torch.nn.Linear(3, 2)), count_params(CopyRNN(16)), count_params(CopyLSTM(16)), count_params(CopyGRU(16)))
except NotImplementedError:
    print("(write the function first)")
game.test("q13_params", _t4_params)

# %%
game.need("q13_params")
for name, h, P in [("RNN", HANDOFF["rnn"]["hidden"], count_params(CopyRNN(HANDOFF["rnn"]["hidden"]))),
                   ("LSTM", HANDOFF["lstm"]["hidden"], count_params(CopyLSTM(HANDOFF["lstm"]["hidden"]))),
                   ("GRU", GRU_RUNS[0]["hidden"], count_params(CopyGRU(GRU_RUNS[0]["hidden"])))]:
    print(f"{name:5s} hidden={h:<4d} params={P:>7d}")
print("(equal width does NOT mean equal parameters: compare the three numbers)")

# %% [markdown]
# ### 🎯 QUEST 14 — The wall-time trap
#
# **🤔 Why we need this**
#
# The day forbids comparing your Python-loop time to a fused-library time as if it measured architecture speed. This quest makes sure you can say what the recorded times are *and aren't*.
#
# **🧩 What it does, in plain words**
#
# Your three cells are each stepped through time by a **Python `for` loop** you (or I) wrote. A library GRU runs fused, optimized kernels. Also, timings depend on this machine, other processes, and your code.
#
# So a time in the table is a **fact about this run of this code**, not a ranking of architectures.
#
# **🧭 How to think about it**
#
# Who wrote the loop being timed? What would change if a fused library ran it?
#
# **⚠️ Traps**
#
# Even among your own three, small differences can come from implementation details (how many matmuls, how many chunk calls).

# %% [markdown]
# **The question:** Your GRU run took 20% less wall time than your LSTM run. What can you responsibly say?
#
# - **a)** The GRU is architecturally faster than the LSTM
# - **b)** These are times from my own Python-loop implementations on this machine, so I can report them as recorded facts but not as architecture speed
# - **c)** Library fused times are directly comparable if the width is the same
# - **d)** Time doesn't matter, so don't record it

# %%
game.need("q13_params")
ANSWER = "b"
game.mcq("q14_time", ANSWER)

# %% [markdown]
# ### 🎯 QUEST 15 — Build the three-way table
#
# **🤔 Why we need this**
#
# The day's central artifact: one table where RNN, LSTM and GRU sit side by side, **with the matching rule stated**. The table doesn't pick a winner. It makes the comparison checkable.
#
# **🧩 What it does, in plain words**
#
# Write `build_table(handoff, gru_run)` returning a list of **3 rows** (order: **RNN, LSTM, GRU**). Each row is a dict:
#
# | key | meaning | where it comes from |
# |---|---|---|
# | `model` | `"RNN"`, `"LSTM"` or `"GRU"` | |
# | `hidden` | the width used | handoff / GRU run |
# | `updates` | updates actually run | handoff / GRU run |
# | `params` | real parameter count | `count_params` on a model built with that width |
# | `time_s` | wall time | handoff / GRU run |
# | `val_token` | validation token accuracy | handoff / GRU run |
# | `val_exact` | validation exact-match | handoff / GRU run |
#
# Then write `MATCHING_RULE`: one sentence saying **what was held equal** and what was not. It must state each hidden width, each update count, and that equal width is **not parameter-matched** (the parameter counts differ).
#
# *Example shape with made-up numbers (not yours):* "Same hidden width 64 and the same 500 updates for all three, but not parameter-matched: the parameter counts differ (5320, 19720, 15112)."
#
#
# **🧭 How to think about it**
#
# 1. `rnn = handoff["rnn"]`, `lstm = handoff["lstm"]`; the GRU values come from `gru_run`.
# 2. Build each row by copying the right numbers.
# 3. For `params`, build a model with the stated width and call `count_params`.
#
# **⚠️ Traps**
#
# - Copy numbers **exactly** (the checker compares them to your records).
# - Row order matters.

# %%
HANDOFF

# %%
game.need("q14_time")

def build_table(handoff, gru_run):
    def make_row(name, src, params):
        return {
            "model": name,
            "hidden": src["hidden"],
            "updates": src["updates"],
            "params": params,
            "time_s": src["elapsed_s"],
            "val_token": src["val_token_acc"],
            "val_exact": src["val_exact_acc"],
        }

    rnn, lstm = handoff["rnn"], handoff["lstm"]
    return [
        make_row("RNN",  rnn,     count_params(CopyRNN(rnn["hidden"]))),
        make_row("LSTM", lstm,    count_params(CopyLSTM(lstm["hidden"]))),
        make_row("GRU",  gru_run, count_params(CopyGRU(gru_run["hidden"]))),
    ]

MATCHING_RULE = "Same hidden width 64 and the same 500 updates but RNNs have 128  for all three, but not parameter-matched: the parameter counts differ."
try:
    TABLE = build_table(HANDOFF, GRU_RUNS[0])
except NotImplementedError:
    TABLE = None
    print("(write build_table first)")
game.test("q15_table", _t4_table)

# %%
game.need("q15_table")
print(f"{'model':5} | {'width':>5} | {'updates':>7} | {'params':>7} | {'time(s)':>7} | {'val token':>9} | {'val exact':>9}")
for r in TABLE:
    print(f"{r['model']:5} | {r['hidden']:>5} | {r['updates']:>7} | {r['params']:>7} | {r['time_s']:>7.0f} | {r['val_token']:>9.3f} | {r['val_exact']:>9.4f}")
print(f"\nchance:  token {1/NS:.3f}, exact {(1/NS)**M:.5f}")
print("matching rule:", MATCHING_RULE)

fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
names = [r["model"] for r in TABLE]
for a, key, title in zip(ax, ("params", "time_s", "val_exact"), ("parameters", "wall time (s)", "val exact-match")):
    a.bar(names, [r[key] for r in TABLE]); a.set_title(title); a.grid(axis="y", alpha=.3)
fig.suptitle("Side by side: bars are observations from one run each, not rankings", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 🐉 FINAL BOSS — Three sentences. No more, no less.
#
# **The day's finish:** an honest paragraph of exactly three sentences. They're entered as three fields so the checker can hold each to its job.
#
# | Field | Its job | Checked for |
# |---|---|---|
# | `sentence_1` | **what the table shows** | mentions RNN, LSTM and GRU; cites real numbers |
# | `sentence_2` | **one alternative explanation** | hedged (*may, might, could*) and names a concrete alternative: seeds, training budget, learning rate, parameters, width... |
# | `sentence_3` | **what you'd need before recommending any cell** | at least two of: more seeds, more runs, tuning the learning rate, longer training, repeating... |
#
# No sentence may use winner or overclaiming words (*wins, beats, outperform, proves, always, never, cannot...*).
#
# **Other fields** (checked against your own records, so they can't be invented): `parity_tol`, `parity_status`, `tiny_fit_status`, `gap`, `runs_used`, `updates_matched` (did RNN, LSTM and GRU all run the same number of updates?), `param_counts` for all three, `gru_time_s`, a `time_caveat` (say the times are from your own Python-loop implementations, not architecture speed), and `claims_winner = False`.
#
# *Example shape with made-up numbers (NOT yours):*
# > 1. "At G=NN with equal width, the RNN, LSTM and GRU reached validation exact-match 0.xx, 0.xx and 0.xx, with 5320, 19720 and 15112 parameters."
# > 2. "The GRU result may reflect its smaller parameter count or a training budget that suits it differently, rather than anything about the architecture itself."
# > 3. "Before recommending any cell I would need more seeds, more runs and some tuning of the learning rate for each."
#
# ---
#
# ### 🛑 If a stop rule is active
#
# If parity or the tiny fit was unresolved, the quests after it were skipped and the report is the **open-bug handoff**. Set `mode = "open_bug"` and fill `failed_stage` (`"parity"` or `"tiny_fit"`), `attempts`, `what_i_checked` (for parity: say whether you checked the **reset position**), and `next_step`. No claims like "fixed" or "works now": it's unresolved, and saying so plainly **is** the valid result.

# %%
game.need("q15_table")      # (skipped automatically if a stop rule is active)

REPORT = {
    "mode": "full",                 # "full"  (normal)   or   "open_bug"  (if a stop rule is active)

    # ---- mode == "full" ----
    "parity_tol": TOL, "parity_status": "passed", "tiny_fit_status": "learned",
    "gap": HANDOFF_GAP, "runs_used": 1, "updates_matched": True,
    "param_counts": {"rnn": 18824, "lstm": 19720, "gru": 15112},         # {"rnn": ..., "lstm": ..., "gru": ...}
    "gru_time_s":  GRU_RUNS[0]["elapsed_s"], "time_caveat":"These times come from my own Python-loop implementations on this machine, so they are recorded facts and not a ranking of architectures.", "claims_winner": False,
    "sentence_1": "the tabel of shows that token val of RNN , LSTM and GRU is 0.374 , 0.127 , 0.375 respectively thats what so measured differecces we get in out smaller runs and the val exect is not one that i would like to discus on rn for this small runs ", "sentence_2": "the LSTM and GRU could be able to perform better in those all val exect if we have tuned lr and expecialy more training budget and might the width of the Hidden layer could help but needs mroe runs to test and understand", "sentence_3": "i need to check more seeds and more runs and als playing with the lr for each and more type of data to cunclude anything ",

    # ---- mode == "open_bug" ----
    "failed_stage": None,         # "parity" or "tiny_fit"
    "attempts": None, "what_i_checked": "", "next_step": "",
}
if game.s["flags"].get("blocked"):
    print("🛑 Stop rule active:", game.s["flags"]["blocked"], "\n   → fill the open-bug fields and set mode = 'open_bug'.")
else:
    print("TOL:", TOL, "| gap:", HANDOFF_GAP, "| runs:", len(GRU_RUNS), "| tiny status:", game.s.get("tiny_status"))
game.test("boss", _t4_report)

# %% [markdown]
# ## 🏆 Handoff — evidence checklist, self-test, certificate
#
# The day's checklist, ticked automatically, plus a re-run of your own function checks ("your own notebook tests pass"). If a stop rule is active, skipped items show ⏭️ and the open bug is stated plainly.

# %%
game.need("boss")
selftest()
print()
evidence()
print()
PLAYER_NAME = "Hariom"
game.certificate(PLAYER_NAME, "built a GRU from raw ops, proved it against the reference, and compared three cells honestly")

# %% [markdown]
# ## ⭐ Side quests (optional, after the boss)

# %% [markdown]
# ### ⭐ Reset-position detective
#
# Below is a perfectly reasonable GRU that applies the reset **before** the hidden matrix (the original-paper convention). The parity golem is run against `nn.GRUCell` using **your** copy function. Read the numbers, then answer.

# %%
game.need("boss")
if game.s["flags"].get("blocked"):
    print("⏭️ Skipped: a stop rule is active, so the cell/parity pieces this puzzle relies on are not available.")
else:
    class ResetBeforeCell(MyGRUCell):
        def forward(self, x, h):
            xr, xz, xn = (x @ self.W_x + self.b_x).chunk(3, dim=-1)
            H = self.H
            r = torch.sigmoid(xr + h @ self.W_h[:, :H] + self.b_h[:H])
            z = torch.sigmoid(xz + h @ self.W_h[:, H:2 * H] + self.b_h[H:2 * H])
            n = torch.tanh(xn + (r * h) @ self.W_h[:, 2 * H:] + self.b_h[2 * H:])      # reset applied BEFORE the matrix
            return (1 - z) * n + z * h

    _ref_rb = torch.nn.GRUCell(4, 5); _rb = ResetBeforeCell(4, 5, seed=3)
    copy_to_reference(_rb, _ref_rb)
    _d = _parity_compute_gru(_rb, _ref_rb)
    _golem_rows([("outputs h", _d["h"]), ("input gradients", _d["dx"]), ("parameter gradients", _d["dp"])], TOL, "Parity Golem vs a reset-BEFORE cell")

# %% [markdown]
# **The question:** The golem is *not* defeated by this cell. What is going on?
#
# - **a)** The cell's math is broken, so it must be thrown away
# - **b)** It's a valid GRU variant with the reset applied before the hidden matrix; parity with PyTorch's reset-after convention fails by design, and that's bookkeeping rather than broken math
# - **c)** The gate order must be r | n | z
# - **d)** The biases are merged

# %%
game.need("boss")
ANSWER = "?"
game.mcq("s1_reset_detective", ANSWER)

# %% [markdown]
# ### ⭐ Find the param-matched GRU width
#
# If you wanted a GRU with **about the same number of parameters** as a given target (say, your LSTM's), what hidden width would that be? Write `matched_gru_hidden(target_params)`.
#
# For `CopyGRU`: `gru_params(H) = 3·NTOK·H + 3·H² + 6·H + H·NS + NS`. Try every `H` from 1 to 512 and return the one with the smallest `|gru_params(H) − target|`.
#
# *(A calculation only: no training. A param-matched run would be a separate, declared experiment, not part of today's table.)*

# %%
game.need("boss")

def matched_gru_hidden(target_params):
    """
    PURPOSE : the GRU hidden width whose CopyGRU parameter count is closest to target_params.
    INPUT   : target_params (int)
    OUTPUT  : int H in 1..512
    EXAMPLE : matched_gru_hidden(19720) -> 74   (about the size of a hidden=64 LSTM)
    """
    raise NotImplementedError

try:
    print(matched_gru_hidden(19720))                 # expected: 74
except NotImplementedError:
    print("(write the function first)")
game.test("s2_matched_width", _t4_s2)

# %% [markdown]
# ### ⭐ Quiz gauntlet: 5 practice questions
#
# At handoff you'll be quizzed (5 questions, one by one). This is a **practice run** on today's ideas. Each question maps to a quest. Answer with `"a"`, `"b"`, `"c"` or `"d"`.
#
# **1.** In `h_new = (1 − z) ⊙ n + z ⊙ h`, what does `z ≈ 0` do?
# - a) Keeps yesterday's state unchanged
# - b) Almost completely replaces the state with the candidate `n`
# - c) Zeroes the output
# - d) Makes the reset gate inactive
#
# **2.** Which convention does PyTorch use for the candidate?
# - a) `W_hn (r ⊙ h) + b_hn` (reset before the matrix)
# - b) no reset gate at all
# - c) `r ⊙ (W_hn h + b_hn)` (reset after the matrix)
# - d) `r ⊙ h` added to the input
#
# **3.** Three models share hidden width 64. What follows?
# - a) They have equal parameter counts
# - b) They have equal training speed
# - c) They are therefore a fair match
# - d) Their parameter counts still differ (RNN has 1 recurrent block, GRU 3, LSTM 4), so it's not parameter-matched
#
# **4.** Which statement about your recorded wall times is safe?
# - a) They're facts about my own Python-loop runs on this machine, not a ranking of architectures
# - b) They show which architecture is faster
# - c) They're comparable to a fused library implementation's time
# - d) They're meaningless, so omit them
#
# **5.** One run, one seed gave GRU 0.10 and LSTM 0.08 exact-match. What can you say?
# - a) The GRU is better
# - b) The LSTM is broken
# - c) It's an observation about these two runs; it doesn't establish a difference
# - d) The result is statistically significant

# %%
game.need("boss")
GAUNTLET = ["?", "?", "?", "?", "?"]      # five answers, e.g. ["a", "d", "b", "c", "a"]
game.test("s3_gauntlet", _t4_gauntlet)

# %% [markdown]
# ## Post-game: what you can now say, and what you can't
#
# **You can say** (from checks): *my GRU matches `nn.GRUCell` within TOL, in both copy directions, for outputs, input gradients and parameter gradients; the tiny fit learned (or the open bug is logged plainly).*
#
# **You may suggest** (from one run each): *at this gap and budget, the three cells scored X, Y and Z, with these parameter counts and wall times, under this matching rule.*
#
# **You may not say:** that any cell "wins", that equal width means a fair match, or that your Python-loop times measure architecture speed.
#
# ## What's next
#
# Day 21 is the **character-language-model pipeline**. Keep your table, your matching rule and your parameter counts. They are the baseline you'll point back to when the task changes.
