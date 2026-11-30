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
# # 🎮 W3 D2 (Day 17) — The Copy Task: how far can a vanilla RNN remember?
#
# **One-line goal:** measure how recall changes when the delay gets longer, without fooling yourself, and report what the numbers actually show.
#
# **Wall-clock plan (5–6 h):** read the big picture (15 min) → task code + loss/scores (2 h) → splits + X-ray (1 h) → training + tiny fit (1 h) → plan, sweep, plots (1 h) → report + side quests (1 h). Max 10 minutes per gap run.

# %% [markdown]
# ## 🎮 COPY-TASK QUEST — how this works
#
# Same game as Day 16, with a few new rules. **Each section is locked until you clear the quest before it.**
#
# | Mechanic | How it works |
# |---|---|
# | 🎯 **Quests** | 16 main quests (real code graded against references, or concept questions) |
# | 🔥 **Combo** | Flawless clears chain. Each one in a row raises the next flawless bonus (+5, +6, +7, then +8). A fail or a hint-clear breaks the chain |
# | 💡 **Hints** | `game.hint("q5_mce")` costs 3 XP each |
# | 🔬 **Pre-registration** | You write your experiment plan *before* training. It's fingerprinted. If you change it later the notebook knows |
# | 🐉 **Boss** | The honest report. It's graded against **your own** results and the day's rules, so overclaiming fails |
# | ⭐ **Side quests** | Three optional quests after the boss: stick to the plan, multi-seed sentinel, and the cheat experiment |
# | 🏆 **Certificate** | Needs the boss. Achievements depend on how you played |
# | 📋 **Evidence checklist** | Mirrors the day sheet's "Done when" list and ticks itself off |
#
# **You don't need a GPU.** Everything here is small. Colab CPU is fine.
#
# **Expect real work.** You'll write the encoder, the loss mask, the scorer, the splits, the gradient X-ray and the training loop yourself. The sweep results are whatever they are. The notebook never tells you what they "should" be.
#
#
# ### 📖 How every quest is laid out (new in this version)
#
# Each quest now has the same four parts, in this order:
#
# 1. **🤔 Why we need this**: the problem this function solves, so you know the *point* of it.
# 2. **🧩 What it does, in plain words**, with **input → output** and a **worked example with real numbers**.
# 3. **🧰 Toolbox**: a cell you can run *before* writing anything. It shows the exact PyTorch operations you'll need, on tiny data, with the output written next to each line.
# 4. **🧭 How to think about it**: the steps in words, plus the traps people fall into. Then the code cell with a docstring (purpose / input / output / example) and a "look at your output" line so you can compare with the expected answer *before* the hidden test runs.
#
# If anything is still unclear after that, that's a bug in the notebook, not in you.

# %% [markdown]
# ## 🧭 BIG PICTURE — read this first (5 minutes, it makes everything else click)
#
# ### What question are we answering?
#
# An RNN reads a sequence one step at a time and keeps a **memory** (the hidden state $h_t$). So here is a clean test of that memory:
#
# > Show the RNN **5 symbols**. Then make it **wait** for $G$ empty steps. Then say "**GO**" and ask it to **repeat the 5 symbols in order**.
#
# During the wait there is *nothing else to use*. If it gets the symbols right, the memory carried them across the gap. If the gap is too long and the answers get worse, the memory failed.
#
# Yesterday (Day 16) you saw *why* it might fail: gradients shrink when they travel back through many steps. Today you **measure** it for $G = 5, 10, 15, 20, 30$.
#
# ### Why so many careful rules?
#
# Because it is very easy to get a number that *looks* great and means nothing. Each function you write today closes one of these holes:
#
# | The hole | How it fools you | The function that closes it |
# |---|---|---|
# | **Leakage** | The answer is secretly shown again in the input, so there is no memory at all | `make_example`, `leaks_content` |
# | **Scoring BLANKs** | A model that says "BLANK" all the time looks 88% accurate | `blank_bait`, `masked_ce`, `scores` |
# | **Memorizing, not recalling** | Model has seen the test sequences in training | `make_splits` |
# | **Blaming the wrong cause** | "The gradient shrank, so that's why it failed" (maybe, maybe not) | `grad_norms_per_step`, Quests 14–15 |
# | **Changing the plan after seeing results** | You quietly pick the threshold that makes the story nice | the pre-registered `PLAN` |
# | **Overclaiming** | "RNNs can never remember" from one seed | the boss report checker |
#
# ### The pipeline: who calls whom
#
# ```
# make_splits ─────────────► content_train / content_val / content_test      (rows of 5 symbols)   [Quest 8]
#                                    │
# make_example, encode_batch ──► x : the input ids  (5 content + G BLANK + GO + 5 BLANK)          [Quest 2, 3]
#                                    │
# CopyRNN.forward(x) ──────────► logits : 8 scores (one per symbol) at EVERY position             [given]
#                                    │
# masked_ce(logits, content) ──► loss : ONE number, counting only the last 5 positions            [Quest 5]
#                                    │
# train_gap : repeat 500 times { loss → backward → clip → optimizer step }  ──► trained model      [Quest 10]
#                                    │
# scores(logits, content) ─────► token accuracy and exact-match accuracy                          [Quest 6]
#                                    │
# sweep over 5 gaps ──► plots ──► honest report                                                    [Quests 12–16]
# ```
#
# ### Mini glossary (come back here whenever a word is unfamiliar)
#
# | Word | Meaning here |
# |---|---|
# | **content symbol** | one of 8 "letters" with ids 0–7. The thing to remember |
# | **BLANK (id 8)** | the token for "keep waiting / nothing to say" |
# | **GO (id 9)** | the token that means "waiting is over, start repeating now" |
# | **gap G** | how many BLANK steps the model must wait between seeing and repeating |
# | **slot** | one position in the sequence. The **last 5 slots** are where the model must answer |
# | **logits** | the model's raw scores at one position: 8 numbers, one per symbol. Biggest = its guess |
# | **mask** | "only count these positions". Here: only the last 5 slots count |
# | **token accuracy** | fraction of single slots answered correctly |
# | **exact-match accuracy** | fraction of *whole sequences* where all 5 slots are right |
# | **update** | one step of learning: look at a batch, compute the loss, nudge the weights |
# | **split** | train (learn from), validation (tune/judge), test (open once at the end) |
# | **leakage** | information the model shouldn't have getting into its input |

# %%
import math, time, json, hashlib
import torch
import matplotlib.pyplot as plt

torch.manual_seed(0)
M, NS, BLANK, GO = 5, 8, 8, 9      # M symbols to remember | 8 content symbols (ids 0-7) | BLANK id | GO id
NTOK = 10                          # 8 content + BLANK + GO
SEED_RESULTS = {}                  # filled only by the optional multi-seed side quest

# ---- from Day 16 (your own version works too: paste yours over this one if you prefer)
def clip_by_global_norm(grads, max_norm):
    norm = torch.sqrt(sum((g ** 2).sum() for g in grads))
    if norm <= max_norm:
        return grads
    return [g * (max_norm / norm) for g in grads]

print(f"M={M} symbols to remember, {NS} content symbols, BLANK={BLANK}, GO={GO}")
print(f"baselines: token 1/{NS} = {1/NS:.3f}   |   exact-match (1/{NS})^{M} = {(1/NS)**M:.5f}")

# %%
#@title 🎮 Game engine — just run this cell { display-mode: "form" }
import json, os, time, hashlib, html, datetime
from IPython.display import HTML, display

def _h(key, ans):
    return hashlib.sha256(f"rnnquest:{key}:{ans}".encode()).hexdigest()[:10]

class QuestLocked(Exception):
    pass

class Game:
    ORDER = [('q1_recall', 'Recall before you code', 'Step 0', 10, False), ('q2_encode', 'Encode the task', 'Step 1', 25, False), ('q3_leak', 'Build the leak detector', 'Step 1', 15, False), ('q4_blankbait', 'The blank-bait trap', 'Step 1', 15, False), ('q5_mce', 'Masked cross-entropy', 'Step 2', 30, False), ('q6_scores', 'The honest scorekeeper', 'Step 2', 25, False), ('q7_tokexact', 'Token is not exact', 'Step 2', 15, False), ('q8_splits', 'Fixed, disjoint splits', 'Step 3', 30, False), ('q9_xray', 'Gradient X-ray', 'Step 4', 30, False), ('q10_train', 'The training loop', 'Step 5', 50, False), ('q11_tinyfit', 'Tiny short-gap fit', 'Step 5', 25, False), ('q12_plan', 'Pre-register the plan', 'Step 6', 20, False), ('q13_sweep', 'Run the gap sweep', 'Step 7', 30, False), ('q14_gradread', 'Read the gradient plot', 'Step 8', 15, False), ('q15_bothlow', 'Both curves low?', 'Step 8', 15, False), ('boss', 'BOSS: the honest report', 'Boss', 60, False), ('s1_plan', '⭐ Stick to the plan', 'Side', 20, True), ('s2_seeds', '⭐ Multi-seed sentinel', 'Side', 20, True), ('s3_leak', '⭐ The cheat experiment', 'Side', 20, True)]
    BONUS, COMBO_CAP, HINT_COST = 5, 3, 3
    NAMES = ["Tourist","Rookie","Sequence Cadet","Gap Walker","Memory Auditor","Copy Master","Legend"]
    FRACS = [0, .12, .28, .46, .64, .85]
    HINTS = {
 "q1_recall": [
  "Training loss is measured on sequences the model has already seen.",
  "Memory means producing the right answer for a sequence it has never seen."
 ],
 "q2_encode": [
  "Layout: M content symbols, G BLANKs, one GO, then M BLANK slots.",
  "x = list(content) + [BLANK]*G + [GO] + [BLANK]*M ; slots = positions of the last M entries"
 ],
 "q3_leak": [
  "Content symbols have ids 0..7. Where are they allowed to live?",
  "Look at x[M:] — is any id < 8 in there?"
 ],
 "q4_blankbait": [
  "Count positions: how many are BLANK-or-GO targets, out of the total length 2M+G+1?",
  "(M + G + 1) / (2*M + G + 1)"
 ],
 "q5_mce": [
  "Cross-entropy per slot = logsumexp(logits) - logit_of_the_true_class.",
  "Slice logits[:, -M:, :] first, so earlier positions cannot affect the loss at all."
 ],
 "q6_scores": [
  "Take argmax over the class dimension on the last M slots only.",
  "token = (pred == content).float().mean() ; exact = (pred == content).all(dim=1).float().mean()"
 ],
 "q7_tokexact": [
  "If each slot is right with probability 0.9 and slots are independent, all 5 must be right.",
  "0.9 ** 5"
 ],
 "q8_splits": [
  "There are 8**5 = 32768 possible sequences. Shuffle their indices once, then cut the permutation into three consecutive pieces.",
  "Disjoint is automatic when you slice one permutation. Convert an index to 5 base-8 digits with // and %."
 ],
 "q9_xray": [
  "Order: zero grads → forward with retain=True → masked loss → backward → read h.grad on every hidden state.",
  "return [h.grad.norm().item() for h in hs]"
 ],
 "q10_train": [
  "Each update: sample a batch → encode → forward → masked loss → zero_grad → backward → clip → step.",
  "Clip with your D1 function: grads = clip_by_global_norm([p.grad for p in model.parameters()], plan['clip']); then set p.grad = g for each pair."
 ],
 "q11_tinyfit": [
  "This is a memorization check, so more updates / larger lr / larger hidden all help.",
  "Try TINY_PLAN with hidden=64, lr=1e-2, max_updates=400."
 ],
 "q12_plan": [
  "Every field must be filled with a concrete value. Use SPLIT_SEED and SPLITS_HASH for the split fields.",
  "solved_if example: {'metric': 'val_exact_acc', 'min': 0.9}. Choose your own, but choose it NOW."
 ],
 "q13_sweep": [
  "Run the cell above and wait for all five gaps to finish.",
  "If it stops early on the time cap, that's allowed — it is reported, not hidden."
 ],
 "q14_gradread": [
  "Two separate statements: what the plot suggests, and what it can prove.",
  "A correlation in one diagnostic is not the same as an isolated cause."
 ],
 "q15_bothlow": [
  "Low on BOTH train and validation points away from 'it cannot remember new sequences'.",
  "Check the pipeline and the budget before the memory story."
 ],
 "boss": [
  "Compute everything from RESULTS and PLAN, not from memory of the printed table.",
  "solved = gaps where RESULTS[G][metric] >= min ; budget_matched = len({updates}) == 1"
 ],
 "s1_plan": [
  "If you did not declare a probe in PLAN before training, you may not run one now.",
  "This quest only checks that PLAN still matches the registered fingerprint."
 ],
 "s2_seeds": [
  "Run the cell above; it trains 3 seeds at SEED_GAP.",
  "Three distinct seeds are required."
 ],
 "s3_leak": [
  "Ask: where is the answer during the recall slots?",
  "If the answer is in the input at recall time, nothing needs to cross the gap."
 ]
}
    ANSWERS = {'q1_recall': 'd38ac9eb91', 'q7_tokexact': '50f9c08712', 'q14_gradread': '49a0cec864', 'q15_bothlow': 'a90fd1b603', 's3_leak': '1ea2b271e0'}

    def __init__(self):
        self.keys = [o[0] for o in self.ORDER]
        self.info = {o[0]: (o[1], o[2], o[3], o[4]) for o in self.ORDER}
        self.main = [k for k in self.keys if not self.info[k][3]]
        base = "/content" if os.path.isdir("/content") else "."
        self.path = os.path.join(base, "rnn_quest_d2_progress.json")
        self.s = {"done":{}, "tries":{}, "hints":{}, "t0":time.time(), "combo":0, "flags":{}}
        if os.path.exists(self.path):
            try: self.s.update(json.load(open(self.path)))
            except Exception: pass
        self.s.setdefault("flags", {}); self.s.setdefault("combo", 0)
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
        display(HTML(
            "<div style='border:1px solid #8886;border-radius:10px;padding:12px 16px;max-width:680px'>"
            f"<div style='font-size:18px'><b>🧙 Level {idx+1}: {name}</b></div>"
            f"<div style='margin:4px 0 2px'>{lvl_line}</div>{self._bar(lvl_frac,'#7e57c2')}"
            f"<div style='margin:10px 0 2px'>Main quests cleared: {done_main}/{total}</div>{self._bar(done_main/total,'#2e7d32')}"
            f"<div style='margin:8px 0'>{combo_line}</div>"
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
            print("🛠️ Not implemented yet. Write your code above, delete the `raise NotImplementedError` line, run again."); return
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
        self.s = {"done":{}, "tries":{}, "hints":{}, "t0":time.time(), "combo":0, "flags":{}}; self._save(); print("Progress reset.")

    def certificate(self, name="Player", line="did the experiment and reported it honestly"):
        self.need("boss")
        d = self.s["done"]
        ach = ["🩸 First Blood"]
        if sum(1 for v in d.values() if v.get("flawless")) >= 3: ach.append("⚡ Flawless Trio (3+ first-try clears)")
        if sum(v.get("hints", 0) for v in d.values()) == 0: ach.append("🧠 Hint-Free Run")
        if all(d[k].get("flawless") for k in self.main if k in d) and all(k in d for k in self.main): ach.append("💎 Perfectionist (every main quest first try, no hints)")
        if self.s["flags"].get("plan_registered"): ach.append("🔬 Pre-registered (plan locked before training)")
        if any(k in d for k in self.keys if self.info[k][3]): ach.append("🧪 Beyond the Brief (side quest cleared)")
        if d.get("boss", {}).get("flawless"): ach.append("🧑‍🔬 Honest Scientist (report right first try)")
        ach.append("🐉 Boss Slayer")
        mins = (time.time() - self.s["t0"]) / 60
        display(HTML(
            "<div style='border:3px double #b8860b;border-radius:14px;padding:22px 26px;max-width:680px;text-align:center'>"
            "<div style='font-size:13px;letter-spacing:3px;opacity:.7'>DAY 17 · CERTIFICATE OF COMPLETION</div>"
            f"<div style='font-size:26px;margin:8px 0'><b>{html.escape(name)}</b></div>"
            f"<div>{html.escape(line)}</div>"
            f"<div style='margin:10px 0;font-size:18px'>🏆 {self.level()[1]} · {self.xp} XP</div>"
            f"<div style='font-size:14px;line-height:1.7'>{'<br>'.join(ach)}</div>"
            f"<div style='margin-top:10px;font-size:12px;opacity:.7'>{datetime.date.today().isoformat()} · total elapsed ~{mins:.0f} min across sessions</div></div>"))

game = Game()
game.board()


# %%
#@title 🧪 Quest tests & lab helpers (hidden on purpose — honour system, no peeking) { display-mode: "form" }
def plan_fingerprint(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, default=str).encode()).hexdigest()[:12]

def _solved():
    thr = PLAN["solved_if"]
    return sorted(G for G, r in RESULTS.items() if r[thr["metric"]] >= thr["min"])

def _t_encode():
    for G_ in (0, 3, 10):
        content = [3, 0, 7, 7, 1]
        out = make_example(content, G_)
        assert isinstance(out, tuple) and len(out) == 2, "Return a tuple (x, loss_slots)."
        x, slots = out
        x = torch.as_tensor(x); L_ = M + G_ + 1 + M
        assert tuple(x.shape) == (L_,), f"G={G_}: expected length {L_} = 2M+G+1, got {tuple(x.shape)}"
        assert x[:M].tolist() == content, "The first M positions must be the content symbols."
        assert bool((x[M:M+G_] == BLANK).all()), "The wait region must be BLANK tokens only."
        assert x[M+G_].item() == GO, "GO must come right after the wait."
        assert bool((x[M+G_+1:] == BLANK).all()), "Recall slots must be BLANK only: content must NOT be fed again."
        assert list(slots) == list(range(L_ - M, L_)), f"loss_slots should be the final M positions {list(range(L_-M, L_))}, got {list(slots)}"

def _t_leak():
    x, _ = make_example([1, 2, 3, 4, 5], 6); x = torch.as_tensor(x)
    assert bool(leaks_content(x)) is False, "A clean example must return False."
    x2 = x.clone(); x2[-2] = 4
    assert bool(leaks_content(x2)) is True, "A content symbol in a recall slot must return True."
    x3 = x.clone(); x3[7] = 0
    assert bool(leaks_content(x3)) is True, "A content symbol inside the wait must return True."

def _t_blank():
    for G_, want in [(0, 6/11), (5, 11/16), (30, 36/41)]:
        got = blank_bait(G_)
        assert abs(float(got) - want) < 1e-6, f"blank_bait({G_}) should be {want:.4f}, you returned {got}"

def _t_mce():
    g = torch.Generator().manual_seed(5); B_, L_ = 4, 13
    logits = torch.randn(B_, L_, NS, generator=g); content = torch.randint(0, NS, (B_, M), generator=g)
    got = masked_ce(logits, content)
    ref = torch.nn.functional.cross_entropy(logits[:, -M:, :].reshape(-1, NS), content.reshape(-1))
    assert torch.allclose(got, ref, atol=1e-5), f"Value differs from the reference cross-entropy on the final M slots ({got.item():.4f} vs {ref.item():.4f})."
    logits2 = logits.clone(); logits2[:, :-M, :] = torch.randn(B_, L_ - M, NS, generator=g) * 10
    assert torch.allclose(masked_ce(logits2, content), got, atol=1e-6), "Loss changed when only NON-final positions changed: you are scoring slots you must not."
    lg = logits.clone().requires_grad_(); masked_ce(lg, content).backward()
    assert lg.grad[:, :-M, :].abs().max().item() == 0.0, "Gradient leaks into non-final positions."

def _t_scores():
    B_, L_ = 4, 12
    content = torch.tensor([[0,1,2,3,4],[1,1,1,1,1],[7,6,5,4,3],[2,2,2,2,2]])
    pred = content.clone(); pred[1, 0] = 0; pred[2, 0] = 0; pred[2, 1] = 0
    logits = torch.randn(B_, L_, NS) * 5                     # garbage everywhere ...
    for b in range(B_):
        for j in range(M):
            logits[b, L_ - M + j] = -10.0; logits[b, L_ - M + j, pred[b, j]] = 10.0   # ... except the final M slots
    tok, ex = scores(logits, content)
    assert abs(float(tok) - 17/20) < 1e-6, f"token accuracy should be 0.85, got {float(tok):.4f}"
    assert abs(float(ex) - 0.5) < 1e-6, f"exact-match should be 0.5, got {float(ex):.4f}"

def _t_splits():
    a = make_splits(123); b = make_splits(123); c = make_splits(124)
    tr, va, te = a
    assert tuple(tr.shape) == (4096, M) and tuple(va.shape) == (1024, M) and tuple(te.shape) == (1024, M), "Shapes must be (4096,5), (1024,5), (1024,5)."
    assert int(tr.min()) >= 0 and int(tr.max()) <= NS - 1, "Symbols must be 0..7."
    w = torch.tensor([8**4, 8**3, 8**2, 8, 1])
    k = [set((t.long() * w).sum(1).tolist()) for t in (tr, va, te)]
    assert [len(s) for s in k] == [4096, 1024, 1024], "A split contains repeated sequences."
    assert not (k[0] & k[1]) and not (k[0] & k[2]) and not (k[1] & k[2]), "Splits overlap: they must be disjoint."
    assert all(torch.equal(x, y) for x, y in zip(a, b)), "Same seed must give identical splits."
    assert not torch.equal(a[0], c[0]), "A different seed must give a different split."

def _t_xray():
    net = CopyRNN(16, seed=1)
    g = torch.Generator().manual_seed(3); content = torch.randint(0, NS, (1, M), generator=g)
    G_ = 4; x = encode_batch(content, G_); L_ = 2 * M + G_ + 1
    norms = grad_norms_per_step(net, x, content, G_)
    assert isinstance(norms, (list, tuple)) and len(norms) == L_, f"Return one norm per time step: expected {L_} numbers."
    assert all(math.isfinite(float(v)) for v in norms), "Non-finite gradient norm."
    assert float(norms[-1]) > 0, "The last step has its own loss term: its gradient must be > 0."
    assert float(norms[0]) > 0, "Gradient must reach the very first step (nothing may be detached)."

def _t_train_gap():
    g = torch.Generator().manual_seed(9)
    Ctr = torch.randint(0, NS, (64, M), generator=g); Cva = torch.randint(0, NS, (32, M), generator=g)
    P = dict(hidden=16, lr=1e-2, batch=16, max_updates=5, time_cap_s=30, clip=1.0)
    r1 = train_gap(2, Ctr, Cva, P, seed=7)
    for k in ("model", "updates", "elapsed_s", "stopped_by", "loss_hist", "val_token_acc", "val_exact_acc"):
        assert k in r1, f"result dict is missing '{k}'"
    assert r1["updates"] == 5 and r1["stopped_by"] == "updates", f"expected 5 updates stopped by 'updates', got {r1['updates']} / {r1['stopped_by']}"
    assert len(r1["loss_hist"]) == 5, "loss_hist needs one loss per update."
    assert not torch.allclose(r1["model"].W_hh, CopyRNN(16, seed=7).W_hh), "Weights never changed: is opt.step() being called?"
    r2 = train_gap(2, Ctr, Cva, P, seed=7)
    assert torch.allclose(r1["model"].W_hh, r2["model"].W_hh, atol=1e-6), "Same seed + same data must reproduce the same weights."
    r3 = train_gap(2, Ctr, Cva, dict(P, time_cap_s=0.0), seed=7)
    assert r3["stopped_by"] == "time" and r3["updates"] < 5, "Time cap not respected: with time_cap_s=0 the run must stop by 'time' before 5 updates."

def _t_tiny(res):
    assert res["updates"] > 0, "No updates ran."
    assert res["val_token_acc"] >= 0.9, f"Tiny fit only reached token accuracy {res['val_token_acc']:.2f}. Memorizing 16 short-gap sequences must work: raise updates / lr / hidden in TINY_PLAN, or re-check your loss mask."

def _t_plan():
    need = ["gaps","max_updates","time_cap_s","seed","split_hash","init_seed","hidden","lr","batch","clip","solved_if"]
    if any(PLAN[k] is None for k in need): raise NotImplementedError
    assert sorted(PLAN["gaps"]) == [5, 10, 15, 20, 30], "The day sheet fixes the gaps: G in {5, 10, 15, 20, 30}."
    assert 1 <= PLAN["max_updates"] <= 500, "Shared update cap must be between 1 and 500."
    assert 1 <= PLAN["time_cap_s"] <= 600, "Per-run time cap must be at most 600 s (10 min)."
    assert PLAN["seed"] == SPLIT_SEED and PLAN["split_hash"] == SPLITS_HASH, "Record the real split seed and hash (SPLIT_SEED, SPLITS_HASH)."
    s = PLAN["solved_if"]
    assert isinstance(s, dict) and s.get("metric") in ("val_exact_acc", "val_token_acc") and 0 < s.get("min", -1) <= 1, "solved_if needs {'metric': 'val_exact_acc' or 'val_token_acc', 'min': a number in (0,1]}."
    pg = PLAN.get("probe_gap", "none")
    assert pg == "none" or (isinstance(pg, int) and pg > 30), "probe_gap must be 'none' or ONE integer gap larger than 30."
    assert not game.s.get("sweep_started"), "The sweep already started. A plan written after training is not a plan."
    game.s["plan_hash"] = plan_fingerprint(PLAN); game.s["plan_time"] = time.time(); game.flag("plan_registered")

def _t_sweep():
    assert "RESULTS" in globals() and set(RESULTS) == set(PLAN["gaps"]), "Run the sweep for every gap in PLAN."
    for G, r in RESULTS.items():
        for k in ("updates","elapsed_s","stopped_by","val_token_acc","val_exact_acc","grad_norms_trained","grad_norms_init"):
            assert k in r, f"G={G}: missing '{k}'"
        assert 0 <= r["val_token_acc"] <= 1 and 0 <= r["val_exact_acc"] <= 1, f"G={G}: accuracy out of range."
        assert r["updates"] <= PLAN["max_updates"], f"G={G}: more updates than the cap."
        assert len(r["grad_norms_trained"]) == 2 * M + G + 1, f"G={G}: need one gradient norm per time step."

def _t_report():
    R = REPORT
    if R["tested_gaps"] is None: raise NotImplementedError
    gaps = sorted(PLAN["gaps"]); solved = _solved(); unsolved = sorted(set(gaps) - set(solved))
    assert sorted(R["tested_gaps"]) == gaps, "tested_gaps must be exactly the gaps you trained."
    assert sorted(R["solved_gaps"]) == solved, f"solved_gaps must follow YOUR pre-registered rule {PLAN['solved_if']}: re-check RESULTS."
    assert sorted(R["unsolved_gaps"]) == unsolved, "unsolved_gaps = tested gaps that did not meet your rule."
    matched = len({r["updates"] for r in RESULTS.values()}) == 1
    assert R["budget_matched"] == matched, "budget_matched is True only if every gap ran the same number of updates."
    if not matched:
        assert R["disclosed_mismatch"] is True, "Update counts differ across gaps: you must disclose it (disclosed_mismatch=True)."
    assert R["seeds_per_gap"] == 1 or SEED_RESULTS, "seeds_per_gap can only exceed 1 if you actually ran the multi-seed side quest."
    if R["collapse_claimed"]:
        assert unsolved, "You claim a collapse, but every gap met your own rule."
        assert matched, "No collapse claim from an untracked or unequal budget."
        assert all(len(SEED_RESULTS.get(G, [])) >= 3 for G in unsolved), "A collapse claim needs >= 3 seeds at every unsolved gap."
    s = R["one_sentence_result"]
    assert isinstance(s, str) and len(s) >= 40, "Write one real sentence (at least 40 characters)."
    assert str(min(gaps)) in s and str(max(gaps)) in s, "State the tested range (smallest and largest gap) in your sentence."
    assert any(ch.isdigit() for ch in s), "Cite at least one number from your results."
    bad = [w for w in ("proves", "always", "never", "cannot", "can't", "impossible") if w in s.lower()]
    assert not bad, f"Overclaiming words found: {bad}. One setup, one seed, one budget does not support that."

def _t_s1():
    assert plan_fingerprint(PLAN) == game.s.get("plan_hash"), "PLAN differs from what you registered before training. Do not edit a plan after seeing results; disclose changes in your report."
    if PLAN.get("probe_gap", "none") != "none":
        assert "PROBE" in globals() and PROBE["G"] == PLAN["probe_gap"], "Run the declared probe (cell above)."

def _t_s2():
    assert SEED_RESULTS, "Run the multi-seed cell first."
    ok = [G for G, v in SEED_RESULTS.items() if len({r["seed"] for r in v}) >= 3]
    assert ok, "Need results from >= 3 distinct seeds at one gap."

def results_table():
    print(f"{'gap':>4} | {'updates':>7} | {'time(s)':>7} | {'stopped':>7} | {'val token':>9} | {'val exact':>9} | {'train token':>11}")
    for G in sorted(RESULTS):
        r = RESULTS[G]
        print(f"{G:>4} | {r['updates']:>7} | {r['elapsed_s']:>7.0f} | {r['stopped_by']:>7} | {r['val_token_acc']:>9.3f} | {r['val_exact_acc']:>9.4f} | {r.get('train_token_acc', float('nan')):>11.3f}")
    print(f"baselines: token {1/NS:.3f}, exact {(1/NS)**M:.5f}")

def selftest():
    ok = True
    for name, fn in [("make_example", _t_encode), ("leaks_content", _t_leak), ("blank_bait", _t_blank), ("masked_ce", _t_mce),
                     ("scores", _t_scores), ("make_splits", _t_splits), ("grad_norms_per_step", _t_xray), ("train_gap", _t_train_gap)]:
        try: fn(); print("✅", name)
        except Exception as e: ok = False; print("❌", name, "→", e)
    game.flag("selftest", ok)
    return ok

def evidence():
    f = game.s["flags"]; d = game.s["done"]
    items = [("Encoded/decoded example + loss slots shown; no content leaked into recall", f.get("example") and "q3_leak" in d),
             ("Tiny short-gap fit learns", "q11_tinyfit" in d),
             ("Fixed 4096/1024/1024 splits from a recorded seed, reused across gaps", f.get("splits") and f.get("plan_registered")),
             ("All five gaps trained under the stated update/time policy (mismatches disclosed)", "q13_sweep" in d and "boss" in d),
             ("Token-vs-gap and exact-vs-gap plots + one diagnostic gradient check", f.get("plots")),
             ("Honest report: solvable range stated, no forced collapse story", "boss" in d),
             ("Your own notebook tests pass before handoff", f.get("selftest"))]
    for text, ok in items:
        print(("✅ " if ok else "⬜ ") + text)


# %% [markdown]
# ## Step 0 — Recall (write it down first)
#
# Two facts to have in your head before touching code. Write them in your own words on paper.
#
# 1. **The one-step RNN Jacobian** from Day 16: $\dfrac{\partial h_t}{\partial h_{t-1}} = \operatorname{diag}(1-h_t^2)\,W_{hh}$. A gradient that crosses a gap of $G$ steps goes through a product of about $G$ of these, which is why it can shrink or blow up.
# 2. **Training loss is not recall.** Training loss is measured on sequences the model already saw. Recall means getting it right on sequences it has **never** seen.

# %% [markdown]
# ### 🎯 QUEST 1 — Recall before you code
#
# **🤔 Why we need this**
#
# Everything today is built to measure *recall*, not *memorization*. This question checks you have that distinction before we start.
#
# **🧩 What it does, in plain words**
#
# Think of a student. If they memorize last year's exam questions, they'll score 100% on those. That says nothing about whether they understand the subject. The only fair test uses **new questions**.
#
# Training loss is the "last year's questions" score. Validation accuracy on **unseen** sequences is the "new questions" score.
#
# **🧭 How to think about it**
#
# Read the four options and ask of each: *is this measured on sequences the model has already seen, or on new ones?*
#
# **⚠️ Traps**
#
# - Option **a)** sounds natural but confuses 'fits what it saw' with 'remembers new things'.

# %% [markdown]
# **The question:** A model reaches near-zero training loss on the copy task. What does that tell you about recall?
#
# - **a)** It has learned to remember new sequences
# - **b)** The gradient is stable across the gap
# - **c)** Only that it fits sequences it has already seen; recall must be measured on new, held-out sequences
# - **d)** Nothing: near-zero loss is impossible on this task

# %%
ANSWER = "c"      # "a", "b", "c" or "d"
game.mcq("q1_recall", ANSWER)

# %% [markdown]
# ## Step 1 — The exact task you will build
#
# - **8 content symbols** (ids 0–7), plus two special input tokens: `BLANK` (id 8) and `GO` (id 9).
# - **M = 5** symbols to remember.
# - **Input layout, exact:** `5 content + G BLANKs + GO + 5 BLANK slots`, so the length is $L = 2M + G + 1 = 11 + G$.
# - In the last 5 slots the model must **output the original 5 symbols in order**.
#
# ```
# position :   0 .. 4      5 .. 5+G-1     5+G     5+G+1 .. 5+G+5
# input    :  c0 c1 c2 c3 c4   BLANK × G     GO      BLANK BLANK BLANK BLANK BLANK
# scored   :   -  -  -  -  -        -         -       ✔     ✔     ✔     ✔     ✔   → must output c0..c4
# ```
#
# Example with G = 3 (ids; 8 = BLANK, 9 = GO):
#
# ```
# [3, 0, 7, 7, 1,  8, 8, 8,  9,  8, 8, 8, 8, 8]      length 14 = 11 + 3
#  └─ content ──┘  └ wait ┘  GO  └── recall slots ──┘
# ```
#
# **The key restriction:** the content is shown **once**, at the start, and **never again**. The only way to answer is to carry it across the gap in the hidden state.

# %% [markdown]
# ### 🎯 QUEST 2 — Encode the task
#
# **🤔 Why we need this**
#
# The model only understands numbers in a fixed layout. If the layout is off by even one position (GO in the wrong place, content repeated, wrong length), every result later in the notebook is meaningless, and you'd never know. So we build the layout once, carefully, and check it.
#
# **🧩 What it does, in plain words**
#
# `make_example(content, G)` builds **one** input sequence.
#
# - **Input:** `content` = the 5 symbols to remember, e.g. `[3, 0, 7, 7, 1]`; `G` = how many BLANK steps to wait.
# - **Output:** a pair `(x, loss_slots)`:
#   - `x` = a `LongTensor` of ids with length $2\cdot5 + G + 1$
#   - `loss_slots` = the list of positions that will be **scored** (always the last 5)
#
# **Worked example** `make_example([3,0,7,7,1], 3)`:
#
# | positions | 0–4 | 5–7 | 8 | 9–13 |
# |---|---|---|---|---|
# | what goes there | `3,0,7,7,1` | `8,8,8` (G=3 BLANKs) | `9` (GO) | `8,8,8,8,8` (5 BLANKs) |
#
# So `x = [3,0,7,7,1, 8,8,8, 9, 8,8,8,8,8]` (length 14) and `loss_slots = [9,10,11,12,13]`.
#
# **🧭 How to think about it**
#
# 1. Build the pieces as Python lists: the content, then `[BLANK]*G`, then `[GO]`, then `[BLANK]*M`.
# 2. Join them into one list and turn it into a tensor of integers.
# 3. The scored slots are the **last M positions**: if the total length is `L`, they are positions `L-M` up to `L-1`.
#
# **⚠️ Traps**
#
# - **Off by one:** GO sits at position `M + G` (it comes right *after* the G BLANKs).
# - Content must appear **only** in the first 5 positions. The last 5 slots are BLANK, not the answer.
# - `x` must hold integers (ids), not floats.

# %% [markdown]
# **🧰 Toolbox: run this cell first.** It shows the operations you need, with the output written next to each line.

# %%
a = [3, 0, 7]
b = [8] * 3                          # [8] * 3  repeats an item: [8, 8, 8]
print(a + b + [9])                   # joining lists: [3, 0, 7, 8, 8, 8, 9]

t = torch.tensor(a + b + [9])        # list of ints -> tensor
print(t)                             # tensor([3, 0, 7, 8, 8, 8, 9])
print(t.dtype, t.shape)              # torch.int64  torch.Size([7])    (int64 = LongTensor, what we need)

L = len(t)                           # 7
list(range(L - 5, L))         # [5, 6]   <- the last 2 positions. For us it's the last M = 5.

# %%
M


# %%
def make_example(content, G):
    """
    PURPOSE : build ONE input sequence for the copy task (the model's 'homework sheet').
    INPUT   : content = list of 5 symbols (0..7) | G = number of BLANK steps to wait
    OUTPUT  : (x, loss_slots)
                x          = LongTensor of ids, length 2*5 + G + 1
                loss_slots = list of the positions that get scored (the last 5)
    EXAMPLE : make_example([3,0,7,7,1], 3)
                -> x = [3,0,7,7,1, 8,8,8, 9, 8,8,8,8,8]    loss_slots = [9,10,11,12,13]
    """
    x = content + G * [BLANK] + [GO] + [BLANK] * 5
    len_x = len(x)
    loss_slots = list(range(len_x -5 , len_x))


    return (x, loss_slots)


# 👀 look at your output; compare with the EXAMPLE in the docstring
try:
    print(make_example([3, 0, 7, 7, 1], 3))
except NotImplementedError:
    print("(write the function first)")
game.test("q2_encode", _t_encode)

# %%

# %% [markdown]
# ### 🎯 QUEST 3 — Build the leak detector
#
# **🤔 Why we need this**
#
# The one forbidden move in this experiment is **feeding the answer to the model again** during recall. If that happens, the model can just copy what it sees, and its high accuracy says *nothing* about memory. The day sheet asks you to **prove** no content leaks, so we build a detector.
#
# **🧩 What it does, in plain words**
#
# `leaks_content(x)` looks at one encoded example and answers **True** (leak!) or **False** (clean).
#
# Rule: content symbols (ids 0–7) are only allowed in the **first 5 positions**. After that, only BLANK (8) and GO (9) may appear.
#
# **Worked examples**
# - clean: `[3,0,7,7,1, 8,8,8, 9, 8,8,8,8,8]` → after position 4 there are only 8s and one 9 → **False**
# - leaky: `[3,0,7,7,1, 8,8,8, 9, 8,8,4,8,8]` → a **4** is hiding in a recall slot → **True**
#
# **🧭 How to think about it**
#
# 1. Take only the part of `x` **after the first M positions** (a slice).
# 2. Ask: is any id in that part smaller than 8? (BLANK = 8 and GO = 9 are not content.)
# 3. Return a plain Python `True`/`False`.
#
# **⚠️ Traps**
#
# - Don't check the first M positions; content is *supposed* to be there.
# - Returning a tensor like `tensor(True)` usually works, but `bool(...)` is safest.

# %% [markdown]
# **🧰 Toolbox**

# %%
x = torch.tensor([3, 0, 7, 7, 1, 8, 8, 9, 8, 4])
print(x[5:])                 # tensor([8, 8, 9, 8, 4])           everything from position 5 on (a slice)
print(x[5:] < 8)             # tensor([False, False, False, False,  True])    element-wise comparison
print((x[5:] < 8).any())     # tensor(True)                      "is at least one of them True?"
print(bool((x[5:] < 8).any()))   # True                          turn it into a plain Python bool

# %%
any(x[5:] < 8)

# %%
game.need("q2_encode")

def leaks_content(x):
    """
    PURPOSE : detect the forbidden move, content symbols reappearing after the first 5 positions.
    INPUT   : x = 1-D LongTensor, ONE encoded example
    OUTPUT  : True if any id < 8 appears at position >= 5, else False
    EXAMPLE : [3,0,7,7,1, 8,8,8, 9, 8,8,8,8,8]  -> False
              [3,0,7,7,1, 8,8,8, 9, 8,8,4,8,8]  -> True
    """
    if all(x[:5] > 8):
      return True
    elif any(x[5:] < 8):
      return True
    else:
      return False
# 👀 expected: False, then True
try:
    print(leaks_content(torch.tensor([3,0,7,7,1, 8,8,8, 9, 8,8,8,8,8])),
          leaks_content(torch.tensor([3,0,7,7,1, 8,8,8, 9, 8,8,4,8,8])))
except NotImplementedError:
    print("(write the function first)")
game.test("q3_leak", _t_leak)

# %% [markdown]
# ### Proof of layout (the day sheet asks for this)
#
# This cell (given) prints one encoded example, its decoded form, the loss slots and the target, and runs **your** leak detector on it. It also defines `encode_batch`, a fast version of your `make_example` that builds a whole batch at once, and checks the two agree.

# %%
game.need("q3_leak")

def encode_batch(content, G):
    # vectorized version of make_example for a whole batch: (B, M) -> (B, L)
    B = content.shape[0]; L = 2 * M + G + 1
    x = torch.full((B, L), BLANK, dtype=torch.long)
    x[:, :M] = content
    x[:, M + G] = GO
    return x

def decode(x):
    return " ".join("GO" if t == GO else ("_" if t == BLANK else str(int(t))) for t in x)

def show_example(content, G):
    x, slots = make_example(content, G); x = torch.as_tensor(x)
    print("encoded :", x.tolist())
    print("decoded :", decode(x))
    print("length  :", len(x), f"(= 2*{M} + {G} + 1)")
    print("loss slots (positions scored):", list(slots))
    print("target at those slots        :", list(content))
    print("leak detector says leaked?   :", bool(leaks_content(x)))
    print("content ids seen after position", M - 1, ":", [int(t) for t in x[M:] if t < NS], "(must be empty)")
    return x

_c = [3, 0, 7, 7, 1]
for _G in (3, 10):
    x_demo = show_example(_c, _G); print()
    assert torch.equal(encode_batch(torch.tensor([_c]), _G)[0], x_demo), "encode_batch disagrees with your make_example"
game.flag("example")
print("encode_batch matches make_example ✔")

# %% [markdown]
# ### 🎯 QUEST 4 — The blank-bait trap
#
# **🤔 Why we need this**
#
# Why do we score **only the last 5 slots**? Because if we scored every position, a model that learned *nothing* could still look great. This quest makes you **compute exactly how great**, so you'll never trust a number that includes BLANK positions.
#
# **🧩 What it does, in plain words**
#
# Imagine a lazy scoring rule that checks **every** position of the sequence:
# - the first $M+G+1$ positions (content, wait, GO): the "right answer" is just BLANK/nothing
# - the last $M$ positions: the real content
#
# A model that outputs **BLANK at every position** gets the first group right and the last group wrong. `blank_bait(G)` returns what fraction of **all** positions it gets right.
#
# **Worked example** `G = 5`:
# - total length $L = 2\cdot5 + 5 + 1 = 16$
# - positions where "BLANK" is correct: $5 + 5 + 1 = 11$
# - answer: $11 / 16 = 0.6875$, so a model with **zero memory** looks 69% accurate!
# - for `G = 0`: $6/11 = 0.5454\ldots$
#
# **🧭 How to think about it**
#
# 1. Compute the total number of positions $L$.
# 2. Compute how many of them a "BLANK always" model gets right.
# 3. Divide, and return a float.
#
# **⚠️ Traps**
#
# - Don't forget the GO position: it counts as a 'nothing to say yet' position.

# %% [markdown]
# **🧰 Toolbox:** this one is just arithmetic. A quick check by hand:

# %%
M = 5
G = 5
L = 2 * M + G + 1
print("L =", L)                # 16
print("right positions =", M + G + 1)   # 11
print((M + G + 1) / L)         # 0.6875

# %%
game.need("q3_leak")

def blank_bait(G):
    """
    PURPOSE : show how good a ZERO-memory model looks if BLANK positions were scored.
    INPUT   : G = gap length
    OUTPUT  : float in [0, 1]
    EXAMPLE : blank_bait(5) -> 0.6875      blank_bait(0) -> 0.5454...
    """
    L = 2 * M + G + 1
    right_p = M + G + 1

    return right_p / L


# 👀 expected: 0.6875 and 0.5454...
try:
    print(blank_bait(5), blank_bait(0))
except NotImplementedError:
    print("(write the function first)")
game.test("q4_blankbait", _t_blank)

# %%
game.need("q4_blankbait")
for _G in (5, 15, 30):
    print(f"G={_G:2d}: a model with ZERO memory would look {blank_bait(_G):.0%} accurate if BLANK positions were scored")

# %% [markdown]
# ## Step 2 — Model, loss mask, scores
#
# The model is the plain vanilla RNN from Day 16, adapted:
#
# $$h_t = \tanh(\text{onehot}(x_t)\,W_{xh} + h_{t-1} W_{hh} + b_h), \qquad \text{logits}_t = h_t W_{hy} + b_y \in \mathbb{R}^{8}$$
#
# - A one-hot input times $W_{xh}$ is just **row lookup** `W_xh[x_t]`.
# - The hidden state starts at **zero for every sequence**, so the state is reset between sequences automatically.
# - There is **no `.detach()` anywhere**, so the gradient can travel the full length of the wait.
#
# **What the model outputs:** at *every* position it produces 8 numbers (logits), one score per symbol. The biggest score is its guess. Shape: `(B, L, 8)`, meaning batch × positions × symbols.
#
# The class below is given (your Day 16 cell, adapted). `forward(..., retain=True)` keeps the gradient of every hidden state, which you'll need for the X-ray quest.

# %%
game.need("q4_blankbait")

class CopyRNN:
    def __init__(self, hidden, seed=0):
        g = torch.Generator().manual_seed(seed)
        k = 1.0 / math.sqrt(hidden)
        u = lambda *shape: (torch.rand(*shape, generator=g) * 2 - 1) * k
        self.H = hidden
        self.W_xh, self.W_hh, self.b_h = u(NTOK, hidden), u(hidden, hidden), u(hidden)
        self.W_hy, self.b_y = u(hidden, NS), u(NS)
        for p in self.parameters():
            p.requires_grad_()

    def parameters(self):
        return [self.W_xh, self.W_hh, self.b_h, self.W_hy, self.b_y]

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def forward(self, x_ids, retain=False):
        # x_ids: (B, L) long  ->  logits (B, L, NS), hs: list of L hidden states (B, H)
        B, L = x_ids.shape
        h = torch.zeros(B, self.H)            # reset for every sequence: fresh zeros each call
        hs = []
        for t in range(L):
            h = torch.tanh(self.W_xh[x_ids[:, t]] + h @ self.W_hh + self.b_h)   # NO detach here, ever
            if retain:
                h.retain_grad()
            hs.append(h)
        logits = torch.stack(hs, 1) @ self.W_hy + self.b_y
        return logits, hs

net = CopyRNN(32)
lg, hs = net.forward(encode_batch(torch.randint(0, NS, (4, M)), 6))
print("logits:", tuple(lg.shape), "(batch=4, positions=17, symbols=8) | hidden states:", len(hs))

# %% [markdown]
# ### 🎯 QUEST 5 — Masked cross-entropy
#
# **🤔 Why we need this**
#
# Training works by making **one number**, the loss, smaller. The loss must measure exactly what we care about: *"how wrong were the answers in the last 5 slots?"*
#
# If the loss also counted the wait positions, the model would be rewarded for saying "BLANK" there, and the whole experiment would be polluted. The **mask** ("only the last 5") is what keeps it honest.
#
# **🧩 What it does, in plain words**
#
# `masked_ce(logits, content)` returns one number: the average "wrongness" over the last 5 slots of every sequence in the batch.
#
# - **Inputs:** `logits` shape `(B, L, 8)`: 8 scores at every position. `content` shape `(B, 5)`: the true symbols.
# - **Output:** a single scalar tensor.
#
# **How "wrongness" is measured for ONE slot** (cross-entropy):
#
# $$\ell = \log\sum_c e^{z_c} - z_{\text{true}}$$
#
# where $z_c$ are the 8 scores and $z_{\text{true}}$ is the score of the correct symbol.
#
# **Feel for the numbers**
#
# | the model's scores at one slot | loss |
# |---|---|
# | all 8 scores equal (pure guessing) | $\log 8 = 2.0794$ |
# | correct symbol has score 10, others 0 (confident and right) | about **0.0003** |
# | a wrong symbol has score 10, correct has 0 (confident and wrong) | about **10** |
#
# So: lower loss = more confident in the right answer.
#
# **🧭 How to think about it**
#
# 1. **Slice** the logits to the last M positions only → shape `(B, 5, 8)`. This one line is the mask.
# 2. Compute `logsumexp` over the last dimension (the 8 symbols) → shape `(B, 5)`.
# 3. Pick out the score of the **correct** symbol at each slot → shape `(B, 5)`.
# 4. Subtract (step 2 − step 3), then take the **mean** over everything.
#
# **⚠️ Traps**
#
# - If you don't slice first, changing logits at other positions changes your loss. The test checks for that.
# - `logsumexp` needs `dim=-1` (over the symbols), not over positions.
# - Use the mean, not the sum.

# %% [markdown]
# **🧰 Toolbox: run it. Each line shows what the operation does on tiny data.**

# %%
z = torch.zeros(8)
print(torch.logsumexp(z, dim=0))                 # tensor(2.0794)  = log(8): the loss of pure guessing

logits = torch.tensor([[[1., 2., 3.],
                        [4., 5., 6.]]])          # shape (1, 2, 3) = (batch, positions, symbols)
print(logits[:, -1:, :].shape)                   # torch.Size([1, 1, 3])   slicing: keep only the LAST position
print(torch.logsumexp(logits, dim=-1))           # tensor([[3.4076, 6.4076]])  one number per position, shape (1, 2)

y = torch.tensor([[2, 0]])                       # true symbol at each of the 2 positions, shape (1, 2)
print(logits.gather(-1, y.unsqueeze(-1)))        # tensor([[[3.], [4.]]])   gathers logits[0,0,2]=3 and logits[0,1,0]=4
print(logits.gather(-1, y.unsqueeze(-1)).squeeze(-1))   # tensor([[3., 4.]])   shape (1, 2) again

# %%
game.need("q4_blankbait")

def masked_ce(logits, content):
    """
    PURPOSE : the training loss: how wrong the answers are, counting ONLY the last 5 slots.
    INPUT   : logits  (B, L, 8)  scores at every position
              content (B, 5)     the true symbols
    OUTPUT  : one scalar tensor (mean cross-entropy over B*5 slots)
    EXAMPLE : all-zero logits -> log(8) = 2.0794, whatever the content is
    """
    last_M = logits[:, -M:, :]
    lse = torch.logsumexp(last_M, dim=-1)
    picked = last_M.gather(-1, content.unsqueeze(-1)).squeeze(-1)
    per_slot = lse - picked
    return per_slot.mean()
# 👀 expected: tensor(2.0794), then ~0.0003, then ~10.0
try:
    c = torch.tensor([[0, 1, 2, 3, 4]])
    print(masked_ce(torch.zeros(1, 7, 8), c))                       # guessing
    good = torch.zeros(1, 7, 8)
    for j, s in enumerate([0, 1, 2, 3, 4]): good[0, 2 + j, s] = 10.0     # confident and RIGHT in the last 5 slots
    print(masked_ce(good, c))
    bad = torch.zeros(1, 7, 8); bad[0, 2:, 7] = 10.0                     # confident and WRONG
    print(masked_ce(bad, c))
except NotImplementedError:
    print("(write the function first)")
game.test("q5_mce", _t_mce)

# %% [markdown]
# ### 🎯 QUEST 6 — The honest scorekeeper
#
# **🤔 Why we need this**
#
# Loss tells the *model* how to improve, but *you* need numbers a human can read: "what fraction did it get right?". We report two, because they tell very different stories (Quest 7 explains why).
#
# **🧩 What it does, in plain words**
#
# `scores(logits, content)` returns `(token_acc, exact_acc)`, both computed on the **last 5 slots only**.
#
# - The model's **guess** at a slot = the symbol with the biggest score (`argmax`).
# - **token accuracy** = fraction of *single slots* guessed right.
# - **exact-match accuracy** = fraction of *whole sequences* where **all 5** slots are right.
#
# **Worked example (2 sequences)**
# - sequence A: true `[0,1,2,3,4]`, guessed `[0,1,2,3,4]` → 5/5 right, exact ✅
# - sequence B: true `[5,5,5,5,5]`, guessed `[5,5,5,2,5]` → 4/5 right, exact ❌
# - token accuracy = (5 + 4) / 10 = **0.9**
# - exact-match = 1 / 2 = **0.5**
#
# **🧭 How to think about it**
#
# 1. Slice the last M positions → `(B, 5, 8)`.
# 2. `argmax` over the symbol dimension → guesses, shape `(B, 5)`.
# 3. Compare with `content` → a True/False table `(B, 5)`.
# 4. Token accuracy = mean of that whole table. Exact = for each sequence "are all 5 True?" then mean.
# 5. Return two Python floats.
#
# **⚠️ Traps**
#
# - `argmax` must be over the **last** dimension (`dim=-1`), the symbols.
# - Booleans need `.float()` before `.mean()`.

# %% [markdown]
# **🧰 Toolbox**

# %%
lg = torch.tensor([[[0., 5., 1.],
                    [9., 0., 0.]]])              # (1 sequence, 2 positions, 3 symbols)
pred = lg.argmax(dim=-1)
print(pred)                                      # tensor([[1, 0]])   the biggest score at each position
truth = torch.tensor([[1, 2]])
ok = pred == truth
print(ok)                                        # tensor([[ True, False]])
print(ok.float().mean())                         # tensor(0.5000)    fraction of single slots right
print(ok.all(dim=1))                             # tensor([False])   was the WHOLE sequence right?
print(ok.all(dim=1).float().mean())              # tensor(0.)        exact-match

# %%
game.need("q5_mce")

def scores(logits, content):
    """
    PURPOSE : the honest numbers: token accuracy and exact-match, on the last 5 slots only.
    INPUT   : logits (B, L, 8) | content (B, 5)
    OUTPUT  : (token_acc, exact_acc) as floats
    EXAMPLE : 2 sequences, 5/5 right and 4/5 right -> (0.9, 0.5)
    """
    lg = logits[:, -M: , :]
    pred = lg.argmax(dim = -1)
    ok = pred == content
    token_acc = ok.float().mean()
    exact_acc = ok.all(dim=1).float().mean()
    return (float(token_acc), float(exact_acc))

# 👀 expected: (0.9, 0.5)
try:
    truth = torch.tensor([[0,1,2,3,4], [5,5,5,5,5]])
    guess = torch.tensor([[0,1,2,3,4], [5,5,5,2,5]])
    lg = torch.zeros(2, 7, 8)
    for b in range(2):
        for j in range(5): lg[b, 2 + j, guess[b, j]] = 10.0
    print(scores(lg, truth))
except NotImplementedError:
    print("(write the function first)")
game.test("q6_scores", _t_scores)

# %% [markdown]
# ### 🎯 QUEST 7 — Token is not exact
#
# **🤔 Why we need this**
#
# One of the day's four questions. It explains why we always report **both** numbers and never say 'the model is 90% accurate' without saying which kind.
#
# **🧩 What it does, in plain words**
#
# Imagine 5 coin flips, each lands heads with probability 0.9. The chance that **all five** are heads is not 90%. You multiply: $0.9 \times 0.9 \times 0.9 \times 0.9 \times 0.9$.
#
# Same here: if each slot is right 90% of the time **independently**, all 5 right at once is a much smaller number.
#
# **🧭 How to think about it**
#
# Compute $0.9^5$ on a calculator, then look for the closest option.
#
# **⚠️ Traps**
#
# This assumes mistakes are independent across slots. Real models can be correlated, but it's the right first estimate.

# %% [markdown]
# **The question:** A model gets **90% token accuracy** with $M = 5$. If its mistakes are independent across slots, roughly what **exact-match** accuracy should you expect?
#
# - **a)** 90%
# - **b)** about 59%
# - **c)** about 45%
# - **d)** about 81%

# %%
game.need("q6_scores")
ANSWER = "b"
game.mcq("q7_tokexact", ANSWER)

# %% [markdown]
# ## Step 3 — Fixed, disjoint splits from a recorded seed
#
# There are only $8^5 = 32768$ possible content sequences. If you just sample random sequences with repeats, the **same** sequence can land in both training and validation. Then "recall" is secretly memorization.
#
# So: draw **unique** sequences once, cut them into **4096 train / 1024 validation / 1024 test**, **disjoint**, and use the **same splits for every gap and every later model** (including Day 18's LSTM).

# %% [markdown]
# ### 🎯 QUEST 8 — Fixed, disjoint splits
#
# **🤔 Why we need this**
#
# To judge recall honestly, the validation and test sequences must be ones the model **never trained on**. And to compare gaps (and later the LSTM) fairly, everyone must use the **exact same** splits. A recorded seed makes that repeatable.
#
# **🧩 What it does, in plain words**
#
# `make_splits(seed)` returns three tensors `(train, val, test)`:
#
# | split | shape | used for |
# |---|---|---|
# | train | `(4096, 5)` | learning |
# | val | `(1024, 5)` | judging recall for the report |
# | test | `(1024, 5)` | opened **once** at the very end (Day 18+) |
#
# Each row is a sequence of 5 symbols (0–7). Rules: no duplicate rows inside a split, **no row in two splits**, and the same seed always gives the same answer.
#
# **The trick:** think of every sequence as a 5-digit number in **base 8** (digits 0–7):
#
# | index | sequence |
# |---|---|
# | 5 | `[0,0,0,0,5]` |
# | 8 | `[0,0,0,1,0]` |
# | 32767 | `[7,7,7,7,7]` |
#
# There are exactly 32768 of them. **Shuffle the numbers 0…32767 once**, take the first 4096 as train, the next 1024 as val, the next 1024 as test, then convert each index to its 5 digits. Overlap is impossible because you're slicing one shuffled list.
#
# **🧭 How to think about it**
#
# 1. Make a seeded random generator, then a random permutation of `0..32767`.
# 2. Slice it into three consecutive pieces.
# 3. Convert each piece (a vector of indices) into `(n, 5)` digits using `//` and `%` (see the toolbox).
# 4. Return `(train, val, test)`.
#
# **⚠️ Traps**
#
# - Use the **generator** (`generator=g`) or the result won't be repeatable.
# - Cut **one** permutation into three pieces; don't call `randperm` three times.

# %% [markdown]
# **🧰 Toolbox**

# %%
g = torch.Generator().manual_seed(0)
perm = torch.randperm(10, generator=g)
print(perm)                           # a shuffled 0..9; the SAME shuffle every time you run this (because of the seed)
print(perm[:4], perm[4:7])            # slicing it into consecutive pieces

idx = torch.tensor([5, 8, 32767])     # index -> 5 base-8 digits
digits = torch.stack([(idx // 8 ** (4 - k)) % 8 for k in range(5)], dim=1)
print(digits)
# tensor([[0, 0, 0, 0, 5],
#         [0, 0, 0, 1, 0],
#         [7, 7, 7, 7, 7]])

# %%
game.need("q7_tokexact")

def make_splits(seed, n_train=4096, n_val=1024, n_test=1024):
    """
    PURPOSE : draw UNIQUE content sequences once and split them into disjoint train / val / test.
    INPUT   : seed (int)
    OUTPUT  : (train, val, test): LongTensors of shape (4096,5), (1024,5), (1024,5), symbols 0..7
    EXAMPLE : same seed twice -> identical splits ; no row appears in two splits
    """
    g = torch.Generator().manual_seed(seed)

    total = n_train + n_val + n_test
    idx = torch.randperm(8 ** 5, generator=g)
    print(idx[n_train:][:n_val] )

    train = torch.stack([(idx[:n_train] // 8 ** (4 - k)) % 8 for k in range(5)], dim=1)
    val =  torch.stack([(idx[n_train : n_train + n_val] // 8 ** (4 - k)) % 8 for k in range(5)], dim=1)
    test = torch.stack([(idx[n_train + n_val:][:n_test] // 8 ** (4 - k)) % 8 for k in range(5)], dim=1)
    return (train, val, test)

# 👀 expected: three shapes, then 0 overlapping rows
try:
    tr, va, te = make_splits(0)
    print(tr.shape, va.shape, te.shape)
    print("rows in both train and val:", len(set(map(tuple, tr.tolist())) & set(map(tuple, va.tolist()))))
except NotImplementedError:
    print("(write the function first)")
game.test("q8_splits", _t_splits)

# %%
game.hint('q8_splits')

# %%
game.need("q8_splits")
SPLIT_SEED = 1717                                            # the recorded seed
content_train, content_val, content_test = make_splits(SPLIT_SEED)
SPLITS_HASH = hashlib.sha256(torch.cat([content_train, content_val, content_test]).numpy().tobytes()).hexdigest()[:10]
print("train/val/test:", tuple(content_train.shape), tuple(content_val.shape), tuple(content_test.shape))
print("recorded seed:", SPLIT_SEED, "| splits fingerprint:", SPLITS_HASH, "(you'll put both in your plan)")
game.flag("splits")

# %% [markdown]
# ## Step 4 — Gradient X-ray (and proof that nothing is detached)
#
# **The picture:** after the model answers, the loss says "you were wrong by this much". `loss.backward()` then sends a *blame signal* backward through time: "how much did each earlier hidden state $h_t$ contribute to that error?" That signal at step $t$ is $\partial L/\partial h_t$.
#
# - If it is **big** at step $t$: the model gets a strong learning signal about what happened at $t$.
# - If it is **tiny** at early steps: the model barely learns anything about the content symbols (this is the *vanishing-gradient* story).
# - If it is **exactly 0** at step 0: something cut the graph (a `.detach()`), so it's a **no-detach proof** too.

# %% [markdown]
# ### 🎯 QUEST 9 — Gradient X-ray
#
# **🤔 Why we need this**
#
# We want to *see* how much learning signal reaches the early time steps (where the content symbols are) for different gaps. This is the diagnostic plot the day asks for. It also double-checks that your pipeline never detaches anything.
#
# **🧩 What it does, in plain words**
#
# `grad_norms_per_step(model, x_ids, content, G)` returns a **list with one number per time step**: the length (norm) of $\partial L/\partial h_t$.
#
# - **Input:** the model, encoded input `x_ids` `(1, L)`, the `content` `(1, 5)`, and the gap `G`.
# - **Output:** a list of `L = 2*5 + G + 1` floats. For `G=4` that's 15 numbers.
# - Expect: the last numbers (near the loss) are bigger; the first numbers (the content symbols) can be much smaller, and for long gaps *very* small.
#
# **Why `retain=True`?** The hidden states are *intermediate* tensors. PyTorch normally throws away their gradients to save memory. `model.forward(x, retain=True)` tells it to keep them, so `h.grad` exists after `backward()`.
#
# **🧭 How to think about it**
#
# Five things, in this order:
# 1. Clear old gradients: `model.zero_grad()`.
# 2. Run `model.forward(x_ids, retain=True)`. You get `logits` and `hs`.
# 3. Compute the loss with **your** `masked_ce`.
# 4. `loss.backward()`.
# 5. For each `h` in `hs`, take `h.grad.norm().item()`; collect them into a list.
#
# **⚠️ Traps**
#
# - Forgetting `retain=True` → `h.grad` is `None` → *"NoneType has no attribute norm"*.
# - Not clearing grads → old values pile up.

# %% [markdown]
# **🧰 Toolbox: see `retain_grad` in the smallest possible example.**

# %%
w = torch.tensor([2.0], requires_grad=True)

h = w * 3                         # an INTERMEDIATE tensor (like a hidden state), h = 6
h.retain_grad()                   # "keep my gradient"
loss = (h ** 2).sum()             # loss = 36
loss.backward()
print(h.grad)                     # tensor([12.])  = dL/dh = 2h = 12. We kept it.

h2 = w * 3                        # same thing but WITHOUT retain_grad
(h2 ** 2).sum().backward()
print(h2.grad)                    # None (with a UserWarning): PyTorch threw it away

print(h.grad.norm().item())       # 12.0   <- how you turn a gradient into one number

# %%
game.need("q8_splits")

def grad_norms_per_step(model, x_ids, content, G):
    """
    PURPOSE : measure how big dLoss/dh_t is at EVERY time step (the learning signal reaching each step).
    INPUT   : model (CopyRNN) | x_ids (1, L) | content (1, 5) | G
    OUTPUT  : list of L floats (one norm per time step)
    EXAMPLE : G=4 -> L=15 -> a list of 15 positive numbers; the last ones are usually the biggest
    STEPS   : clear grads -> forward(retain=True) -> masked_ce -> backward -> read h.grad.norm() for each h
    """
    model.zero_grad()
    logits , hs = model.forward(x_ids, retain=True)
    loss = masked_ce(logits , content)
    loss.backward()
    out = [h.grad.norm().item() for h in hs]

    return out

# 👀 expected: 15, then 15 positive numbers
try:
    _net = CopyRNN(16, seed=1); _c = torch.randint(0, NS, (1, M))
    _n = grad_norms_per_step(_net, encode_batch(_c, 4), _c, 4)
    print(len(_n)); print([round(v, 6) for v in _n])
except NotImplementedError:
    print("(write the function first)")
game.test("q9_xray", _t_xray)

# %% [markdown]
# ## Step 5 — The training loop (with a budget)
#
# One run = **one fresh vanilla RNN for one gap**. The rules:
#
# - **Shared update cap** (up to 500 per gap) **and** a **10-minute wall-clock cap** per run.
# - If a run stops early on the clock, **record both the elapsed time and the update count**. Never call endpoints "update-matched" when they aren't.
# - The same recorded seed and initialization for every gap.
# - Hidden state is reset per sequence (our `forward` starts from zeros) and **nothing is detached**.
# - Adam on the raw tensors is fine; the *model* is yours.

# %% [markdown]
# ### 🎯 QUEST 10 — The training loop
#
# **🤔 Why we need this**
#
# This is the **engine of the whole experiment**. Every gap you test goes through this function: build a fresh model, train it under a budget, evaluate on unseen sequences, report numbers. If it's wrong, every result is wrong.
#
# **🧩 What it does, in plain words**
#
# `train_gap` already does the setup (fresh model, optimizer, random generator, timer) and the evaluation at the end. **You write the middle: one training update, repeated.**
#
# **One update, in plain words:** pick 128 random training sequences → encode them → let the model guess → measure the loss → compute gradients → keep gradients from exploding (clip) → nudge the weights.
#
# **The `plan` dict** holds the settings: `plan["batch"]` (how many sequences per update, e.g. 128), `plan["clip"]` (gradient clipping threshold, e.g. 1.0), `plan["max_updates"]`, `plan["time_cap_s"]`, `plan["lr"]`, `plan["hidden"]`.
#
# **The order of operations matters:**
#
# | # | What | Why it must be here |
# |---|---|---|
# | 1 | sample a batch | new data each update |
# | 2 | encode → forward → loss | the model guesses, we measure |
# | 3 | `opt.zero_grad()` | clear old gradients **before** computing new ones |
# | 4 | `loss.backward()` | compute the gradients |
# | 5 | clip | between backward and step |
# | 6 | `opt.step()` | actually change the weights |
# | 7 | `updates += 1`, save the loss | bookkeeping for the budget and the report |
#
# **Your four TODOs map to this:** TODO 1 = step 1, TODO 2 = step 2, TODO 3 = steps 3–6, TODO 4 = step 7.
#
# **🧭 How to think about it**
#
# - TODO 1: `torch.randint(low, high, (batch,), generator=rng)` gives random row numbers; index `content_train` with them (see the toolbox).
# - TODO 2: `encode_batch(content, G)`, then `model.forward(x)`, then `masked_ce(logits, content)`.
# - TODO 3: use the function names from the table. Clip with your `clip_by_global_norm`: pass it the list `[p.grad for p in model.parameters()]`, then put the returned tensors back into `p.grad`.
# - TODO 4: increase `updates`, append `loss.item()` to `loss_hist`.
#
# **⚠️ Traps**
#
# - Calling `zero_grad()` **after** `backward()` wipes the gradients you just computed.
# - Forgetting `opt.step()`: the weights never change (the test catches it).
# - Forgetting `updates += 1`: the loop never ends.

# %% [markdown]
# **🧰 Toolbox**

# %%
rng = torch.Generator().manual_seed(0)
ids = torch.randint(0, 100, (4,), generator=rng)    # 4 random integers in [0, 100)
print(ids)                                          # repeatable: same numbers each run because of the seed

data = torch.arange(10).reshape(5, 2)               # a tiny "dataset" with 5 rows
print(data[torch.tensor([0, 3])])                   # tensor([[0, 1], [6, 7]])   picks rows 0 and 3

# %%
game.need("q9_xray")

def train_gap(G, content_train, content_val, plan, seed):
    """
    PURPOSE : train ONE fresh vanilla RNN for gap G under the budget, then evaluate on unseen sequences.
    INPUT   : G | content_train (4096,5) | content_val (1024,5) | plan (settings dict) | seed
    OUTPUT  : dict with the trained model, update count, elapsed time, why it stopped, loss history, accuracies
    """
    model = CopyRNN(plan["hidden"], seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=plan["lr"])
    rng = torch.Generator().manual_seed(seed + 1)
    t0 = time.time(); updates = 0; stopped_by = "updates"; loss_hist = []

    rng = torch.Generator().manual_seed(seed)
    while updates < plan["max_updates"]:
        if time.time() - t0 >= plan["time_cap_s"]:
            stopped_by = "time"; break
        # TODO 1: sample a batch of content sequences, shape (B, M), using rng          (table step 1)
        idx = torch.randint(0, content_train.shape[0], (plan["batch"],), generator=rng)   # (B,) random row numbers
        content = content_train[idx]                                                      # (B, 5) the sequences
        # TODO 2: encode, forward, masked loss                                           (table step 2)
        x = encode_batch(content, G)
        logits , _ = model.forward(x)
        loss = masked_ce(logits, content)
        # TODO 3: zero_grad, backward, clip, opt.step()                                  (table steps 3-6)
        opt.zero_grad()
        loss.backward()
        grads = clip_by_global_norm([p.grad for p in model.parameters()], plan["clip"])
        for p, g in zip(model.parameters(), grads):
          p.grad = g
        opt.step()
        # TODO 4: updates += 1 ; loss_hist.append(loss.item())
        updates += 1
        loss_hist.append(loss.item())

    elapsed = time.time() - t0
    with torch.no_grad():                                   # ---- evaluation (given)
        lv, _ = model.forward(encode_batch(content_val, G));  v_tok, v_ex = scores(lv, content_val)
        sub = content_train[:1024]
        lt, _ = model.forward(encode_batch(sub, G));          t_tok, t_ex = scores(lt, sub)
    return {"G": G, "model": model, "updates": updates, "elapsed_s": elapsed, "stopped_by": stopped_by,
            "loss_hist": loss_hist, "val_token_acc": float(v_tok), "val_exact_acc": float(v_ex),
            "train_token_acc": float(t_tok), "train_exact_acc": float(t_ex)}

game.test("q10_train", _t_train_gap)

# %% [markdown]
# ### Tiny short-gap fit: *prove the task convention before spending budget*
#
# Before the real sweep, fit a **tiny set of short-gap sequences** (16 sequences, $G=2$). A vanilla RNN must be able to **memorize** this. It validates your **encoding, mask, scores and loop**. It says **nothing about recall of new sequences**, because we train and evaluate on the same 16.
#
# If it doesn't learn, the bug is in your pipeline, **not** in memory length. That's why we do this *first*: it saves you from spending 50 minutes on a broken sweep.

# %% [markdown]
# ### 🎯 QUEST 11 — Tiny short-gap fit
#
# **🤔 Why we need this**
#
# A cheap sanity check (a few seconds) before the expensive sweep. If this fails, something upstream is broken.
#
# **🧩 What it does, in plain words**
#
# Run the cell below. It trains on 16 sequences with `G=2` and measures accuracy on those same 16. **Pass condition: token accuracy ≥ 0.9.** You may edit `TINY_PLAN`.
#
# **🧭 How to think about it**
#
# If it fails: raise `max_updates`, try a larger `lr` or `hidden`; if it still fails, re-check `masked_ce` and `scores` (the two usual suspects).
#
# **⚠️ Traps**
#
# Don't confuse this with an experiment. It's a smoke test for your code.

# %%
game.need("q10_train")
TINY_PLAN = dict(hidden=64, lr=1e-2, batch=16, max_updates=400, time_cap_s=60, clip=1.0)
tiny = content_train[:16]
res_tiny = train_gap(2, tiny, tiny, TINY_PLAN, seed=0)         # train == eval on purpose: this is a memorization check
print(f"tiny fit: {res_tiny['updates']} updates, {res_tiny['elapsed_s']:.1f}s, token acc {res_tiny['val_token_acc']:.3f}, exact {res_tiny['val_exact_acc']:.3f}")
game.test("q11_tinyfit", lambda: _t_tiny(res_tiny))

# %% [markdown]
# ## Step 6 — Write the plan BEFORE training
#
# This is the habit that separates an experiment from a story. You fill in `PLAN` **now**, before you see a single sweep result. Once it passes, it's **fingerprinted**; if you edit it later the notebook notices.
#
# **An analogy:** a teacher announces the pass mark *before* marking the exams. If they pick it afterwards, they can make any result look good.

# %% [markdown]
# ### 🎯 QUEST 12 — Pre-register the plan
#
# **🤔 Why we need this**
#
# Without a pre-written plan it's too easy (even by accident) to choose the threshold, the budget or the gaps *after* seeing which story looks nice. The plan locks those choices in advance.
#
# **🧩 What it does, in plain words**
#
# Replace every `None` in `PLAN`. Here is what each field means and a **reasonable value** (the choices are yours; these are sensible starting points):
#
# | Field | Meaning | Suggested value |
# |---|---|---|
# | `gaps` | which gaps to test (fixed by the day sheet) | `[5, 10, 15, 20, 30]` |
# | `max_updates` | the shared update cap | `500` (max allowed) |
# | `time_cap_s` | per-run wall-clock cap in seconds | `600` (10 min, max allowed) |
# | `seed` | the recorded split seed | `SPLIT_SEED` |
# | `split_hash` | proof you reuse the same splits | `SPLITS_HASH` |
# | `init_seed` | recorded initialization/batch seed, same for every gap | e.g. `0` |
# | `hidden` | RNN hidden size | e.g. `128` |
# | `lr` | learning rate | e.g. `3e-3` |
# | `batch` | sequences per update | e.g. `128` |
# | `clip` | gradient clipping threshold | e.g. `1.0` |
# | `solved_if` | the rule that decides whether a gap counts as "solved" | e.g. `{"metric": "val_exact_acc", "min": 0.9}` |
# | `probe_gap` | optional ONE larger-gap probe (an integer > 30), declared **now** | `"none"` (safest) |
#
# **`solved_if` is the important one.** You are deciding in advance what "it works" means. `val_exact_acc ≥ 0.9` is strict. `val_token_acc ≥ 0.9` is more forgiving. Pick, write it down, and live with it.
#
# **🧭 How to think about it**
#
# Fill every field, run the cell. If the test complains, the message tells you which rule you broke.
#
# **⚠️ Traps**
#
# Once the sweep has started the plan is locked. Editing it afterwards is exactly what this exercise forbids; you would have to disclose it in the report.

# %%
game.need("q11_tinyfit")

PLAN = {
    "gaps": [5, 10, 15, 20, 30],          # list of gaps
    "max_updates": 500,   # shared cap, <= 500
    "time_cap_s": 600,    # per-run wall-clock cap in seconds, <= 600
    "seed": SPLIT_SEED,          # recorded split seed
    "split_hash": SPLITS_HASH,    # fingerprint of the splits you printed above
    "init_seed": 0,     # recorded initialization seed (same start for every gap)
    "hidden": 128, "lr": 3e-3, "batch": 128, "clip": 1.0,
    "solved_if": {"metric": "val_exact_acc", "min": 0.9},     # {"metric": ..., "min": ...}  chosen BEFORE seeing results
    "probe_gap": "none",   # "none", or ONE integer > 30 declared now
}
game.test("q12_plan", _t_plan)

# %% [markdown]
# ## Step 7 — The gap sweep
#
# **What happens when you run the next cell:** for each gap in your plan, it trains one fresh RNN with `train_gap` (your function), evaluates on unseen validation sequences, and also measures the diagnostic gradient norms for **one fixed sequence** (the first validation sequence, the same at every gap), both **at initialization** and **after training**.
#
# **What the printed line means:**
#
# ```
# G=10 | updates=500 | 31s (updates) | val token=0.XXX | val exact=0.XXXX
#        ↑ how many        ↑ time and why it stopped        ↑ the two honest scores on unseen data
# ```
#
# Results are saved after each gap, so if Colab disconnects you resume instead of starting over. If capped runs end at different update counts, the report must say so.

# %%
game.need("q12_plan")
game.s["sweep_started"] = True; game._save()
if plan_fingerprint(PLAN) != game.s.get("plan_hash"):
    print("⚠️  PLAN changed after registration. That is a deviation: disclose it in your report.")

_RES_PATH = "/content/d2_results.json" if __import__("os").path.isdir("/content") else "./d2_results.json"
_saved = {}
try:
    _blob = json.load(open(_RES_PATH))
    if _blob.get("plan_hash") == plan_fingerprint(PLAN):
        _saved = _blob["results"]; print("↩️  resuming: gaps already done =", sorted(map(int, _saved)))
except Exception:
    pass

RESULTS = {}
diag_content = content_val[:1]                                 # ONE fixed diagnostic sequence, reused at every gap
for G in PLAN["gaps"]:
    if str(G) in _saved:
        RESULTS[G] = _saved[str(G)]; r = RESULTS[G]
    else:
        r = train_gap(G, content_train, content_val, PLAN, seed=PLAN["init_seed"])
        xd = encode_batch(diag_content, G)
        r["grad_norms_trained"] = grad_norms_per_step(r["model"], xd, diag_content, G)
        r["grad_norms_init"] = grad_norms_per_step(CopyRNN(PLAN["hidden"], seed=PLAN["init_seed"]), xd, diag_content, G)
        RESULTS[G] = r
        json.dump({"plan_hash": plan_fingerprint(PLAN),
                   "results": {str(g): {k: v for k, v in rr.items() if k != "model"} for g, rr in RESULTS.items()}}, open(_RES_PATH, "w"))
    print(f"G={G:2d} | updates={r['updates']:3d} | {r['elapsed_s']:5.0f}s ({r['stopped_by']}) | val token={r['val_token_acc']:.3f} | val exact={r['val_exact_acc']:.4f}")

game.flag("sweep")
game.test("q13_sweep", _t_sweep)

# %% [markdown]
# ### 🎯 QUEST 13 — Run the gap sweep
#
# **🤔 Why we need this**
#
# This is the actual experiment. Everything before this was making it trustworthy.
#
# **🧩 What it does, in plain words**
#
# Running the cell above and passing its check **is** the quest. Wait for all five gaps. It may take a few minutes on Colab CPU.
#
# **🧭 How to think about it**
#
# While it runs, think about what you *expect* and write your guess down; it's good practice to compare prediction with result afterwards.
#
# **⚠️ Traps**
#
# Don't interrupt and re-run with different settings after seeing early gaps. That's changing the plan mid-experiment.

# %%
game.need("q13_sweep")
results_table()
_ups = {G: r["updates"] for G, r in RESULTS.items()}
if len(set(_ups.values())) == 1:
    print(f"\n✅ Budget matched: every gap ran {next(iter(_ups.values()))} updates.")
else:
    print("\n⚠️  NOT update-matched:", _ups, "\n   Do not describe these endpoints as update-matched. Disclose this in your report.")

# %% [markdown]
# ## Step 8 — Plots, and what they can and can't tell you
#
# Three plots (given):
#
# 1. **Token accuracy vs gap** (validation, plus the training score for comparison). The dotted line is chance (1/8 = 0.125).
# 2. **Exact-match vs gap.** The dotted line is chance for a whole sequence, $(1/8)^5 \approx 0.00003$, essentially zero.
# 3. **Hidden-gradient norms** for the fixed diagnostic sequence, on a **log scale**. The x-axis is "steps back from the last step", so the **far left is the recall end** and the **far right is close to the content symbols**. The left panel is the untrained model, the right panel the trained one.
#
# **How to read them:** compare each gap's validation score with the chance line; check whether train and validation agree (if both are low, see Quest 15); and see whether the gradient curves for longer gaps fall further as they approach the content symbols.

# %%
game.need("q13_sweep")
gaps = sorted(RESULTS)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(gaps, [RESULTS[g]["val_token_acc"] for g in gaps], "o-", label="validation")
ax[0].plot(gaps, [RESULTS[g]["train_token_acc"] for g in gaps], "s--", label="train (first 1024)", alpha=.6)
ax[0].axhline(1/NS, ls=":", c="gray", label="chance 1/8"); ax[0].set_ylim(0, 1.05)
ax[0].set_xlabel("gap G"); ax[0].set_ylabel("token accuracy"); ax[0].set_title("Token accuracy vs gap"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(gaps, [RESULTS[g]["val_exact_acc"] for g in gaps], "o-", label="validation")
ax[1].plot(gaps, [RESULTS[g]["train_exact_acc"] for g in gaps], "s--", label="train (first 1024)", alpha=.6)
ax[1].axhline((1/NS)**M, ls=":", c="gray", label="chance (1/8)^5"); ax[1].set_ylim(0, 1.05)
ax[1].set_xlabel("gap G"); ax[1].set_ylabel("exact-match accuracy"); ax[1].set_title("Exact-match vs gap"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for which, a in zip(("grad_norms_init", "grad_norms_trained"), ax):
    for g in gaps:
        n = RESULTS[g][which]; a.semilogy(range(len(n)), n[::-1], label=f"G={g}")
    a.set_xlabel("steps back from the last step"); a.set_title(which.replace("grad_norms_", "gradient norms, ") + " (fixed sequence)"); a.grid(alpha=.3)
ax[0].set_ylabel(r"$\|\partial L/\partial h_t\|$"); ax[0].legend()
plt.tight_layout(); plt.show()
game.flag("plots")

# %% [markdown]
# ### 🎯 QUEST 14 — Read the gradient plot
#
# **🤔 Why we need this**
#
# One of the day's four questions. It tests whether you can separate **what a plot suggests** from **what it proves**. That's the core of honest reporting.
#
# **🧩 What it does, in plain words**
#
# A shrinking gradient plot is a **symptom** that fits the vanishing-gradient story. But accuracy can also be low because of the update budget, the learning rate, the initialization, or a bug. The plot shows one diagnostic; it doesn't isolate the cause.
#
# Analogy: a fever suggests an infection, but it doesn't tell you which one, and other things also cause fevers.
#
# **🧭 How to think about it**
#
# For each option ask: *does it say 'suggests' or 'proves'? Does it admit other possible causes?*
#
# **⚠️ Traps**
#
# Options that say 'proves' are overclaiming. Options about the loss mask or overfitting don't follow from a gradient plot.

# %% [markdown]
# **The question:** For the longer gaps, the gradient norms shrink as you go back toward the content symbols. What can you responsibly say?
#
# - **a)** It proves the model failed because of vanishing gradients
# - **b)** It shows the loss mask is wrong
# - **c)** It shows the model is overfitting
# - **d)** It suggests the training signal reaching the content symbols is weak (consistent with vanishing gradients), but it does not alone prove that this caused any accuracy failure: budget, learning rate or initialization could also matter

# %%
game.need("q13_sweep")
ANSWER = "d"
game.mcq("q14_gradread", ANSWER)

# %% [markdown]
# ### 🎯 QUEST 15 — Both curves low?
#
# **🤔 Why we need this**
#
# One of the day's four questions: a checklist for the moment when results look bad and you're tempted to say 'the RNN can't remember this long'.
#
# **🧩 What it does, in plain words**
#
# If **training** accuracy is also low, the model isn't even fitting the data it has seen. That points at the *pipeline or the budget* before it points at memory length. Memory failure is the last explanation to reach for, not the first.
#
# **🧭 How to think about it**
#
# Make your own checklist before reading the options:
# 1. Is the loss mask / target alignment right?
# 2. Any leakage or encoding bug?
# 3. Are the learning rate and update count sane?
# 4. Did the tiny short-gap fit pass?
#
# **⚠️ Traps**
#
# Option **c)** uses the word 'always': that's the overclaim.

# %% [markdown]
# **The question:** At some long gap **both training and validation accuracy stay low**. Before blaming memory length, what should you inspect first?
#
# - **a)** The pipeline and the budget: loss slots and target alignment, leakage/encoding, learning rate and update count, and whether the tiny short-gap fit passed
# - **b)** Only the test set
# - **c)** Nothing: low accuracy on both always means the gap is too long
# - **d)** The validation split, because it must be harder than training

# %%
game.need("q14_gradread")
ANSWER = "a"
game.mcq("q15_bothlow", ANSWER)

# %% [markdown]
# ## 🐉 FINAL BOSS — The honest report
#
# **Why this exists:** the whole day has been about not fooling yourself. The report is where you *state* what you found, and where overclaiming usually sneaks in. The checker compares your report to **your own `RESULTS`** and to **your pre-registered rule**, so you can't write a story the data doesn't support.
#
# **What you do:** fill in `REPORT`. Every field, explained:
#
# | Field | Meaning | How to get it |
# |---|---|---|
# | `tested_gaps` | the gaps you trained | from `PLAN["gaps"]` |
# | `solved_gaps` | gaps that met **your** `solved_if` rule | check `RESULTS[G][metric] >= min` for each gap |
# | `unsolved_gaps` | tested gaps that did **not** meet it | the rest |
# | `budget_matched` | `True` only if every gap ran the **same number of updates** | compare the `updates` column |
# | `disclosed_mismatch` | `True` if update counts differ and you're disclosing it (required in that case) | otherwise `False` |
# | `seeds_per_gap` | seeds per gap | `1` unless you did the multi-seed side quest |
# | `collapse_claimed` | `True` only with ≥ 3 seeds at every unsolved gap **and** a matched budget | usually `False` |
# | `one_sentence_result` | one sentence: the tested range and what the numbers show | see below |
#
# **How to write `one_sentence_result`:** it must state the **smallest and largest tested gap**, cite **at least one real number from your results**, and avoid absolute words (*proves, always, never, cannot, impossible*).
#
# *Example shape with made-up numbers (NOT yours, don't copy):*
# > "Under this setup (one seed, 500 updates), validation exact-match was 0.xx at G=5 and 0.xx at G=30, so the tested range 5 to 30 [was/was not] solvable by my pre-registered rule."
#
# **Remember:** if no collapse appears, "solvable across the tested range under this setup" is a **result, not a failure**. And if something does fail, one seed and one budget don't make a law.

# %%
PLAN

# %%
PLAN["init_seed"]

# %%
game.need("q15_bothlow")
results_table()          # re-print your numbers; build the report from THESE, not from memory
print("your rule:", PLAN["solved_if"])

REPORT = {
    "tested_gaps": [5, 10, 15, 20, 30],
    "solved_gaps": [5],
    "unsolved_gaps": [10,15,20,30],
    "budget_matched": True,
    "disclosed_mismatch": False,
    "seeds_per_gap": 1,
    "collapse_claimed": False,
    "one_sentence_result": "Under this setup we use the gaps of [5, 10, 15, 20, 30] and we got solved gap in G = 5 only all other are unsolved and for G = 5 the val token | val exact | train token are     1.000 |    1.0000 |       1.000 respectively  and All things oof today is done and the warining showing in this is of changes the PLAN is by mistake i chosse the hidden to be 64 rather than 128 nothing else is changed",
}
game.test("boss", _t_report)

# %% [markdown]
# ## 🏆 Handoff — evidence checklist, self-test, certificate
#
# The day sheet's "Done when" list, ticked automatically, plus a re-run of your own function checks ("your own notebook tests pass before handoff").

# %%
game.need("boss")
selftest()
print()
evidence()
print()
PLAYER_NAME = "Hariom Lohar"
game.certificate(PLAYER_NAME, "ran a controlled copy-task experiment and reported it honestly")

# %% [markdown]
# ## ⭐ Side quests (optional, after the boss)
#
# None of these block the certificate. They exist because the day sheet's restrictions are worth *feeling*.

# %% [markdown]
# ### ⭐ Stick to the plan
#
# **Why:** if you declared a `probe_gap` in the plan, this cell runs that **one** larger-gap probe. If you didn't, the day's rules say you may **not** run one now. The honest move is to skip it. Either way, the check confirms your `PLAN` still matches the fingerprint registered before training.

# %%
game.need("boss")
if PLAN.get("probe_gap", "none") != "none":
    PROBE = train_gap(PLAN["probe_gap"], content_train, content_val, PLAN, seed=PLAN["init_seed"])
    print(f"PROBE G={PROBE['G']}: updates={PROBE['updates']} | val token={PROBE['val_token_acc']:.3f} | val exact={PROBE['val_exact_acc']:.4f}  (report this separately; it is one declared probe, not a sweep)")
else:
    print("No probe was declared before training, so none may be run. ✅ That's the disciplined choice.")
game.test("s1_plan", _t_s1)

# %% [markdown]
# ### ⭐ Multi-seed sentinel
#
# **Why:** one seed can't support a collapse claim: a different random start might give a different result. Pick **one** gap and run **3 seeds**; look at the spread to see how much a single-seed number was worth.

# %%
game.need("s1_plan")
SEED_GAP = 20                      # pick a gap from PLAN["gaps"]
SEED_RESULTS = {SEED_GAP: []}
for s in (1, 2, 3):
    r = train_gap(SEED_GAP, content_train, content_val, PLAN, seed=s); r["seed"] = s
    SEED_RESULTS[SEED_GAP].append({k: v for k, v in r.items() if k != "model"})
    print(f"G={SEED_GAP} seed={s}: val token={r['val_token_acc']:.3f}  exact={r['val_exact_acc']:.4f}  ({r['updates']} updates, {r['stopped_by']})")
game.test("s2_seeds", _t_s2)

# %% [markdown]
# ### ⭐ The cheat experiment
#
# **Why:** to *feel* why leakage is forbidden. This cell runs what the day sheet bans, on purpose: it feeds the content symbols again **during the recall slots**, and trains a leaky model at $G=30$ for only 150 updates. Your own leak detector from Quest 3 confirms the input is dirty. Then compare the number with what your honest model got at $G=30$.

# %%
game.need("s2_seeds")

def train_leaky(G, content_train, content_val, plan, updates=150, seed=0):
    def leaky_x(c):
        x = encode_batch(c, G); x[:, -M:] = c            # <- the forbidden move: answer shown again in the recall slots
        return x
    model = CopyRNN(plan["hidden"], seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=plan["lr"])
    rng = torch.Generator().manual_seed(seed + 1)
    for _ in range(updates):
        c = content_train[torch.randint(0, content_train.shape[0], (plan["batch"],), generator=rng)]
        logits, _ = model.forward(leaky_x(c))
        loss = masked_ce(logits, c)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        lv, _ = model.forward(leaky_x(content_val)); tok, ex = scores(lv, content_val)
    return float(tok), float(ex), leaky_x

tok, ex, leaky_x = train_leaky(30, content_train, content_val, PLAN)
print("leak detector on a leaky input says leaked? ->", bool(leaks_content(leaky_x(content_val[:1])[0])))
print(f"LEAKY model, G=30, 150 updates: val token={tok:.3f}  exact={ex:.3f}")
if 30 in RESULTS:
    print(f"HONEST model, G=30, {RESULTS[30]['updates']} updates: val token={RESULTS[30]['val_token_acc']:.3f}  exact={RESULTS[30]['val_exact_acc']:.4f}")

# %% [markdown]
# **The question:** Why is the leaky model's high accuracy **not** evidence of memory?
#
# - **a)** It proves vanilla RNNs remember across long gaps
# - **b)** Leaky models just train faster, but they still remember
# - **c)** The answer is visible in the input during the recall slots, so no information has to cross the gap
# - **d)** It's fine as long as the loss is masked

# %%
game.need("s2_seeds")
ANSWER = "?"
game.mcq("s3_leak", ANSWER)

# %% [markdown]
# ## Post-game: the 4 questions you must be able to answer
#
# Answer these in your own words, out loud or on paper, without scrolling up:
#
# 1. Why would counting BLANK accuracy make a poor model look successful? *(Quest 4 gave you the number.)*
# 2. Why does 90% token accuracy not mean 90% exact-sequence accuracy? *(Quest 7.)*
# 3. What can a shrinking gradient plot suggest, and why does it not alone prove the cause of an accuracy failure? *(Quest 14.)*
# 4. If both training and validation accuracy stay low, what would you inspect before blaming memory length? *(Quest 15.)*
#
# ## What's next
#
# - **Day 18 (LSTM):** same splits, same gaps, same scores, same plan discipline, but a gated cell. Because you reused the fixed splits and the pre-registered style, the comparison will be fair.
# - Keep `RESULTS` (the notebook already saved it to `d2_results.json`): it's your baseline for the comparison.
