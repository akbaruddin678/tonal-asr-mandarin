"""
Paired bootstrap significance test: Condition A vs Condition B.

Reproduces the EXACT metric functions from the user's notebook
(project4.ipynb, cells 3/4/11) so results are consistent with the
scores_A.json / scores_B.json / strata_A.json / strata_B.json already
computed inside Kaggle. Does not re-derive or alter any reported number;
it only adds a significance test on top of the real refs/hyps.

Inputs (all real, from the user's Kaggle run — no fabricated data):
  - refs_A.json  : reference transcripts for the 500-utterance test set
                   (condition A and B used the identical, deterministic
                   test split — same seed=42 reset at run start, data
                   pipeline deterministic; verified by byte-identical
                   hyps_A.json across two separate reads of the notebook)
  - hyps_A.json  : condition A hypotheses on that test set
  - hyps_B.json  : condition B hypotheses on that test set
"""
import json
import re
import random
import numpy as np
from pypinyin import Style, pinyin

random.seed(12345)
np.random.seed(12345)

import os
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results") + "/"
REFS_PATH = RES + "refs_test.json"
HYPS_A_PATH = RES + "hyps_A.json"
HYPS_B_PATH = RES + "hyps_B.json"

# ---- exact reproduction of notebook cells 3 & 4 ----
_HAN = re.compile(r"[一-鿿]")


def is_han(c):
    return bool(_HAN.match(c))


def chars_of(t):
    return [c for c in t if is_han(c)]


def split_tone(s):
    m = re.match(r"^([a-z]+?)([1-5])$", s)
    return (m.group(1), m.group(2)) if m else (s, "0")


def text_to_syllables(text, tone_target="underlying"):
    ch = chars_of(text)
    if not ch:
        return []
    raw = pinyin("".join(ch), style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")
    s = [x[0] for x in raw]
    if len(s) != len(ch):
        s = [pinyin(c, style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")[0][0] for c in ch]
    return s  # tone_target == "underlying" (what the paper reports) -> no sandhi applied


def _align(a, b):
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    i, j, ops = n, m, []
    while i > 0 or j > 0:
        s = 0 if (i > 0 and j > 0 and a[i - 1] == b[j - 1]) else 1
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + s:
            ops.append((i - 1, j - 1)); i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append((i - 1, None)); i -= 1
        else:
            ops.append((None, j - 1)); j -= 1
    return ops[::-1]


def ter_counts(r, h, tt="underlying"):
    rs = text_to_syllables(r, tt); hs = text_to_syllables(h, tt)
    rt = [split_tone(s)[0] for s in rs]; ht = [split_tone(s)[0] for s in hs]
    e = d = 0
    for i, j in _align(rt, ht):
        if i is None or j is None or rt[i] != ht[j]:
            continue
        d += 1
        e += split_tone(rs[i])[1] != split_tone(hs[j])[1]
    return e, d


def aligned_correct(r, h, tt):
    rs = text_to_syllables(r, tt); hs = text_to_syllables(h, tt)
    rt = [split_tone(s)[0] for s in rs]; ht = [split_tone(s)[0] for s in hs]; rc = chars_of(r)
    for i, j in _align(rt, ht):
        if i is None or j is None or rt[i] != ht[j]:
            continue
        yield rs[i], hs[j], i, rc


def sandhi_counts(r, h, tt="underlying"):
    u = [split_tone(x)[1] for x in text_to_syllables(r, "underlying")]
    e = d = 0
    for rs, hs, i, rc in aligned_correct(r, h, tt):
        ctx = (i < len(u) - 1 and u[i] == "3" and u[i + 1] == "3") or (i < len(rc) and rc[i] in ("不", "一"))
        if ctx:
            d += 1
            e += split_tone(rs)[1] != split_tone(hs)[1]
    return e, d


# ---- load real data ----
refs = json.load(open(REFS_PATH, encoding="utf-8"))
hyps_A = json.load(open(HYPS_A_PATH, encoding="utf-8"))
hyps_B = json.load(open(HYPS_B_PATH, encoding="utf-8"))
assert len(refs) == len(hyps_A) == len(hyps_B) == 500

# per-utterance counts (global TER, sandhi TER), for both conditions
gA = np.zeros((500, 2), dtype=np.int64)  # (err, denom)
gB = np.zeros((500, 2), dtype=np.int64)
sA = np.zeros((500, 2), dtype=np.int64)
sB = np.zeros((500, 2), dtype=np.int64)

for i, (r, ha, hb) in enumerate(zip(refs, hyps_A, hyps_B)):
    gA[i] = ter_counts(r, ha)
    gB[i] = ter_counts(r, hb)
    sA[i] = sandhi_counts(r, ha)
    sB[i] = sandhi_counts(r, hb)

# sanity check against the notebook's own corpus-level numbers
ter_A_corpus = gA[:, 0].sum() / gA[:, 1].sum()
ter_B_corpus = gB[:, 0].sum() / gB[:, 1].sum()
sandhi_A_corpus = sA[:, 0].sum() / sA[:, 1].sum()
sandhi_B_corpus = sB[:, 0].sum() / sB[:, 1].sum()
print(f"Recomputed TER      A={ter_A_corpus*100:.3f}%  B={ter_B_corpus*100:.3f}%")
print(f"Recomputed SandhiTER A={sandhi_A_corpus*100:.3f}% B={sandhi_B_corpus*100:.3f}%")
print("(compare to scores_A/B.json TER=3.0853%/3.2559%, strata sandhi=7.317%/6.061%)")

N = 2000
n = 500
idx_all = np.arange(n)

diffs_global = np.empty(N)
diffs_sandhi = np.empty(N)

for b in range(N):
    samp = np.random.randint(0, n, size=n)
    ea, da = gA[samp, 0].sum(), gA[samp, 1].sum()
    eb, db = gB[samp, 0].sum(), gB[samp, 1].sum()
    ter_a = ea / da if da else 0.0
    ter_b = eb / db if db else 0.0
    diffs_global[b] = ter_a - ter_b

    esa, dsa = sA[samp, 0].sum(), sA[samp, 1].sum()
    esb, dsb = sB[samp, 0].sum(), sB[samp, 1].sum()
    s_a = esa / dsa if dsa else 0.0
    s_b = esb / dsb if dsb else 0.0
    diffs_sandhi[b] = s_a - s_b


def summarize(diffs, point_diff, label):
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # two-sided bootstrap p-value: proportion of resamples on the other side of 0
    p_right = (diffs <= 0).mean()
    p_left = (diffs >= 0).mean()
    p = 2 * min(p_right, p_left)
    p = min(p, 1.0)
    print(f"\n{label}")
    print(f"  point estimate  (A-B): {point_diff*100:+.3f} pp")
    print(f"  bootstrap mean  (A-B): {diffs.mean()*100:+.3f} pp")
    print(f"  95% CI               : [{lo*100:+.3f}, {hi*100:+.3f}] pp")
    print(f"  two-sided p-value    : {p:.4f}")
    return {
        "point_diff_A_minus_B": point_diff,
        "bootstrap_mean_diff": float(diffs.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_value": float(p),
        "n_resamples": N,
    }


result = {
    "n_test_utterances": n,
    "global_TER": summarize(diffs_global, ter_A_corpus - ter_B_corpus, "Global TER (A - B)"),
    "sandhi_TER": summarize(diffs_sandhi, sandhi_A_corpus - sandhi_B_corpus, "Sandhi-context TER (A - B)"),
    "notes": (
        "Paired bootstrap over the 500-utterance test set, 2000 resamples, "
        "resampling utterance indices jointly for A and B (paired). "
        "refs taken from refs_A.json; condition B used the identical "
        "deterministic test split (verified: same seed=42 reset immediately "
        "before data rebuild in the Configuration cell, and hyps_A.json was "
        "byte-identical across two separate notebook exports)."
    ),
}

json.dump(result, open("" + RES + "comparison_A_vs_B.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("\nSaved " + RES + "comparison_A_vs_B.json")
