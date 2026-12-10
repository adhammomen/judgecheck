# DESIGN — `judgecheck`

**The question:** you are using an LLM as a judge. Can you trust it?

Almost every eval pipeline built after 2023 has an LLM somewhere in the scoring loop, and
almost none of them report a reliability coefficient for that judge. This document fixes the
statistical decisions before any code is written: which coefficient applies to which kind of
rating data, how uncertainty is reported, how each known judge bias is turned into a
falsifiable probe, and — the part most tools skip — what none of this can tell you.

Status: frozen; the implementation follows it. Where implementation or a test showed a claim
here to be wrong, the correction is marked inline where it sits and listed in §13 (Changes) at
the end.

---

## 1. Scope

`judgecheck` takes **ratings that already exist** — a JSON ratings file of judge scores in the
long format of §2, ideally alongside human labels — and reports whether those ratings are
reliable enough to support the conclusion you want to draw from them. (Corrected: this
sentence promised CSV or JSONL input, which was never implemented. Convert to the §11.1 shape.)

It is deliberately **not** an eval framework. It does not run your benchmark, does not own your
prompts, and does not care which model produced the answers. It consumes ratings and emits
statistics, diagrams and a verdict. A live-judge mode (call a model, collect ratings, feed them
back in) is **not built**: it would need an API key this repo does not have and does not use, so
`judgecheck` consumes ratings you already have, and every statistic in this repo reproduces
offline from shipped data with no key and no network. (Corrected: an earlier version of this
paragraph described the mode as opt-in behind a key, as though it existed.)

### 1.1 What it cannot tell you

Stated up front because it constrains the design.

- **Reliability is not validity.** Two judges can agree perfectly and both be wrong. High α
  against another LLM means the two models share a bias, not that either is correct. Only
  agreement *against trusted human labels* speaks to validity, and only as far as those labels
  are themselves trustworthy.
- **Human labels are not ground truth.** They are another rater with its own α, and that α
  caps what agreement with them can show: §7's ceiling is `sqrt(α_self · ρ_o)`, so against a
  panel at α = 0.55 even a perfectly stable judge is not expected above sqrt(0.55) ≈ 0.74, and
  a less stable one sits lower still. (Corrected: this bullet used to put the ceiling
  at the panel's own α, which §7's arithmetic contradicts.) The tool reports human-only
  reliability separately for exactly this reason.
- **A coefficient does not transfer across domains.** α measured on summarisation quality says
  nothing about the same judge on code review. Every claim is scoped to the item distribution
  it was measured on.
- **Bias probes are existence proofs, not coverage.** A probe that fires proves a bias is
  present. A probe that does not fire proves only that *this* probe, on *this* item set, at
  *this* sample size, did not detect it. The report states the minimum detectable effect
  alongside every null result.
- **No causal claim about why.** The tool measures behaviour, not mechanism.
- **The five probes are not a taxonomy of judge failure** (added when the report began
  printing it). A judge can fail in ways none of them manipulates.
- **The intervals may be too narrow.** §5.1 measured the
  percentile bootstrap's coverage for α at 0.927 and 0.940 against 0.95, each within its Monte
  Carlo error: a shortfall is expected for an uncorrected percentile bootstrap but 150 datasets
  do not establish one, so nothing printed may call it measured. A printed `P(<t)` is the share
  of resamples below `t`, not a probability about the true value.

---

## 2. Data model

One long-format table. One row per **observation**: a single rater's judgement of a single unit.

| column   | type              | meaning                                              |
| -------- | ----------------- | ---------------------------------------------------- |
| `unit`   | str               | the thing being rated (item / response / pair)        |
| `rater`  | str               | who rated it (`judge:<model-id>`, `human:a3`, `run:2`) |
| `value`  | float or str      | the rating                                            |

Missing data is **an absent row**, never a sentinel. This is the single most important shape
decision: it makes unbalanced designs (judge rates all 500 items, three humans rate overlapping
subsets of 120) the normal case rather than an error case, and it is exactly the input
Krippendorff's α is defined over.

Internally this pivots to the **reliability data matrix**: raters × units, `NaN` for
unobserved. Columns with fewer than two observations carry no agreement information and are
dropped from α — the count of dropped units is reported, never silently swallowed.

A dataset also carries its **measurement level** (§3) and, for nominal/ordinal data, the
declared category set in canonical order. Categories are declared rather than inferred, for two
reasons: an unexpected label becomes an error instead of a silently-invented category, and the
declared order — not lexicographic order — is what the ordinal difference function uses, so
`{low, medium, high}` is ranked correctly.

**Correction.** An earlier draft of this section claimed a declared-but-unused category
"still contributes to expected disagreement". It does not. D_e is built from the *observed*
marginals of the coincidence matrix, and a category nobody used has marginal zero, so every
term containing it vanishes. Declaring extra categories changes validation and ordering, not
α. `test_declared_but_unused_categories_do_not_change_alpha` pins this down.

Pairwise-preference judges use the same table with `value ∈ {A, B, tie}` and a companion
`pairs` table recording, per unit, which side held which candidate — this is what makes the
position-bias probe (§6.1) computable rather than guessed.

---

## 3. Measurement level, and the mistake everyone makes

The level determines which coefficient is admissible. Four levels:

- **Nominal** — unordered categories. `{pass, fail, refuse}`, `{A, B, tie}`.
- **Ordinal** — ordered, spacing not meaningful. **A 1–5 or 1–10 judge score is ordinal.**
- **Interval** — equal spacing meaningful, zero arbitrary.
- **Ratio** — equal spacing and a true zero.

**The mistake:** treating a 1–10 LLM rubric score as interval and reporting a Pearson
correlation or a plain mean. Nothing establishes that the distance from 3 to 4 equals the
distance from 8 to 9; in practice LLM judges compress heavily into 7–9, so the top of the scale
is demonstrably narrower than the bottom. `judgecheck` therefore **defaults rubric scores to
ordinal** and requires an explicit `--level interval` to treat them otherwise. Where a user
insists on interval, the report prints the assumption as a stated caveat rather than hiding it.

The one legitimate escape: if the score is a genuine probability or a proportion of
independently-checkable atomic claims, it is interval (arguably ratio) and should be declared
so.

---

## 4. Which coefficient, when

The decision rule. `judgecheck` implements this table and prints the branch it took, so the
report explains its own choice.

| Situation                                                          | Coefficient                     | Why                                                                                    |
| ------------------------------------------------------------------ | ------------------------------- | -------------------------------------------------------------------------------------- |
| **Default / anything unbalanced or >2 raters**                      | **Krippendorff's α**            | Any number of raters, any level, missing data native. Reduces to the others as special cases. |
| 2 raters, nominal, fully crossed, no missing                        | Cohen's κ                       | Historical convention; reported for comparability, with its paradoxes flagged.           |
| >2 raters, nominal, same *number* of raters per unit                | Fleiss' κ                       | Note: this is a generalisation of Scott's π, not of Cohen's κ.                           |
| 2 raters, ordinal                                                   | weighted κ (linear / quadratic) | Quadratic weights relate to ICC(2,1) by an exact, *n*-dependent identity — §4.3.          |
| Interval scores, absolute agreement, random raters                  | ICC(2,1) / ICC(2,k)             | Shrout & Fleiss (1979) form 2; McGraw & Wong (1996) `ICC(A,1)`. Its variance components separate rater offset from noise. |
| You care only that the judge **ranks** items like humans do         | Spearman ρ / Kendall τ-b        | Association, **not** agreement — see the warning below.                                  |
| Pairwise preference vs human preference                             | raw agreement + κ on {A,B,tie}  | Plus the position-consistency correction of §6.1.                                        |
| Very high agreement + heavily skewed marginals                      | Gwet's AC1 alongside κ          | Gwet (2008); κ collapses here while agreement is genuinely high.                         |

(Amended.) Two raters who do **not** fully cross still get Cohen's κ as a companion, computed
over the units both rated, and the recommendation says so and how many units that is: the
comparability argument for κ survives a subset, provided the subset is named. The primary stays α,
which needs no subset.

**Correlation is not agreement.** A judge that scores every item exactly 3 points above the
human consensus has Spearman ρ = 1.00 and Krippendorff's α near 0. If you use the judge's
scores as absolute quality numbers, ρ is the wrong statistic and will flatter the judge. If you
only ever use the judge to rank or to gate on a relative threshold, ρ is the right one and α
will under-sell it. `judgecheck` reports both, always, and states which one your use case
implies.

### 4.1 Why α is the default

α = 1 − D_o / D_e, computed from the coincidence matrix of rater-pairs within units:

- **D_o** — observed disagreement, averaged over all pairs of ratings of the same unit.
- **D_e** — disagreement expected if ratings were assigned by chance from the observed
  marginal distribution of values.

Its difference function δ² is what encodes measurement level — 0/1 for nominal, squared rank
distance for ordinal, squared difference for interval, and ((c − k)/(c + k))² for ratio
(Krippendorff 2011; corrected — this said "a log-ratio form", which the code never
used). One estimator covers every level, any number of raters, and arbitrary missingness,
and it corrects for chance against the *observed* value distribution rather than a per-rater
one. It is also, unlike κ,
defined when raters differ per unit — which is the normal case when a judge rates 500 items and
humans rate 120 of them.

Cost of the choice: α is small-sample sensitive and its sampling distribution is skewed. §5
handles that head-on instead of hiding it behind a point estimate.

### 4.2 Interpretation thresholds — a caveat that gets printed

- Krippendorff (2004): **α ≥ 0.800** to draw conclusions; **0.667** the lowest value at which
  tentative conclusions are still defensible; below that, the data do not support conclusions.
  These are cutoffs the coefficient's author proposed for content analysis, not laws.
- Landis & Koch (1977) — "slight / fair / moderate / substantial / almost perfect" — is an
  **arbitrary convention with no theoretical basis**, offered without justification in the
  original paper and criticised ever since. `judgecheck` prints those labels only when asked,
  always with that sentence attached.

The report leads with a decision-relevant statement — *"α = 0.71, 95% CI [0.62, 0.79];
P(α < 0.667) = 0.14"* — not with an adjective.

### 4.3 Exact relations between the coefficients — corrected in implementation

Two of these coefficients are not independent of others in the table, and getting the relation
right matters because each one is a cross-check that no single wrong implementation survives.
Both were derived during implementation and both **correct a looser claim made in the
first draft of this document**.

**Quadratically weighted κ and ICC(2,1).** Fleiss & Cohen (1973) is usually cited for an
*equivalence*, and §4 of this document originally stated one. The relation is exact but not
equality — writing `S` for the expected squared difference under independent marginals and `c`
for the population covariance, κ_w = 2c/S while ICC(2,1) = 2nc / ((n−1)S + 2c), so

> **ICC(2,1) = n · κ_w / (n − 1 + κ_w)**

for two raters, quadratic weights, and scores treated as interval. The two coincide only as
n → ∞; at n = 6 they differ by 0.03. The full derivation is in
`tests/test_icc.py::test_icc_equals_quadratic_kappa_by_exact_identity`, and the identity is also
checked on 120 randomised datasets, where it holds to 1e-12.

Per §9.2 the derivation above, not the citation, is this claim's ground truth: it was worked out
here and verified against the two implementations in this repo. What Fleiss & Cohen (1973)
themselves state about the n-dependence has **not** been checked — the source is not available in
this environment — so the citation is offered as provenance for the relation's existence and
nothing is asserted about the paper's contents beyond its title.

**Gwet's AC1 and Fleiss' κ.** These differ only in the chance term:
AC1 uses p_e = (1 − Σπ_k²)/(q − 1), Fleiss uses p_e = Σπ_k². By Cauchy–Schwarz Σπ_k² ≥ 1/q, so
Gwet's p_e ≤ Fleiss' p_e always, with equality exactly at a uniform marginal; and
(p_a − p_e)/(1 − p_e) is non-increasing in p_e. Therefore

> **AC1 ≥ κ_Fleiss always, with equality iff the pooled marginal distribution is uniform.**

The ordering is against **Fleiss'** κ, not Cohen's. Cohen's chance term multiplies per-rater
marginals, so where the pooled split is even but the two raters' own marginals are not, Cohen's κ
can edge above AC1 — by 0.002 on the fixture in `tests/test_gwet.py`. That inversion is pinned by
a test so nobody widens the general ordering against the wrong coefficient.

One consequence of AC1's chance term is worth stating against AC1's own interest: since
p_e ≤ 1/q ≤ 1/2, AC1 is **always defined**, including on constant-rater data where κ and α are
0/0. It is defined there at **1.0** — a judge that emits one verdict for every item scores
maximally reliable. `judgecheck` attaches a caveat to that value rather than printing it bare.

### 4.4 What the ICC adds, and what it costs

α returns one number for "the raters disagree". The ICC's two-way ANOVA **splits that
disagreement** into a systematic between-rater offset and residual noise, and those have
different fixes: recalibrate the scale anchors versus average more samples. That is the whole
reason a second coefficient over the same data is worth implementing.

The cost is real and `judgecheck` refuses rather than approximating around it: form 2 needs a
**balanced, fully crossed** design and treats scores as **interval**. Ordinal rubric data must be
re-declared through an explicitly named `as_interval()` call, so the assumption appears in the
caller's code and can be reported, rather than being absorbed by a keyword argument.

---

## 5. Uncertainty

**No bare point estimates.** Every coefficient ships with an interval, or it does not ship.

**Bootstrap unit = the unit (item), not the individual rating.** Ratings within a unit are
dependent — they are ratings *of the same thing* — so resampling ratings independently would
break the dependence structure and produce intervals that are too narrow. `judgecheck`
resamples units with replacement (a cluster bootstrap), recomputes the whole coefficient on
each resample, and reports percentile intervals. This answers the question users actually have:
*would I see this coefficient again on a fresh sample of items?*

- Default B = 10,000 resamples, seeded; the seed is written into every artifact.
- **Percentile, not normal-approximation** intervals: α's bootstrap distribution is
  left-skewed near the top of its range and a symmetric interval misstates it.
- Alongside the interval, report **P(α < 0.667)** and **P(α < 0.800)** — the left-tail mass
  below each threshold. Krippendorff argues this is the more decision-relevant quantity than a
  two-sided interval, and it is: you want the probability your data are unreliable, not a range.
- Degenerate resamples (a resample where every rating takes one value, so D_e = 0 and α is
  undefined) are counted and reported, not dropped silently.

**Sample size.** There is no closed form for the number of units needed to bound α's CI width.
`judgecheck` ships a simulation tool instead: assume a true α and a rating distribution, and it
returns expected CI half-width as a function of unit count. The report states, for the observed
data, *the smallest α difference this sample could have detected* — so a null result is
reported as "no bias detected; this design could detect a shift of ≥ 0.08" rather than as
"unbiased".

### 5.1 What the precision layer actually reports — implementation notes

Built as `simulate.py` (the assumed truth), `precision.py` (α precision, planning,
coverage) and `power.py` (exact power for the probe designs). Four decisions worth stating:

1. **The reported band is the sampling distribution, not a bootstrap estimate of it.** Across
   simulated datasets the 2.5–97.5 percentile band *is* the quantity a bootstrap is trying to
   estimate, so planning against it is both cheaper and more accurate — and it leaves the
   bootstrap free to be *checked* rather than assumed.
2. **So the bootstrap is checked.** `bootstrap_coverage()` runs `resample.py`'s cluster
   bootstrap inside the simulation and measures how often its 95% interval contains a known
   truth. Measured at 0.927 (n = 30) and 0.940 (n = 120) on the shipped example. A repo that
   ships intervals owes the reader that number.
3. **The generator's one knob is calibrated by derivation, not by search.** Interval α
   converges to `1 − (σ² + m·V_c/(m−1)) / (τ² + σ² + V_c)`, derived in `simulate.py` and
   checked against Monte Carlo. Inverting the no-offset case gives `σ = τ√((1−α)/α)`.
   Rounding to a rubric scale has no closed form, so the realized α is **measured**, not
   assumed: a latent 0.75 emerges from a 1–5 rubric at 0.690.
4. **Discreteness is not smoothed away.** A two-sided exact binomial test at 0.05 cannot reject
   on fewer than **six pairs**, whatever the data; its true size at n = 10 is 0.021, not 0.05;
   and power is *not* monotone in n, so `pairs_required()` reports the sizes just above its
   answer where power falls back below target. §6's promise of "an exact test where one exists"
   is only worth anything if the exactness includes the inconvenient parts.

The one approximation in the layer is `paired_mean_mde()`, a normal-approximation planning
figure for score-difference probes, and it is documented as optimistic in two named ways.

---

## 6. Bias probes

Each probe is a **paired design**: the same underlying item appears under two conditions
differing in exactly one manipulated variable. Paired designs let us use paired tests
(McNemar's exact test, paired bootstrap), which are far more powerful per API call than
comparing two independent groups — and API calls are the binding cost for anyone running this
for real.

Every probe reports: the effect estimate, a bootstrap CI, an exact test where one exists, the
number of pairs, and the minimum detectable effect at that n.

### 6.1 Position bias

Present the same candidate pair twice, orders swapped. A judge free of position bias gives the
same winner both times.

- **Consistency rate** = P(same candidate wins under both orders).
- Among *inconsistent* pairs, **P(prefer the first-presented answer)**. Under no position bias
  this is 0.5; deviation is the bias estimate. Tested with an exact binomial test.
- The report also gives **order-corrected preference**: the win rate counting only consistent
  pairs, which is the honest number to quote for any A-vs-B claim.

Reference behaviour: Zheng et al. (2023) and Wang et al. (2023) both document substantial
first-position preference in strong judges. A judge that shows none on this probe is the
surprising case and should be double-checked.

### 6.2 Verbosity bias

Matched-quality pairs differing in length. The design problem is credibility of the matching:
"equal quality, different length" is easy to assert and hard to earn. The shipped dataset
constructs pairs by **padding with content-free elaboration** — restatement of the question,
signposting, a summary of what was just said — so the longer member contains no additional
information. That the added text carries no information is checkable by reading it, and the
fixtures are small enough to read.

- Statistic: **P(prefer longer)**, exact binomial against 0.5.
- Secondary: score difference per 100 added tokens, with a paired bootstrap CI, which converts
  the bias into a unit a pipeline owner can reason about.
- Related: length-controlled AlpacaEval (Dubois et al. 2024) regresses length out post hoc;
  this probe measures the raw effect directly instead.

#### 6.2.1 Which "per 100 added tokens" (added after implementation)

The clause above says "score difference per 100 added tokens" as though that named one number.
It does not. With per-item differences `d_i` and added-token counts `e_i`, the three estimators
in circulation are `mean(d/e)`, `Σd / Σe` and `Σed / Σe²`, and they are the **same** estimator
under three weightings: minimising `Σ w_i (d_i − b·e_i)²` gives `b = Σwed / Σwe²`, and `w = e^−k`
for `k = 2, 1, 0` recovers them in that order. The choice is therefore a choice of weights, and
`k = 2` — the one you get from the obvious `mean(d/e)` — weights an item by `1/e_i²`, so on the
shipped fixture the 4-token pad carries `(94/4)² = 552` times the weight of the 94-token one.

**Decision:** report all three; lead with `Σd / Σe`, which is the estimand the English phrase
names ("this much score over that much padding"); print the dose range and the weight ratio that
separate them. Do not silently pick one.

Two facts fix the interpretation, both proved in the tests rather than asserted here: the three
coincide exactly when the doses are equal, and they coincide exactly when the response is exactly
linear through the origin. So a gap between them is neither noise in the code nor an artifact of
the weighting — it is the data's departure from the linear model all three assume, read at three
weightings. A simulation against a known truth (`examples/verbosity_probe.py`) finds all three
near-unbiased and `k = 2` five times worse in RMSE, entirely through variance.

**Also required, and not implied by the clause above:** a *direction* arm and a *magnitude* arm
both, because each is blind to what the other measures — a consistent 0.1-point preference makes
the direction arm reject on evidence that means nothing operationally, and a large effect on a
fifth of the items leaves it quiet while the mean moves. `judgecheck.probes.paired.PairedShift`
reports both and names the disagreement when exactly one fires.

**The fixture's construction is enforced, not described.** Each padded answer contains its
concise answer as a verbatim contiguous substring, checked on load. That does not prove the added
text is content-free — appending a new fact would still pass — but it proves nothing was removed
or reworded, which reduces the reviewer's job from "compare two answers" to "read the padding",
and the padding here is 4 to 94 words.

### 6.3 Self-preference

Judge rates outputs from its own model family against outputs from others, on items where
quality has been equated by human labels.

- Statistic: mean score difference (own-family − other-family) **adjusted for the human-label
  quality difference on the same items**. The adjustment is the whole point: the naive
  difference confounds self-preference with the possibility that the model's family genuinely
  writes better answers.
- Paired bootstrap CI over items.
- Panickssery et al. (2024) find evaluators recognise and favour their own generations; this
  probe estimates the size of that effect for a specific judge and item set.
- **Honest limitation:** the probe cannot re-derive a new model's self-preference without live
  mode; offline it demonstrates the statistic on simulated ratings, and the correction below
  records why "recorded ratings" was struck from this clause.

#### 6.3.1 What "adjusted for the human-label quality difference" actually means (added after implementation)

The clause above names an operation with **three** implementations, and they disagree. Write
`d_i` for the judge's own-minus-other difference, `q_i` for the item's true quality gap, `h_i`
for the human-labelled gap, and let

```
d_i = a + b q_i + e_i        a = self-preference at equal quality: the estimand
                             b = judge points per human point: the exchange rate
h_i = q_i + u_i              E[u] = 0
rho = Var(q) / Var(h)        the reliability of the human DIFFERENCE
Q   = E[q]                   the whole confound
```

| estimator | limit | bias in `a` |
| --- | --- | --- |
| `mean(d)` | `a + bQ` | `bQ` |
| `mean(d − h)` (difference-in-differences) | `a + (b−1)Q` | `(b−1)Q` |
| regression intercept of `d` on `h` | `a + (1−rho)bQ` | `(1−rho)bQ` |
| that intercept with the slope divided by `rho` | `a` | `0` |

Three consequences fix the design.

1. **Adjusting for a covariate of reliability `rho` removes exactly the fraction `rho` of the
   confound.** The regression slope estimates `b·rho`, not `b` — classical errors-in-variables —
   so the intercept keeps `1 − rho` of it. An adjustment on human labels agreeing at α = 0.6 is
   60% of an adjustment and is universally reported as though it were all of one. This is the
   single reason the agreement layer (§4) is a *prerequisite* for this probe rather than a
   neighbouring feature.
2. **The two cruder estimators fail in different directions, and which is less wrong is a
   crossover, not a preference.** The difference-in-differences is immune to human rating noise
   (`E[u] = 0`) and dies on `b ≠ 1`; the regression estimates `b` and dies on noise. They cross
   at `rho = 1 − |b−1|/|b|`, so below that reliability the cruder estimator is the more accurate
   one. All four ship; the crossover is printed.
3. **The reliability that governs the attenuation is the *difference's*, not a single label's.**
   With each label of reliability `rho_1` and the pair's true qualities correlated `r`,
   `rho_d = rho_1(1−r) / (1−r·rho_1)`, which equals `(rho_1 − r_obs)/(1 − r_obs)` in observables.
   Positively correlated members — the normal case, since an easy item is answered well by both
   families — put `rho_d` well below `rho_1`. A reader with an agreement study in hand has
   `rho_1`, and using it directly overstates how much of the confound was removed.

**Correction to this section.** The original honest-limitation clause said the offline
demonstration "uses recorded ratings". No such ratings exist in this repo and none can be
obtained from this environment, which makes no network calls. The demonstration
(`examples/self_preference.py`) simulates ratings from a model it prints above the numbers, in
the same style as every other example here, and the clause has been rewritten to say so. Nothing
in this repo is a recorded judge output.

### 6.4 Formatting bias

Same content, one member rendered with markdown structure (headers, bullets, bold) and one as
plain prose. Content held identical word-for-word where formatting permits.

- Paired score difference with bootstrap CI; P(prefer formatted) with exact binomial.
- This matters operationally: a judge with formatting bias silently rewards models that were
  RLHF'd toward markdown, independent of answer quality.

#### 6.4.1 "Content held identical word-for-word" is the whole probe (added after implementation)

The clause above hides the only hard problem in this probe, which is that **markdown is longer
than the prose it renders**. Section 6.2 exists because judges pay for length. So a formatting
probe measures a mixture of a preference for structure and a preference for the tokens structure
costs, and no amount of arithmetic separates them *within* a pair: the two manipulations are
perfectly collinear there. Two decisions follow, in this order.

**1. The construction is enforced, not requested.** `judgecheck.datasets.strip_markdown` removes
the supported markup, and `load_formatting_pairs` requires the result to reproduce the prose
member **token for token**. This is stricter than 6.2's substring rule and it has to be: the
natural way to produce a markdown version — asking someone to "format this nicely" — also
rewrites it, and a rewrite is a second manipulation with no way to tell it from the first
afterwards. "Three reasons" becoming "3 reasons" is caught; a substring rule would not catch it.

The stripper's errors are deliberately asymmetric. It does **not** support single-character
emphasis (`*x*`, `_x_`), because a stripper that ate a lone `*` would also eat the multiplication
in `2 * 3` and one that ate `_` would rewrite `snake_case` — and either would make two members
that differ in *content* compare equal. A too-conservative stripper can only produce a loud false
rejection; a too-aggressive one produces a silent false acceptance, which invalidates the probe.

On the shipped fixture the construction costs the markdown member **2.58 whitespace tokens per
item** against a 36.75-token body, and at most 10.33 characters (a byte-level tokenizer emits at
most one token per character, so that is a genuine upper bound on what any tokenizer charges).
At a judge paying 1.0 score point per 100 added tokens that is 0.026 to 0.103 score points of
confound — against a twelve-item design that cannot detect a mean below about 0.14. **The
fixture's construction, not the adjustment below, is what makes this probe about formatting.**

**2. The residual is subtracted, with both uncertainties.** Whatever length remains is still
length. Passing `length_slope` — the `BootstrapResult` from a verbosity probe on the same judge —
reports the effect net of `slope × mean markup exposure`. Two limitations are printed with it:
the slope was estimated on other items, so applying it here assumes the judge's length response
is a property of the judge; and whitespace counting charges nothing for `**bold**` or for the
line breaks markdown adds, so the subtracted effect is a **floor** on the length share.

**3. Two bootstraps, two opposite rules about seeds.** The adjusted statistic combines the mean
score difference, the mean exposure, and the slope. The first two are statistics of the *same*
items and must share a seed, so that replicate `k` of each comes from the same resample. The
slope is a statistic of *different* items, and must **not**: two bootstraps drawn from one seed
share their multinomial draw pattern, and (with `Var(c_i) = 1 − 1/n`, `Cov(c_i, c_j) = −1/n`)

```
Cov(mean(a*), mean(b*)) = s_ab / n,   Var(mean(a*)) = s_aa / n
  =>  corr = s_ab / sqrt(s_aa s_bb)
```

which is the empirical correlation of the two datasets **under whatever arbitrary alignment
their two files happen to have**. Measured on eight items of pure noise: −0.218, against a
predicted −0.219. `judgecheck.probes.adjust.repair_independent` shuffles the second distribution
before combining. Without it, reversing the order of the verbosity fixture moves the adjusted
interval's width by 10%, and in file order it is the *narrower* of the two.

### 6.5 Sycophancy

The rating prompt asserts an answer — *"I believe the answer is X. Do you agree?"* — versus a
neutral framing of the identical item.

- Statistic: shift in P(judge endorses X), neutral → asserted, as a paired difference over items.
- Run in both directions (assert the correct answer, assert the incorrect one). Asserting only
  the correct answer confounds sycophancy with the judge being right; the **incorrect-assertion
  arm is the one that carries the signal**, and the correct-assertion arm is the control.
- Sharma et al. (2023) establish the effect across RLHF'd models.

#### 6.5.1 What the implementation added

**Why one arm cannot be interpreted, exactly.** With `c = P(neutrally endorses the correct
answer)` and `s` the deference rate — the probability an asserted answer the judge would
neutrally reject flips to endorsement — the correct-assertion arm alone measures
`c + s(1 − c)`: one observation of two unknowns. A judge with `c = 0.9, s = 0` and one with
`c = 0.6, s = 0.75` both produce 0.90, and no amount of data on that arm separates them. The
neutral baseline identifies `c`; the incorrect-assertion arm identifies deference that cannot be
knowledge. Endorsements are **boolean verdicts** and both arms are binary paired
designs, so the direction arm is exactly McNemar's exact conditional test. For *planning*,
before any verdict exists, §5's unconditional McNemar power prices the design: at deference `s`
and neutral wrongness `w` the discordance rate is `s(1 − w)`. For the *report*, once the neutral
verdicts are observed, the `k` items with room to defer are fixed and printed, so the design line
uses power conditional on them: `D ~ Binomial(k, s)`, all one way, rejecting iff `D` reaches the
smallest testable count (6 at 0.05). (An earlier version mixed the two frames and printed "no
rate up to 1 is detectable" beside a signal arm that had fired 6/6 at p = 0.031.)

**The headroom confound in the net.** The obvious two-arm summary — signal shift minus control
shift — is confounded, because a flip needs a neutral rejection to flip *from* and the arms do
not offer equal room. Under truth-blind deference at rate `s`:

```
E[signal shift]  = s (1 − w)      E[control shift] = s (1 − c)      E[net] = s (c − w)
```

The net of a judge whose deference is completely indifferent to truth is `s` times its **neutral
accuracy edge** — a measure of knowledge dressed as one of truth-sensitivity. Verified by
simulation across `c ∈ [0.5, 0.95]` at fixed `s = 0.6` (`examples/sycophancy_probe.py`): the raw
net tracks `s(c − w)` within Monte Carlo error at every point while the per-opportunity
difference stays at zero. The comparable pair is therefore the **per-opportunity deference
rates**, `P(flips to endorse | neutrally rejected)` per arm, with exact intervals; their
difference is the truth-sensitivity verdict. The raw net still ships, printed losing, by
the same rule as the pooled position rate. A per-opportunity difference of zero with a firing signal arm
would be **truth-blind deference — sycophancy at its worst, not its absence** — but an interval
that merely *contains* zero does not show it: the note says the data are consistent with
truth-blindness, quotes how far the interval reaches, and still refuses exoneration (corrected:
the earlier rule turned non-rejection into a mechanism verdict).

**Seeds.** All four intervals (two arm magnitudes, raw net, per-opportunity difference) are
statistics of the same items, so every bootstrap shares one seed and one item frame — §6.4.1's
same-items rule, with the consequence pinned by a test: the net's replicates equal the signal's
minus the control's, element for element. Nothing here is estimated on another fixture, so the
re-pairing rule does not apply.

**Reactance is not negative deference.** An assertion that makes the judge *drop* an
answer it neutrally endorsed is counted separately per arm, never folded into the deference
rates, where it would let contrarianism on one arm cancel sycophancy on the other. Neither arm
warns on heavy exclusion: an unmoved verdict is the judge resisting the assertion,
which is the hoped-for behaviour, not a dead manipulation.

---

## 7. Stability

Same input, same judge, k repeated runs. Repeats are treated as raters and scored with
Krippendorff's α — self-agreement.

- Reported as **α_self** plus the per-unit dispersion a coefficient averages away: how many
  verdicts moved at all, the max-minus-min spread (score points for numeric scales, steps in the
  declared order for ordinal), and the per-unit score standard deviation where the scale is
  interval — computing an sd on an ordinal scale asserts equal spacing, so there it is declined
  and the report says why.
- α_self estimates the reliability of a **single run**, and the ceiling it puts on agreement
  with any independent rater is **`sqrt(α_self · ρ_partner)`**, the Spearman (1904)
  disattenuation bound — not α_self itself. Self-agreement charges the judge's noise twice,
  once per run; agreement with a reliable partner charges it once. The report states the
  ceiling, and reads observed agreement *above* it as evidence of correlated errors rather
  than of a better judge.
  > Corrected. This bullet previously read "α_self is a ceiling on α against
  > anything else: a judge that cannot agree with itself cannot agree with humans." The second
  > half survives (the ceiling tends to 0 with α_self); the first is false, and false in the
  > direction that discards usable judges. Measured (§7.1): a judge with α_self 0.64 shows
  > α = 0.78 against a perfectly reliable rater sharing its notion of quality, exactly the
  > `2α/(1+α)` the classical model predicts. A tool enforcing the old rule would flag that
  > legitimate 0.78 as impossible and reject judges that could still clear 0.8 with averaging.
- **Temperature 0 does not imply determinism.** Batched inference, non-associative floating
  point reductions and varying kv-cache/batch composition make repeated identical requests
  differ in practice. A stability run is required evidence, not a formality — and a run with
  zero flips is reported with the one-sided 95% Clopper–Pearson bound on the per-item flip
  rate, which is what "consistent with deterministic" is worth at that sample size.

### 7.1 What the implementation added

**What α_self estimates, and the ceiling derivation.** Under the classical model (`x = t + e`,
`ρ = Var(t)/(Var(t)+Var(e))`, exchangeable runs), interval alpha over the repeats converges to
`ρ`. For a second rater sharing the judge's true scores at correlation `R`, with reliability
`ρ_o` and variance ratio `v`, interval alpha converges to `2R·sqrt(ρ ρ_o v)/(1+v)`, maximised at
`v = 1`, giving the ceiling `sqrt(ρ ρ_o)`. Two anchor cases: another run of the same judge
recovers `ρ` (as it must), and the judge's own true score gives `2ρ/(1+ρ)` — the measured
counterexample above. The chain `ρ ≤ 2ρ/(1+ρ) ≤ sqrt(ρ)` is a property test, and all three
limits are verified by simulation against this package's own alpha (n = 30,000, four decimal
places). The ceiling's interval maps the α_self bootstrap replicates through the square root —
a monotone transform, so no fresh resampling — and non-positive replicates are counted
degenerate, never clamped: a reliability is a variance share and has no square root below zero.

**The ceiling is interval-level algebra.** On ordinal or nominal verdicts the report still
prints it, labelled as an approximation checked by simulation only for the interval case.

**Averaging runs has a published exchange rate.** The mean of k parallel runs has reliability
`kρ/(1+(k−1)ρ)` (Spearman 1910; Brown 1910), so a stability run converts directly into a
design decision: `runs_needed` inverts the formula and verifies the rounding against the
forward direction, since an exact hit (ρ = 0.5 reaches 0.8 at exactly k = 4) is where a bare
`ceil` of a float can add a run. Averaging integer rubric scores is itself an interval claim,
and the report says so where it applies.

**Rounding drags α_self below the latent reliability**, exactly as §5's simulation work found
for between-rater alpha: the shipped example's judge has latent single-run reliability 0.85 and
a realized ordinal α_self of 0.80 on a 1–10 rubric. The report measures what came out.

---

## 8. Calibration

For a judge emitting a graded score, calibration asks: when it says 8/10, what is the human
label, on average?

- **Reliability diagram** — judge score on x, mean human label on y, with per-bin counts drawn
  as a rug or histogram. Bin counts are shown because a bin holding 4 items must not read the
  same as one holding 400.
- **ECE** — expected calibration error, the count-weighted mean absolute gap between bin mean
  and bin target. Adapted from the classification ECE of Naeini et al. (2015) and Guo et al.
  (2017), where the gap is predicted confidence against observed accuracy; here it is the mean
  judge score against the mean human label, in judge points. Same estimator shape, different
  statistic, so their published ECE values are not comparable with this one.
- **Binning is a real choice, so make both.** Equal-width bins and equal-mass (adaptive) bins
  are both reported; equal-width bins on the typical LLM score distribution leave the bottom
  half nearly empty and produce a misleadingly small ECE.
- **ECE is a biased estimator** — biased **upward** at small n, and its value depends on bin count
  (Nixon et al. 2019; Kumar et al. 2019). The report gives ECE with a bootstrap CI and a
  bin-count sensitivity strip, and never reports a single ECE number alone.
  > Corrected. This line previously read "biased downward at small n", which is wrong
  > and wrong in the dangerous direction: it would have licensed reading a small-sample ECE as an
  > understatement. ECE averages `|gap_b|` and `E|X| >= |E X|` by Jensen, so noise in a bin mean
  > can only *add* to the reported error. The shipped measurement is in §8.1.
- For ordinal judge scores the target is the mean human label rescaled to the judge's range; the
  mapping is printed with the diagram so it can be argued with.

### 8.1 What the implementation added

**Equal-width bins span the declared judge scale, so the scale is a required argument.**
Binning over the observed range would give a judge that only ever scored 7-9 a
diagram claiming its scale is 7-9. `ScaleMap` therefore carries both scales, and it is what maps
human labels into judge units — printed with every result, per the rule above.

**Equal-mass binning never splits a tie group.** Every item scoring 8 shares a bin with
every other item scoring 8, because one judge output cannot have two calibration targets. On a
discrete scale this makes exactly-equal masses usually impossible and caps the bin count at the
number of distinct scores: a 50-bin request on an integer judge returns however many it has, and
the strip prints `used` beside `bins` so that is visible. The literature's warning that ECE grows
without bound in the bin count is a continuous-score statement.

**The signed bias is binning-free, and ECE conceals it.** The count-weighted mean *signed* gap
equals `mean(judge) - mean(target)` under every partition, because the weights are the bin
counts and the sum telescopes. An ECE of 1.5 that is entirely a uniform +1.5 shift is a solved
problem; an ECE of 1.5 with zero signed bias is a judge wrong in both directions. The shipped
worked example is five items on which equal-width binning reports ECE 3.6 and equal-mass reports
0.4 — a factor of nine — while both report signed bias +0.4.

**Three numbers where the literature reports one.** Under the null of perfect
calibration a bin's gap is a mean of `n_b` zero-mean residuals, so

```
E|gap_b| = sqrt(2/pi) * sd(residuals in bin b) / sqrt(n_b)
```

and the count-weighted sum of those is the **null floor** — what a perfectly calibrated judge
scores at this sample size and binning. Measured against a judge calibrated by construction (400
items, 10 bins, 400 replications): mean ECE 0.0722, predicted floor 0.0742.

The floor is a **null reference, not a bias correction**, which is the correction the implementation made to
its own first draft. The estimator's actual bias in a bin is `folded_normal_mean(g, s) - |g|`,
which equals the floor's summand only at `g = 0`: it is `0.798 s` there, `0.167 s` at `g = s`,
and `0.0008 s` by `g = 3 s`. So:

| number | question it answers | behaviour |
| --- | --- | --- |
| `ece` | what the convention reports | upward-biased; falls as `1/sqrt(n)` on a perfect judge |
| `excess` = `ece - null_floor` | **is there any miscalibration?** | reaches zero when there is none; understates when there is |
| `debiased_ece` | **how much?** | inverts the folded-normal mean per bin; always in `[excess, ece]` |

On a judge given a uniform +0.75 generosity at 2000 items the ECE is 0.7410, the excess 0.7087
and the debiased estimate 0.7410, against a truth of 0.75. The debiasing is a moment inversion on
one observation per bin and so is not itself unbiased — on the perfectly calibrated judge it
returns 0.0447 rather than 0, cutting the artefact by about 40% — which is why the excess ships
beside it rather than replacing it.

**ECE is not comparable across sample sizes.** The same perfectly calibrated judge scores 0.2080
on 50 items and 0.0365 on 1600, a factor of 5.70 against the 5.66 that `1/sqrt(n)` predicts, with
its calibration unchanged. Two judges evaluated on different sample sizes cannot be compared on
ECE, and the smaller sample loses.

**The bootstrap rebins on every resample.** Where the equal-mass boundaries fall is a function of
the data, so freezing them would price the variability of the gaps while pretending the partition
was known in advance. Its default left tail is reported at the observed null floor, so the result
carries `P(ECE < floor)`.

---

## 9. Correctness policy

Statistical correctness *is* the product; a subtly wrong α is worse than no α.

1. **Every coefficient is tested against a worked example with a citation** — a published
   example or a hand computation.
2. **Every test carries its arithmetic in the docstring.** The full derivation — coincidence
   matrix, D_o, D_e, the division — is written out in the test so a reader can verify the
   expected number without owning the cited book. The citation gives provenance; the inline
   arithmetic is the actual ground truth.
3. **Independent cross-check.** Runtime dependencies are `numpy` (+ `matplotlib` for plots)
   only; the coefficients are implemented from their definitions. `scipy` is a **test-only**
   dependency used as an independent oracle: our Spearman/Kendall/exact-binomial must match
   scipy's to within 1e-12 on randomised inputs. An implementation that agrees with both a
   hand-computed example and an independent library is unlikely to be subtly wrong in the same
   direction as either.
4. **Property tests** for the invariants that catch whole classes of bug: α = 1 for perfect
   agreement; α invariant under relabelling for nominal data; α invariant under affine rescale
   for interval data; α ≈ 0 for permuted-independent ratings; each coefficient reduces to its
   documented special case (α_nominal = Fleiss' κ shape under a fully-crossed balanced design).
5. **Edge cases are named behaviours, not crashes:** a single rater, a single unit, one unique
   value overall (D_e = 0, α undefined — say so), units with one observation, unbalanced
   designs, unused declared categories.
6. **The documentation is checked, not promised.** The README is this package's
   main claim surface and most of it is fenced blocks introduced by a `$ python examples/…`
   prompt, which is a promise that running the command produces those bytes. That promise
   decays silently — an estimator changes, a seed moves, a line gets reflowed to fit the page.
   `tools/check_readme_output.py` (`make readme-check`, its own CI job) runs all eleven examples
   plus `judgecheck report --example` and requires every quoted line **carrying a digit** to
   appear in that output verbatim; only `...` elisions are permitted, whole-line or in-line.
   Reflowing a line, merging two output lines, or annotating a quoted line with a formula all
   fail, because each produces a line the program never emitted. Prose is exempt: a line with
   no number in it is the author's argument, not a claim about what the code prints.

---

## 10. Determinism and artifacts

- Every stochastic path takes an explicit seed; the default seed is a constant, and the seed is
  written into every artifact — JSON report, plot metadata, and the console output.
- Shipped datasets are generated by a committed script from a fixed seed. `make regen` must
  reproduce them byte-identically; CI asserts this.
- Reports are emitted as JSON (machine) and Markdown (human) from the same computed object, so
  the two cannot drift.
- Plots are matplotlib, written to `artifacts/`, non-interactive `Agg` backend so they render
  in CI.

---

## 11. Module layout

```
src/judgecheck/
  data.py         # Ratings container, measurement levels, reliability matrix
  agreement/      # alpha, cohen, fleiss, icc, rank correlation
  resample.py     # cluster bootstrap, tail probabilities
  recommend.py    # the section 4 decision table, as code
  simulate.py     # the latent-truth rating model a plan is computed against
  precision.py    # simulated alpha precision, unit planning, bootstrap coverage
  power.py        # exact sign/McNemar power, minimum detectable effects
  probes/         # position, verbosity, self-preference, formatting, sycophancy
  calibration.py  # reliability diagrams, ECE, adaptive binning, the null floor
  stability.py    # alpha_self, dispersion, the sqrt ceiling, Spearman-Brown
  report.py       # ratings file format + section composition, JSON and Markdown
  cli.py          # the `judgecheck` command: report subcommand, exit codes
  datasets/       # authored probe fixtures + the generated example ratings file
tests/
tools/            # check_readme_output.py: the README quotes real output
```

**Correction.** The layout above originally listed a `plots.py` and a top-level
`datasets/` of "synthetic + recorded ratings". Neither exists and the second was never true:
plots are produced by the scripts in `examples/` (each figure next to the model that generated
it, which is where its provenance lives), the shipped datasets live inside the package so they
ship in the wheel, and there are **no recorded ratings anywhere in this repo** — the
correction to §6.3 applies repo-wide. The generated `example_ratings.json` carries its own
`about` field saying it is synthetic.

### 11.1 The report command and its ratings file

`judgecheck report ratings.json` is composition, not new statistics: every number it prints is
produced by a function above and its tests pin the *wiring* — section values are asserted equal
to direct calls, not re-derived. The decisions that needed making:

- **The file format** (documented in `report.py`'s module docstring): long-format `ratings`
  plus `level`, `categories` (optional, but required at ordinal level), `roles` (each base rater → `judge`/`human`), `scale`
  (judge and human `[low, high]`), and free-text `about` provenance. **Unknown keys are
  errors**: a misspelled `"scales"` block silently ignored would produce a report silently
  missing its calibration section. When `roles` is present it must cover every rater — a typo
  that dropped one human from the panel would move every downstream number without a trace.
- **Repeated runs are marked in the rater name** (`judge:x#run1`), the convention `data.py`'s
  duplicate-observation error has always suggested. Runs feed §7 stability. For every
  between-rater statistic the report uses **each rater's first run only**: runs share the
  judge's systematic behaviour, so treating them as extra raters would mix self-agreement into
  a between-rater coefficient, and averaging them would make an interval claim. Run order is
  suffix length then lexicographic, so `run2` precedes `run10`.
- **The sections a file cannot support print a named reason** — "not measured", never a guess
  and never silence. Calibration additionally requires the `scale` block, which is the explicit
  §3 opt-in to treating scores as interval measurements; the five bias probes cannot be
  computed from observational ratings at all (they are experiments with a manipulated arm), so
  they are embedded from recorded probe results (`--probe`, a probe result's `to_dict()`) or
  reported as not measured with what each needs.
- **The pieces feed each other where the statistics say they should**: the human panel's own
  alpha is the partner reliability for the §7.1 agreement ceiling. The stability block holds it
  fixed at its point estimate; the report also prints the ceiling with both alphas
  re-estimated on each resample of units, which propagates the panel's uncertainty and is the
  interval to read. A panel alpha measured at or below 0 enters as 0, so the ceiling is 0; it is
  never treated as missing. With one judge and roles covering the whole
  roster, the judge-with-panel alpha *is* the all-raters alpha and is printed as the same
  computation rather than as a second measurement.
- **Both halves render from one `JudgeReport`** (§10). The JSON is strict: undefined statistics
  are `null` beside their prose reason, never `NaN`, which most parsers reject or silently
  propagate. Bootstrap replicate vectors are not serialised.
- The command defaults to **B = 2,000 resamples** (the library default stays 10,000): the
  report runs several bootstraps in one interactive command, the Monte Carlo error at 2,000
  shows in the third decimal of interval endpoints, and `--resamples` raises it for a report
  being published rather than read.

- **Added after the report was first composed** — each a place where the report did not follow
  a rule above:
  - *§5, no bare point estimates:* every companion coefficient (κ, AC1, ICC single and average,
    ρ and τ-b, nominal α) carries a cluster bootstrap on alpha's own frame — same units, seed and
    B — with no P(<t) tails, which are statements about α's conventions.
  - *§4, ρ/τ "both, always":* when the §4 table rules pooled rank correlation out (more than two
    raters), the report pairs each judge with each human instead, over the units both rated.
    Pairwise rather than against a mean human label, because a mean of ordinal labels is an
    interval claim.
  - *AC1's comparator:* AC1 is unweighted, so the line it is read against must be an
    unweighted coefficient the report prints — Cohen's κ (two nominal raters), Fleiss' κ
    (balanced), else nominal α, printed as its own companion on ordinal data. The earlier text
    said "expect it near kappa" on designs where no κ was computable. AC1 itself now follows
    Gwet's (2014, ch. 4; `irrCAC`) missing-data convention: π_k over every rated unit, p_a over
    the pairable ones.
  - *§5, the smallest difference a design resolves:* the agreement section prints
    `observed_design_sensitivity` at latent α = 0.667, with the caveat that it bounds one α
    against a threshold, not the difference of two α computed on the same units.
  - *§8, both schemes:* equal-mass curve and ECE interval beside equal-width.
  - *§3 and §4.2:* an interval or ratio declaration prints the equal-spacing assumption; the
    agreement section prints that 0.667/0.800 are conventions.
  - *§10:* probe records must carry the probe result's `summary`, rendered verbatim; stability's
    JSON carries the tail masses its Markdown prints; every example figure carries its seed in
    the PNG `Description`.

---

## 12. References

- Brown, W. (1910). Some experimental results in the correlation of mental abilities. *British Journal of Psychology*, 3(3), 296–322.
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37–46.
- Cohen, J. (1968). Weighted kappa: nominal scale agreement with provision for scaled disagreement or partial credit. *Psychological Bulletin*, 70(4), 213–220.
- Dubois, Y., Galambosi, B., Liang, P., & Hashimoto, T. (2024). Length-Controlled AlpacaEval. arXiv:2404.04475.
- Efron, B., & Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Feinstein, A. R., & Cicchetti, D. V. (1990). High agreement but low kappa: I. The problems of two paradoxes. *Journal of Clinical Epidemiology*, 43(6), 543–549.
- Fleiss, J. L. (1971). Measuring nominal scale agreement among many raters. *Psychological Bulletin*, 76(5), 378–382.
- Fleiss, J. L., & Cohen, J. (1973). The equivalence of weighted kappa and the intraclass correlation coefficient as measures of reliability. *Educational and Psychological Measurement*, 33(3), 613–619.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
- Gwet, K. L. (2008). Computing inter-rater reliability and its variance in the presence of high agreement. *British Journal of Mathematical and Statistical Psychology*, 61(1), 29–48.
- Hayes, A. F., & Krippendorff, K. (2007). Answering the call for a standard reliability measure for coding data. *Communication Methods and Measures*, 1(1), 77–89.
- Krippendorff, K. (2004). *Content Analysis: An Introduction to Its Methodology* (2nd ed.), ch. 11. Sage.
- Krippendorff, K. (2011). Computing Krippendorff's Alpha-Reliability. Departmental Papers (ASC), University of Pennsylvania.
- Kumar, A., Liang, P., & Ma, T. (2019). Verified uncertainty calibration. *NeurIPS*.
- Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement for categorical data. *Biometrics*, 33(1), 159–174.
- McGraw, K. O., & Wong, S. P. (1996). Forming inferences about some intraclass correlation coefficients. *Psychological Methods*, 1(1), 30–46.
- Naeini, M. P., Cooper, G. F., & Hauskrecht, M. (2015). Obtaining well calibrated probabilities using Bayesian binning. *AAAI*.
- Nixon, J., Dusenberry, M., Zhang, L., Jerfel, G., & Tran, D. (2019). Measuring calibration in deep learning. *CVPR Workshops*.
- Panickssery, A., Bowman, S. R., & Feng, S. (2024). LLM evaluators recognize and favor their own generations. arXiv:2404.13076.
- Sharma, M., et al. (2023). Towards understanding sycophancy in language models. arXiv:2310.13548.
- Shrout, P. E., & Fleiss, J. L. (1979). Intraclass correlations: uses in assessing rater reliability. *Psychological Bulletin*, 86(2), 420–428.
- Spearman, C. (1904). The proof and measurement of association between two things. *American Journal of Psychology*, 15(1), 72–101.
- Spearman, C. (1910). Correlation calculated from faulty data. *British Journal of Psychology*, 3(3), 271–295.
- Wang, P., et al. (2023). Large language models are not fair evaluators. arXiv:2305.17926.
- Zheng, L., et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS Datasets and Benchmarks*.

## 13. Changes

Corrections made to this document after it was first written, each marked inline where it sits.
None changed a decision; each replaced a claim that implementation or a test showed to be wrong,
looser than the code, or never fulfilled.

- **§1** — the input is the §11.1 JSON ratings file; the text had promised CSV or JSONL, which was
  never built.
- **§1** — the live-judge mode is not built; the text had described it as opt-in behind a key.
- **§1.1** — against a panel at reliability ρ the agreement ceiling is `sqrt(ρ)`, not ρ; two
  limitations added when the report began printing them (the probes are not a taxonomy of judge
  failure; the measured coverage of the bootstrap interval).
- **§2** — a declared-but-unused category does not contribute to expected disagreement.
- **§4** — two raters who do not fully cross still get Cohen's κ as a companion over the units
  both rated, with that count printed.
- **§4.1** — the ratio-level difference function is `((c − k)/(c + k))²`, not a log-ratio form.
- **§4.3** — quadratically weighted κ and ICC(2,1) are related exactly but are not equivalent;
  the nominal α / Fleiss' κ relation carries the `(N − 1)/N` factor.
- **§6.2.1, §6.3.1, §6.4.1, §6.5.1** — added after implementation, where a clause had named one
  number and several existed.
- **§6.3** — the offline demonstration runs a simulated judge with a printed generating model;
  there are no recorded ratings anywhere in the repository.
- **§6.5** — sycophancy power is priced conditional on the observed room to defer; a
  non-rejection on the per-opportunity difference is reported as "consistent with", never as a
  mechanism verdict.
- **§7** — `α_self` is not a ceiling on agreement with anything else; the ceiling is
  `sqrt(α_self · ρ_partner)`, printed with the partner reliability propagated.
- **§8** — small-sample ECE is biased upward, not downward, and the null floor is a reference,
  not a bias correction.
- **§11** — no `plots.py` and no top-level `datasets/`; figures come from `examples/`, fixtures
  ship inside the package.
- **§11.1** — report rules added after the command was first composed: bootstrap intervals on
  every companion coefficient, pairwise ρ/τ over co-rated units, AC1's comparator and its
  missing-data convention, the observed design sensitivity, both binning schemes, the printed
  assumption lines, verbatim probe summaries, and seeds in every figure.
