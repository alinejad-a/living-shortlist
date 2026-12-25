#!/usr/bin/env python3
"""Living shortlist: a patient-aware and target-aware way to grow a cohort.

Two ideas in one file.

1. Patient-aware. Before the next patient is profiled, ask which KIND of patient
   (tumour subtype x response to treatment) would sharpen the target ranking the
   most, and profile that kind first.

2. Target-aware. Store every go / no-go decision together with the rule that
   made it, and re-check every decision automatically each time the cohort grows.
   A rejected target that the new data lifts raises an alert. Two reviews in a row
   confirm it.

The replay tests both ideas on public cohorts with known outcomes: patients "arrive"
in a chosen order, the ranking is rebuilt at each review, and the result is compared
with the ranking from the whole archive. Two cohorts are expression trials; the third
is a spatial single-cell cohort (imaging mass cytometry).

Commands
    replay            run the replay and write results/ and docs/data.js
    recheck           re-check your own decisions against a new ranking table
    next              which kind of patient your own cohort needs next
    saving            how much choosing patients would save on your archive, from counts alone
    surface           rebuild data/surface_genes.csv from the Zenodo table
    prepare-gse25066  build the gene-level table of the second trial from GEO files
    prepare-spatial   build the per-patient table of the spatial cohort from its single cells
    drug-targets      rebuild data/breast_cancer_drug_targets.csv from an Open Targets answer
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import time
from statistics import NormalDist

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- every choice of the demo is a constant here -----------------------------------------
SHORTLIST = 25            # the rule: a target is "go" if it ranks in the top 25
CONFIRM = 2               # reviews in a row that must disagree with a decision before it flips
HISTORIES = 500           # replayed arrival orders per way of choosing patients
SEED = 2
MIN_DATABASES = 3         # a gene is a surface protein if >= 3 of 5 databases list it
PRICE_USD = 5091          # one spatial slide per patient, US core-facility list price
START_PER_KIND = 3        # chosen cohorts start with 3 patients of every kind
WAYS = ["random", "guided", "subtype"]   # as they come / chosen by subtype and response / by subtype only
PREDICTOR_AUCS = [0.6, 0.7, 0.8, 0.9, 0.95]   # how well a predictor of response separates responders (0.5 = not at all)
PREDICTOR_BINS = 3                         # patients are grouped into thirds of the predicted score inside each subtype
STUDIES = {
    "ispy2": dict(name="I-SPY2 (GEO GSE194040)", strata=["HR- HER2-", "HR- HER2+", "HR+ HER2-", "HR+ HER2+"],
                  reviews=[100, 150, 200, 300, 400, 500, 600, 800], proxy=("mp", "MammaPrint risk class, known before treatment")),
    "gse25066": dict(name="Hatzis et al. 2011 (GEO GSE25066)", strata=["ER-", "ER+"], reviews=[100, 150, 200, 300, 400],
                     proxy=("grade3", "Tumour grade 3 or lower, known before treatment")),
    "metabric_imc": dict(name="METABRIC imaging mass cytometry (Zenodo 5850952)", strata=["ER+ HER2-", "ER- HER2-", "HER2+"],
                         reviews=[100, 150, 200, 300, 400], shortlist=15,
                         outcomes={"10 years": "alive_10y", "5 years": "alive_5y"}),
}
SPATIAL_PLACES = ["tumour cells", "stroma cells", "tumour cells at the border", "stroma cells at the border"]
SPATIAL_MIN_CELLS = 20    # a patient needs this many cells in every place
SPATIAL_SKIP = ["Histone H3", "DNA1", "DNA2"]   # channels that mark nuclei, not proteins of interest


def rule_text(shortlist=SHORTLIST):
    return f"rank <= {shortlist} among surface proteins (>= {MIN_DATABASES} of 5 databases)"


# ---- data ---------------------------------------------------------------------------------
class Trial:
    """The archive: one row per patient, one column per gene.

    A patient's kind is 2 * subtype + response, so even kinds are non-responders.
    """

    def __init__(self, Z, subtype, response, genes, patients, strata, proxy=None):
        Z = np.asarray(Z, dtype=np.float64)
        self.Z = Z - Z.mean(0)                                          # centred, for stable sums of squares
        self.Z2 = self.Z * self.Z
        self.n, self.g = self.Z.shape
        self.genes, self.patients, self.strata = list(genes), list(patients), list(strata)
        self.subtype = np.asarray(subtype, dtype=int)
        self.kind = 2 * self.subtype + np.asarray(response, dtype=int)
        self.k = 2 * len(self.strata)
        self.kinds = [f"{s}, {r}" for s in self.strata for r in ("non-responder", "responder")]
        self.weights = np.bincount(self.subtype, minlength=len(self.strata)) / self.n   # subtype shares in the archive
        self.available = np.bincount(self.kind, minlength=self.k)                       # patients of each kind in the archive
        self.proxy = None if proxy is None else np.asarray(proxy)                      # a field known before profiling

    @classmethod
    def from_files(cls, expr_path, clinical_path, strata, surface_path=None, min_databases=MIN_DATABASES, proxy=None,
                   outcome="response", rows=None):
        """expr: genes x patients table. clinical: patient_id, stratum, response (1 = responder).

        outcome names another 0/1 column to use as the response; patients without a value are left out.
        rows keeps only the measurements for which rows(name) is true.
        """
        clinical = pd.read_csv(clinical_path, dtype=str)
        expr = pd.read_csv(expr_path, sep="\t", index_col=0)
        expr.columns = expr.columns.astype(str)
        if rows is not None:
            expr = expr[[bool(rows(name)) for name in expr.index]]
        clinical = clinical[clinical[outcome].isin(["0", "1"])].assign(response=lambda t: t[outcome])
        use = clinical[clinical.patient_id.isin(expr.columns) & clinical.stratum.isin(strata)]
        use = use.drop_duplicates("patient_id").reset_index(drop=True)
        genes = set(expr.index[~expr.isna().any(axis=1)])               # genes measured in every sample
        if surface_path:
            surface = pd.read_csv(surface_path, dtype=str)
            genes &= set(surface.gene[surface.n_databases.astype(int) >= min_databases])
        genes = sorted(genes)
        Z = expr.loc[genes, use.patient_id].T.to_numpy(np.float64)
        return cls(Z, use.stratum.map(strata.index), use.response.astype(int), genes, use.patient_id.tolist(), strata,
                   use[proxy].to_numpy() if proxy and proxy in use else None)


# ---- the score: how much higher is a gene in non-responders -------------------------------
def effects(S, Q, cnt, w, raw=None):
    """Standardised difference (non-responders minus responders), averaged over subtypes.

    S, Q: sums and sums of squares per cohort and kind, shape (cohorts, kinds, genes).
    cnt:  patients per cohort and kind, shape (cohorts, kinds).
    The subtype weights w come from the archive, so the target of the estimate does not
    depend on which patients were chosen. That keeps guided choice unbiased.
    """
    cnt = cnt.astype(np.float64)
    c1 = np.maximum(cnt, 1)[:, :, None]
    ok = (cnt if raw is None else raw) >= 2                             # at least two patients really profiled
    var = np.where(ok[:, :, None], (Q - S * S / c1) / (np.maximum(cnt, 2)[:, :, None] - 1), 0.0)
    both = ok[:, 0::2] & ok[:, 1::2]                                    # subtype has both groups
    wh = w[None] * both
    wh = wh / np.maximum(wh.sum(1, keepdims=True), 1e-12)
    spread = (wh[:, :, None] * (var[:, 0::2] + var[:, 1::2]) / 2).sum(1)
    diff = (wh[:, :, None] * (S[:, 0::2] / c1[:, 0::2] - S[:, 1::2] / c1[:, 1::2])).sum(1)
    return diff / np.sqrt(np.maximum(spread, 1e-12))


def rank_cohorts(trial, cohorts, patient_weights=None):
    """Rank every gene (1 = best) in each cohort. A cohort is an array of patient indices.

    patient_weights: one array per cohort. A patient chosen on a field other than subtype and
    response stands for several archive patients, and is weighted by that number.
    """
    k = trial.k
    rows = np.concatenate([np.full(len(c), i) for i, c in enumerate(cohorts)])
    cols = np.concatenate(cohorts)
    shape = (len(cohorts) * k, trial.n)
    raw = sp.csr_matrix((np.ones(len(cols)), (rows * k + trial.kind[cols], cols)), shape=shape)
    member = raw if patient_weights is None else sp.csr_matrix((np.concatenate(patient_weights), (rows * k + trial.kind[cols], cols)), shape=shape)
    d = effects((member @ trial.Z).reshape(-1, k, trial.g), (member @ trial.Z2).reshape(-1, k, trial.g),
                np.asarray(member.sum(1)).reshape(-1, k), trial.weights, np.asarray(raw.sum(1)).reshape(-1, k))
    return (np.argsort(np.argsort(-d, axis=1), axis=1) + 1).astype(np.int16), d


# ---- idea 1: which patient next -----------------------------------------------------------
def next_patient_gain(counts, weights, available=None):
    """How much one more patient of each kind reduces the uncertainty of the score.

    The sampling variance of the score is proportional to
        sum over subtypes of  weight^2 * (1/n_non_responders + 1/n_responders),
    so one more patient of a kind with n patients removes  weight^2 / (n * (n + 1)).
    Assumes a similar spread in every kind. Kinds with nobody left are excluded.
    """
    counts = np.asarray(counts, dtype=float)
    per_patient = np.where(counts > 0, 1.0 / np.maximum(counts * (counts + 1.0), 1e-12), 2.0)
    gain = np.repeat(np.asarray(weights, dtype=float), 2) ** 2 * per_patient
    if available is not None:
        gain[counts >= np.asarray(available)] = -1.0
    return gain


def expected_saving(available, weights, sizes, start=START_PER_KIND):
    """Percent fewer patients the chosen cohort should need, from the archive's counts alone.

    available: patients of each kind in the archive (subtype by subtype: non-responders, responders).
    weights:   each subtype's share. No expression data is used.

    The error of a cohort's score against the whole archive is close to
        sum over kinds of  weight^2 * (1/n_kind - 1/N_kind).
    A random cohort of n patients keeps the archive's proportions, so its error is (1/n - 1/N) * C
    with C = sum of weight^2 * N / N_kind. Grow a cohort by the rule, take its error, and solve
    for the size of the random cohort with the same error. Assumes a similar spread in every kind.
    """
    available = np.asarray(available, dtype=float)
    assert (available > 0).all(), "every kind needs at least one patient in the archive"
    total = available.sum()
    w2 = np.repeat(np.asarray(weights, dtype=float), 2) ** 2
    C = float((w2 * total / available).sum())
    counts = np.minimum(float(start), available)
    sizes, out = set(int(n) for n in sizes), {}
    for n in range(int(counts.sum()), int(min(max(sizes), total)) + 1):
        if n in sizes:
            error = float((w2 * (1.0 / counts - 1.0 / available)).sum())
            out[n] = 100.0 * (1.0 - n * (error / C + 1.0 / total))
        if n < total:
            counts[int(np.argmax(next_patient_gain(counts, weights, available)))] += 1
    return out


def saving_without_limit(available, weights):
    """The same, for an archive so large that no kind runs out: 1 - 4 / sum of share / (p * (1 - p))."""
    available = np.asarray(available, dtype=float)
    w2 = np.repeat(np.asarray(weights, dtype=float), 2) ** 2
    return 100.0 * (1.0 - 4.0 * float(np.sum(weights)) ** 2 / float((w2 * available.sum() / available).sum()))


def predicted_vs_observed(replays):
    """For every replay and review: the saving the replay measured next to the saving predicted from counts."""
    rows = []
    for name, r in replays.items():
        trial = r["trial"]
        seen = r["equal"][r["equal"].way == "guided"]
        predicted = expected_saving(trial.available, trial.weights, seen.chosen_patients)
        for n, observed in zip(seen.chosen_patients.astype(int), seen.fewer_pct):
            rows.append(dict(dataset=name, archive_patients=trial.n, chosen_patients=n, observed_fewer_pct=observed,
                             predicted_fewer_pct=predicted[n], large_archive_fewer_pct=saving_without_limit(trial.available, trial.weights),
                             less_common_outcome_pct=100 * min(trial.available[0::2].sum(), trial.available[1::2].sum()) / trial.n))
    return pd.DataFrame(rows)


def guided_order(trial, shuffled_by_kind):
    """Arrival order when the next patient is always of the kind with the largest gain."""
    counts = np.zeros(trial.k, int)
    order = []
    for k in range(trial.k):
        for _ in range(min(START_PER_KIND, len(shuffled_by_kind[k]))):
            order.append(shuffled_by_kind[k][counts[k]])
            counts[k] += 1
    while len(order) < trial.n:
        k = int(np.argmax(next_patient_gain(counts, trial.weights, trial.available)))
        order.append(shuffled_by_kind[k][counts[k]])
        counts[k] += 1
    return np.array(order)


def grouped_order(trial, group_subtype, shuffled_by_group, stop=None):
    """Arrival order when patients can only be told apart by a group known before profiling.

    A group is a subtype, or a subtype split by a predictor of response. The next patient comes
    from the group with the largest EXPECTED gain: the chance that the patient is a responder is
    the response rate seen so far in that group.
    """
    n_groups = len(shuffled_by_group)
    sizes = np.array([len(x) for x in shuffled_by_group])
    counts, taken, order = np.zeros(trial.k, int), np.zeros(n_groups, int), []
    seen = np.zeros((n_groups, 2))                                      # non-responders, responders seen per group
    stop = trial.n if stop is None else min(stop, trial.n)
    per_subtype = np.bincount(group_subtype, minlength=len(trial.strata))

    def take(g):
        patient = shuffled_by_group[g][taken[g]]
        taken[g] += 1
        counts[trial.kind[patient]] += 1
        seen[g, trial.kind[patient] % 2] += 1
        order.append(patient)

    for g in range(n_groups):                                           # the same start for every subtype
        for _ in range(min(-(-2 * START_PER_KIND // per_subtype[group_subtype[g]]), sizes[g])):
            take(g)
    while len(order) < stop:
        per_kind = next_patient_gain(counts, trial.weights)             # gain if the next one is of that kind
        rate = (seen[:, 1] + 1.0) / (seen.sum(1) + 2.0)
        expected = (1 - rate) * per_kind[2 * group_subtype] + rate * per_kind[2 * group_subtype + 1]
        expected[taken >= sizes] = -1.0
        take(int(np.argmax(expected)))
    return np.array(order)


def weighted_order(trial, group_subtype, shuffled_by_group, stop=None):
    """Arrival order for groups known before profiling, designed for the weighted analysis.

    In the weighted analysis each profiled patient stands for the archive patients of its group.
    For a subtype with groups g, the variance of the weighted difference is proportional to
        sum over g of  N_g^2 * b_g / n_g,   b_g = p_g / R^2 + (1 - p_g) / M^2,
    with N_g the group's size in the archive, n_g its profiled patients, p_g its response rate seen
    so far, and R and M the responders and non-responders expected in the subtype. The next patient
    comes from the group whose next member removes the most of it. No group is ever starved, which
    is what keeps the weights small.
    """
    n_groups, n_sub = len(shuffled_by_group), len(trial.strata)
    sizes = np.array([len(x) for x in shuffled_by_group], dtype=float)
    taken, seen, order = np.zeros(n_groups), np.zeros((n_groups, 2)), []
    stop = trial.n if stop is None else min(stop, trial.n)
    weight2 = trial.weights[group_subtype] ** 2

    def take(g):
        patient = shuffled_by_group[g][int(taken[g])]
        taken[g] += 1
        seen[g, trial.kind[patient] % 2] += 1
        order.append(patient)

    for g in range(n_groups):
        for _ in range(int(min(4, sizes[g]))):
            take(g)
    while len(order) < stop:
        rate = (seen[:, 1] + 1.0) / (seen.sum(1) + 2.0)
        responders = np.bincount(group_subtype, sizes * rate, n_sub)[group_subtype]
        others = np.bincount(group_subtype, sizes * (1 - rate), n_sub)[group_subtype]
        gain = weight2 * sizes ** 2 * (rate / responders ** 2 + (1 - rate) / others ** 2) / (taken * (taken + 1))
        gain[taken >= sizes] = -1.0
        take(int(np.argmax(gain)))
    return np.array(order)


def subtype_order(trial, shuffled_by_subtype):
    """Arrival order when only the subtype is known before profiling."""
    return grouped_order(trial, np.arange(len(trial.strata)), shuffled_by_subtype)


def predicted_orders(trial, label, n_histories, rng, stop, rule=None):
    """Orders when a predictor of response is known for every patient before profiling.

    label(h) gives the score of every patient in history h. The score is cut into groups inside
    each subtype; the rule (weighted_order unless another is given) does the rest.
    """
    orders, groups = [], []
    for h in range(n_histories):
        group = np.zeros(trial.n, int)
        group_subtype = []
        for s in range(len(trial.strata)):
            ix = np.flatnonzero(trial.subtype == s)
            values = label(h)[ix]
            cuts = np.unique(np.quantile(values, np.linspace(0, 1, PREDICTOR_BINS + 1)[1:-1]))
            bins = np.searchsorted(cuts, values, side="left") if len(np.unique(values)) > 2 else (values > values.min()).astype(int)
            for b in np.unique(bins):
                group[ix[bins == b]] = len(group_subtype)
                group_subtype.append(s)
        shuffled = [rng.permutation(np.flatnonzero(group == g)) for g in range(len(group_subtype))]
        orders.append((rule or weighted_order)(trial, np.array(group_subtype), shuffled, stop))
        groups.append(group)
    return orders, groups


def auc_within_subtypes(trial, score):
    """How well a score separates responders from non-responders, averaged over subtypes."""
    total = 0.0
    for s in range(len(trial.strata)):
        ix = np.flatnonzero(trial.subtype == s)
        pos, neg = score[ix][trial.kind[ix] % 2 == 1], score[ix][trial.kind[ix] % 2 == 0]
        wins = (pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()
        total += trial.weights[s] * wins
    return float(total)


def predictor_quality(r, proxy_label, n_histories=HISTORIES, seed=SEED, log=print):
    """The saving when the response is only predicted: one row per quality of the predictor.

    A simulated predictor is a score drawn higher for responders, with the separation set to give the
    stated AUC. The real field of the trial is one more row. 0.5 is the subtype alone, 1.0 the known response.
    Two rules are compared: weighted_order, designed for the weighted analysis, and grouped_order,
    which chases likely responders. Each row is measured twice. The plain analysis treats the chosen
    patients like any others; that is only right if the predictor says nothing about a gene beyond
    what the response says. The weighted analysis is right for any predictor: each profiled patient
    counts for the archive patients of its group that it stands for (inverse probability weighting).
    """
    trial, K, top = r["trial"], r["shortlist"], r["top"]
    sizes = [n for n in r["reviews"][:-1] if n <= 400]
    rng = np.random.default_rng(seed + 100)
    is_responder = (trial.kind % 2 == 1)
    random_curve = r["curve"]["random"]
    rows = []

    def measure(label, auc, simulated, chosen, rule="weighted"):
        orders, groups = chosen
        fewer = {False: [], True: []}
        for n in sizes:
            stands_for = []
            for o, group in zip(orders, groups):
                in_archive, profiled = np.bincount(group), np.bincount(group[o[:n]], minlength=group.max() + 1)
                stands_for.append((in_archive / np.maximum(profiled, 1))[group[o[:n]]])
            for weighted in (False, True):
                ranks, _ = rank_cohorts(trial, [o[:n] for o in orders], stands_for if weighted else None)
                kept = (ranks[:, top] <= K).sum(1).mean()
                same = float(np.interp(kept, np.maximum.accumulate(random_curve.final_top_on_shortlist.to_numpy()), random_curve.patients.to_numpy()))
                fewer[weighted].append(100 * (same - n) / same)
        rows.append(dict(predictor=label, auc=auc, simulated=simulated, rule=rule, fewer_pct_mean=float(np.mean(fewer[False])),
                         fewer_pct_min=float(np.min(fewer[False])), fewer_pct_max=float(np.max(fewer[False])),
                         weighted_fewer_pct_mean=float(np.mean(fewer[True])), weighted_fewer_pct_min=float(np.min(fewer[True])),
                         weighted_fewer_pct_max=float(np.max(fewer[True]))))
        log(f"predictor ({rule} rule): {label}, AUC {auc:.2f}: plain analysis {np.mean(fewer[False]):.1f}% fewer patients "
            f"({np.min(fewer[False]):.1f} to {np.max(fewer[False]):.1f}); weighted analysis {np.mean(fewer[True]):.1f}% "
            f"({np.min(fewer[True]):.1f} to {np.max(fewer[True]):.1f})")

    for mode, auc, label in (("subtype", 0.5, "Subtype alone"), ("guided", 1.0, "Response known")):
        e = r["equal"][(r["equal"].way == mode) & (r["equal"].chosen_patients.isin(sizes))]
        rows.append(dict(predictor=label, auc=auc, simulated=False, rule="", fewer_pct_mean=e.fewer_pct.mean(), fewer_pct_min=e.fewer_pct.min(), fewer_pct_max=e.fewer_pct.max(),
                         weighted_fewer_pct_mean=e.fewer_pct.mean(), weighted_fewer_pct_min=e.fewer_pct.min(), weighted_fewer_pct_max=e.fewer_pct.max()))
    rules = (("weighted", weighted_order), ("chase", grouped_order))    # the rule that holds, and the first attempt that did not
    for auc in PREDICTOR_AUCS:
        shift = 2 ** 0.5 * NormalDist().inv_cdf(auc)
        scores = [rng.normal(size=trial.n) + shift * is_responder for _ in range(n_histories)]
        for name, rule in rules:
            measure(f"Simulated predictor, AUC {auc:.2f}", auc, True, predicted_orders(trial, lambda h: scores[h], n_histories, rng, max(sizes), rule), name)
    if trial.proxy is not None:
        known = pd.to_numeric(pd.Series(trial.proxy), errors="coerce").fillna(0).to_numpy(float)
        for name, rule in rules:
            measure(proxy_label, auc_within_subtypes(trial, known), False, predicted_orders(trial, lambda h: known, n_histories, rng, max(sizes), rule), name)
    return pd.DataFrame(rows).sort_values(["rule", "auc"]).reset_index(drop=True)


def make_histories(trial, n_histories, seed, ways=WAYS):
    """Arrival orders for each way of choosing patients."""
    rng = np.random.default_rng(seed)
    by_kind = [np.flatnonzero(trial.kind == k) for k in range(trial.k)]
    by_subtype = [np.flatnonzero(trial.subtype == s) for s in range(len(trial.strata))]
    hist = {"random": [rng.permutation(trial.n) for _ in range(n_histories)]}
    if "guided" in ways:
        hist["guided"] = [guided_order(trial, [rng.permutation(ix) for ix in by_kind]) for _ in range(n_histories)]
    if "subtype" in ways:
        hist["subtype"] = [subtype_order(trial, [rng.permutation(ix) for ix in by_subtype]) for _ in range(n_histories)]
    return hist


# ---- idea 2: decisions that stay alive ----------------------------------------------------
class DecisionLog:
    """Every decision is stored with its rule and re-checked at every review.

    A review that disagrees with a stored decision raises an alert. `confirm` reviews in a
    row flip the decision: a rejected target is reopened, a go target is dropped.
    """

    def __init__(self, rule_top=SHORTLIST, confirm=CONFIRM):
        self.rule_top, self.confirm = rule_top, confirm
        self.decision, self.pending, self.rows = {}, {}, []

    def review(self, build_id, n_patients, ranks):
        """ranks: {target: rank in this build}. Returns the rows this review adds to the log."""
        added = []
        for gene, rank in ranks.items():
            outcome = "go" if rank <= self.rule_top else "rejected"
            if gene not in self.decision:
                self.decision[gene], self.pending[gene], event = outcome, 0, "first decision"
            elif outcome == self.decision[gene]:
                self.pending[gene], event = 0, ""
            else:
                self.pending[gene] += 1
                if self.pending[gene] >= self.confirm:
                    self.decision[gene], self.pending[gene] = outcome, 0
                    event = "reopened" if outcome == "go" else "dropped"
                else:
                    event = "alert: would enter" if outcome == "go" else "alert: would leave"
            added.append(dict(build=build_id, patients=n_patients, gene=gene, rank=int(rank),
                              rule_says=outcome, decision=self.decision[gene], event=event))
        self.rows += added
        return added


def living_decisions(go, confirm=CONFIRM):
    """The same logic as DecisionLog for many histories at once. go: (histories, reviews, genes)."""
    decision = go[:, 0].copy()
    pending = np.zeros(decision.shape, np.int8)
    out = np.empty_like(go)
    out[:, 0] = decision
    for j in range(1, go.shape[1]):
        differs = go[:, j] != decision
        pending = np.where(differs, pending + 1, 0)
        flip = pending >= confirm
        decision = np.where(flip, go[:, j], decision)
        pending[flip] = 0
        out[:, j] = decision
    return out


def build_id(patient_ids, rule):
    """A build is named by what went into it: the patients and the rule."""
    text = "\n".join(sorted(patient_ids)) + "\n" + rule
    return "B-" + hashlib.sha256(text.encode()).hexdigest()[:8].upper()


# ---- the replay ---------------------------------------------------------------------------
def replay(trial, reviews, shortlist=SHORTLIST, n_histories=HISTORIES, seed=SEED, ways=WAYS, step=10, largest=None, log=print):
    """Grow the cohort every way, rebuild the ranking at every size, and measure it against the whole archive."""
    hist = make_histories(trial, n_histories, seed, ways)
    final, d_final = rank_cohorts(trial, [np.arange(trial.n)])
    final, d_final = final[0], d_final[0]
    top = np.flatnonzero(final <= shortlist)
    best = int(np.flatnonzero(final == 1)[0])
    g = trial.g
    reviews = [n for n in reviews if n < trial.n] + [trial.n]
    sizes = sorted(set(range(60, largest or trial.n, step)) | set(reviews if largest is None else [n for n in reviews if n <= largest]))

    curve, at_review = {}, {}
    for mode, orders in hist.items():
        rows, keep = [], {}
        for n in sizes:
            ranks, _ = rank_cohorts(trial, [o[:n] for o in orders])
            kept = (ranks[:, top] <= shortlist).sum(1)
            gap = ranks.astype(np.float64) - final
            rho = 1 - 6 * (gap * gap).sum(1) / (g * (g * g - 1))
            rows.append(dict(way=mode, patients=n, cost_usd=n * PRICE_USD, final_top_on_shortlist=kept.mean(),
                             p10=np.percentile(kept, 10), p90=np.percentile(kept, 90),
                             number_one_on_shortlist_pct=100 * (ranks[:, best] <= shortlist).mean(), rank_correlation=rho.mean()))
            if n in reviews:
                keep[n] = ranks
        curve[mode] = pd.DataFrame(rows)
        if largest is None:
            at_review[mode] = np.stack([keep[n] for n in reviews], axis=1)      # (histories, reviews, genes)
            assert (at_review[mode][:, -1] == final).all(), "the whole archive must not depend on the order"
        else:
            at_review[mode] = keep
    log(f"{trial.n} patients, {g} genes, {n_histories} histories per way, shortlist = top {shortlist}")

    def same_as_random(column, value):          # random patients needed to reach a value
        r = curve["random"]
        return float(np.interp(value, np.maximum.accumulate(r[column].to_numpy()), r.patients.to_numpy()))

    equal = []
    for mode in hist:
        if mode == "random":
            continue
        by_size = curve[mode].set_index("patients")
        for n in reviews[:-1]:
            if n not in by_size.index:
                continue
            a = same_as_random("final_top_on_shortlist", by_size.loc[n].final_top_on_shortlist)
            b = same_as_random("rank_correlation", by_size.loc[n].rank_correlation)
            equal.append(dict(way=mode, chosen_patients=n, final_top_on_shortlist=by_size.loc[n].final_top_on_shortlist,
                              random_patients_same_shortlist=a, fewer_patients=a - n, fewer_pct=100 * (a - n) / a,
                              saved_usd=(a - n) * PRICE_USD, random_patients_same_rank_correlation=b,
                              fewer_pct_rank_correlation=100 * (b - n) / b))
    equal = pd.DataFrame(equal)
    out = dict(trial=trial, hist=hist, final=final, d_final=d_final, top=top, best=best, sizes=sizes, reviews=reviews,
               shortlist=shortlist, curve=curve, at_review=at_review, equal=equal)
    if largest is None:
        out.update(decision_replay(out, log))
    return out


def decision_replay(r, log=print):
    """What happens to decisions: made once, re-analysed now and then, or re-checked at every review."""
    final, top, best, reviews, K = r["final"], r["top"], r["best"], r["reviews"], r["shortlist"]
    in1, in2 = final <= K, final <= 2 * K
    decisions, alerts, confirm_rows = [], [], []
    for mode, ranks in r["at_review"].items():
        go = ranks <= K
        living = living_decisions(go)
        ever = np.zeros_like(go[:, 0])
        first_at = {}
        for j, n in enumerate(reviews):
            stale = go[:, j - j % 2]                                    # last re-analysis at every second review
            decisions.append(dict(way=mode, review_at_patients=n, cost_usd=n * PRICE_USD,
                                  decided_once_final_top_rejected=(~go[:, j][:, top]).sum(1).mean(),
                                  decided_once_number_one_rejected_pct=100 * (~go[:, j, best]).mean(),
                                  frozen_at_first_review_in_hand=go[:, 0][:, top].sum(1).mean(),
                                  reanalysed_every_second_review_in_hand=stale[:, top].sum(1).mean(),
                                  rechecked_in_hand=go[:, j][:, top].sum(1).mean(),
                                  living_log_in_hand=living[:, j][:, top].sum(1).mean(),
                                  living_log_size=living[:, j].sum(1).mean()))
            if 0 < j < len(reviews) - 1:
                first = go[:, j] & ~ever                                # on the shortlist for the first time
                first_at[j] = first
                row = dict(way=mode, review_at_patients=n, places_changing_hands=(go[:, j] & ~go[:, j - 1]).sum(1).mean(),
                           first_time_alerts=first.sum(1).mean(),
                           alerts_ending_in_final_top_pct=100 * (first & in1).sum() / max(first.sum(), 1),
                           alerts_ending_in_twice_the_top_pct=100 * (first & in2).sum() / max(first.sum(), 1))
                for c in (2, 3):                                        # still on the shortlist c reviews in a row
                    if j - (c - 1) in first_at:
                        held = first_at[j - (c - 1)].copy()
                        for i in range(j - (c - 2), j + 1):
                            held &= go[:, i]
                        row[f"confirmed{c}"] = held.sum(1).mean()
                        row[f"confirmed{c}_in_final_top_pct"] = 100 * (held & in1).sum() / max(held.sum(), 1)
                        row[f"confirmed{c}_in_twice_the_top_pct"] = 100 * (held & in2).sum() / max(held.sum(), 1)
                alerts.append(row)
            ever |= go[:, j]
        lost = ~go[:, 0][:, top]
        back = np.array(reviews)[np.argmax(go[:, :, top], axis=1)[lost]]
        log(f"{mode}: final-top targets rejected at {reviews[0]} return at a median of {np.median(back):.0f} patients "
            f"(quartiles {np.percentile(back, 25):.0f} to {np.percentile(back, 75):.0f})")
    return dict(decisions=pd.DataFrame(decisions), alerts=pd.DataFrame(alerts))


def run_checks(r, seed=SEED, log=print):
    trial, K = r["trial"], r["shortlist"]
    checks = []
    rng = np.random.default_rng(seed + 1)
    shuffled = trial.kind.copy()
    for s in range(len(trial.strata)):                                  # shuffle response within subtype
        ix = np.flatnonzero(trial.subtype == s)
        shuffled[ix] = 2 * s + rng.permutation(trial.kind[ix] % 2)
    real_kind, trial.kind = trial.kind, shuffled
    _, d_null = rank_cohorts(trial, [np.arange(trial.n)])
    trial.kind = real_kind
    at_rule = np.sort(r["d_final"])[-K]
    checks.append(("Shuffled outcomes give no signal",
                   f"With response shuffled inside each subtype the strongest gene scores {np.abs(d_null).max():.2f}; "
                   f"the real rank-{K} gene scores {at_rule:.2f}.", bool(np.abs(d_null).max() < at_rule)))
    for mode, label in (("guided", "by subtype and response"), ("subtype", "by subtype only")):
        if mode in r["hist"]:
            _, d300 = rank_cohorts(trial, [o[:300] for o in r["hist"][mode]])
            bias = float((d300.mean(0) - r["d_final"]).mean())
            checks.append((f"Choosing patients {label} does not bias the score",
                           f"Mean score of a chosen 300-patient cohort minus the whole-archive score, over genes: {bias:+.4f}.",
                           abs(bias) < 0.01))
    example = example_history(trial, r["hist"]["random"][0], r["reviews"], K)
    fast = living_decisions((r["at_review"]["random"][:1] <= K))[0]
    index = {gene: i for i, gene in enumerate(trial.genes)}
    same = all((row["decision"] == "go") == bool(fast[r["reviews"].index(row["patients"]), index[row["gene"]]]) for row in example["log"].rows)
    checks.append(("The readable decision log and the fast one agree", "Compared on every gene and review of one history.", bool(same)))
    for name, text, ok in checks:
        log(("PASS  " if ok else "FAIL  ") + name + " -- " + text)
    return checks


def example_history(trial, order, reviews, shortlist=SHORTLIST):
    """One history written out the slow, readable way: builds, cohort make-up and the decision log."""
    book, builds, counts, ranks_by_review = DecisionLog(shortlist), [], [], []
    for n in reviews:
        cohort = order[:n]
        ranks = rank_cohorts(trial, [cohort])[0][0]
        bid = build_id([trial.patients[i] for i in cohort], rule_text(shortlist))
        book.review(bid, n, dict(zip(trial.genes, ranks)))
        builds.append(bid)
        counts.append(np.bincount(trial.kind[cohort], minlength=trial.k).tolist())
        ranks_by_review.append(ranks)
    return dict(log=book, builds=builds, counts=counts, ranks=np.stack(ranks_by_review))


# ---- does it hold up under other choices --------------------------------------------------
def summary_row(label, r):
    """One line per variant: the saving up to 400 patients and what the first review loses."""
    e = r["equal"][(r["equal"].way == "guided") & (r["equal"].chosen_patients <= 400)]
    at300 = e[e.chosen_patients == 300].iloc[0]
    go = {m: r["at_review"][m][100] if isinstance(r["at_review"][m], dict) else r["at_review"][m][:, 0] for m in ("random", "guided")}
    K = r["shortlist"]
    return dict(variant=label, genes=r["trial"].g, shortlist=K, histories=len(r["hist"]["random"]),
                fewer_pct_mean_100_to_400=e.fewer_pct.mean(), fewer_pct_min=e.fewer_pct.min(), fewer_pct_max=e.fewer_pct.max(),
                random_patients_equal_to_300_chosen=at300.random_patients_same_shortlist,
                final_top_rejected_at_100_pct=100 * (go["random"][:, r["top"]] > K).mean(),
                number_one_rejected_at_100_pct=100 * (go["random"][:, r["best"]] > K).mean(),
                number_one_rejected_at_100_chosen_pct=100 * (go["guided"][:, r["best"]] > K).mean())


def robustness(expr_path, clinical_path, surface_path, base, log=print):
    """Re-run the core comparison under other choices: shortlist size, surface list, seed, all genes."""
    study = STUDIES["ispy2"]
    rows = [summary_row("As shown on the page", base)]
    quick = dict(reviews=[100, 150, 200, 300, 400], ways=["random", "guided"], step=20, largest=640, log=lambda *_: None)
    surface_trial = base["trial"]
    for label, trial, extra in [
        ("Shortlist of 10", surface_trial, dict(shortlist=10)),
        ("Shortlist of 50", surface_trial, dict(shortlist=50)),
        ("Another random seed", surface_trial, dict(seed=SEED + 9)),
        ("Surface list: 2 of 5 databases", Trial.from_files(expr_path, clinical_path, study["strata"], surface_path, 2), {}),
        ("Surface list: 4 of 5 databases", Trial.from_files(expr_path, clinical_path, study["strata"], surface_path, 4), {}),
        ("All genes, no surface filter", Trial.from_files(expr_path, clinical_path, study["strata"]), dict(n_histories=200)),
    ]:
        t0 = time.time()
        rows.append(summary_row(label, replay(trial, **{**quick, **extra})))
        log(f"variant done: {label} ({time.time() - t0:.0f} s)")
    return pd.DataFrame(rows)


# ---- output -------------------------------------------------------------------------------
def cols(frame, names):
    return {n: [None if pd.isna(v) else round(float(v), 3) for v in frame[n]] for n in names if n in frame}


def study_block(r, name, rule=None):
    trial = r["trial"]
    block = dict(
        meta=dict(dataset=name, patients=trial.n, genes=trial.g, shortlist=r["shortlist"], confirm=CONFIRM,
                  histories=len(r["hist"]["random"]), price_usd=PRICE_USD, rule=rule or rule_text(r["shortlist"]), kinds=trial.kinds,
                  subtypes=trial.strata, weights=[round(float(w), 5) for w in trial.weights], available=trial.available.tolist(),
                  reviews=r["reviews"], start_per_kind=START_PER_KIND, number_one=trial.genes[r["best"]]),
        curve={m: dict(patients=f.patients.tolist(), **cols(f, ["final_top_on_shortlist", "p10", "p90",
                                                              "number_one_on_shortlist_pct", "rank_correlation"]))
               for m, f in r["curve"].items()},
        equal={m: f.drop(columns="way").round(1).to_dict("records") for m, f in r["equal"].groupby("way")},
        decisions={m: cols(f, [c for c in f.columns if c not in ("way", "review_at_patients", "cost_usd")])
                   for m, f in r["decisions"].groupby("way")},
        alerts={m: dict(reviews=f.review_at_patients.tolist(), **cols(f, [c for c in f.columns if c not in ("way", "review_at_patients")]))
                for m, f in r["alerts"].groupby("way")},
    )
    return block


STAGES = ["PRECLINICAL", "UNKNOWN", "EARLY_PHASE_1", "PHASE_1", "PHASE_1_2", "PHASE_2", "PHASE_2_3", "PHASE_3", "APPROVAL"]
BIOLOGICS = ("Antibody", "Antibody drug conjugate", "Protein", "Cell")


def known_targets(r, targets_path, second=None):
    """What the reviews did to targets of drugs that reached the clinic. The list comes from outside the replay.

    Returns one row per listed target that is ranked, and a summary: how many sit in the final top,
    how many chance would put there, and how much of the final top carries over to the second trial.
    """
    from scipy.stats import hypergeom, spearmanr
    trial, K, reviews = r["trial"], r["shortlist"], r["reviews"]
    listed = pd.read_csv(targets_path).set_index("gene")
    index = {g: i for i, g in enumerate(trial.genes)}
    A, G = r["at_review"]["random"], r["at_review"]["guided"]            # (replays, reviews, genes)
    other, A2, reviews2 = {}, None, []
    if second is not None:
        other = {g: i for i, g in enumerate(second["trial"].genes)}
        A2, reviews2 = second["at_review"]["random"], second["reviews"]
    rows = []
    for gene in sorted(set(listed.index) & set(index), key=lambda g: r["final"][index[g]]):
        i, info = index[gene], listed.loc[gene]
        on = A[:, :, i] <= K
        twice = on[:, 1:-1] & on[:, 2:]                                 # on the shortlist at two reviews in a row
        back = np.where(twice.any(1), np.array(reviews[2:])[twice.argmax(1)], np.inf)[~on[:, 0]]
        row = dict(gene=gene, final_rank=int(r["final"][i]), score=float(r["d_final"][i]),
                   second_trial_rank=int(second["final"][other[gene]]) if gene in other else None,
                   highest_stage=info.highest_stage, example_drug=info.example_drug, drug_type=info.drug_type,
                   biologic=int(info.biologic), n_drugs=int(info.n_drugs))
        for j, n in enumerate(reviews[:-1]):
            row[f"rejected_at_{n}_pct"] = 100 * (~on[:, j]).mean()
        row.update(rejected_at_first_review_chosen_pct=100 * (G[:, 0, i] > K).mean(),
                   reopened_at_median=float(np.median(back)) if len(back) else None,
                   never_reopened_pct=100 * float(np.isinf(back).mean()) if len(back) else None)
        if gene in other:
            for j, n in enumerate(reviews2[:-1]):
                row[f"second_trial_rejected_at_{n}_pct"] = 100 * (A2[:, j, other[gene]] > second["shortlist"]).mean()
        rows.append(row)
    table = pd.DataFrame(rows)

    def against_chance(part):
        hits = int((part.final_rank <= K).sum())
        return dict(listed=len(part), in_final_top=hits, expected_by_chance=K * len(part) / trial.g,
                    chance_of_as_many=float(hypergeom.sf(hits - 1, trial.g, len(part), K)))

    summary = dict(any_drug=against_chance(table), biologic=against_chance(table[table.biologic == 1]), genes_ranked=trial.g, shortlist=K,
                   landmarks={g: int(r["final"][index[g]]) for g in ("ERBB2", "TACSTD2") if g in index})
    if second is not None:
        top = [g for g in np.array(trial.genes)[r["final"] <= K] if g in other]
        both = [g for g in trial.genes if g in other]
        ranks = [int(second["final"][other[g]]) for g in top]
        summary["carry_over"] = dict(final_top_measured_in_second=len(top), in_second_top=sum(x <= second["shortlist"] for x in ranks),
                                     in_second_top_100=sum(x <= 100 for x in ranks), expected_in_second_top=len(top) * second["shortlist"] / second["trial"].g,
                                     score_correlation=float(spearmanr([r["d_final"][index[g]] for g in both], [second["d_final"][other[g]] for g in both]).statistic),
                                     genes_in_both=len(both))
    return table, summary


PROLIFERATION = ["BIRC5", "CCNB1", "CDC20", "NUF2", "CEP55", "NDC80", "MKI67", "PTTG1", "RRM2", "TYMS", "UBE2C"]   # the proliferation genes of the PAM50 set


def adjusted_trial(expr_path, clinical_path, strata, surface_path):
    """The same trial with known biology taken out: ER level (ESR1) and a proliferation score are
    removed from every gene by a straight-line fit inside each subtype, fitted on the whole archive."""
    full = Trial.from_files(expr_path, clinical_path, strata)
    kept = Trial.from_files(expr_path, clinical_path, strata, surface_path)
    column = {g: i for i, g in enumerate(full.genes)}
    unit = lambda v: (v - v.mean()) / v.std()
    growth = unit(np.mean([unit(full.Z[:, column[g]]) for g in PROLIFERATION if g in column], axis=0))
    known = np.column_stack([unit(full.Z[:, column["ESR1"]]), growth])
    Z = kept.Z.copy()
    for s in range(len(strata)):
        m = kept.subtype == s
        X = np.column_stack([np.ones(m.sum()), known[m]])
        Z[m] -= X @ np.linalg.lstsq(X, Z[m], rcond=None)[0]
    return Trial(Z, kept.subtype, kept.kind % 2, kept.genes, kept.patients, strata)


def above_shuffled(trial, n=200, seed=SEED):
    """How many targets score above the best score seen when outcomes are shuffled inside each subtype
    (the 95th percentile of the best score over n shuffles)."""
    rng = np.random.default_rng(seed)
    response = trial.kind % 2
    whole = [np.arange(trial.n)]
    best = []
    for _ in range(n):
        mixed = response.copy()
        for s in range(len(trial.strata)):
            m = np.flatnonzero(trial.subtype == s)
            mixed[m] = rng.permutation(response[m])
        best.append(rank_cohorts(Trial(trial.Z, trial.subtype, mixed, trial.genes, trial.patients, trial.strata), whole)[1][0].max())
    return int((rank_cohorts(trial, whole)[1][0] > np.percentile(best, 95)).sum())


def adjusted_check(base, inputs, surface_path, log=print):
    """Does the result depend on known biology? Replays every trial again with ER level and proliferation removed.

    base: {name: replay as measured}; inputs: {name: (expr_path, clinical_path, strata)}.
    Returns one row per trial and score, and the adjusted replays.
    """
    from scipy.stats import spearmanr
    adjusted, rows = {}, []
    for name, r in base.items():
        trial = adjusted_trial(*inputs[name], surface_path)
        reviews = [n for n in (100, 150, 200, 300, 400) if n < trial.n - 20]
        adjusted[name] = replay(trial, reviews, n_histories=len(r["hist"]["random"]), ways=["random", "guided"], log=lambda *_: None)
        log(f"adjusted replay done: {name}")
        for label, x in (("as measured", r), ("ER level and proliferation removed", adjusted[name])):
            e = x["equal"][(x["equal"].way == "guided") & (x["equal"].chosen_patients <= 300)]
            first, K = x["at_review"]["random"][:, 0], x["shortlist"]
            rows.append(dict(trial=name, score=label, targets_above_best_shuffled=above_shuffled(x["trial"]), fewer_pct_mean=e.fewer_pct.mean(),
                             fewer_pct_min=e.fewer_pct.min(), fewer_pct_max=e.fewer_pct.max(),
                             number_one_rejected_at_100_pct=100 * (first[:, x["best"]] > K).mean(),
                             final_top_rejected_at_100=(first[:, x["top"]] > K).sum(1).mean()))
    names = list(base)
    if len(names) > 1:                                                  # does the first trial's top carry over to the second?
        for j, pair in enumerate(zip(*[(base[n], adjusted[n]) for n in names[:2]])):
            a, b = pair
            other = {g: i for i, g in enumerate(b["trial"].genes)}
            top = [g for g in np.array(a["trial"].genes)[a["final"] <= a["shortlist"]] if g in other]
            both = [(i, other[g]) for i, g in enumerate(a["trial"].genes) if g in other]
            rows[j].update(top_measured_in_second=len(top), of_those_in_second_top=sum(int(b["final"][other[g]]) <= b["shortlist"] for g in top),
                           score_correlation_with_second=float(spearmanr([a["d_final"][i] for i, _ in both], [b["d_final"][k] for _, k in both]).statistic))
    return pd.DataFrame(rows), adjusted


def spatial_rule(r):
    return f"rank <= {r['shortlist']} among {r['trial'].g} measurements (protein x place in the tissue)"


def write_outputs(r, checks, robust, second, predictors, out_results, out_docs, n_examples=12, log=print,
                  spatial=None, spatial_robust=None, predicted=None, known=None, adjusted=None):
    trial = r["trial"]
    os.makedirs(out_results, exist_ok=True)
    os.makedirs(out_docs, exist_ok=True)
    save = lambda frame, name, digits=3: frame.round(digits).to_csv(os.path.join(out_results, name), index=False)
    save(pd.concat(r["curve"].values()), "accuracy_by_cohort_size.csv", 4)
    save(r["equal"], "same_accuracy_fewer_patients.csv", 2)
    save(r["decisions"], "decisions_by_review.csv")
    save(r["alerts"], "alerts_by_review.csv", 2)
    order = np.argsort(r["final"])
    save(pd.DataFrame(dict(rank=r["final"][order], gene=np.array(trial.genes)[order], score=r["d_final"][order])),
         "final_ranking_surface_proteins.csv", 4)
    if robust is not None:
        save(robust, "robustness.csv", 2)
    for study, frame in predictors.items():
        save(frame.assign(trial=study), "predictor_quality.csv" if study == "ispy2" else "second_trial_predictor_quality.csv", 2)
    if second is not None:
        save(pd.concat(second["curve"].values()), "second_trial_accuracy_by_cohort_size.csv", 4)
        save(second["equal"], "second_trial_same_accuracy_fewer_patients.csv", 2)
        save(second["decisions"], "second_trial_decisions_by_review.csv")
    for label, s in (spatial or {}).items():
        tag = "spatial_cohort_" + label.replace(" ", "_")
        save(pd.concat(s["curve"].values()), tag + "_accuracy_by_cohort_size.csv", 4)
        save(s["equal"], tag + "_same_accuracy_fewer_patients.csv", 2)
        save(s["decisions"], tag + "_decisions_by_review.csv")
        save(s["alerts"], tag + "_alerts_by_review.csv", 2)
        o = np.argsort(s["final"])
        save(pd.DataFrame(dict(rank=s["final"][o], measurement=np.array(s["trial"].genes)[o], score=s["d_final"][o])), tag + "_final_ranking.csv", 4)
    if spatial_robust is not None:
        save(spatial_robust, "spatial_cohort_robustness.csv", 2)
    if predicted is not None:
        save(predicted, "predicted_vs_observed_saving.csv", 2)
    if known is not None:
        save(known[0], "known_drug_targets.csv", 2)
    if adjusted is not None:
        save(adjusted, "adjusted_score_check.csv", 2)

    examples = {}
    for mode in ("random", "guided"):
        examples[mode] = []
        for h in range(min(n_examples, len(r["hist"][mode]))):
            ex = example_history(trial, r["hist"][mode][h], r["reviews"])
            show = np.flatnonzero((ex["ranks"] <= SHORTLIST).any(0) | (r["final"] <= SHORTLIST))
            show = show[np.argsort(r["final"][show])]
            examples[mode].append(dict(history=h + 1, builds=ex["builds"], counts=ex["counts"],
                                       genes=[trial.genes[i] for i in show], final=r["final"][show].tolist(),
                                       ranks=ex["ranks"][:, show].T.tolist()))
            if mode == "random" and h == 0:
                pd.DataFrame(ex["log"].rows).query("event != '' or decision == 'go'") \
                    .to_csv(os.path.join(out_results, "example_decision_log.csv"), index=False)

    data = study_block(r, STUDIES["ispy2"]["name"])
    data.update(final=[dict(rank=int(r["final"][i]), gene=trial.genes[i], score=round(float(r["d_final"][i]), 3)) for i in order[:50]],
                checks=[dict(name=n, text=t, ok=ok) for n, t, ok in checks], examples=examples,
                robustness=None if robust is None else json.loads(robust.round(1).to_json(orient="records")),
                predictor={study: json.loads(frame.round(3).to_json(orient="records")) for study, frame in predictors.items()},
                second=None if second is None else study_block(second, STUDIES["gse25066"]["name"]),
                spatial={label: dict(study_block(s, STUDIES["metabric_imc"]["name"], spatial_rule(s)),
                                     final=[dict(rank=int(s["final"][i]), name=s["trial"].genes[i], score=round(float(s["d_final"][i]), 3))
                                            for i in np.argsort(s["final"])[:s["shortlist"]]])
                         for label, s in (spatial or {}).items()},
                spatial_robustness=None if spatial_robust is None else json.loads(spatial_robust.round(1).to_json(orient="records")),
                predicted=None if predicted is None else json.loads(predicted.round(2).to_json(orient="records")),
                adjusted=None if adjusted is None else json.loads(adjusted.round(2).to_json(orient="records")),
                known=None if known is None else dict(summary=known[1], reviews=r["reviews"][:-1],
                                                      second_reviews=None if second is None else second["reviews"][:-1],
                                                      rows=json.loads(known[0][known[0].final_rank <= 2 * r["shortlist"]].round(1).to_json(orient="records"))))
    path = os.path.join(out_docs, "data.js")
    with open(path, "w") as f:
        f.write("window.LIVING_SHORTLIST = " + json.dumps(data, separators=(",", ":")) + ";\n")
    log(f"wrote {out_results}/ and {path} ({os.path.getsize(path) / 1e3:.0f} kB)")


def write_examples(r, folder):
    """Small tables to try `recheck` and `next` on: the first three reviews of the first replay."""
    trial = r["trial"]
    os.makedirs(folder, exist_ok=True)
    ex = example_history(trial, r["hist"]["random"][0], r["reviews"][:3])
    for i, ranks in enumerate(ex["ranks"], 1):
        pd.DataFrame(dict(target=trial.genes, rank=ranks)).sort_values("rank").to_csv(os.path.join(folder, f"review_{i}.csv"), index=False)
    counts = np.array(ex["counts"][0]).reshape(-1, 2)
    left = trial.available.reshape(-1, 2) - counts
    pd.DataFrame(dict(stratum=trial.strata, share=trial.weights.round(4), non_responders=counts[:, 0], responders=counts[:, 1],
                      non_responders_left=left[:, 0], responders_left=left[:, 1])).to_csv(os.path.join(folder, "cohort_counts.csv"), index=False)


# ---- your own data ------------------------------------------------------------------------
def recheck(log_path, ranks_path, top=SHORTLIST, confirm=CONFIRM, name=None):
    """Re-check stored decisions against a new ranking table and print what changed.

    The table needs a column `target` and either `rank` (1 = best) or `score` (higher = better).
    The log file is created on the first call and updated on every later one.
    """
    table = pd.read_csv(ranks_path)
    if "rank" not in table:
        table["rank"] = table["score"].rank(ascending=False, method="first").astype(int)
    state = json.load(open(log_path)) if os.path.exists(log_path) else dict(rule=dict(top=top, confirm=confirm), reviews=[], decisions={})
    rule = state["rule"]
    book = DecisionLog(rule["top"], rule["confirm"])
    book.decision = {t: d["decision"] for t, d in state["decisions"].items()}
    book.pending = {t: d["pending"] for t, d in state["decisions"].items()}
    digest = hashlib.sha256(open(ranks_path, "rb").read()).hexdigest()
    build = "B-" + hashlib.sha256((digest + json.dumps(rule, sort_keys=True)).encode()).hexdigest()[:8].upper()
    rows = book.review(build, len(table), dict(zip(table.target.astype(str), table["rank"].astype(int))))
    for row in rows:
        state["decisions"][row["gene"]] = dict(decision=row["decision"], pending=book.pending[row["gene"]], rank=row["rank"], build=build)
    state["reviews"].append(dict(build=build, name=name or os.path.basename(ranks_path), table_sha256=digest, targets=len(table),
                                 events=[dict(target=x["gene"], rank=x["rank"], event=x["event"]) for x in rows
                                         if x["event"] not in ("", "first decision")]))
    json.dump(state, open(log_path, "w"), indent=1)
    print(f"build {build}: {len(table)} targets, rule: go if rank <= {rule['top']}, confirm after {rule['confirm']} reviews in a row")
    if len(state["reviews"]) == 1:
        print(f"first review: {sum(d['decision'] == 'go' for d in state['decisions'].values())} go, the rest rejected. Decisions stored in {log_path}.")
    for event in ("reopened", "alert: would enter", "alert: would leave", "dropped"):
        hit = sorted((x["rank"], x["gene"]) for x in rows if x["event"] == event)
        if hit:
            print(f"{event:20s}" + ", ".join(f"{gene} (rank {rank})" for rank, gene in hit))
    if len(state["reviews"]) > 1 and not state["reviews"][-1]["events"]:
        print("no change: every stored decision still holds.")
    return state


def next_patient(counts_path):
    """Which kind of patient a cohort needs next.

    The table needs the columns stratum, non_responders, responders. Optional: share (the
    subtype's share of the population you care about; default: its share of this cohort) and
    non_responders_left, responders_left (how many more you could still profile).
    """
    t = pd.read_csv(counts_path)
    counts = t[["non_responders", "responders"]].to_numpy(float).ravel()
    share = t["share"].to_numpy(float) if "share" in t else t[["non_responders", "responders"]].sum(axis=1).to_numpy(float)
    share = share / share.sum()
    left = t[["non_responders_left", "responders_left"]].to_numpy(float).ravel() if "responders_left" in t else None
    gain = next_patient_gain(counts, share, None if left is None else counts + left)
    kinds = [f"{s}, {g}" for s in t.stratum for g in ("non-responder", "responder")]
    for i in np.argsort(-gain):
        note = "none left" if gain[i] < 0 else f"{100 * gain[i] / gain.max():5.0f}%"
        print(f"{kinds[i]:34s} n = {int(counts[i]):4d}   gain {note}")
    print(f"profile next: {kinds[int(np.argmax(gain))]}")
    return kinds[int(np.argmax(gain))]


def saving(counts_path, sizes=(100, 150, 200, 300, 400)):
    """How much choosing patients would save on your archive. Needs no expression data.

    The table needs the columns stratum, non_responders, responders: how many patients of each
    kind the archive holds. Optional: share (default: the subtype's share of the archive).
    """
    t = pd.read_csv(counts_path)
    available = t[["non_responders", "responders"]].to_numpy(float).ravel()
    share = t["share"].to_numpy(float) if "share" in t else t[["non_responders", "responders"]].sum(axis=1).to_numpy(float)
    share = share / share.sum()
    out = expected_saving(available, share, [n for n in sizes if n < available.sum()])
    print(f"archive: {int(available.sum())} patients, {len(t)} subtypes; with a very large archive the saving would be "
          f"{saving_without_limit(available, share):.0f}%")
    for n, pct in sorted(out.items()):
        same = n / (1 - pct / 100)
        print(f"choose {n:4d} patients -> as good as {same:5.0f} taken as they come ({pct:4.1f}% fewer)")
    return out


def spatial_variants(expr_path, clinical_path, base, log=print):
    """The spatial replay under other choices: shortlist size, seed, and without the border measurements."""
    study = STUDIES["metabric_imc"]
    column = study["outcomes"]["10 years"]
    reviews = [n for n in study["reviews"] if n < base["trial"].n - 20]
    quick = dict(n_histories=len(base["hist"]["random"]), ways=["random", "guided"], log=lambda *_: None)
    two = Trial.from_files(expr_path, clinical_path, study["strata"], outcome=column, rows=lambda name: "border" not in name)

    def row(label, r):
        e = r["equal"][r["equal"].way == "guided"]
        first, K = r["at_review"]["random"][:, 0], r["shortlist"]
        return dict(variant=label, measurements=r["trial"].g, shortlist=K, fewer_pct_mean=e.fewer_pct.mean(), fewer_pct_min=e.fewer_pct.min(),
                    fewer_pct_max=e.fewer_pct.max(), final_top_rejected_at_100_pct=100 * (first[:, r["top"]] > K).mean(),
                    number_one_rejected_at_100_pct=100 * (first[:, r["best"]] > K).mean())

    rows = [row("As shown on the page", base)]
    for label, trial, extra in [("Shortlist of 10", base["trial"], dict(shortlist=10)),
                                ("Shortlist of 25", base["trial"], dict(shortlist=25)),
                                ("Another random seed", base["trial"], dict(shortlist=study["shortlist"], seed=SEED + 9)),
                                ("Tumour and stroma only, no border, shortlist of 10", two, dict(shortlist=10))]:
        rows.append(row(label, replay(trial, reviews, **{**quick, **extra})))
        log(f"spatial variant done: {label}")
    return pd.DataFrame(rows)


# ---- preparing the public inputs ----------------------------------------------------------
def make_drug_target_list(answer_path, out_path):
    """Reduce an Open Targets answer to one row per target of a drug that reached the clinic.

    The answer is the JSON of the platform's GraphQL query for a disease's drugs and clinical
    candidates with their targets (the README gives the query). Drugs that never left the lab are left out.
    """
    with open(answer_path) as f:
        rows = json.load(f)["data"]["disease"]["drugAndClinicalCandidates"]["rows"]
    targets = {}
    for row in rows:
        drug, stage = row["drug"], STAGES.index(row["maxClinicalStage"])
        if stage < STAGES.index("EARLY_PHASE_1"):
            continue
        for mechanism in (drug.get("mechanismsOfAction") or {}).get("rows") or []:
            for target in mechanism.get("targets") or []:
                targets.setdefault(target["approvedSymbol"], []).append((drug["drugType"] in BIOLOGICS, stage, drug["name"], drug["drugType"]))
    out = []
    for gene, drugs in sorted(targets.items()):
        best = max(drugs)                                               # a biologic first, then the highest stage
        out.append(dict(gene=gene, highest_stage=STAGES[max(d[1] for d in drugs)], example_drug=best[2].title(), drug_type=best[3],
                        biologic=int(best[0]), n_drugs=len({d[2] for d in drugs})))
    pd.DataFrame(out).to_csv(out_path, index=False)
    print(f"{len(rows)} drugs and candidates, {len(out)} targets of drugs that reached the clinic -> {out_path}")


def prepare_spatial(cells_path, clinical_path, out_expr, out_clinical):
    """Spatial cohort: single cells (SingleCells.csv, Zenodo 5850952) and clinical fields -> per-patient table.

    One row per measurement: the mean arcsinh signal of a protein over a patient's cells in one place
    (tumour cells, stroma cells, and each of those at the tumour-stroma border). Only tumour samples.
    The clinical table needs patient_id, ER_STATUS, HER2_STATUS, VITAL_STATUS, OS_MONTHS
    (cBioPortal study brca_metabric). Outcome: 0 = died of the disease within the window,
    1 = followed for longer than the window, blank = neither.
    """
    header = pd.read_csv(cells_path, nrows=0).columns.tolist()
    proteins = [c for c in header[header.index("Histone H3"):header.index("DNA2") + 1] if c not in SPATIAL_SKIP]
    flags = ["is_epithelial", "is_tumour", "is_interface", "is_hotAggregate"]
    cells = pd.read_csv(cells_path, usecols=["metabric_id"] + flags + proteins, dtype={p: np.float32 for p in proteins})
    cells = cells[(cells.is_tumour == 1) & (cells.is_hotAggregate == 0)]
    signal = np.arcsinh(cells[proteins].clip(lower=0))
    tumour, border = cells.is_epithelial == 1, cells.is_interface == 1
    places = dict(zip(SPATIAL_PLACES, [tumour, ~tumour, tumour & border, ~tumour & border]))
    parts, counts = [], {}
    for place, mask in places.items():
        grouped = signal[mask].groupby(cells.metabric_id[mask])
        parts.append(grouped.mean().rename(columns=lambda p: f"{p} | {place}"))
        counts[place] = grouped.size()
    counts = pd.DataFrame(counts).fillna(0)
    table = pd.concat(parts, axis=1).loc[counts.index[(counts >= SPATIAL_MIN_CELLS).all(axis=1)]]
    table.T.rename_axis("measurement").to_csv(out_expr, sep="\t", compression="gzip", float_format="%.4f")

    c = pd.read_csv(clinical_path).set_index("patient_id").reindex(table.index)
    c = c[c.ER_STATUS.notna() & c.HER2_STATUS.notna()]
    months = c.OS_MONTHS.to_numpy(float)
    out = pd.DataFrame(dict(patient_id=c.index, er_status=c.ER_STATUS.values, her2_status=c.HER2_STATUS.values,
                            vital_status=c.VITAL_STATUS.values, months_followed=months.round(1)))
    out["stratum"] = np.where(out.her2_status == "Positive", "HER2+", np.where(out.er_status == "Positive", "ER+ HER2-", "ER- HER2-"))
    for years, column in ((10, "alive_10y"), (5, "alive_5y")):
        died = (out.vital_status == "Died of Disease").to_numpy() & (months <= 12 * years)
        out[column] = np.where(died, "0", np.where(months > 12 * years, "1", ""))
    out.to_csv(out_clinical, index=False)
    print(f"{table.shape[1]} measurements x {table.shape[0]} patients with >= {SPATIAL_MIN_CELLS} cells in every place -> {out_expr}; "
          f"{len(out)} with receptor status -> {out_clinical} "
          f"({(out.alive_10y != '').sum()} with a 10-year outcome, {(out.alive_5y != '').sum()} with a 5-year outcome)")

def make_surface_list(table_path, out_path):
    """Reduce the surface-protein table (Zenodo 24853723) to the five database columns."""
    dbs = ["db_uniprot", "db_go", "db_surfy", "db_cspa", "db_hpa"]
    t = pd.read_csv(table_path, sep="\t", usecols=["gene_symbol"] + dbs, dtype=str)
    flags = (t[dbs] == "1").astype(int).groupby(t.gene_symbol).max()
    flags.insert(0, "n_databases", flags.sum(axis=1))
    flags.rename_axis("gene").reset_index().to_csv(out_path, index=False)
    print(f"{len(flags)} genes, {(flags.n_databases >= MIN_DATABASES).sum()} listed by >= {MIN_DATABASES} of 5 databases -> {out_path}")


def prepare_gse25066(matrix_path, annot_path, out_expr, out_clinical):
    """Second trial: series matrix (probes x samples) and GPL96 annotation -> gene-level table and clinical table.

    One probe per gene: the probe with the highest mean signal among probes that name exactly one gene.
    """
    fields, header_rows = {}, 0
    with gzip.open(matrix_path, "rt", errors="replace") as f:
        for line in f:
            header_rows += 1
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_geo_accession"):
                gsm = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            if line.startswith("!Sample_characteristics_ch1"):
                for i, cell in enumerate(line.rstrip("\n").split("\t")[1:]):
                    tag, _, value = cell.strip('"').partition(": ")
                    fields.setdefault(tag, {})[i] = value
    probes = pd.read_csv(matrix_path, sep="\t", skiprows=header_rows, index_col=0, comment="!")
    probes.columns = [c.strip('"') for c in probes.columns]
    if np.nanmax(probes.to_numpy()) > 100:                              # not yet on a log scale
        probes = np.log2(probes.clip(lower=1))
    with gzip.open(annot_path, "rt", errors="replace") as f:
        skip = next(i for i, line in enumerate(f) if line.startswith("!platform_table_begin")) + 1
    annot = pd.read_csv(annot_path, sep="\t", skiprows=skip, comment="!", dtype=str, usecols=["ID", "Gene symbol"]).dropna()
    annot = annot[~annot["Gene symbol"].str.contains("///")].set_index("ID")["Gene symbol"]
    probes = probes[probes.index.isin(annot.index)]
    strongest = probes.mean(axis=1).groupby(annot.reindex(probes.index)).idxmax()
    genes = probes.loc[strongest.values]
    genes.index = strongest.index
    genes.rename_axis("gene").round(4).to_csv(out_expr, sep="\t", compression="gzip")
    clinical = pd.DataFrame(dict(patient_id=gsm, er=pd.Series(fields["er_status_ihc"]), outcome=pd.Series(fields["pathologic_response_pcr_rd"]),
                                 grade=pd.Series(fields["grade"])))
    clinical = clinical[clinical.er.isin(["P", "N"]) & clinical.outcome.isin(["pCR", "RD"])]
    clinical["stratum"] = clinical.er.map({"P": "ER+", "N": "ER-"})
    clinical["response"] = (clinical.outcome == "pCR").astype(int)
    clinical["grade3"] = (clinical.grade == "3").astype(int)
    clinical.to_csv(out_clinical, index=False)
    print(f"{genes.shape[0]} genes x {genes.shape[1]} samples -> {out_expr}; {len(clinical)} patients with ER status and outcome -> {out_clinical}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("replay", help="run the replay and write results/ and docs/data.js")
    q.add_argument("--expr", required=True, help="GSE194040 gene-level expression table (.txt.gz)")
    q.add_argument("--clinical", default=os.path.join(HERE, "data", "clinical.csv"))
    q.add_argument("--surface", default=os.path.join(HERE, "data", "surface_genes.csv"))
    q.add_argument("--second-expr", help="gene-level table of GSE25066 made by prepare-gse25066 (optional)")
    q.add_argument("--second-clinical", default=os.path.join(HERE, "data", "gse25066_clinical.csv"))
    q.add_argument("--spatial-expr", default=os.path.join(HERE, "data", "spatial_cohort_measurements.tsv.gz"),
                   help="per-patient table of the spatial cohort (in this repository)")
    q.add_argument("--spatial-clinical", default=os.path.join(HERE, "data", "spatial_cohort_clinical.csv"))
    q.add_argument("--drug-targets", default=os.path.join(HERE, "data", "breast_cancer_drug_targets.csv"),
                   help="targets of drugs that reached the clinic, from Open Targets (in this repository)")
    q.add_argument("--quick", action="store_true", help="skip the robustness runs")
    q.add_argument("--histories", type=int, default=HISTORIES)
    q.add_argument("--results", default=os.path.join(HERE, "results"))
    q.add_argument("--docs", default=os.path.join(HERE, "docs"))
    c = sub.add_parser("recheck", help="re-check your own decisions against a new ranking table")
    c.add_argument("ranks", help="CSV with a column target and a column rank or score")
    c.add_argument("--log", required=True, help="decision log (JSON), created on first use")
    c.add_argument("--top", type=int, default=SHORTLIST)
    c.add_argument("--confirm", type=int, default=CONFIRM)
    c.add_argument("--name")
    n = sub.add_parser("next", help="which kind of patient your own cohort needs next")
    n.add_argument("counts", help="CSV with the columns stratum, non_responders, responders")
    v = sub.add_parser("saving", help="how much choosing patients would save on your archive, from counts alone")
    v.add_argument("counts", help="CSV with the columns stratum, non_responders, responders (the whole archive)")
    v.add_argument("--sizes", type=int, nargs="+", default=[100, 150, 200, 300, 400])
    m = sub.add_parser("prepare-spatial", help="build the per-patient table of the spatial cohort")
    m.add_argument("cells", help="SingleCells.csv from Zenodo record 5850952")
    m.add_argument("clinical", help="CSV with patient_id, ER_STATUS, HER2_STATUS, VITAL_STATUS, OS_MONTHS")
    m.add_argument("--out-expr", default=os.path.join(HERE, "data", "spatial_cohort_measurements.tsv.gz"))
    m.add_argument("--out-clinical", default=os.path.join(HERE, "data", "spatial_cohort_clinical.csv"))
    d = sub.add_parser("drug-targets", help="rebuild data/breast_cancer_drug_targets.csv from an Open Targets answer")
    d.add_argument("answer", help="JSON answer of the Open Targets query in the README")
    d.add_argument("--out", default=os.path.join(HERE, "data", "breast_cancer_drug_targets.csv"))
    s = sub.add_parser("surface", help="rebuild data/surface_genes.csv from the Zenodo table")
    s.add_argument("table")
    s.add_argument("--out", default=os.path.join(HERE, "data", "surface_genes.csv"))
    g = sub.add_parser("prepare-gse25066", help="build the gene-level table of the second trial")
    g.add_argument("matrix", help="GSE25066_series_matrix.txt.gz")
    g.add_argument("annot", help="GPL96.annot.gz")
    g.add_argument("--out-expr", default="GSE25066_gene_level.txt.gz")
    g.add_argument("--out-clinical", default=os.path.join(HERE, "data", "gse25066_clinical.csv"))
    a = p.parse_args()
    if a.command == "surface":
        make_surface_list(a.table, a.out)
    elif a.command == "prepare-gse25066":
        prepare_gse25066(a.matrix, a.annot, a.out_expr, a.out_clinical)
    elif a.command == "recheck":
        recheck(a.log, a.ranks, a.top, a.confirm, a.name)
    elif a.command == "next":
        next_patient(a.counts)
    elif a.command == "saving":
        saving(a.counts, a.sizes)
    elif a.command == "drug-targets":
        make_drug_target_list(a.answer, a.out)
    elif a.command == "prepare-spatial":
        prepare_spatial(a.cells, a.clinical, a.out_expr, a.out_clinical)
    else:
        lines = []

        def log(text):
            print(text, flush=True)
            lines.append(str(text))

        t0 = time.time()
        study = STUDIES["ispy2"]
        r = replay(Trial.from_files(a.expr, a.clinical, study["strata"], a.surface, proxy=study["proxy"][0]), study["reviews"],
                   n_histories=a.histories, log=log)
        checks = run_checks(r, log=log)
        for frame in (r["equal"].round(1), r["decisions"].round(2), r["alerts"].round(1)):
            log(frame.to_string(index=False))
        robust = None if a.quick else robustness(a.expr, a.clinical, a.surface, r, log=log)
        if robust is not None:
            log(robust.round(1).to_string(index=False))
        second = None
        if a.second_expr:
            log("second trial")
            other = STUDIES["gse25066"]
            second = replay(Trial.from_files(a.second_expr, a.second_clinical, other["strata"], a.surface, proxy=other["proxy"][0]),
                            other["reviews"], n_histories=a.histories, log=log)
            log(second["equal"].round(1).to_string(index=False))
            log(second["decisions"].round(2).to_string(index=False))
        log("when the response is only predicted")
        predictors = {"ispy2": predictor_quality(r, study["proxy"][1], a.histories, log=log)}
        if second is not None:
            log("second trial")
            predictors["gse25066"] = predictor_quality(second, STUDIES["gse25066"]["proxy"][1], a.histories, log=log)
        known = None
        if os.path.exists(a.drug_targets):
            known = known_targets(r, a.drug_targets, second)
            log("targets of drugs that reached the clinic for breast cancer (Open Targets): what the reviews did to them")
            log(known[0][known[0].final_rank <= 2 * SHORTLIST].round(1).to_string(index=False))
            log(json.dumps(known[1], indent=1))
        adjusted = None
        if not a.quick:
            log("the same replays with ER level and proliferation removed from every gene")
            inputs = {study["name"]: (a.expr, a.clinical, study["strata"])}
            trials = {study["name"]: r}
            if second is not None:
                inputs[STUDIES["gse25066"]["name"]] = (a.second_expr, a.second_clinical, STUDIES["gse25066"]["strata"])
                trials[STUDIES["gse25066"]["name"]] = second
            adjusted, again = adjusted_check(trials, inputs, a.surface, log=log)
            log(adjusted.round(2).to_string(index=False))
            if known is not None:                                        # where the listed targets rank once known biology is removed
                for column, x in zip(("rank_score_adjusted", "second_trial_rank_score_adjusted"), again.values()):
                    known[0][column] = known[0].gene.map(dict(zip(x["trial"].genes, x["final"].astype(float))))
        spatial, spatial_robust = {}, None
        if os.path.exists(a.spatial_expr):
            place = STUDIES["metabric_imc"]
            for label, column in place["outcomes"].items():
                log(f"spatial cohort, outcome at {label}")
                trial = Trial.from_files(a.spatial_expr, a.spatial_clinical, place["strata"], outcome=column)
                spatial[label] = replay(trial, [n for n in place["reviews"] if n < trial.n - 20], shortlist=place["shortlist"],
                                        n_histories=a.histories, log=log)
                log(spatial[label]["equal"].round(1).to_string(index=False))
                log(spatial[label]["decisions"].round(2).to_string(index=False))
                log(spatial[label]["alerts"].round(1).to_string(index=False))
            if not a.quick:
                spatial_robust = spatial_variants(a.spatial_expr, a.spatial_clinical, spatial["10 years"], log=log)
                log(spatial_robust.round(1).to_string(index=False))
        replays = {STUDIES["ispy2"]["name"]: r}
        if second is not None:
            replays[STUDIES["gse25066"]["name"]] = second
        replays.update({f"Spatial cohort, outcome at {label}": s for label, s in spatial.items()})
        predicted = predicted_vs_observed(replays)
        log("saving predicted from counts alone, next to the saving measured")
        log(predicted.round(1).to_string(index=False))
        gap = (predicted.observed_fewer_pct - predicted.predicted_fewer_pct).abs()
        log(f"mean gap {gap.mean():.1f} points over {len(predicted)} rows, "
            f"correlation {np.corrcoef(predicted.observed_fewer_pct, predicted.predicted_fewer_pct)[0, 1]:.2f}")
        write_outputs(r, checks, robust, second, predictors, a.results, a.docs, log=lambda *_: None,
                      spatial=spatial, spatial_robust=spatial_robust, predicted=predicted, known=known, adjusted=adjusted)
        write_examples(r, os.path.join(HERE, "examples"))
        with open(os.path.join(a.results, "run_log.txt"), "w") as f:       # what this run printed, minus timings
            f.write("\n".join(x for x in lines if "variant done" not in x and "replay done" not in x) + "\n")
        print(f"finished in {time.time() - t0:.0f} s; wrote {a.results}/ and {a.docs}/data.js")


if __name__ == "__main__":
    main()
