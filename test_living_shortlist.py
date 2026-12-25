"""Tests on made-up data. Run with `python test_living_shortlist.py` or `pytest`."""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import living_shortlist as ls


def toy_trial(n=400, genes=60, seed=0):
    """Two subtypes, unequal in size and in response rate; gene 0 is truly higher in non-responders."""
    rng = np.random.default_rng(seed)
    subtype = (rng.random(n) < 0.3).astype(int)
    response = (rng.random(n) < np.where(subtype == 1, 0.5, 0.15)).astype(int)
    Z = rng.normal(size=(n, genes))
    Z[:, 0] += 1.5 * (response == 0)
    return ls.Trial(Z, subtype, response, [f"G{i}" for i in range(genes)], [f"P{i}" for i in range(n)], ["A", "B"])


def test_gain_prefers_the_starved_kind():
    gain = ls.next_patient_gain([50, 5, 50, 50], [0.5, 0.5])
    assert int(np.argmax(gain)) == 1
    gain = ls.next_patient_gain([50, 5, 50, 50], [0.5, 0.5], available=[60, 5, 60, 60])
    assert gain[1] < 0 and int(np.argmax(gain)) != 1          # nobody of that kind is left


def test_gain_weighs_the_larger_subtype_more():
    gain = ls.next_patient_gain([10, 10, 10, 10], [0.8, 0.2])
    assert gain[0] > gain[2]


def test_orders_use_every_patient_once():
    trial = toy_trial()
    for way, orders in ls.make_histories(trial, 3, seed=1).items():
        for order in orders:
            assert sorted(order.tolist()) == list(range(trial.n)), way


def test_weighted_rule_uses_every_patient_once_and_starves_no_group():
    trial = toy_trial()
    rng = np.random.default_rng(4)
    score = rng.normal(size=trial.n) + 1.5 * (trial.kind % 2 == 1)
    orders, groups = ls.predicted_orders(trial, lambda h: score, 3, rng, trial.n)
    for order, group in zip(orders, groups):
        assert sorted(order.tolist()) == list(range(trial.n))
        share = np.bincount(group[order[:120]], minlength=group.max() + 1) / np.bincount(group)
        assert share.min() > 0.1                               # every group keeps a real share of the cohort


def test_guided_cohort_is_more_balanced_than_a_random_one():
    trial = toy_trial()
    hist = ls.make_histories(trial, 20, seed=1)
    spread = lambda orders: np.mean([np.bincount(trial.kind[o[:80]], minlength=trial.k).min() for o in orders])
    assert spread(hist["guided"]) > spread(hist["random"])


def test_planted_gene_ranks_first_and_choice_does_not_bias_the_score():
    trial = toy_trial()
    ranks, d = ls.rank_cohorts(trial, [np.arange(trial.n)])
    assert ranks[0, 0] == 1
    hist = ls.make_histories(trial, 200, seed=3)
    for way in ("guided", "subtype"):
        _, d_small = ls.rank_cohorts(trial, [o[:150] for o in hist[way]])
        assert abs((d_small.mean(0) - d[0]).mean()) < 0.02, way


def test_alert_then_confirm():
    book = ls.DecisionLog(rule_top=2, confirm=2)
    assert book.review("b1", 10, {"X": 5, "Y": 1})[0]["event"] == "first decision"
    assert book.decision == {"X": "rejected", "Y": "go"}
    assert book.review("b2", 20, {"X": 2, "Y": 1})[0]["event"] == "alert: would enter"
    assert book.decision["X"] == "rejected"                     # one review is not enough
    assert book.review("b3", 30, {"X": 1, "Y": 3})[0]["event"] == "reopened"
    assert book.decision["X"] == "go"


def test_an_alert_that_does_not_repeat_is_cleared():
    book = ls.DecisionLog(rule_top=2, confirm=2)
    book.review("b1", 10, {"X": 5})
    book.review("b2", 20, {"X": 1})
    book.review("b3", 30, {"X": 9})
    assert book.review("b4", 40, {"X": 2})[0]["event"] == "alert: would enter"
    assert book.decision["X"] == "rejected"


def test_fast_log_matches_readable_log():
    rng = np.random.default_rng(5)
    ranks = rng.integers(1, 40, size=(6, 30))                   # reviews x targets
    book = ls.DecisionLog(rule_top=10, confirm=2)
    slow = []
    for j in range(6):
        rows = book.review(f"b{j}", j, {f"T{i}": int(ranks[j, i]) for i in range(30)})
        slow.append([row["decision"] == "go" for row in rows])
    fast = ls.living_decisions((ranks <= 10)[None])[0]
    assert (np.array(slow) == fast).all()


def test_build_id_ignores_order_and_follows_the_rule():
    a = ls.build_id(["p1", "p2", "p3"], "rank <= 25")
    assert a == ls.build_id(["p3", "p1", "p2"], "rank <= 25")
    assert a != ls.build_id(["p1", "p2"], "rank <= 25")
    assert a != ls.build_id(["p1", "p2", "p3"], "rank <= 10")


def test_recheck_command_keeps_state_between_calls():
    folder = tempfile.mkdtemp()
    log = os.path.join(folder, "decisions.json")
    for i, scores in enumerate(([9, 8, 1, 0], [9, 1, 8, 0], [9, 1, 8, 0])):
        path = os.path.join(folder, f"review{i}.csv")
        pd.DataFrame(dict(target=list("ABCD"), score=scores)).to_csv(path, index=False)
        state = ls.recheck(log, path, top=2, confirm=2)
    assert state["decisions"]["C"]["decision"] == "go" and state["decisions"]["B"]["decision"] == "rejected"
    assert [e["event"] for e in state["reviews"][1]["events"]] == ["alert: would leave", "alert: would enter"]
    assert len(json.load(open(log))["reviews"]) == 3


def test_next_patient_command():
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "counts.csv")
    pd.DataFrame(dict(stratum=["A", "B"], share=[0.5, 0.5], non_responders=[40, 40], responders=[40, 4])).to_csv(path, index=False)
    assert ls.next_patient(path) == "B, responder"


def test_saving_from_counts_is_zero_when_balanced_and_large_when_one_outcome_is_rare():
    balanced = ls.expected_saving([500, 500, 500, 500], [0.5, 0.5], [100, 200])
    rare = ls.expected_saving([900, 100, 900, 100], [0.5, 0.5], [100, 200])
    assert abs(balanced[100]) < 1 and abs(balanced[200]) < 1
    assert rare[100] > 50 and rare[200] < rare[100]                    # the rare kind runs out, so the saving shrinks
    assert abs(ls.saving_without_limit([900, 100, 900, 100], [0.5, 0.5]) - 64) < 0.5


def test_predicted_table_has_a_row_per_review():
    trial = toy_trial(n=1200, seed=3)
    r = ls.replay(trial, [100, 200], shortlist=8, n_histories=20, ways=["random", "guided"], log=lambda *_: None)
    table = ls.predicted_vs_observed({"toy": r})
    assert list(table.chosen_patients) == [100, 200] and table.predicted_fewer_pct.between(15, 50).all()


def test_saving_command():
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "archive.csv")
    pd.DataFrame(dict(stratum=["A", "B"], non_responders=[450, 300], responders=[50, 200])).to_csv(path, index=False)
    out = ls.saving(path, sizes=[100, 5000])
    assert list(out) == [100] and out[100] > 20


def test_spatial_table_from_single_cells():
    folder = tempfile.mkdtemp()
    rng = np.random.default_rng(5)
    rows = []
    for patient, cells_per_place in (("MB-1", 25), ("MB-2", 30), ("MB-3", 5)):          # MB-3 has too few cells
        for tumour in (1, 0):
            for border in (1, 0):
                for _ in range(cells_per_place):
                    rows.append([patient, tumour, 1, border, 0, 9.0, rng.gamma(2.0) + 3 * tumour, rng.gamma(2.0), 5.0, 5.0])
    cells = pd.DataFrame(rows, columns=["metabric_id", "is_epithelial", "is_tumour", "is_interface", "is_hotAggregate",
                                        "Histone H3", "Ki-67", "CD8", "DNA1", "DNA2"])
    cells.to_csv(os.path.join(folder, "cells.csv"), index=False)
    pd.DataFrame(dict(patient_id=["MB-1", "MB-2"], ER_STATUS=["Positive", "Negative"], HER2_STATUS=["Negative", "Negative"],
                      VITAL_STATUS=["Living", "Died of Disease"], OS_MONTHS=[130.0, 40.0])).to_csv(os.path.join(folder, "clin.csv"), index=False)
    expr, clinical = os.path.join(folder, "m.tsv.gz"), os.path.join(folder, "c.csv")
    ls.prepare_spatial(os.path.join(folder, "cells.csv"), os.path.join(folder, "clin.csv"), expr, clinical)
    table = pd.read_csv(expr, sep="\t", index_col=0)
    assert table.shape == (8, 2) and "Ki-67 | tumour cells at the border" in table.index       # 2 proteins x 4 places, 2 patients
    assert table.loc["Ki-67 | tumour cells"].mean() > table.loc["Ki-67 | stroma cells"].mean() + 0.5
    c = pd.read_csv(clinical, dtype=str, keep_default_na=False).set_index("patient_id")
    assert c.loc["MB-1", ["stratum", "alive_10y", "alive_5y"]].tolist() == ["ER+ HER2-", "1", "1"]
    assert c.loc["MB-2", ["stratum", "alive_10y", "alive_5y"]].tolist() == ["ER- HER2-", "0", "0"]


def test_known_targets_table():
    trial = toy_trial(n=600, seed=4)
    r = ls.replay(trial, [100, 200, 300], shortlist=5, n_histories=20, ways=["random", "guided"], log=lambda *_: None)
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "targets.csv")
    pd.DataFrame(dict(gene=["G0", "G7", "NOT_MEASURED"], highest_stage=["PHASE_3", "PHASE_1", "PHASE_2"], example_drug=["a", "b", "c"],
                      drug_type=["Antibody", "Small molecule", "Antibody"], biologic=[1, 0, 1], n_drugs=[2, 1, 1])).to_csv(path, index=False)
    table, summary = ls.known_targets(r, path)
    assert list(table.gene)[0] == "G0" and len(table) == 2 and table.final_rank.iloc[0] == 1      # the planted gene, an outside list of two
    assert summary["any_drug"]["listed"] == 2 and summary["biologic"]["listed"] == 1
    assert table.rejected_at_100_pct.between(0, 100).all() and table.rejected_at_300_pct.iloc[0] <= table.rejected_at_100_pct.iloc[0]


def test_drug_target_list_from_an_open_targets_answer():
    folder = tempfile.mkdtemp()
    drug = lambda name, kind, stage, genes: dict(maxClinicalStage=stage, drug=dict(id="X", name=name, drugType=kind,
                                                 mechanismsOfAction=dict(rows=[dict(actionType="x", targets=[dict(approvedSymbol=g) for g in genes])])))
    answer = dict(data=dict(disease=dict(drugAndClinicalCandidates=dict(rows=[
        drug("SMALL ONE", "Small molecule", "APPROVAL", ["AAA", "BBB"]), drug("BIG ONE", "Antibody", "PHASE_2", ["AAA"]),
        drug("LAB ONLY", "Antibody", "PRECLINICAL", ["CCC"]), dict(maxClinicalStage="PHASE_3", drug=dict(id="Y", name="NO TARGET", drugType="Unknown", mechanismsOfAction=None))]))))
    with open(os.path.join(folder, "answer.json"), "w") as f:
        json.dump(answer, f)
    ls.make_drug_target_list(os.path.join(folder, "answer.json"), os.path.join(folder, "out.csv"))
    out = pd.read_csv(os.path.join(folder, "out.csv")).set_index("gene")
    assert list(out.index) == ["AAA", "BBB"]
    assert out.loc["AAA"].tolist() == ["APPROVAL", "Big One", "Antibody", 1, 2] and out.loc["BBB", "biologic"] == 0


def test_adjusting_removes_a_marker_of_er_level_and_keeps_a_direct_effect():
    folder = tempfile.mkdtemp()
    rng = np.random.default_rng(8)
    n = 400
    stratum = np.where(rng.random(n) < 0.5, "A", "B")
    er = rng.normal(size=n)
    response = (rng.random(n) < 1 / (1 + np.exp(1.5 * er))).astype(int)          # tumours with a high ER level respond less often
    genes = {"ESR1": er, "MKI67": rng.normal(size=n), "BIRC5": rng.normal(size=n),
             "MARKER": er + 0.3 * rng.normal(size=n),                             # follows ER level, nothing else
             "DIRECT": 1.2 * (response == 0) + rng.normal(size=n)}                # higher in non-responders whatever the ER level
    genes.update({f"N{i}": rng.normal(size=n) for i in range(30)})
    patients = [f"P{i}" for i in range(n)]
    expr, clinical, surface = (os.path.join(folder, x) for x in ("expr.tsv", "clinical.csv", "surface.csv"))
    pd.DataFrame(genes, index=patients).T.to_csv(expr, sep="\t")
    pd.DataFrame(dict(patient_id=patients, stratum=stratum, response=response)).to_csv(clinical, index=False)
    pd.DataFrame(dict(gene=[g for g in genes if g not in ("ESR1", "MKI67", "BIRC5")], n_databases=5)).to_csv(surface, index=False)
    whole = lambda trial: dict(zip(trial.genes, ls.rank_cohorts(trial, [np.arange(trial.n)])[0][0]))
    before = whole(ls.Trial.from_files(expr, clinical, ["A", "B"], surface))
    after = whole(ls.adjusted_trial(expr, clinical, ["A", "B"], surface))
    assert before["MARKER"] <= 2 and after["MARKER"] > 5 and after["DIRECT"] == 1


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} tests passed")
