# Living shortlist: the same shortlist with fewer patients, and a measure of how far a small shortlist can be trusted

A tested method for target discovery, patient-aware and target-aware, as a working demo.

- **Patient-aware.** Before the next patient is profiled, it works out which kind of patient would sharpen the target ranking the most.
- **Target-aware.** It stores every go or no-go decision with the rule that made it, and re-checks every decision each time the cohort grows.

What the replays support: choosing patients reaches the same shortlist with 5% to 40% fewer patients, depending on the cohort, and the saving can be forecast from counts.
Small shortlists are unstable in every cohort. What they do not support: that the targets arriving late are real ones. See "With known biology removed" below.

**Live demo:** https://alinejad-a.github.io/living-shortlist/

[![300 chosen patients reach the same shortlist as 416 patients taken as they come](docs/preview.png)](https://alinejad-a.github.io/living-shortlist/)

Built by Alireza Alinejad. This is the second demo in a series. The first one, a target dossier that rebuilds itself, is at https://github.com/alinejad-a/target-dossier-demo.

## The problem

A new patient in a spatial cohort costs far more than the slide: consent, tissue, the run, quality checks, segmentation, annotation.
Two questions decide what a target programme really costs.

1. Which patient do you add next?
2. What happens to the targets you rejected before that patient arrived?

Most teams take patients as they come, and decide once.

## What the demo does

It replays a cohort that grows, on three public breast cancer cohorts: two expression trials and one spatial single-cell cohort.
The main data are the public I-SPY2 trial: 986 patients with gene expression, receptor subtype and response to treatment.
In a replay, patients "arrive" in some order. At each review the code ranks 1,420 surface proteins by how much higher they are in non-responders,
keeps the top 25 as "go" and rejects the rest. The result is compared with the ranking from all 986 patients, called "final" below.

There are 500 replays for each way of choosing patients:

- **as they come**: a random order;
- **chosen by subtype and response**: the next patient is always of the kind that removes the most uncertainty. This needs the response before profiling, so it fits archived samples with known outcomes;
- **chosen by subtype only**: the same rule when only the subtype is known in advance.

## Results in short

**The same shortlist with fewer patients (subtype and response known).**

| Chosen | As they come, same shortlist | Fewer patients | At $5,091 per patient |
|---|---|---|---|
| 100 | 140 | 40 (29%) | $205,000 |
| 200 | 266 | 66 (25%) | $334,000 |
| 300 | 416 | 116 (28%) | $589,000 |
| 400 | 547 | 147 (27%) | $749,000 |
| 600 | 756 | 156 (21%) | $794,000 |

Between 100 and 400 patients the saving is 25% to 29%, 27% on average. "Same shortlist" means the same number of the final top 25 on it.
Measured by rank correlation with the final ranking, 300 chosen patients equal 413 who arrive by chance.

**How large the saving is depends on the outcome balance, and it can be forecast.** Choosing patients helps by balancing the two outcomes inside each subtype.
If the archive is already balanced there is little to gain; if one outcome is rare the gain is large. A short formula (`expected_saving`) forecasts the saving
from the archive's counts alone, with no expression data. Measured and forecast saving for chosen cohorts of 100 to 300 patients:

| Cohort | Patients | Less common outcome | Measured in the replay | Forecast from counts |
|---|---|---|---|---|
| I-SPY2 | 986 | 32% | 27% (25 to 29) | 25% |
| Second trial | 482 | 20% | 40% (28 to 47) | 42% |
| Spatial cohort, outcome at 10 years | 364 | 38% | 5% (4 to 6) | 11% |
| Spatial cohort, outcome at 5 years | 476 | 19% | 35% (26 to 39) | 42% |

Over all 22 review sizes of these replays the forecast is off by 3.6 points on average (correlation 0.96). It was too high on the spatial cohort, by up to 9 points.
So the honest headline is a range, about 5% to 40%, and a way to know where a cohort sits before any slide is run:

```
python living_shortlist.py saving examples/archive_counts.csv
```

**With the subtype alone the saving nearly disappears: 3% to 10%, 5% on average.** Almost all of the gain comes from balancing responders against non-responders.
So the rule pays for samples whose outcome is known before they are profiled.

**How to make the outcome known: bank first.** The biopsy is taken before treatment and can be stored. The framework's working order is:

1. Bank every sample when the patient arrives. Do not spend the slide yet.
2. Once responses are recorded, profile a first wave that covers every subtype and both outcomes.
3. Choose each later wave with the rule.

Statisticians call this two-phase sampling in waves (for example Chen and Lumley, Statistics in Medicine 2020, doi:10.1002/sim.8760). The price is waiting for the outcome, not money. A team that already holds archived samples does not wait at all.

**If you cannot wait for the outcome: a ladder.** When slides are run before outcomes arrive, the rule cannot balance responders against non-responders.
It can still use whatever is known beforehand that leans towards response. The replay measured the saving at each level of that knowledge, on cohorts of 100 to 400 patients,
with an analysis that is valid for any predictor.

| Known before profiling | Main trial | Second trial |
|---|---|---|
| Subtype only | 5% | 3% |
| Subtype and a routine pre-treatment field (risk class; tumour grade) | 7% | 10% |
| Subtype and a predictor, AUC 0.70 | 1% | 8% |
| Subtype and a predictor, AUC 0.80 | 6% | 13% |
| Subtype and a predictor, AUC 0.90 | 14% | 17% |
| Outcome known: bank first | 27% | 35% |

The ladder is clear in the second trial and weak in the main one, where only a strong predictor (AUC 0.9 or more) beats the subtype alone.
The predictors are simulated scores, drawn higher for responders; the routine fields are real (AUC about 0.6). No published predictor was run on these trials.

Two things had to be designed together for this to hold.

- The analysis is weighted: each profiled patient counts for the archive patients of its group that it stands for. A plain analysis is only right if the predictor says nothing about a gene beyond what the response says, which is true of no real predictor.
- The rule (`weighted_order`) takes the next patient from the group that most sharpens that weighted estimate, so no group is starved.

A first attempt (`grouped_order` with a predictor) simply chased likely responders. Under the weighted analysis it did worse than taking patients as they come:
-62% in the main trial and -6% in the second at an AUC of 0.8, because a few patients ended up standing for very many. Both rules are in the code and in `results/predictor_quality.csv`.

**Decided once, never revisited.**

| Review held at | Of the final top 25, rejected | The eventual number one was rejected |
|---|---|---|
| 100 patients | 18.7 | in 55% of replays |
| 200 patients | 15.8 | in 30% |
| 300 patients | 13.0 | in 14% |
| 400 patients | 11.0 | in 4% |

With patients chosen by subtype and response the last column reads 47%, 18%, 2% and under 1%.

**Three ways to keep a shortlist.** Final-top targets held as go:

| Review at | Never revisited | Re-analysed at every second review | Re-checked at every review |
|---|---|---|---|
| 150 patients | 6.3 | 6.3 | 7.8 |
| 300 patients | 6.3 | 9.2 | 12.0 |
| 500 patients | 6.3 | 14.0 | 15.7 |
| 800 patients | 6.3 | 17.4 | 20.5 |

A team that re-analyses now and then holds two to three fewer of the final 25 between its re-analyses.

**Alerts.**

- Final-top targets rejected at 100 patients are back on the shortlist at a median of 400 patients (300 when patients are chosen by subtype and response).
- Early alerts are noisy. Of the targets that reach the shortlist for the first time at 150 patients, 25% end in the final top 25. At 500 patients it is 45%, and 71% end in the final top 50.
- Waiting helps. Of the alerts still on the shortlist at the next review, 55% end in the final top 25 at 400 patients and 61% at 600. After three reviews in a row it is 60% and 70%.
  The price is one review of delay for each step. The page turns this into a cost per correctly reopened target for a follow-up cost you type in.
- Both ideas together: at 300 patients a chosen cohort with re-checks has 14.3 of the final top 25 on its shortlist.
  A cohort whose 100-patient decision is never revisited still has 6.3.

The final top 10: CACNA2D2, SLC22A5, ANO1, ADCY9, ZMYND10, CA12, HTR7, SLC39A6, TPBG, PRRT2. This list is an output of the replay, not a claim about these genes.

## Does it hold up?

**Other choices on the same trial.** Saving for cohorts of 100 to 400 chosen patients:

| Variant | Genes | Fewer patients | Number one rejected at 100 patients |
|---|---|---|---|
| As above | 1,420 | 27% | 55% |
| Shortlist of 10 | 1,420 | 29% | 72% |
| Shortlist of 50 | 1,420 | 27% | 38% |
| Another random seed | 1,420 | 24% | 56% |
| Surface list: 2 of 5 databases | 2,590 | 27% | 54% |
| Surface list: 4 of 5 databases | 590 | 26% | 36% |
| All genes, no surface filter (200 replays) | 17,993 | 23% | 85% |

The saving stays between 23% and 29%. "About a quarter" is the fair summary for this trial; 27% is the value of the main run.

**A second trial.** GEO series GSE25066 (Hatzis et al. 2011): 482 patients with ER status and outcome, another array platform, two subtypes (ER-negative, ER-positive), 1,222 surface proteins.

| Chosen | As they come, same shortlist | Fewer patients | Number one rejected: as they come / chosen |
|---|---|---|---|
| 100 | 187 | 87 (47%) | 54% / 23% |
| 150 | 277 | 127 (46%) | 33% / 6% |
| 200 | 333 | 133 (40%) | 17% / 1% |
| 300 | 416 | 116 (28%) | 1% / 0% |

The saving is larger here because only 30 of the 482 patients are ER-positive responders, so a cohort that grows by chance has very few of them.
For the same reason a chosen cohort runs out of that kind early, and the saving shrinks as the cohort approaches the whole trial (13% at 400).
With the subtype alone the saving is 2% to 4%, as in the first trial.

**A spatial cohort.** METABRIC imaging mass cytometry (Danenberg et al., Zenodo record 5850952): archived breast tumours with 36 proteins measured in about 1.1 million single cells.
Each protein is averaged over a patient's cells in four places: tumour cells, stroma cells, and each of those at the tumour-stroma border. That gives 144 measurements per patient.
The outcome is survival: died of breast cancer within the window, or followed for longer. Three subtypes (ER+ HER2-, ER- HER2-, HER2+), shortlist of the top 15, the same code.

| Outcome window | Patients | Chosen 100 / 200 / 300: fewer patients | Final top 15 rejected at 100 | Number one rejected at 100 | In hand at 300: never revisited / re-checked |
|---|---|---|---|---|---|
| 10 years | 364 | 4% / 5% / 4% | 10.0 | 47% | 5.0 / 10.1 |
| 5 years | 476 | 39% / 35% / 26% | 10.3 | 53% | 4.7 / 9.6 |

The target-aware result is the same as in the trials: a 100-patient review rejects about two thirds of the targets that end at the top, and the eventual number one about half the time.
The patient-aware result follows the outcome balance. With the 10-year window 38% of patients died of the disease, the two groups are close to balanced, and choosing patients saves about 5%.
With the 5-year window 19% died, and the saving is 26% to 39% up to 300 patients. Other choices for the 10-year replay (shortlist of 10 or 25, another seed, no border measurements) give 4% to 8%;
they are in `results/spatial_cohort_robustness.csv`. The top measurements (cleaved caspase-3 in stroma cells, Ki-67 in tumour cells) are known markers, as expected from a 36-protein panel.

**With known biology removed.** A ranking of genes linked to response can be led by biology everyone knows: in breast cancer, ER level and how fast the tumour grows.
The check removes both from every gene inside each subtype (a straight-line fit on ESR1 and an 11-gene proliferation score, fitted on the whole archive) and runs the replays again.

| Trial | Score | Targets above the best shuffled score | Fewer patients, 100 to 300 chosen | Number one rejected at 100 | Final top 25 rejected at 100 | Main trial's top 25 in the second trial's top 25 |
|---|---|---|---|---|---|---|
| Main trial | as measured | 66 | 27% (25 to 29) | 55% | 18.7 | 5 of 20 |
| Main trial | ER level and proliferation removed | 5 | 26% (25 to 28) | 72% | 21.8 | 0 of 21 |
| Second trial | as measured | 2 | 40% (28 to 47) | 54% | 19.6 | - |
| Second trial | ER level and proliferation removed | 0 | 40% (28 to 47) | 77% | 21.6 | - |

Two things follow. The saving does not move (27% and 26% on the main trial), because it comes from how patients are chosen and not from what the ranking finds.
The ranking does move: with known biology removed, 5 targets still beat the best shuffled score against 66 as measured,
and 0 of the main trial's top 25 are found in the second trial's top 25 against 5 as measured.
So the demo measures how a shortlist behaves as a cohort grows. It does not show that the targets arriving late are real ones.

**A story that did not hold: named targets.** To put names on the result, the replay looked up an outside list: every target of a drug that reached the clinic for breast cancer,
from the Open Targets Platform. 166 of them are among the 1,420 surface proteins and 6 end in the main trial's final top 25 (chance would give 2.9; the odds of that many are about 6%).
Three are also near the top in the second trial:

| Target | Drug on the outside list | Final rank, main trial | With known biology removed | Second trial | With known biology removed | Rejected at a 100-patient review |
|---|---|---|---|---|---|---|
| SLC39A6 (LIV-1) | ladiratuzumab vedotin | 8 | 295 | 12 | 336 | 67% |
| ERBB4 (HER4) | neratinib maleate | 14 | 491 | 2 | 166 | 79% |
| ERBB3 (HER3) | patritumab deruxtecan | 21 | 257 | 24 | 270 | 83% |

With ER level and proliferation removed all three fall far from the top in both trials: in this ranking they are markers of the tumour's subtype, not targets found by the replay.
Of the 6 listed targets in the top 25, 2 stay there after the adjustment, and they do not hold in the second trial.
HER2 and TROP2 rank 957 and 819 as measured: the score is about response inside a subtype, not about what makes a good target. All listed targets are in `results/known_drug_targets.csv`.

## How it works

Everything is in `living_shortlist.py`.

| Piece | Where | In one line |
|---|---|---|
| The score | `effects` | Non-responders minus responders inside each subtype, averaged with the subtype shares of the whole archive. Choosing patients changes how sure the score is, not what it measures. |
| The next patient | `next_patient_gain` | One more patient of a kind with n patients removes `subtype_share² / (n × (n + 1))` of the uncertainty. Profile the kind with the largest value. |
| Subtype only | `subtype_order` | The same gain, weighted by the response rate seen so far in each subtype. |
| The decision log | `DecisionLog` | Each decision is a record: target, decision, rule, build. At every review each rule runs again. A disagreement raises an alert; two reviews in a row flip the decision. |
| A build | `build_id` | A build is named by a hash of its patients and its rule, so the same cohort always gives the same build. |
| A predictor instead of the response | `weighted_order`, `predictor_quality` | Groups of predicted score inside each subtype; the next patient comes from the group that most sharpens the weighted estimate. |
| The forecast | `expected_saving` | Grows a cohort by the rule from counts alone and finds the random cohort with the same error. For a very large archive: `1 - 4 / sum(subtype_share / (p × (1 - p)))`, with p the share of one outcome in the subtype. |
| Known biology removed | `adjusted_trial`, `adjusted_check` | Takes ER level and a proliferation score out of every gene inside each subtype, replays again, and compares signal, saving and carry-over to the second trial. |
| Named targets | `known_targets` | Looks up an outside list of drug targets in every replay: how often each review rejected them, and when the log reopened them. |
| The spatial table | `prepare_spatial` | Single cells to one row per protein and place, one column per patient. |
| The replay | `replay`, `decision_replay` | Runs every way of choosing, every 10 patients, and measures everything above. |
| Other choices | `robustness` | Re-runs the comparison with one choice changed at a time. |

## Use it on your own tables

Three commands need no trial data.

```
python living_shortlist.py saving examples/archive_counts.csv
```

An archive table needs the columns `stratum`, `non_responders`, `responders`: how many patients of each kind the archive holds. Optional: `share`.
It prints, for cohorts of 100 to 400 chosen patients, how many patients taken as they come would do the same work. `--sizes` sets other cohort sizes.

```
python living_shortlist.py recheck examples/review_1.csv --log my_decisions.json
python living_shortlist.py recheck examples/review_2.csv --log my_decisions.json
python living_shortlist.py recheck examples/review_3.csv --log my_decisions.json
```

A ranking table needs a column `target` and a column `rank` (1 is best) or `score` (higher is better). The first call stores the decisions.
Each later call re-runs the stored rule and prints what changed: alerts, reopened targets, dropped targets. `--top` and `--confirm` set the rule on the first call.
The three example tables are the first three reviews of the first replay; the third call reopens GJC1 and ADRA2A.

```
python living_shortlist.py next examples/cohort_counts.csv
```

A counts table needs the columns `stratum`, `non_responders`, `responders`. Optional: `share` (each subtype's share of the population you care about)
and `non_responders_left`, `responders_left` (how many more you could still profile). It prints the gain of one more patient of each kind and names the kind to profile next.

## Run the replay

```
pip install -r requirements.txt
python test_living_shortlist.py
```

1. Download the gene-level expression table of GEO series GSE194040 (49 MB):
   `GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz`, from the supplementary files at
   https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194040
2. For the second trial, download `GSE25066_series_matrix.txt.gz` (62 MB) from the series matrix files of
   https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE25066 and the platform annotation `GPL96.annot.gz` from
   https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL96, then build its gene-level table:

```
python living_shortlist.py prepare-gse25066 GSE25066_series_matrix.txt.gz GPL96.annot.gz
```

3. Run:

```
python living_shortlist.py replay \
    --expr GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz \
    --second-expr GSE25066_gene_level.txt.gz
```

This takes about fifteen minutes on two cores. It rewrites `results/`, `examples/` and `docs/data.js`. `--quick` skips the robustness runs, and the second trial is optional.
The spatial cohort needs no download: its two tables are in `data/` and the replay reads them. To rebuild them, download `METABRICBreastCancerIMCTME.zip` (6.2 GB) from
https://doi.org/10.5281/zenodo.5850952, take `SingleCells.csv` out of it, save the clinical fields `ER_STATUS`, `HER2_STATUS`, `VITAL_STATUS` and `OS_MONTHS` of
cBioPortal study `brca_metabric` as a CSV with a `patient_id` column, and run `python living_shortlist.py prepare-spatial SingleCells.csv clinical.csv`.
The run that produced this repository is in `results/run_log.txt`. Then serve the page: `python -m http.server --directory docs`.

The small input tables are in `data/`:

- `clinical.csv`: one row per sample of GSE194040 with the fields `hr`, `her2`, `pcr`, `mp` and `arm` from the sample records of the series, plus `stratum` (built from `hr` and `her2`) and `response` (equal to `pcr`).
- `gse25066_clinical.csv`: written by `prepare-gse25066` from the series matrix: ER status, tumour grade and outcome (pCR or residual disease) of 482 patients.
- `spatial_cohort_measurements.tsv.gz`: written by `prepare-spatial`: 144 measurements (36 proteins in 4 places) for the 618 patients with at least 20 cells in every place.
- `spatial_cohort_clinical.csv`: receptor status, vital status and months of follow-up of 529 of those patients, from cBioPortal study `brca_metabric`,
  plus `stratum` and the two outcome columns `alive_10y` and `alive_5y` (0 = died of the disease within the window, 1 = followed for longer, blank = neither).
- `breast_cancer_drug_targets.csv`: one row per target of a drug that reached the clinic for breast cancer (600 targets), from the Open Targets Platform.
  To rebuild it, send this GraphQL query to the platform's API with `id` set to `MONDO_0007254`, save the answer as JSON and run `python living_shortlist.py drug-targets answer.json`:
  `query($id: String!){ disease(efoId: $id){ id name drugAndClinicalCandidates{ count rows{ maxClinicalStage drug{ id name drugType mechanismsOfAction{ rows{ actionType targets{ approvedSymbol } } } } } } } }`
- `surface_genes.csv`: for each gene, which of five databases list it as a surface protein. Rebuild it with
  `python living_shortlist.py surface triage-runs-genome-with-reasoning.tsv` from the table of Zenodo record 24853723.

## Choices made for the demo (each is a constant at the top of the file)

- Patients: 986 in the main trial. One patient has two samples in the series under two platform names and is left out.
- Genes: surface proteins measured in every sample. A gene counts as a surface protein if at least 3 of 5 databases (UniProt, GO, SURFY, CSPA, HPA) list it. That gives 1,420.
- Kinds of patient: 4 receptor subtypes (HR and HER2, each positive or negative) times responder or non-responder, where a responder had a pathologic complete response.
- Rule: go if the rank is 25 or better. Confirm rule: two reviews in a row.
- Reviews at 100, 150, 200, 300, 400, 500, 600 and 800 patients, and the whole archive.
- Chosen cohorts start with 3 patients of every kind (6 of every subtype when only the subtype is known).
- Second trial: one probe per gene, the one with the highest mean signal among probes that name exactly one gene. Patients without ER status or outcome are left out.
- Spatial cohort: tumour samples only; signal is the arcsinh of the mean ion count per cell; nuclear channels (histone H3, DNA) are left out;
  a patient needs at least 20 cells in each of the four places; shortlist of the top 15 of 144 measurements; reviews at 100 to 400 patients.
  The 10-year outcome was looked at first and the 5-year outcome second; both are reported.
- Cost per patient: $5,091, the external rate for one 10x Xenium V1 slide at the UCLA Technology Center for Genomics and Bioinformatics, effective 1 July 2026
  (https://www.uclahealth.org/departments/pathology/research-services/technology-center-genomics-bioinformatics-tcgb/pricing). One slide per patient by default.
  The page lets you change the slide price and the number of patients per slide: with a tissue array several patients share a slide, each as a small core
  (for example Kao et al., Frontiers in Medicine 2026, doi:10.3389/fmed.2026.1749401). The patient counts do not change; the dollars do.
- 500 replays per way, seed 2.

## Checks in every run

- Shuffled outcomes give no signal: with response shuffled inside each subtype, the strongest gene scores 0.25; the real rank-25 gene scores 0.36.
- Choosing patients does not bias the score: a chosen 300-patient cohort differs from the whole archive by -0.0012 on average over genes (-0.0014 with the subtype alone).
- The readable decision log (`DecisionLog`) and the fast one used for 500 replays agree on every gene and review of one history.
- The ranking from the whole archive does not depend on the order of arrival.
- The saving forecast from counts is printed next to the measured saving for every cohort and review (`results/predicted_vs_observed_saving.csv`).
- Every full run repeats the replays with known biology removed and counts the targets that beat shuffled outcomes (`results/adjusted_score_check.csv`).
- `test_living_shortlist.py` holds 19 tests on made-up data.

## Limits

- "Final" is the ranking from all patients of a trial. It is the best estimate that archive gives, not the truth.
- Two cohorts are bulk expression arrays. The third is spatial, but it is a 36-protein panel, not a transcriptome, and its outcome is survival under mixed treatments, not response to one drug.
  No open spatial cohort with treatment response was large enough to replay. The cost is a spatial list price applied to cohorts that were not priced that way.
- The forecast assumes a similar spread in every group. It was within 4 points on the two trials and up to 9 points too high on the spatial cohort.
- The full saving needs the response before profiling: bank first. Without it the saving is a ladder that depends on what else is known, and it was clear in only one of the two trials. The predictors on that ladder are simulated.
- In the main trial ten drug arms are pooled, so the response signal is weak. A cohort treated with one drug may settle faster.
- "Decided once, never revisited" is the worst case. The table of three ways shows where a team that re-analyses now and then sits.
- That small cohorts give unstable gene lists is well known (for example Ein-Dor, Zuk and Domany, PNAS 2006), and balanced sampling is textbook statistics.
  What this demo adds is the two put together as one working framework: a stored rule per decision, a re-check at every build, and a selection rule, measured on real data with a price.
- The targets that reach the top late are not shown to be real. As measured, the part of the ranking that repeats in the second trial is mostly ER level and proliferation; with those removed it does not repeat. The adjustment is a straight-line fit on the whole archive, which is a simplification.
- A drug's stage is the highest that Open Targets lists for breast cancer in any country; the current status of each drug was not checked for this table.
- A real go or no-go uses more than a rank cut-off.
- Three cohorts, all breast cancer, and one kind of score. The size of the saving will differ elsewhere; the forecast says by how much.
- The second trial includes samples of the earlier I-SPY 1 study. That is a different trial from I-SPY2, but some of the same hospitals took part in both.

## Data and credits

- I-SPY2 trial: Wolf DM, Yau C, Wulfkuhle J, et al. Redefining breast cancer subtypes to guide treatment prioritization and maximize response:
  Predictive biomarkers across 10 cancer therapies. Cancer Cell 2022;40(6):609-623.e6. doi:10.1016/j.ccell.2022.05.005. Data from NCBI GEO, series GSE194040.
- Second trial: Hatzis C, Pusztai L, Valero V, et al. A genomic predictor of response and survival following taxane-anthracycline chemotherapy for invasive breast cancer.
  JAMA 2011;305(18):1873-81. doi:10.1001/jama.2011.593. Data from NCBI GEO, series GSE25066.
- NCBI's disclaimer and copyright notice: https://www.ncbi.nlm.nih.gov/home/about/policies/
- Spatial cohort: Danenberg E, Bardwell H, Zanotelli VRT, et al. Breast tumour microenvironment structures are associated with genomic features and clinical outcome.
  Data from Zenodo, doi:10.5281/zenodo.5850952 (CC BY 4.0). The table in `data/` is derived from its `SingleCells.csv`.
- Clinical fields of the spatial cohort: cBioPortal (https://www.cbioportal.org), study `brca_metabric` (Curtis et al., Nature 2012; Pereira et al., Nature Communications 2016;
  Rueda et al., Nature 2019). cBioPortal makes its data available under the Open Database License; `data/spatial_cohort_clinical.csv` is offered under the same licence.
- Drug targets: Open Targets Platform (https://platform.opentargets.org), drugs and clinical candidates for breast cancer (MONDO_0007254) with their targets, released under CC0.
- Surface proteins: the five database columns of the table in Zenodo record 24853723 (doi:10.5281/zenodo.24853723, CC0). No other column of that table is used.

## Licence

The code and the page are under the MIT licence, see `LICENSE`. The tables in `data/` keep the terms of their sources, listed above:

| Table | Terms |
|---|---|
| `spatial_cohort_measurements.tsv.gz` | CC BY 4.0, derived from Zenodo record 5850952 |
| `spatial_cohort_clinical.csv` | Open Database License, from cBioPortal |
| `breast_cancer_drug_targets.csv` | CC0, from the Open Targets Platform |
| `surface_genes.csv` | CC0, from Zenodo record 24853723 |
| `clinical.csv`, `gse25066_clinical.csv` | sample records of NCBI GEO, see NCBI's notice above |

To cite this work, use the "Cite this repository" button on GitHub or the file `CITATION.cff`.
