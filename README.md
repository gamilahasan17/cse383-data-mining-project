# CSE383 Data Mining – Course Project (Fall 2026 / S91) – Track S

**Can transparent classifiers flag malignant breast-mass aspirates for priority review?**
A leakage-safe comparison of a majority-class baseline, a CART decision tree and an ordered rule list
on the Breast Cancer Wisconsin (Diagnostic) data. Includes a supporting K-means analysis on development data only.

Team: Gamila Hasan (242127) · Marina Ayman (246635)  ·  Instructor: Dr. Ahmed Ayoub  ·  TA: Eng. Dina Magdy

## Reproduce (about 3 minutes on one CPU)
```bash
python3 -m venv .venv          # Python 3.13 recorded
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/run_all.py                          # regenerates everything in results/
.venv/bin/python tests/check_leakage.py                  # leakage-firewall assertions
PY=.venv/bin/python bash tests/check_reproducibility.sh  # two clean runs must give identical files
```
No download is needed: the data ships inside scikit-learn (`sklearn.datasets.load_breast_cancer`).
The SHA-256 of the loaded arrays is recorded in `results/data_card.json` so a changed copy is detectable.

## Layout
| Path | What it is |
|---|---|
| `src/run_all.py` | Single entry point: data card, locked split, nested CV, threshold, final test, bootstrap, figures, run record |
| `src/rule_list.py` | Ordered rule-list classifier (sequential covering, Lecture 4) written for this project |
| `src/supporting_kmeans.py` | Supporting K-means study (Lectures 10–12), development rows only |
| `tests/check_leakage.py` | Asserts test/development separation and fold-local rule cut points |
| `tests/check_reproducibility.sh` | Clean-run rehearsal; writes `results/output_hashes.sha256.txt` |
| `results/` | Every table and figure used in the report (CSV/TXT/JSON/PNG) |
| `report/` | Technical report and milestone/evidence tracker (.docx) plus `build_docs.py` that fills them from `results/` |

## Frozen protocol
* Positive class = **malignant**. Seed **383** everywhere; second seed **2026** only for the sensitivity re-run.
* Stratified 80/20 split → development (455) / **locked test (114)**. Test indices are in `results/test_indices.txt`.
* On development only: outer **RepeatedStratifiedKFold 5×10 = 50 folds**, identical for all methods.
  Hyperparameters are tuned by an inner stratified 3-fold grid search on **MCC** inside each outer training fold (nested CV).
* Pre-declared selection rule: final method = highest mean development MCC.
* Threshold: chosen on **out-of-fold development scores** to minimise cost with FN : FP = 5 : 1 (a stated assumption),
  ties broken toward 0.5. It is fixed before the test is touched.
* The final model is refit on all development rows and evaluated **once** on the locked test set, with 2,000-resample bootstrap 95% intervals.

## Final configuration (from `results/run_record.json`)
Ordered rule list, `max_rules=5, max_conditions=2, n_cuts=9, min_coverage=5`, threshold 0.50.

## Known limitations
See section 9 of the report. Briefly: the tree and the rule list are not separable on this evidence; the data come from a single
institution and the 1990s; the rule list's coarse scores make threshold tuning ineffective; the dataset is not a screening population.
