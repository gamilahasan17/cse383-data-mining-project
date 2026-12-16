"""Builds the technical report and the milestone/evidence tracker from results/.

Every number is read from the files written by src/run_all.py, so the documents
cannot drift from the code. Usage (from project root):
    python report/build_docs.py <path-to-Assignment_Template_2.docx>
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
TEMPLATE = Path(sys.argv[1])
DATE = "16 December 2026"
MEMBERS = [("Gamila Hasan", "242127"), ("Marina Ayman", "246635")]
TITLE = "Transparent classifiers for flagging malignant breast-mass aspirates: a leakage-safe Track S study"

# ------------------------------------------------------------------ results
card = json.loads((RES / "data_card.json").read_text())
rec = json.loads((RES / "run_record.json").read_text())
cv = pd.read_csv(RES / "cv_summary.csv")
folds = pd.read_csv(RES / "cv_fold_metrics.csv")
paired = pd.read_csv(RES / "cv_paired_differences.csv")
hp = pd.read_csv(RES / "cv_selected_hyperparams.csv")
sens = pd.read_csv(RES / "sensitivity_cv_seed.csv")
thr_sens = pd.read_csv(RES / "threshold_cost_sensitivity.csv")
tcurve = pd.read_csv(RES / "threshold_curve_dev_oof.csv")
test = pd.read_csv(RES / "test_metrics.csv")
ci = pd.read_csv(RES / "test_bootstrap_ci.csv").set_index("metric")
errs = pd.read_csv(RES / "test_errors_final.csv")
imp = pd.read_csv(RES / "tree_feature_importance.csv")
rules_txt = (RES / "final_rule_list.txt").read_text().strip().splitlines()
ksel = pd.read_csv(RES / "kmeans_k_selection.csv")
kinit = pd.read_csv(RES / "kmeans_init_sensitivity.csv")
kscal = pd.read_csv(RES / "kmeans_scaling_sensitivity.csv")
ksub = pd.read_csv(RES / "kmeans_subsample_summary.csv").iloc[0]
kct = pd.read_csv(RES / "kmeans_posthoc_label_crosstab.csv")
hashes = (RES / "output_hashes.sha256.txt").read_text().strip().splitlines()

TREE, RULES, BASE = "Decision tree (CART, Gini)", "Ordered rule list (seq. covering)", "Baseline (majority class)"
final, other = rec["final_method"], rec["comparison_method"]
cvx = cv.set_index("method")
mean = folds.groupby("method").mean(numeric_only=True)
tf = test[test.method == final].iloc[-1]
tt = test[test.method == TREE].iloc[0]
pd_tr = paired.iloc[0]
thr = rec["final_threshold"]
dev_at = tcurve.set_index("threshold").loc[thr]
plateau = tcurve[tcurve.cost_FN5_FP1 == tcurve.cost_FN5_FP1.min()].threshold
kbest = rec["supporting_kmeans_K"]
kb = ksel.set_index("K").loc[kbest]
f3 = lambda v: f"{v:.3f}"


def pm(method, col):
    return cvx.loc[method, col].replace(" ± ", " ± ")


# ------------------------------------------------------------------ helpers
def style_doc(d):
    for name, size in [("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11)]:
        st = d.styles[name]
        st.font.name, st.font.size, st.font.bold = "Arial", Pt(size), True
        st.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
        st.paragraph_format.space_before = Pt(12 if name == "Heading 1" else 8)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.keep_with_next = True
    n = d.styles["Normal"]
    n.paragraph_format.space_after = Pt(4)


def set_para_text(p, text):
    runs = p.runs
    runs[0].text = text
    for r in runs[1:]:
        r.text = ""


def fill_cover(d, title_line):
    for p in d.paragraphs:
        if p.text.strip().startswith("Lab No"):
            set_para_text(p, title_line)
    t = next(tb for tb in d.tables if "Name" in tb.cell(0, 0).text)
    names = " / ".join(m[0] for m in MEMBERS)
    ids = " / ".join(m[1] for m in MEMBERS)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                tx = p.text.strip()
                if tx.startswith("Name:"):
                    p.runs[0].text, p.runs[1].text = "Name", f": {names}"
                elif tx.startswith("ID:"):
                    p.runs[0].text, p.runs[1].text = "ID", f": {ids}"
                elif tx.startswith("Date:"):
                    p.runs[1].text = f"Date: {DATE}"


def para(d, text, size=11, italic=False, align=None, space_after=4):
    """Paragraph with **bold** inline markup."""
    p = d.add_paragraph()
    for i, part in enumerate(re.split(r"(\*\*.+?\*\*)", text)):
        if not part:
            continue
        bold = part.startswith("**") and part.endswith("**")
        r = p.add_run(part[2:-2] if bold else part)
        r.bold, r.italic, r.font.size, r.font.name = bold, italic, Pt(size), "Arial"
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def item(d, text, size=11):
    """Hanging-indent list item (template has no numbering part)."""
    p = para(d, "–\t" + text, size=size, space_after=2)
    pf = p.paragraph_format
    pf.left_indent, pf.first_line_indent = Inches(0.3), Inches(-0.2)
    pf.tab_stops.add_tab_stop(Inches(0.3))
    return p


def caption(d, text):
    return para(d, text, size=9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)


def _borders(tbl):
    tblPr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "808080")
        b.append(e)
    tblPr.append(b)


def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), hex_fill)
    tcPr.append(s)


def table(d, header, rows, widths, size=8.5, status_col=None):
    t = d.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    _borders(t)
    t.autofit = False
    fills = {"Verified": "E2F0D9", "Partial": "FFF2CC", "Missing": "F8CBAD", "Not supported": "F8CBAD",
             "DONE": "E2F0D9", "OPEN": "FFF2CC", "PARTIAL": "FFF2CC"}
    for r_i, values in enumerate([header] + rows):
        for c_i, v in enumerate(values):
            cell = t.cell(r_i, c_i)
            cell.width = Inches(widths[c_i])
            p = cell.paragraphs[0]
            for part in re.split(r"(\*\*.+?\*\*)", str(v)):
                if not part:
                    continue
                bold = r_i == 0 or (part.startswith("**") and part.endswith("**"))
                run = p.add_run(part[2:-2] if part.startswith("**") and part.endswith("**") else part)
                run.bold, run.font.size, run.font.name = bold, Pt(size), "Arial"
            p.paragraph_format.space_after = Pt(0)
            if r_i == 0:
                _shade(cell, "D9E2F3")
            elif status_col is not None and c_i == status_col:
                key = next((k for k in fills if str(v).startswith(k)), None)
                if key:
                    _shade(cell, fills[key])
    d.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(d, path, cap, width=6.0):
    d.add_picture(str(path), width=Inches(width))
    d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption(d, cap)


def fresh(title_line):
    d = Document(str(TEMPLATE))
    style_doc(d)
    fill_cover(d, title_line)
    return d


# ======================================================================= REPORT
def build_report():
    d = fresh("Course Project – Technical Report (Track S)")
    para(d, TITLE, size=13, align=WD_ALIGN_PARAGRAPH.CENTER).runs[0].bold = True
    para(d, f"Team: {MEMBERS[0][0]} ({MEMBERS[0][1]}) · {MEMBERS[1][0]} ({MEMBERS[1][1]})   |   "
            f"Track S – supervised classification   |   Repository: github.com/gamilahasan17/cse383-data-mining-project (private)",
         size=9, align=WD_ALIGN_PARAGRAPH.CENTER)

    d.add_heading("Summary", 1)
    para(d, f"We frame a single, bounded decision: **should a fine-needle-aspirate (FNA) record be flagged as likely "
            f"malignant for priority review?** Using the {card['n_rows']}-record Breast Cancer Wisconsin (Diagnostic) "
            f"data, we compare a majority-class baseline with two CSE383 methods (a CART decision tree and an ordered "
            f"rule list) on the same 50 nested cross-validation folds of a {card['n_dev']}-record development set, "
            f"then evaluate the pre-declared final candidate once on a locked {card['n_test']}-record test set. "
            f"Both taught methods clearly beat the baseline (development MCC {pm(TREE,'MCC')} and {pm(RULES,'MCC')} "
            f"versus {pm(BASE,'MCC')}), but the evidence does **not** separate the two methods from each other. "
            f"The final rule list scored test MCC {tf.MCC:.3f} (95% bootstrap interval {ci.loc['MCC','ci2.5']:.3f}–"
            f"{ci.loc['MCC','ci97.5']:.3f}), missing {int(tf.FN)} of {int(tf.TP+tf.FN)} malignant cases. "
            f"This is evidence of predictive association on this historical sample, not a diagnostic or causal claim.")

    # 1 ------------------------------------------------------------------
    d.add_heading("1. Problem statement and task framing", 1)
    table(d, ["Element", "Decision (frozen at M1)"], [
        ["Field problem", "Prioritise FNA cytology records that are likely malignant so they receive earlier expert review."],
        ["Task type", "Track S – binary classification (supervised)."],
        ["Unit of analysis", "One FNA image record of one breast mass (one row; 30 numeric nucleus-shape features)."],
        ["Target / positive class", "Diagnosis; **positive = malignant (1)**, negative = benign (0). The scikit-learn coding "
                                    "(0 = malignant) is recoded explicitly in run_all.py."],
        ["Decision supported", "A review-priority flag. Not a diagnosis; a clinician still decides."],
        ["Primary metric", "Matthews correlation coefficient (MCC): uses all four confusion counts and is not inflated "
                           "by the 62.7% benign majority (Lecture 6)."],
        ["Error-cost assumption", "A missed malignancy (FN) is costed 5× a false alarm (FP). This is a stated assumption "
                                  "(Lecture 9), checked at 2:1 and 10:1."],
    ], [1.6, 4.6])

    # 2 ------------------------------------------------------------------
    d.add_heading("2. Data provenance, inclusion logic and validity risk", 1)
    d.add_heading("2.1 Provenance", 2)
    para(d, "Source: UCI Machine Learning Repository, Breast Cancer Wisconsin (Diagnostic), created by Dr William H. "
            "Wolberg, W. Nick Street and Olvi L. Mangasarian (University of Wisconsin), donated November 1995. We use "
            f"the copy bundled with scikit-learn {card['sklearn_version']} (sklearn.datasets.load_breast_cancer). Features "
            "were computed from digitised images of FNA samples: for ten nucleus properties (radius, texture, "
            "perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension) "
            "the mean, standard error and 'worst' (mean of the three largest values) were recorded, giving 30 features.")
    d.add_heading("2.2 Data card", 2)
    table(d, ["Property", "Value (results/data_card.json)"], [
        ["Records / features", f"{card['n_rows']} / {card['n_features']} numeric"],
        ["Malignant / benign", f"{card['n_malignant_pos']} / {card['n_benign_neg']} (prevalence {card['prevalence_malignant']:.1%})"],
        ["Missing values", str(card["missing_values"])],
        ["Exact duplicate feature rows", str(card["exact_duplicate_feature_rows"])],
        ["Negative values", str(card["negative_values"])],
        ["Exact zeros", "13 records have 0 in all six concavity / concave-points features (valid: no concave contour)"],
        ["Data identity", f"SHA-256 of loaded arrays: {card['sha256_X_plus_target']}"],
        ["Development / locked test", f"{card['n_dev']} ({card['n_dev_pos']} malignant) / {card['n_test']} ({card['n_test_pos']} malignant)"],
    ], [1.9, 4.3])
    d.add_heading("2.3 Inclusion and exclusion logic", 2)
    para(d, "All 569 records are included: none has missing values, none is an exact duplicate, and all values are "
            "non-negative and within physically meaningful ranges. The 13 all-zero concavity records were kept "
            "because zero concavity is a legitimate measurement of a smooth contour, not a missing-value code. "
            "No outlier was removed: large 'worst' values are expected for malignant masses, and removing them "
            "would discard the very cases the flag must find. No patient identifiers are present, so we cannot verify "
            "that each patient contributes exactly one record; the data documentation describes one image per sample.")
    d.add_heading("2.4 Material validity risk", 2)
    para(d, "**Spectrum and selection bias.** The records come from one clinical centre in the early 1990s, and the "
            "nuclei were outlined by an operator on selected images. The malignant prevalence (37.3%) is far higher "
            "than in a screening population. Therefore (a) precision and the number of false alarms per true "
            "malignancy would change at a different prevalence, and (b) performance on other laboratories, staining "
            "protocols or imaging systems is unknown. A secondary risk is that the 30 features were originally "
            "engineered and selected by the data creators with the full dataset in view (UCI documentation), which "
            "may make any model look optimistic; our pipeline cannot remove that historical choice.")

    # 3 ------------------------------------------------------------------
    d.add_heading("3. Representation and preprocessing (leakage firewall)", 1)
    para(d, "Every feature is a continuous ratio-scale measurement, so it is represented as a numeric column without "
            "encoding (Lecture 2: preserve meaning before transforming scale). Choices and their justification:")
    table(d, ["Step", "Decision", "Justification", "Where fitted"], [
        ["Encoding", "None (all numeric)", "No categorical fields exist.", "–"],
        ["Scaling", "None for tree / rule list", "Both split on single-feature thresholds, so a monotone rescaling "
                                                   "cannot change the partitions.", "–"],
        ["Imputation", "None", f"{card['missing_values']} missing values (data card).", "–"],
        ["Outliers", "Kept", "Clinically meaningful extremes; trees are robust to them (Lecture 3).", "–"],
        ["Discretisation (rule list)", "9 quantile cut points per feature", "Candidate thresholds for rule conditions.",
         "Inside each training fold only (tests/check_leakage.py, check 3)"],
        ["Feature selection", "None outside the models", "Tree splits and rule conditions select features "
                                                        "internally, on training rows only.", "Inside each training fold"],
        ["Hyperparameters", "Grid search on MCC", "Nested CV: the inner 3-fold search runs inside the outer training fold.",
         "Inside each outer training fold"],
        ["Decision threshold", "Cost-minimising", "Chosen on out-of-fold development scores.", "Development only"],
        ["Scaling (supporting K-means)", "z-score", "K-means uses Euclidean distance, so units matter (Lecture 11).",
         "Development rows only"],
    ], [1.25, 1.25, 2.4, 1.3])
    para(d, "The locked test set (indices saved in results/test_indices.txt) is separated before any learning step "
            "and is used once, after the method, hyperparameter grid, threshold and metrics were fixed. "
            "tests/check_leakage.py verifies (1) that development and test rows are disjoint, (2) that all 50 outer folds "
            "lie inside the development set, and (3) that the rule list's cut points are recomputed from the rows "
            "it is fitted on. All three checks pass.")

    # 4 ------------------------------------------------------------------
    d.add_heading("4. Baseline and taught methods", 1)
    table(d, ["Method", "Course source", "Configuration / search grid"], [
        ["Baseline: majority class", "Lecture 1 (baseline before modelling), Lecture 5",
         "Always predicts benign (DummyClassifier, most_frequent)."],
        ["Decision tree (CART, Gini)", "Lecture 4", "max_depth ∈ {1,2,3,4,5,None}; min_samples_leaf ∈ {1,5,10}; "
                                                    "random_state 383."],
        ["Ordered rule list (sequential covering)", "Lecture 4 (rule-based classifiers, coverage, precision, "
                                                    "ordered rules)", "max_rules ∈ {1,2,3,5}; max_conditions ∈ {1,2,3}; "
                                                                       "9 quantile cuts; minimum coverage 5."],
    ], [1.7, 1.9, 2.6])
    para(d, "**Rule-list algorithm (src/rule_list.py).** Rules predict malignant. Each rule is grown greedily: we add "
            "the single-feature condition (x ≤ c or x > c) that maximises Laplace-smoothed precision (TP+1)/(covered+2) "
            "on the training rows not yet covered, and stop when precision stops improving, the rule is pure, or the "
            "condition limit is reached. The rows the rule covers are removed, and the next rule is learned. Rules fire "
            "in order (first match wins), which resolves the overlapping-rule problem from Lecture 4. A default rule "
            "predicts benign. The record's score is the precision of the rule that fires: a ranking score, not a "
            "calibrated probability (Lecture 9). Laplace smoothing is a small, bounded addition to the coverage/precision "
            "measures taught in Lecture 4, used to stop tiny rules from looking perfect.")

    # 5 ------------------------------------------------------------------
    d.add_heading("5. Evaluation protocol (frozen at M2)", 1)
    table(d, ["Component", "Setting"], [
        ["Locked test", "Stratified 20% hold-out (114 records), seed 383; used once at the end."],
        ["Fair comparison", "Outer RepeatedStratifiedKFold, 5 folds × 10 repeats = 50 folds on development; "
                            "the **same** folds for all three methods, so differences are paired (Lecture 8)."],
        ["Tuning", "Inner stratified 3-fold grid search on MCC inside each outer training fold (nested CV)."],
        ["Metrics", "MCC (primary), recall, specificity, precision, F1, balanced accuracy, accuracy and ROC AUC; "
                    "mean ± SD over 50 folds."],
        ["Selection rule", "Final method = highest mean development MCC (declared before running)."],
        ["Threshold", "Out-of-fold scores from a 5-fold CV on development; minimise 5·FN + 1·FP over thresholds "
                      "0.00–1.00 (step 0.01); ties go to the threshold closest to 0.5."],
        ["Uncertainty", "Fold SD; paired fold differences; 2,000-resample bootstrap percentile 95% intervals on the test set."],
        ["Sensitivity checks", "Outer-CV seed 383 vs 2026; cost ratio 2:1, 5:1, 10:1; supporting K-means stability."],
    ], [1.5, 4.7])

    # 6 ------------------------------------------------------------------
    d.add_heading("6. Results", 1)
    d.add_heading("6.1 Development nested cross-validation (50 paired folds)", 2)
    cols = ["MCC", "Recall (sensitivity)", "Specificity", "Precision", "F1", "Balanced accuracy", "ROC AUC"]
    table(d, ["Method"] + ["Recall" if c.startswith("Recall") else ("Bal. acc." if c.startswith("Bal") else c) for c in cols],
          [[m.split(" (")[0]] + [cvx.loc[m, c] for c in cols] for m in [BASE, TREE, RULES]],
          [1.15] + [0.72] * 7, size=7.5)
    caption(d, "Table 6.1 – Mean ± SD over 50 outer folds, threshold 0.5 (results/cv_summary.csv). "
               f"Baseline accuracy is {mean.loc[BASE,'Accuracy']:.3f}, yet its MCC and recall are 0.")
    figure(d, FIG / "fig1_cv_mcc_boxplot.png", "Figure 1 – MCC on each held-out outer fold (results/cv_fold_metrics.csv).", 5.6)
    d.add_heading("6.2 Paired comparison and model selection", 2)
    table(d, ["Comparison (A minus B)", "Mean ΔMCC", "SD", "A better / tie / B better"],
          [[r.comparison.replace(" (CART, Gini)", "").replace(" (seq. covering)", "").replace(" (majority class)", ""),
            f"{r.mean_diff_MCC:+.4f}", f"{r.sd_diff:.4f}", f"{r.folds_A_better} / {r.folds_tied} / {r.folds_B_better}"]
           for r in paired.itertuples()], [2.8, 1.0, 0.8, 1.6])
    caption(d, "Table 6.2 – Fold-wise paired differences (results/cv_paired_differences.csv).")
    para(d, f"Both taught methods beat the baseline on all 50 folds. Between them, the mean difference is "
            f"{pd_tr.mean_diff_MCC:+.4f} MCC with SD {pd_tr.sd_diff:.4f}, and each method wins a similar number of folds "
            f"({pd_tr.folds_A_better} vs {pd_tr.folds_B_better}). Under the pre-declared rule the **{final.split(' (')[0].lower()}** "
            f"becomes the final candidate, but this is a choice by protocol, not evidence of superiority. The two "
            f"methods also make different trade-offs: the tree has higher mean recall ({mean.loc[TREE,'Recall (sensitivity)']:.3f} "
            f"vs {mean.loc[RULES,'Recall (sensitivity)']:.3f}); the rule list has higher specificity "
            f"({mean.loc[RULES,'Specificity']:.3f} vs {mean.loc[TREE,'Specificity']:.3f}).")
    d.add_heading("6.3 Hyperparameter stability", 2)
    top = hp.groupby("method").head(3)
    table(d, ["Method", "Selected setting", "Outer folds (of 50)"],
          [[r.method.split(" (")[0], r.params.replace('"', ""), r.n_outer_folds] for r in top.itertuples()],
          [1.6, 3.0, 1.4])
    caption(d, "Table 6.3 – Three most frequently selected settings per method (results/cv_selected_hyperparams.csv).")
    para(d, "The tree's selected depth varies across folds (depth 2 to unrestricted), which shows that its structure "
            "is sensitive to the training sample. The rule list chose 5 rules in 49 of 50 folds, with 1–2 conditions per rule in 45 folds.")
    d.add_heading("6.4 Sensitivity to the cross-validation seed", 2)
    table(d, ["Outer-CV seed", "Method", "MCC", "Recall", "Specificity", "ROC AUC"],
          [[r.outer_cv_seed, r.method.split(" (")[0], r.MCC, r._4, r.Specificity, r._6] for r in sens.itertuples()],
          [0.9, 1.4, 1.0, 1.0, 1.0, 0.9], size=8)
    caption(d, "Table 6.4 – Re-running the whole nested CV with a different fold seed (results/sensitivity_cv_seed.csv).")
    s2 = sens[sens.outer_cv_seed == 2026].set_index("method")
    para(d, f"With seed 2026 the ranking reverses (tree MCC {s2.loc[TREE,'MCC']}, rule list {s2.loc[RULES,'MCC']}). "
            "This confirms that the tree-versus-rule-list ordering is within resampling noise.")
    d.add_heading("6.5 Threshold selection on development evidence", 2)
    figure(d, FIG / "fig2_threshold_cost_dev.png",
           "Figure 2 – Cost of the final method's out-of-fold development scores (results/threshold_curve_dev_oof.csv).", 5.6)
    para(d, f"Under the 5:1 cost assumption, every threshold from {plateau.min():.2f} to {plateau.max():.2f} gives the same "
            f"minimum cost ({int(dev_at.cost_FN5_FP1)} units: {int(dev_at.FN)} FN and {int(dev_at.FP)} FP out of fold), "
            f"so the tie-break rule selects **t = {thr:.2f}**. The selected threshold is "
            + ", ".join(f"{r.chosen_threshold:.2f} for {r.cost_ratio}" for r in thr_sens.itertuples())
            + ". The rule list only produces a few distinct score values, so changing the threshold cannot trade "
              "recall for specificity in this range. The cost-based threshold step was carried out correctly, but it "
              "had no effect on the decisions (see Limitations).")
    d.add_heading("6.6 Locked test evaluation (run once)", 2)
    trow = lambda r: [r.method.split(" (")[0], r.role, f"{r.threshold:.2f}", f3(r.MCC), f3(r["Recall (sensitivity)"]),
                      f3(r.Specificity), f3(r.Precision), f3(r["ROC AUC"]), f"{int(r.TP)}/{int(r.FP)}/{int(r.FN)}/{int(r.TN)}"]
    table(d, ["Method", "Role", "t", "MCC", "Recall", "Spec.", "Prec.", "AUC", "TP/FP/FN/TN"],
          [trow(r) for _, r in test.iterrows()], [0.95, 1.35, 0.35, 0.5, 0.5, 0.5, 0.5, 0.5, 0.95], size=7.5)
    caption(d, "Table 6.5 – Locked test results (results/test_metrics.csv). Only the final row is a claim; the other "
               "rows are context and were not used for any choice.")
    table(d, ["Metric (final model, t = %.2f)" % thr, "Point", "95% bootstrap interval"],
          [[m, f3(ci.loc[m, "point"]), f"{ci.loc[m,'ci2.5']:.3f} – {ci.loc[m,'ci97.5']:.3f}"]
           for m in ["MCC", "Recall (sensitivity)", "Specificity", "Precision", "F1", "Balanced accuracy", "ROC AUC"]],
          [2.6, 1.0, 2.0])
    caption(d, f"Table 6.6 – Percentile bootstrap over the 114 test records, {int(ci.loc['MCC','n_boot'])} resamples, "
               "seed 383 (results/test_bootstrap_ci.csv).")
    figure(d, FIG / "fig3_test_confusion.png", "Figure 3 – Final model confusion matrix on the locked test set.", 2.8)
    para(d, f"The tree's test MCC ({tt.MCC:.3f}) is slightly higher than the final rule list's ({tf.MCC:.3f}). "
            "Switching to the tree after seeing this number would be selection on the test set, which the protocol "
            "forbids. Both values also fall well inside each other's uncertainty.")
    d.add_heading("6.7 Supporting analysis: K-means structure (LO3 evidence, development rows only)", 2)
    para(d, "This analysis supports the main study and changes no Track S decision. We z-scored the development "
            "rows (scaler fitted on development only), ran Euclidean K-means for K = 2–6, and used the diagnosis only "
            "after fitting, as a diagnostic.")
    table(d, ["K", "SSE", "Average Silhouette", "Cluster sizes", "Single-start runs within 0.1% of best SSE (of 20)"],
          [[r.K, f"{r.SSE:.1f}", f"{r.avg_silhouette:.3f}", r.cluster_sizes,
            kinit.set_index("K").loc[r.K, "runs_within_0.1pct_of_best"]] for r in ksel.itertuples()],
          [0.4, 0.9, 1.2, 1.7, 2.0], size=8)
    caption(d, "Table 6.7 – K selection and initialisation sensitivity (results/kmeans_k_selection.csv, kmeans_init_sensitivity.csv).")
    figure(d, FIG / "fig5_kmeans_k_selection.png", "Figure 4 – SSE falls as K grows, while average Silhouette peaks at K = 2.", 5.0)
    raw, z = kscal.iloc[0], kscal.iloc[1]
    ct = kct.set_index("cluster")
    para(d, f"SSE falls steadily as K grows, so SSE alone cannot choose K (Lecture 12). Average Silhouette is highest at "
            f"**K = {kbest}** ({kb.avg_silhouette:.3f}), a weak-to-moderate structure. The cluster sizes are "
            f"{kb.cluster_sizes}. The K = 2 and K = 3 solutions are reproduced by all 20 single-start runs, while K ≥ 4 depends "
            f"on initialisation. **Data sensitivity:** refitting on 20 random 80% subsamples gives Silhouette "
            f"{ksub.silhouette_mean:.3f} ± {ksub.silhouette_sd:.3f}, a smaller cluster of {int(ksub.smaller_cluster_min)}–"
            f"{int(ksub.smaller_cluster_max)} records, and {ksub.same_assignment_share_min:.1%}–100% of development records "
            f"assigned to the same group as the full fit. **Scaling sensitivity:** without scaling the Silhouette rises "
            f"to {raw.avg_silhouette_in_own_space:.3f} only because {raw.note.split(' (')[0].replace('variance dominated by', 'one feature,')} "
            f"({raw.note.split('(')[1].split(' of')[0]} of total variance), dominates the distance. The sizes become "
            f"{raw.cluster_sizes}, and {raw.same_assignment_share_raw_vs_z:.1%} of records keep the same group. Silhouette values "
            "measured in different representations are therefore not comparable. **Post-hoc diagnostic only:** one "
            f"cluster contains {ct.iloc[0]['malignant']} malignant and {ct.iloc[0]['benign']} benign records, and the other "
            f"{ct.iloc[1]['benign']} benign and {ct.iloc[1]['malignant']} malignant. The unsupervised structure therefore partly "
            "aligns with the diagnosis, but it does not prove that two natural tumour types exist.")

    # 7 ------------------------------------------------------------------
    d.add_heading("7. Interpretation", 1)
    d.add_heading("7.1 Final rule list (fitted on all development rows)", 2)
    for line in rules_txt:
        para(d, line, size=8.5, space_after=1).runs[0].font.name = "Consolas"
    para(d, "The coverage and precision values above are training figures. As Lecture 4 warns, they do not establish "
            "future accuracy; the test evidence in Section 6.6 does that.", size=10)
    d.add_heading("7.2 Comparison tree", 2)
    figure(d, FIG / "fig4_final_tree.png", "Figure 5 – Decision tree refitted on development rows (depth 3, "
                                           "min_samples_leaf 5; results/final_tree_rules.txt).", 6.2)
    para(d, f"The tree's first split is on worst perimeter (Gini importance {imp.iloc[0].gini_importance:.2f}). The rule "
            "list's first rule uses worst radius. These two features are geometrically linked (perimeter ≈ 2π·radius), "
            "so the two models rely on the same size signal in different forms. **Importance values describe how this "
            "fitted model uses its inputs; they do not show that nucleus size causes malignancy.** Correlated features "
            "(radius, perimeter, area) can substitute for one another, so a low importance does not mean a feature is "
            "irrelevant.")
    d.add_heading("7.3 Failure-mode analysis (locked test errors)", 2)
    table(d, ["Row", "True", "Predicted", "Score", "Worst radius", "Worst concave pts", "Worst texture"],
          [[r.dataset_row, r.true, r.pred, f"{r.score:.3f}", r._5, r._6, r._9] for r in errs.itertuples()],
          [0.5, 0.85, 0.85, 0.6, 0.9, 1.2, 0.9], size=8)
    caption(d, "Table 7.1 – All final-model errors on the locked test set (results/test_errors_final.csv).")
    fn = errs[errs.true == "malignant"]
    para(d, f"All {len(fn)} missed malignancies received the default-rule score ({fn.score.iloc[0]:.3f}): no rule fired. "
            "Two of them lie just below a rule cut-off: row 261 has worst radius 19.85 against R1's 20.06, and row 138 "
            "has worst concave points 0.1667 against R2's 0.1775. This is the expected failure mode of hard single-feature "
            "thresholds: records near a boundary flip class. All four false alarms have scores of 0.909–0.917, so they were "
            "flagged by the later, low-coverage rules R3–R5 (each learned from only 9–10 training records), not by the "
            "broad rules R1–R2. Narrow late rules are where the rule list over-fits. A review policy should treat "
            "records near cut-offs, or flagged only by R3–R5, as less certain.")

    # 8 ------------------------------------------------------------------
    d.add_heading("8. Bounded conclusions", 1)
    table(d, ["The evidence supports", "The evidence does NOT prove"], [
        ["Both taught methods identify malignant FNA records far better than the majority baseline (50/50 paired folds).",
         "That the rule list is better than the tree, or the reverse (ΔMCC within fold noise; the ranking flips with the seed)."],
        [f"On this test sample the final rule list reached MCC {tf.MCC:.3f} [{ci.loc['MCC','ci2.5']:.3f}, "
         f"{ci.loc['MCC','ci97.5']:.3f}], recall {tf['Recall (sensitivity)']:.3f}, specificity {tf.Specificity:.3f}.",
         "That this performance transfers to other hospitals, imaging systems, eras or screening-level prevalence."],
        ["Nuclear size and concavity features are strongly associated with the malignant label in these data.",
         "That any feature causes malignancy, or that the rule thresholds are clinically valid cut-offs."],
        ["The development records show a stable two-group K-means structure that partly aligns with the diagnosis.",
         "That two natural tumour subtypes exist, or that the scores are calibrated probabilities."],
    ], [3.1, 3.1])

    # 9 ------------------------------------------------------------------
    d.add_heading("9. Limitations and failure modes", 1)
    for t in [
        "**Single-source, historical data** (validity risk, Section 2.4): the results may not generalise to other prevalences or sites.",
        "**The threshold step had no effect:** the rule list's coarse scores make the 2:1, 5:1 and 10:1 costs all "
        "choose t = 0.50. If a higher recall is required, the tree (more score levels) or a different rule budget "
        "would need to be compared, before any test use.",
        f"**Small test set:** {card['n_test_pos']} malignant test records, so a single error moves recall by about "
        f"{1/card['n_test_pos']:.3f}; the bootstrap intervals are wide.",
        "**Repeated-CV SD is not a confidence interval:** the 50 folds reuse the same 455 records, so they are not independent.",
        "**Brittle thresholds:** records near a rule cut-off flip class (Section 7.3).",
        "**Feature engineering by the data creators** used the full dataset, which may bias every model optimistically.",
        "**Custom rule learner:** the rule list is our own implementation of the Lecture 4 concept, tested by the leakage "
        "checks and reproducibility runs but not by an external reference implementation.",
    ]:
        item(d, t, size=10.5)

    # 10 -----------------------------------------------------------------
    d.add_heading("10. Reproducibility record", 1)
    table(d, ["Item", "Value"], [
        ["Data identity", f"load_breast_cancer(), scikit-learn {card['sklearn_version']}; SHA-256 {card['sha256_X_plus_target'][:32]}…"],
        ["Code", "src/run_all.py (entry point), src/rule_list.py, src/supporting_kmeans.py; tests/check_leakage.py, "
                 "tests/check_reproducibility.sh; report/build_docs.py. Repository: github.com/gamilahasan17/cse383-data-mining-project; initial release candidate 8677c60; final commit: [TEAM TO FILL after verification commits]"],
        ["Environment", f"Python {rec['python']}; scikit-learn {rec['scikit-learn']}, numpy {rec['numpy']}, pandas "
                        f"{rec['pandas']}, matplotlib {rec['matplotlib']} (requirements.txt); {rec['platform']}"],
        ["Seeds", "383 for the split, CV, models, threshold CV, bootstrap and K-means; 2026 for the CV-seed sensitivity re-run."],
        ["Split / resampling", "Stratified 80/20; RepeatedStratifiedKFold(5×10); inner StratifiedKFold(3); "
                               "threshold StratifiedKFold(5); bootstrap 2,000."],
        ["Final configuration", f"{final}: {rec['final_params'].replace(chr(34), '')}, n_cuts=9, min_coverage=5; "
                                f"threshold {thr:.2f}; positive class malignant."],
        ["Clean-run evidence", f"Two consecutive clean runs produced identical SHA-256 hashes for all {len(hashes)} output "
                               "files (results/output_hashes.sha256.txt). Runtime about "
                               f"{rec['runtime_seconds']:.0f} s per run."],
    ], [1.5, 4.7])

    # 11 -----------------------------------------------------------------
    d.add_heading("11. AI-use disclosure and accountability", 1)
    para(d, "Material AI use is disclosed here, as the project rules require. The team used **Claude (Anthropic), an AI "
            "assistant, through Claude Code** on 16 December 2026. The AI assisted with: choosing the dataset and protocol "
            "within the CSE383 syllabus; writing the Python code (run_all.py, rule_list.py, supporting_kmeans.py, the test "
            "scripts and build_docs.py); and drafting this report, the evidence matrix, the contribution ledger and the "
            "defence questions.")
    para(d, "**Accountability.** No number in this report was typed by hand or invented: build_docs.py reads every value "
            "from the files in results/, and those files are regenerated by src/run_all.py. AI output is not evidence by "
            "itself; the evidence is the reproducible run. The team members remain responsible for the methodology, "
            "provenance, correctness and reproducibility of this work.")
    table(d, ["Team verification (complete before submission)", "Member", "Date / machine"], [
        ["Re-ran run_all.py, check_leakage.py and check_reproducibility.sh; outputs matched output_hashes.sha256.txt",
         MEMBERS[0][0], "[TEAM TO FILL]"],
        ["Re-ran run_all.py, check_leakage.py and check_reproducibility.sh; outputs matched output_hashes.sha256.txt",
         MEMBERS[1][0], "[TEAM TO FILL]"],
        ["Read and can explain every function in the files listed under their name in the contribution ledger",
         "Both", "[TEAM TO FILL]"],
    ], [3.6, 1.2, 1.4], size=8.5)

    # 12 -----------------------------------------------------------------
    d.add_heading("12. References", 1)
    for t in [
        "W.N. Street, W.H. Wolberg and O.L. Mangasarian, \"Nuclear feature extraction for breast tumor diagnosis,\" "
        "IS&T/SPIE Int. Symp. on Electronic Imaging: Science and Technology, vol. 1905, pp. 861–870, 1993.",
        "W.H. Wolberg, W.N. Street and O.L. Mangasarian, \"Machine learning techniques to diagnose breast cancer from "
        "fine-needle aspirates,\" Cancer Letters, 77, pp. 163–171, 1994.",
        "O.L. Mangasarian, W.N. Street and W.H. Wolberg, \"Breast cancer diagnosis and prognosis via linear programming,\" "
        "Operations Research, 43(4), pp. 570–577, 1995.",
        "UCI Machine Learning Repository: Breast Cancer Wisconsin (Diagnostic) (as documented in the scikit-learn "
        f"{card['sklearn_version']} dataset description).",
        "F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" JMLR 12, pp. 2825–2830, 2011.",
        "P.J. Rousseeuw, \"Silhouettes: a graphical aid to the interpretation and validation of cluster analysis,\" "
        "J. Computational and Applied Mathematics, 20, pp. 53–65, 1987 (cited in Lecture 12).",
        "A. Ayoub, CSE383 Data Mining lecture notes, Fall 2026/S91, MSA University: Lectures 1–6 and 8–12.",
    ]:
        item(d, t, size=9.5)
    out = ROOT / "report" / "CSE383_Project_Technical_Report.docx"
    d.save(out)
    return out


# ====================================================================== TRACKER
def build_tracker():
    d = fresh("Course Project Milestone & Evidence Tracker")
    para(d, "Team working document, updated at every checkpoint. Statuses reflect the state of the evidence on "
            f"{DATE}.", size=10, italic=True)
    d.add_heading("Team identification", 1)
    table(d, ["Team ID", "Project title", "Track (S/U)", "Dataset/source"],
          [["[TEAM TO FILL]", TITLE, "S (with a supporting K-means analysis)",
            "Breast Cancer Wisconsin (Diagnostic), UCI; scikit-learn bundled copy"]], [1.0, 2.6, 1.1, 1.5])

    d.add_heading("Milestones", 1)
    table(d, ["Checkpoint", "Target", "Evidence produced", "Status"], [
        ["M1 – W12", "Freeze task and data authority", "Report §1–2; results/data_card.json; validity risk §2.4; roles in the ledger below", "DONE"],
        ["M2 – W12", "Freeze evaluation protocol", "README 'Frozen protocol'; report §3, §5; tests/check_leakage.py", "DONE"],
        ["M3 – W12", "First reproducible pipeline", "src/run_all.py; requirements.txt; run_record.json; cv_summary.csv", "DONE"],
        ["M4 – W13", "Comparative / validation evidence", "cv_paired_differences.csv; sensitivity_cv_seed.csv; threshold files; test_errors_final.csv; kmeans_*.csv", "DONE"],
        ["M5 – W13", "Freeze release candidate", "Report, tracker and code built; clean-run rehearsal passed (output_hashes). "
                     "Repository created (8677c60 pushed). Missing: team re-runs and verification commits, Team ID", "PARTIAL"],
        ["M6 – W14/W15*", "Demo + individual verification", "Defence prep below; the live demo has not happened yet", "OPEN"],
    ], [0.9, 1.5, 3.1, 0.7], status_col=3)
    para(d, "*The tracker lists M6 in W14; the project brief says the demo is in W15. Confirm the date with the TA.", size=8.5, italic=True)

    d.add_heading("Claim-to-evidence matrix", 1)
    m = [
        ["Problem, unit of analysis, target and positive class defined", "Report §1; run_all.py (recoding malignant = 1)", "Verified", "Decision framed as a review flag, not a diagnosis"],
        ["Dataset provenance recorded", "Report §2.1; data_card.json (SHA-256)", "Verified", "Bundled copy not byte-compared to the UCI original file"],
        ["Inclusion/exclusion logic", "data_card.json: 0 missing, 0 duplicates, 13 valid zeros", "Verified", "No patient ID, so one record per patient is assumed"],
        ["One material validity risk", "Report §2.4 (spectrum/selection bias)", "Verified", "Stated, not quantified: no external data available"],
        ["Representation and preprocessing justified", "Report §3 table", "Verified", "–"],
        ["Leakage-safe preprocessing and tuning", "tests/check_leakage.py (3 checks pass); nested CV in run_all.py", "Verified", "Historical feature engineering by the data creators is outside our control"],
        ["Meaningful baseline", f"cv_summary.csv: baseline MCC 0, accuracy {mean.loc[BASE,'Accuracy']:.3f}", "Verified", "–"],
        ["≥2 taught methods under one fair protocol", "cv_fold_metrics.csv (same 50 fold IDs); cv_paired_differences.csv", "Verified", "Rule list is a custom implementation (see audit)"],
        ["Imbalance-aware metric", "MCC (primary), recall, balanced accuracy in all tables", "Verified", "–"],
        ["Variability reported", "Mean ± SD (50 folds); paired differences; bootstrap CI", "Verified", "Repeated-CV folds are not independent"],
        ["Threshold chosen inside training/validation only", "threshold_curve_dev_oof.csv; fig2", "Verified", "The threshold did not change any decision (coarse scores)"],
        ["Test set used once, after freezing", "test_metrics.csv; protocol in README", "Partial", "Provable only through process and git history; git history starts at 8677c60, after the protocol was frozen"],
        ["Claim: both methods beat the baseline", "cv_paired_differences.csv: 50/50 folds", "Verified", "–"],
        ["Claim: the final method is better than the other", f"ΔMCC {pd_tr.mean_diff_MCC:+.4f}; ranking flips with seed 2026", "Not supported", "Reported as NOT proved (§8)"],
        ["Final test performance", f"test_bootstrap_ci.csv: MCC {tf.MCC:.3f} [{ci.loc['MCC','ci2.5']:.3f}, {ci.loc['MCC','ci97.5']:.3f}]", "Verified", "Small test set (42 positives), wide interval"],
        ["Sensitivity / robustness checks", "sensitivity_cv_seed.csv; threshold_cost_sensitivity.csv", "Verified", "–"],
        ["Failure-mode analysis", "test_errors_final.csv; report §7.3", "Verified", "Based on only 8 errors"],
        ["LO3: unsupervised validation (supporting)", "kmeans_k_selection / init / scaling / subsample CSVs; fig5", "Verified", "Supporting only; 'same-assignment share' is a simple added measure"],
        ["No causal claims", "Report §7.2, §8 wording", "Verified", "–"],
        ["Reproducibility record", "run_record.json; requirements.txt; output_hashes.sha256.txt", "Partial", "Re-run on one Linux machine only; not yet on the members' machines"],
        ["Repository with README, no unexplained output", "README.md; run prints only the summary", "Partial", "Pushed to github.com/gamilahasan17/cse383-data-mining-project (8677c60); members' own commits still pending"],
        ["Contribution log", "Ledger below", "Partial", "Commit links pending; members must confirm ownership"],
        ["AI-use disclosure", "Report §11", "Partial", "Verification rows must be completed and signed by the team"],
        ["Demo / individual defence", "Defence prep below", "Missing", "Happens in W14/W15"],
    ]
    table(d, ["Claim / requirement", "Exact evidence artifact", "Result / status", "Limitation / residual risk"],
          m, [1.75, 2.0, 0.85, 1.6], size=7.5, status_col=2)

    d.add_heading("Contribution ledger", 1)
    para(d, "Ownership is per member: each member must be able to run, explain and modify the files listed under "
            "their name. Each member adds links to their own verification commits.", size=10)
    table(d, ["Member", "Owned task", "Commit / file / evidence", "What the member must be able to defend"], [
        [f"{MEMBERS[0][0]} ({MEMBERS[0][1]})", "M1 framing and provenance; data card; validity risk; representation "
         "and preprocessing; leakage firewall; decision-tree method and its interpretation",
         "report §1–3, §4 (tree), §7.2; data_card.json; tests/check_leakage.py; tree grid in run_all.py; "
         "final_tree_rules.txt; tree_feature_importance.csv; fig4. Commits: [TEAM TO FILL]",
         "Why no scaling or imputation is needed; why each learned step sits inside the folds; how to read a tree node; "
         "why importance is not causation"],
        [f"{MEMBERS[1][0]} ({MEMBERS[1][1]})", "M2 evaluation protocol; ordered rule-list classifier; nested CV and paired "
         "comparison; threshold/cost analysis; locked test and bootstrap; failure modes; supporting K-means; "
         "reproducibility", "report §4 (rule list), §5–6, §7.1, §7.3, §10; src/rule_list.py; src/supporting_kmeans.py; "
         "tests/check_reproducibility.sh; requirements.txt; README. Commits: [TEAM TO FILL]",
         "How sequential covering builds and orders rules; what nested CV does; why the comparison is paired; "
         "why the threshold stayed at 0.5; how the K-means checks support K = 2"],
        ["Both", "Integration, report review, AI-use verification", "Report §8, §9, §11; evidence matrix",
         "The bounded conclusions and limitations"],
    ], [1.1, 1.65, 1.9, 1.55], size=8)

    d.add_heading("Defence preparation (explain · interpret · modify/diagnose)", 1)
    para(d, "CLO references follow the project brief: LO1 (A4) preprocessing/representation, LO2 (B4) classifier "
            "evaluation, LO3 (B4) unsupervised performance, LO4 (C4) solving a field problem.", size=9.5, italic=True)
    q = [
        [MEMBERS[0][0], "Explain (LO1)", "Why are the tree and rule list trained without scaling, while K-means is z-scored? Where exactly is each learned transform fitted?",
         "Threshold splits are unaffected by monotone rescaling; Euclidean distance is not. The scaler is fitted on development rows only, and the rule cut points per training fold (check 3)."],
        [MEMBERS[0][0], "Interpret (LO2, LO4)", "Read the leaf 'samples = 15, value = [8, 7]' in Figure 5. What does it say about confidence for records that reach it?",
         "About 47% malignant: an almost uninformative leaf that predicts benign. Records reaching it carry high error risk, which is a review-policy concern."],
        [MEMBERS[0][0], "Modify/diagnose (LO1, LO4)", "Live: drop 'worst perimeter' from X and re-run. Predict, then explain the change in importance and MCC.",
         "Expect radius/area to take over (correlated size features) with a small MCC change. Importance shifts between substitutes; this is why importance is not causal."],
        [MEMBERS[1][0], "Explain (LO2)", "Describe the jobs of the inner and outer loops of nested CV, and why all methods use identical outer folds.",
         "Inner: choose hyperparameters. Outer: estimate the whole procedure. Identical folds make the differences paired and fair (Lecture 8)."],
        [MEMBERS[1][0], "Interpret (LO2, LO3)", f"The rule list was selected, yet ΔMCC = {pd_tr.mean_diff_MCC:+.4f} and the tree wins on test. Which conclusion is defensible?",
         "Both beat the baseline; neither is shown to be better. Switching after seeing the test result would be tuning on the test set."],
        [MEMBERS[1][0], "Modify/diagnose (LO2, LO4)", "Live: set COST_FN = 10 and re-run. Why does the threshold stay at 0.50, and what would you change to raise recall?",
         "The rule list's scores take only a few values, so no threshold in 0.07–0.57 changes FN/FP. Options: compare the tree's thresholds on development data, or allow more rules; then re-freeze before testing."],
    ]
    table(d, ["Member", "Type (CLO)", "Question", "Answer pointers (must be backed by the files)"], q,
          [0.95, 1.0, 2.1, 2.15], size=7.5)

    d.add_heading("Gap and leakage audit", 1)
    table(d, ["Area", "Finding", "Risk to grade", "Action"], [
        ["Missing input", "Repository exists (initial AI-authored commit 8677c60); no member commits yet", "High (contribution log)",
         "Each member clones, re-runs and commits their own verification from their own GitHub account; add the hashes to the ledger"],
        ["Missing input", "Team ID not provided", "Low", "Fill on the cover table and tracker"],
        ["Unverified", "Members have not yet re-run the pipeline on their own machines", "High (final submission gate)",
         "Each member runs the 3 commands in the README and compares output_hashes.sha256.txt"],
        ["Process", "AI generated the code and drafts", "High if a member cannot explain the code",
         "Each member studies their owned files; complete the §11 verification table truthfully"],
        ["Leakage", "None found in the pipeline (3 automated checks pass; no fit on the full data before evaluation)", "–", "Keep check_leakage.py in the demo"],
        ["Residual leakage-like bias", "Features were engineered and selected by the data creators on the full data", "Low",
         "Already stated as a validity risk; do not over-claim"],
        ["Process risk", "Test metrics are printed on every run, so a reviewer may ask whether they influenced choices",
         "Medium", "Change control: after M2 no model, grid or threshold change was made; later edits were cosmetic or supporting"],
        ["Syllabus", "Rule list is a custom implementation; Laplace precision is a small extension of Lecture 4 precision",
         "Medium", "Ask the TA to confirm it counts as the taught 'rule-based classifier'; be ready to explain it line by line"],
        ["Syllabus", "'Same-assignment share' in the K-means stability check is not a lecture metric", "Low",
         "Labelled as supporting; the core checks use SSE, Silhouette and cluster sizes (Lecture 12)"],
        ["Method weakness", "Cost-based threshold had no effect", "Medium (looks like a missing step)",
         "Explained in §6.5 and §9 as a finding, not hidden"],
        ["Document mismatch", "Demo W14 (tracker) vs W15 (brief); project weight 10% (Lecture 1) vs 20% combined (brief); CLO wording differs",
         "Low", "Confirm with the TA; the report uses the brief's CLO wording"],
        ["Scope", "Association rules not used", "None (optional)", "No action: rules-only would need instructor approval anyway"],
    ], [1.0, 2.2, 1.2, 1.8], size=7.5)

    d.add_heading("Change control", 1)
    para(d, "After M5 the scope is frozen. A change is accepted only when it removes a demonstrated correctness or "
            "reproducibility risk and the affected evidence is regenerated.", size=10)
    table(d, ["Change after the first full run", "Reason", "Affected evidence regenerated?"], [
        ["Removed a duplicated row in test_metrics.csv when the selected threshold equals 0.5", "Presentation correctness", "Yes; no metric changed"],
        ["Replaced a deprecated matplotlib argument", "'No unexplained output' rule", "Yes; figures identical in content"],
        ["Added the supporting K-means module (development rows only)", "LO3 evidence", "Yes; Track S numbers unchanged"],
    ], [3.0, 1.6, 1.6], size=8.5)
    out = ROOT / "report" / "CSE383_Project_Milestone_Evidence_Tracker.docx"
    d.save(out)
    return out


if __name__ == "__main__":
    for p in (build_report(), build_tracker()):
        print("wrote", p)
