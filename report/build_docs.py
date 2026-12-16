"""Build the technical report and the milestone/evidence tracker (DOCX + PDF) from results/.

Usage, from the project root:
    python report/build_docs.py path/to/Assignment_Template_2.docx

* Numbers are read from results/ and verification/ (written by src/run_all.py and tests/).
  tests/check_report_numbers.py then traces every decimal and percentage in the report back to results/.
* The template's logo block is kept; everything else is laid out here.
* If LibreOffice (`soffice`, or the command in $SOFFICE) and `pdftotext` are available, the
  documents are built twice so the contents page shows page numbers, and PDFs are written.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION  # noqa: F401  (kept for readers extending the layout)
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, VER = ROOT / "results", ROOT / "results" / "figures", ROOT / "verification"
TEMPLATE = Path(sys.argv[1])

# ----------------------------------------------------------------- identity
DATE = "18 December 2026"
MEMBERS = [("Gamila Hasan", "242127"), ("Marina Ayman", "246635")]
REPO = "github.com/gamilahasan17/cse383-data-mining-project"
TITLE = "Leakage-Safe Supervised Classification of Breast Cancer Diagnostic Records"
SUBTITLE = "A comparative Track S study of a CART decision tree and an ordered rule list"

# ----------------------------------------------------------------- palette
NAVY, GOLD, GREY, INK = "1F3A5F", "B8862E", "5F6B7A", "222222"
ZEBRA, LINE, CALLOUT = "F3F6FA", "C9D2DE", "EEF3FA"
STATUS = {"Verified": "E2F0D9", "Partial": "FFF2CC", "Missing": "F8CBAD", "Not supported": "F8CBAD",
          "DONE": "E2F0D9", "PARTIAL": "FFF2CC", "OPEN": "FCE4D6", "Pass": "E2F0D9"}
TEXT_W = 6.27  # A4 with 1-inch side margins (template)

# ======================================================================= results
card = json.loads((RES / "data_card.json").read_text())
rec = json.loads((RES / "run_record.json").read_text())
cv = pd.read_csv(RES / "cv_summary.csv").set_index("method")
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
kinit = pd.read_csv(RES / "kmeans_init_sensitivity.csv").set_index("K")
kscal = pd.read_csv(RES / "kmeans_scaling_sensitivity.csv")
ksub = pd.read_csv(RES / "kmeans_subsample_summary.csv").iloc[0]
kct = pd.read_csv(RES / "kmeans_posthoc_label_crosstab.csv").set_index("cluster")
n_hashes = len((RES / "output_hashes.sha256.txt").read_text().strip().splitlines())
leak_log = (VER / "leakage_check.txt").read_text().strip().splitlines()
repro_log = (VER / "reproducibility_check.txt").read_text().strip().splitlines()
trace_path = VER / "number_trace.txt"
trace_head = trace_path.read_text().splitlines()[0] if trace_path.exists() else "number trace not yet run"

TREE, RULES, BASE = "Decision tree (CART, Gini)", "Ordered rule list (seq. covering)", "Baseline (majority class)"
final = rec["final_method"]
mean = folds.groupby("method").mean(numeric_only=True)
tf = test[test.method == final].iloc[-1]
ctx = test[test.method != final]
pdiff = paired.iloc[0]
thr = rec["final_threshold"]
dev_at = tcurve.set_index("threshold").loc[thr]
plateau = tcurve[tcurve.cost_FN5_FP1 == tcurve.cost_FN5_FP1.min()].threshold
kbest = rec["supporting_kmeans_K"]
kb = ksel.set_index("K").loc[kbest]
n_zero = sorted(set(card["zero_values_by_feature"].values()))
s2 = sens[sens.outer_cv_seed == 2026].set_index("method")
commit_code = next((l.split(": ")[1] for l in repro_log if l.startswith("Commit")), "?")


def _git(*args):
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


last_code_commit = _git("log", "-1", "--format=%h", "--", "src") or "see git history"
# independent member re-runs: verification/rerun_<first-name>.txt, each committed from the member's own GitHub account
RERUNS = {}
for _name, _sid in MEMBERS:
    _first = _name.split()[0].lower()
    _f = VER / f"rerun_{_first}.txt"
    if _f.exists():
        _lines = _f.read_text().strip().splitlines()
        _info = dict(l.split(": ", 1) for l in _lines if ": " in l)
        _add = (_git("log", "--diff-filter=A", "--format=%h|%an", "--", f"verification/rerun_{_first}.txt").splitlines() or ["?|?"])[-1]
        _h, _acct = _add.split("|", 1)
        RERUNS[_name] = dict(file=f"verification/rerun_{_first}.txt", lines=_lines, commit=_h, account=_acct,
                             leak=_info.get("Leakage checks", "?"), same=_info.get("Committed outputs regenerated byte-identically", "?"),
                             machine=_info.get("Machine", "?"), rerun_of=_info.get("Commit re-run", "?"))


def member_commits(i):
    r = RERUNS.get(MEMBERS[i][0])
    return (f"{r['commit']} from GitHub account {r['account']} (independent re-run, {r['file']})" if r
            else "none (no member-authored commit in the repository history)")


ALL_RERUN = len(RERUNS) == len(MEMBERS)

# rule list facts, parsed from final_rule_list.txt
RULE_RE = re.compile(r"R(\d+): IF (.+?) THEN malignant\s+\[train coverage (\d+), train correct (\d+), Laplace precision ([\d.]+)\]")
rules = [dict(i=int(m[1]), cond=m[2], cov=int(m[3]), tp=int(m[4]), prec=float(m[5]))
         for m in (RULE_RE.match(l) for l in rules_txt) if m]
default_score = float(re.search(r"score for malignant ([\d.]+)", rules_txt[-1])[1])
single = {r["i"]: re.match(r"(.+) > ([\d.]+)$", r["cond"]) for r in rules if " AND " not in r["cond"]}
fn = errs[errs.true == "malignant"]
fp = errs[errs.true == "benign"]
fp_rules = sorted({r["i"] for r in rules for s in fp.score if abs(r["prec"] - s) < 5e-4})
fp_cov = [r["cov"] for r in rules if r["i"] in fp_rules]
near = []  # FN records just below a single-condition rule cut-off (within 10%)
for r in fn.itertuples():
    for i, m in single.items():
        feat, cut = m[1], float(m[2])
        col = {"worst radius": r._5, "worst concave points": r._6}.get(feat)
        if col is not None and 0.9 * cut <= col <= cut:
            near.append((r.dataset_row, feat, col, i, cut))
rl = hp[hp.method == RULES].copy()
rl["p"] = rl.params.map(json.loads)
n5 = int(rl[rl.p.map(lambda p: p["max_rules"] == 5)].n_outer_folds.sum())
n5_12 = int(rl[rl.p.map(lambda p: p["max_rules"] == 5 and p["max_conditions"] <= 2)].n_outer_folds.sum())
tr_depths = [json.loads(s)["max_depth"] for s in hp[hp.method == TREE].params]
f3 = lambda v: f"{v:.3f}"
short = lambda m: m.split(" (")[0]


# ======================================================================= layout helpers
class Doc:
    def __init__(self, header_right):
        self.d = Document(str(TEMPLATE))
        self.tab = self.fig = 0
        self.headings = []
        self._strip_template()
        self._styles()
        self._header(header_right)

    # -- template: keep the logo table and the separator line, drop the rest
    def _strip_template(self):
        body = self.d.element.body
        kids = [k for k in body.iterchildren() if not k.tag.endswith("sectPr")]
        for k in kids[2:]:
            body.remove(k)

    def _styles(self):
        st = self.d.styles
        n = st["Normal"]
        n.font.name, n.font.size = "Arial", Pt(10.5)
        n.font.color.rgb = RGBColor.from_string(INK)
        n.paragraph_format.space_after, n.paragraph_format.line_spacing = Pt(6), 1.15
        for name, size, before, after in [("Heading 1", 16, 18, 8), ("Heading 2", 12, 12, 4)]:
            h = st[name]
            h.font.name, h.font.size, h.font.bold = "Arial", Pt(size), True
            h.font.color.rgb = RGBColor.from_string(NAVY)
            h.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
            pf = h.paragraph_format
            pf.space_before, pf.space_after, pf.keep_with_next = Pt(before), Pt(after), True
            if name == "Heading 1":
                _border(h.element.get_or_add_pPr(), "bottom", GOLD, 8, space=4)

    def _header(self, right):
        sec = self.d.sections[0]
        sec.different_first_page_header_footer = True  # clean cover page
        hdr = sec.header
        t = hdr.add_table(rows=1, cols=2, width=Inches(TEXT_W))
        _table_frame(t, [TEXT_W / 2, TEXT_W / 2], inside=False, outer=False)
        tblPr = t._tbl.tblPr
        b = tblPr.find(qn("w:tblBorders"))
        bot = b.find(qn("w:bottom"))
        bot.set(qn("w:val"), "single"); bot.set(qn("w:sz"), "4"); bot.set(qn("w:color"), LINE)
        left, rightc = t.rows[0].cells
        for c, txt, bold, al in ((left, "CSE383 Data Mining  ·  Course Project", False, None),
                                 (rightc, right, True, WD_ALIGN_PARAGRAPH.RIGHT)):
            c.width = Inches(TEXT_W / 2)
            para = c.paragraphs[0]
            para.paragraph_format.space_after = Pt(0)
            if al is not None:
                para.alignment = al
            _run(para, txt, 8, color=GREY, bold=bold)
        hdr.paragraphs[0].paragraph_format.space_after = Pt(0)
        # move the empty default paragraph after the table so the table sits at the top
        hdr._element.append(hdr.paragraphs[0]._p)

    # -- text
    def p(self, text, size=10.5, align=None, after=6, before=0, color=None, italic=False, keep=False):
        para = self.d.add_paragraph()
        _md(para, text, size, color=color, italic=italic)
        pf = para.paragraph_format
        pf.space_after, pf.space_before, pf.keep_with_next = Pt(after), Pt(before), keep
        if align is not None:
            para.alignment = align
        return para

    def h1(self, text):
        self.headings.append((1, text))
        return self.d.add_heading(text, 1)

    def h2(self, text):
        self.headings.append((2, text))
        return self.d.add_heading(text, 2)

    def bullet(self, text, size=10.5):
        para = self.d.add_paragraph()
        _run(para, "■\t", size - 4, color=GOLD)
        _md(para, text, size)
        pf = para.paragraph_format
        pf.left_indent, pf.first_line_indent, pf.space_after = Inches(0.25), Inches(-0.2), Pt(3)
        pf.tab_stops.add_tab_stop(Inches(0.25))
        return para

    def caption(self, kind, text):
        if kind == "Table":
            self.tab += 1
            n = self.tab
        else:
            self.fig += 1
            n = self.fig
        para = self.d.add_paragraph()
        _run(para, f"{kind} {n}. ", 8.5, bold=True, color=NAVY)
        _md(para, text, 8.5, color=GREY, italic=True)
        para.paragraph_format.space_after = Pt(10)
        return n

    def page_break(self):
        self.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # -- blocks
    def table(self, header, rows, widths, size=8.5, status_col=None, align_right=(), bold_first=False):
        t = self.d.add_table(rows=1 + len(rows), cols=len(header))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        _table_frame(t, widths, inside=True)
        for r_i, values in enumerate([header] + rows):
            row = t.rows[r_i]
            _row_flags(row, header=r_i == 0)
            for c_i, v in enumerate(values):
                cell = row.cells[c_i]
                cell.width = Inches(widths[c_i])
                para = cell.paragraphs[0]
                para.paragraph_format.space_after = Pt(0)
                para.paragraph_format.line_spacing = 1.0
                if c_i in align_right and r_i > 0:
                    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                if r_i == 0:
                    _run(para, str(v), size, bold=True, color="FFFFFF")
                    _shade(cell, NAVY)
                else:
                    _md(para, str(v), size, bold_all=bold_first and c_i == 0)
                    fill = ZEBRA if r_i % 2 == 0 else None
                    if status_col is not None and c_i == status_col:
                        fill = next((STATUS[k] for k in STATUS if str(v).startswith(k)), fill)
                    if fill:
                        _shade(cell, fill)
        # keep the last row, the spacer and the caption that follows on one page (no orphaned captions)
        for cell in t.rows[-1].cells:
            for para in cell.paragraphs:
                para.paragraph_format.keep_with_next = True
        spacer = self.d.add_paragraph()
        spacer.paragraph_format.space_after = Pt(0)
        spacer.paragraph_format.keep_with_next = True
        return t

    def kv(self, pairs, widths=(1.7, 4.57), size=9.5):
        """Key-value table without heavy borders (cover, records)."""
        t = self.d.add_table(rows=len(pairs), cols=2)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        _table_frame(t, widths, inside=True, outer=False)
        for i, (k, v) in enumerate(pairs):
            for j, (txt, bold, col) in enumerate([(k, True, NAVY), (v, False, INK)]):
                c = t.rows[i].cells[j]
                c.width = Inches(widths[j])
                para = c.paragraphs[0]
                para.paragraph_format.space_after = Pt(1)
                para.paragraph_format.space_before = Pt(1)
                _md(para, txt, size, color=col, bold_all=bold)
        return t

    def callout(self, title, lines, fill=CALLOUT, edge=NAVY, size=10):
        t = self.d.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        _table_frame(t, [TEXT_W], inside=False, outer=False)
        _row_flags(t.rows[0])
        c = t.rows[0].cells[0]
        _shade(c, fill)
        tcPr = c._tc.get_or_add_tcPr()
        b = OxmlElement("w:tcBorders")
        e = OxmlElement("w:left")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "24"); e.set(qn("w:color"), edge)
        b.append(e)
        tcPr.append(b)
        para = c.paragraphs[0]
        _run(para, title, size + 0.5, bold=True, color=edge)
        para.paragraph_format.space_after = Pt(3)
        for ln in lines:
            q = c.add_paragraph()
            _md(q, ln, size)
            q.paragraph_format.space_after = Pt(3)
        self.d.add_paragraph().paragraph_format.space_after = Pt(0)

    def code(self, lines, size=8):
        t = self.d.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        _table_frame(t, [TEXT_W], inside=False, outer=True, color=LINE)
        _row_flags(t.rows[0])
        c = t.rows[0].cells[0]
        _shade(c, "F7F8FA")
        first = True
        for ln in lines:
            para = c.paragraphs[0] if first else c.add_paragraph()
            first = False
            _run(para, ln, size, font="Consolas")
            para.paragraph_format.space_after = Pt(0)
            para.paragraph_format.line_spacing = 1.0
        self.d.add_paragraph().paragraph_format.space_after = Pt(0)

    def figure(self, path, cap, width=5.8):
        self.d.add_picture(str(path), width=Inches(width))
        para = self.d.paragraphs[-1]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True
        para.paragraph_format.space_after = Pt(2)
        return self.caption("Figure", cap)

    # -- cover + contents
    def cover(self, kind, extra):
        self.p("", after=0, before=36)
        self.p("FACULTY OF ENGINEERING  ·  COMPUTER SYSTEMS ENGINEERING DEPARTMENT", 9, WD_ALIGN_PARAGRAPH.CENTER,
               after=2, color=GREY)
        self.p("CSE383 – Data Mining  ·  Fall 2026 / S91", 10.5, WD_ALIGN_PARAGRAPH.CENTER, after=40, color=GREY)
        t = self.p("", after=10)
        _border(t._p.get_or_add_pPr(), "bottom", GOLD, 12, space=1)
        para = self.p("", align=WD_ALIGN_PARAGRAPH.CENTER, after=8, before=10)
        _run(para, TITLE, 24, bold=True, color=NAVY)
        self.p(SUBTITLE, 13, WD_ALIGN_PARAGRAPH.CENTER, after=14, color=GREY)
        para = self.p("", align=WD_ALIGN_PARAGRAPH.CENTER, after=10)
        _run(para, kind.upper(), 11, bold=True, color=GOLD)
        t = self.p("", after=40)
        _border(t._p.get_or_add_pPr(), "bottom", GOLD, 12, space=1)
        self.p("Submitted by", 9, WD_ALIGN_PARAGRAPH.CENTER, after=4, color=GREY)
        self.table(["Team member", "Student ID"], [[n, i] for n, i in MEMBERS], [2.6, 1.6], size=10.5, bold_first=True)
        self.p("", after=18)
        self.kv([("Course instructor", "Dr. Ahmed Ayoub"), ("Teaching assistant", "Eng. Dina Magdy")] + extra +
                [("Submission date", DATE), ("Grade", "……………………")], widths=(1.8, 3.6), size=10)
        self.page_break()

    def contents(self, pages):
        para = self.p("", after=10)
        _run(para, "Contents", 16, bold=True, color=NAVY)
        _border(para._p.get_or_add_pPr(), "bottom", GOLD, 8, space=4)
        for level, text in self.toc_plan:
            q = self.d.add_paragraph()
            q.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
            q.paragraph_format.left_indent = Inches(0 if level == 1 else 0.3)
            q.paragraph_format.space_after = Pt(3 if level == 1 else 1)
            q.paragraph_format.space_before = Pt(4 if level == 1 else 0)
            _run(q, text, 10.5 if level == 1 else 9.5, bold=level == 1, color=NAVY if level == 1 else INK)
            _run(q, "\t" + str(pages.get(text, "")), 10 if level == 1 else 9.5, color=GREY)
        self.page_break()

    def save(self, path):
        self.d.save(path)


def _run(p, text, size, bold=False, italic=False, color=None, font="Arial"):
    r = p.add_run(text)
    r.font.size, r.bold, r.italic, r.font.name = Pt(size), bold, italic, font
    r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), font)
    if color:
        r.font.color.rgb = RGBColor.from_string(color)
    return r


def _md(p, text, size, color=None, italic=False, bold_all=False):
    for part in re.split(r"(\*\*.+?\*\*)", text):
        if part:
            b = part.startswith("**") and part.endswith("**")
            _run(p, part[2:-2] if b else part, size, bold=b or bold_all, italic=italic, color=color)


def _border(pPr, edge, color, size, space=1):
    bdr = pPr.find(qn("w:pBdr"))
    if bdr is None:
        bdr = OxmlElement("w:pBdr")
        pPr.append(bdr)
    e = OxmlElement(f"w:{edge}")
    e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(size)); e.set(qn("w:space"), str(space)); e.set(qn("w:color"), color)
    bdr.append(e)


def _shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:shd")):
        tcPr.remove(old)
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), fill)
    tcPr.append(s)


def _table_frame(t, widths, inside=True, outer=True, color=None):
    tblPr = t._tbl.tblPr
    w = OxmlElement("w:tblW")
    w.set(qn("w:w"), str(int(sum(widths) * 1440))); w.set(qn("w:type"), "dxa")
    tblPr.append(w)
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblPr.append(lay)
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        if edge in ("top", "bottom") and outer:
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "8"); e.set(qn("w:color"), color or NAVY)
        elif edge in ("left", "right") and outer and color:
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), color)
        elif edge == "insideH" and inside:
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), LINE)
        else:
            e.set(qn("w:val"), "nil")
        b.append(e)
    tblPr.append(b)
    mar = OxmlElement("w:tblCellMar")
    for edge, v in (("top", 50), ("bottom", 50), ("left", 90), ("right", 90)):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:w"), str(v)); e.set(qn("w:type"), "dxa")
        mar.append(e)
    tblPr.append(mar)
    grid = t._tbl.tblGrid
    for gc, wdt in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(wdt * 1440)))


def _row_flags(row, header=False):
    trPr = row._tr.get_or_add_trPr()
    cs = OxmlElement("w:cantSplit")
    trPr.append(cs)
    if header:
        h = OxmlElement("w:tblHeader")
        trPr.append(h)


# ======================================================================= shared content
def brk(s):
    """Break hints only after '/', so a file name is never split; the Artifact column is sized
    so that the longest file name fits on one line."""
    return s.replace("/", "/\u200b")


def evidence_rows():
    return [[r[0], r[1], brk(r[2]), brk(r[3])] + r[4:] for r in _evidence_rows()]


def _evidence_rows():
    v = lambda s: f"Verified ({s})"
    return [
        ["E01", "Dataset provenance", "results/data_card.json; report §2.1", "SHA-256 of loaded arrays recorded", v("output"), "Bundled copy not byte-compared with the UCI file"],
        ["E02", "Unit of analysis, target, positive class", "src/run_all.py (recode); report §1", "Malignant = 1 recoded in code", v("code"), "–"],
        ["E03", "Inclusion/exclusion checks", "results/data_card.json", "0 missing, 0 duplicates, 0 negatives", v("output"), "No patient ID: independence unverifiable"],
        ["E04", "Material validity risk", "Report §2.4", "Spectrum/selection bias stated", "Verified (report)", "Stated, not quantified"],
        ["E05", "Representation decisions", "Report §3", "Justified per step", "Verified (report)", "–"],
        ["E06", "No preprocessing or tuning leakage", "tests/check_leakage.py", "verification/leakage_check.txt (7/7 pass)", v("check"), "Historical feature design by data creators"],
        ["E07", "Majority-class baseline", "results/cv_summary.csv", f"MCC 0, accuracy {mean.loc[BASE,'Accuracy']:.3f}", v("output"), "–"],
        ["E08", "CART implementation", "src/run_all.py (make_methods)", "scikit-learn DecisionTreeClassifier + grid", v("code"), "–"],
        ["E09", "Ordered rule-list implementation", "src/rule_list.py", "Leakage check 5; rules in final_rule_list.txt", v("check"), "Custom code; TA to confirm it counts as taught"],
        ["E10", "Same outer folds for all methods", "results/cv_outer_folds_validation_rows.csv", "Leakage checks 2–3", v("check"), "–"],
        ["E11", "Nested hyperparameter selection", "results/cv_selected_hyperparams.csv", "Leakage check 4", v("check"), "–"],
        ["E12", "Imbalance-aware evaluation", "results/cv_summary.csv", "MCC primary; recall, balanced accuracy", v("output"), "–"],
        ["E13", "Fold variability", "results/cv_fold_metrics.csv", "Mean ± SD over 50 folds", v("output"), "Folds not independent"],
        ["E14", "Paired model comparison", "results/cv_paired_differences.csv", f"Rule list ahead by only {abs(pdiff.mean_diff_MCC):.4f} MCC", v("output"), "–"],
        ["E15", "Hyperparameter stability", "results/cv_selected_hyperparams.csv", "Selection frequency table", v("output"), "–"],
        ["E16", "Seed sensitivity", "results/sensitivity_cv_seed.csv", "Ranking flips with seed 2026", v("output"), "–"],
        ["E17", "Threshold discipline", "results/threshold_oof_scores.csv; threshold_curve_dev_oof.csv", "Leakage check 6", v("check"), "Threshold changed no decision"],
        ["E18", "Final locked-test result", "results/test_metrics.csv", f"MCC {tf.MCC:.3f}", v("output"), "Small test set"],
        ["E19", "Test uncertainty", "results/test_bootstrap_ci.csv", f"MCC 95% CI {ci.loc['MCC','ci2.5']:.3f}–{ci.loc['MCC','ci97.5']:.3f}", v("output"), "Sampling uncertainty only"],
        ["E20", "Failure-mode analysis", "results/test_errors_final.csv", f"{len(errs)} errors inspected", v("output"), f"Only {len(errs)} errors"],
        ["E21", "K-means representation and scaling", "src/supporting_kmeans.py; kmeans_scaler_fit_record.csv", "Leakage check 7", v("check"), "Supporting analysis only"],
        ["E22", "K selection, internal validation", "results/kmeans_k_selection.csv", "SSE + average Silhouette, K = 2–6", v("output"), "–"],
        ["E23", "Cluster sizes", "results/kmeans_k_selection.csv", "Sizes for every K", v("output"), "–"],
        ["E24", "Clustering stability", "results/kmeans_init_sensitivity.csv; kmeans_scaling_sensitivity.csv; kmeans_subsample_sensitivity.csv", "Initialisation, scaling, sub-sample checks", v("output"), "Agreement measure is an added, simple metric"],
        ["E25", "Bounded conclusions", "Report §8–9", "Supported vs not proved", "Verified (report)", "–"],
        ["E26", "Reproducibility", "requirements.txt; output_hashes.sha256.txt", "verification/reproducibility_check.txt", v("check"), "One Linux machine so far"],
        ["E27", "AI disclosure", "Report §11", "Tools, scope, accountability", "Verified (report)", "AI-use level confirmed with the instructor; separate sign-offs not required"],
        ["E28", "Individual contributions", "Appendix B ledger; verification/rerun_*.txt",
         "Owned files listed; one commit per member from their own account", v("check") if ALL_RERUN else "Partial",
         "Members' commits are re-run records; code is AI-written (§11)"],
        ["E29", "Individual defence", "Appendix B defence preparation", "Questions prepared", "Missing", "Takes place at the demo"],
        ["E30", "Exact final candidate reproduces", "results/output_hashes.sha256.txt",
         "verification/reproducibility_check.txt; verification/rerun_*.txt", v("check"),
         "All re-runs on Linux; figure images differ in bytes across machines"],
        ["E31", "Claim: rule list beats tree", "results/cv_paired_differences.csv; sensitivity_cv_seed.csv", "Not shown by the evidence", "Not supported", "Reported as NOT proved (§8)"],
        ["E32", "Report numbers trace to outputs", "tests/check_report_numbers.py", "verification/number_trace.txt", v("check"), "A match shows existence, not the right source"],
    ]


def ledger_rows():
    return [
        [f"{MEMBERS[0][0]} ({MEMBERS[0][1]})",
         "M1 framing and provenance; data card; validity risk; representation and preprocessing; leakage firewall; "
         "decision-tree method and its interpretation",
         "Report §1–3, §4 (tree), §7.2; data_card.json; tests/check_leakage.py; tree grid in run_all.py; "
         f"final_tree_rules.txt; tree_feature_importance.csv. Member commits: {member_commits(0)}",
         "Why no scaling or imputation; why each learned step sits inside folds; reading a tree node; importance ≠ causation"],
        [f"{MEMBERS[1][0]} ({MEMBERS[1][1]})",
         "M2 evaluation protocol; ordered rule-list classifier; nested CV and paired comparison; threshold/cost analysis; "
         "locked test and bootstrap; failure modes; supporting K-means; reproducibility",
         "Report §4 (rule list), §5–6, §7.1, §7.3, §10; src/rule_list.py; src/supporting_kmeans.py; "
         f"tests/check_reproducibility.sh; requirements.txt; README. Member commits: {member_commits(1)}",
         "Sequential covering and rule order; nested CV; paired comparison; why t stayed 0.50; K-means checks"],
        ["Both", "Dataset choice (before the AI-assisted session); supplied the course brief, tracker, template and "
         "lectures; obtained two external reviews of the drafts and directed the resulting fixes; cleared the level of AI "
         "use with the course instructor; final submission decisions (team details, date, sign-off statement); "
         "integration and report review", "Report §11; change control (Appendix C); Appendix A",
         "Why this dataset; bounded conclusions and limitations; what the AI did and what the team decided"],
    ]


def defence_rows():
    return [
        [MEMBERS[0][0], "Explain (LO1)", "Why are the tree and rule list trained without scaling, while K-means is z-scored? Where is each learned transform fitted?",
         "Threshold splits ignore monotone rescaling; Euclidean distance does not. Scaler: development rows (check 7). Cut points: each training fold (check 5)."],
        [MEMBERS[0][0], "Interpret (LO2, LO4)", "Read the leaf 'samples = 15, value = [8, 7]' in the tree figure. What does it say about confidence?",
         "About half malignant: a near-uninformative leaf that predicts benign; records reaching it are high-risk for errors."],
        [MEMBERS[0][0], "Modify (LO1, LO4)", "Live: drop 'worst perimeter' and re-run. Predict first, then explain the change in importance and MCC.",
         "Expect correlated size features (radius, area) to take over; importance shifts between substitutes, so it is not causal."],
        [MEMBERS[1][0], "Explain (LO2)", "What are the jobs of the inner and outer loops of nested CV? Why do all methods share identical outer folds?",
         "Inner: choose settings. Outer: estimate the whole procedure. Identical folds make differences paired and fair (checks 2–4)."],
        [MEMBERS[1][0], "Interpret (LO2, LO3)", f"The rule list was selected, yet it leads the tree by only {abs(pdiff.mean_diff_MCC):.4f} MCC. Which conclusion is defensible?",
         "Both beat the baseline; neither is shown better. The selection is by pre-declared rule, not evidence of superiority."],
        [MEMBERS[1][0], "Modify (LO2, LO4)", "Live: set COST_FN = 10 and re-run. Why does the threshold stay at 0.50? What would raise recall?",
         f"Rule scores take few values, so thresholds {plateau.min():.2f}–{plateau.max():.2f} give identical decisions. Compare the tree's thresholds or a larger rule budget on development data, then re-freeze."],
    ]


def milestone_rows():
    return [
        ["M1 – W12", "Freeze task and data authority", "Report §1–2; data_card.json; validity risk; roles in the ledger", "DONE"],
        ["M2 – W12", "Freeze evaluation protocol", "README protocol; report §3, §5; tests/check_leakage.py", "DONE"],
        ["M3 – W12", "First reproducible pipeline", "src/run_all.py; requirements.txt; run_record.json; cv_summary.csv", "DONE"],
        ["M4 – W13", "Comparative / validation evidence", "Paired differences; seed and cost sensitivity; failure modes; K-means", "DONE"],
        ["M5 – W13", "Freeze release candidate", f"Code verified at {commit_code}; clean-run and leakage checks pass. "
                                                 "Report, tracker, evidence matrix and ledger complete", "DONE"],
        ["M6 – W14/15*", "Demo + individual verification", "Defence preparation ready; demo not yet held", "OPEN"]
    ]


def team_rows():
    return [("Members", "; ".join(f"{n} ({i})" for n, i in MEMBERS)),
            ("Project title", TITLE), ("Track (S/U)", "S, with a supporting K-means analysis"),
            ("Dataset / source", "Breast Cancer Wisconsin (Diagnostic), UCI; scikit-learn bundled copy")]


def audit_rows():
    return [
        ["Accountability", "Code is AI-authored with the instructor's approval (§11); each member's own commit is an independent re-run", "Low", "Members must still be able to explain their owned files at the demo"],
        ["Reproduction", "Re-run by each member in their own GitHub Codespace: all data outputs byte-identical; figure images differ in bytes (rendering)", "Low", "Optional: a Windows or macOS re-run"],
        ["Process", "AI generated the code and drafts", "High if a member cannot explain the code", "Study owned files before the demo"],
        ["Leakage", "None found: 7 automated checks pass (Appendix D)", "–", "Show check_leakage.py at the demo"],
        ["Residual bias", "Features were engineered by the data creators on the full data", "Low", "Stated as a validity risk"],
        ["Test discipline", "Every pipeline run recomputes the same test pass (baseline, tree, rule list)", "Medium", "Disclosed in §5–6; no setting changed after test results were seen (Appendix C)"],
        ["Syllabus", "Custom rule list; Laplace precision extends Lecture 4 precision", "Medium", "Ask the TA to confirm; be able to explain rule_list.py line by line"],
        ["Syllabus", "'Same-assignment share' in K-means stability is not a lecture metric", "Low", "Supporting only; core checks use SSE, Silhouette, sizes"],
        ["Method weakness", "Cost-based threshold changed no decision", "Medium", "Reported as a finding (§6.5, §9)"],
        ["Document mismatch", "Demo week W14 (tracker) vs W15 (brief); weight 10% vs 20%; CLO wording", "Low", "Confirm with the TA"],
    ]


def change_rows():
    return [
        ["Removed a duplicated test_metrics.csv row when the selected threshold equals 0.5", "Presentation correctness", "Yes; no metric changed"],
        ["Replaced a deprecated matplotlib argument", "'No unexplained output' rule", "Yes; figure content identical"],
        ["Added the supporting K-means module (development rows only)", "LO3 evidence", "Yes; Track S numbers unchanged"],
        ["Saved fold indices, OOF threshold scores and scaler record; 7 leakage checks; number trace (1f17297)",
         "Traceability requested by audit", "Yes; the 26 earlier result files are byte-identical"],
        ["Report and tracker redesigned; wording corrected after an external audit", "Clarity and accuracy", "Yes; rebuilt from results/"],
        ["Placeholders resolved: Team ID field removed (unknown to the team), member commits recorded as N/A from git "
         "history, sign-off statement per instructor", "Submission completeness", "Yes; rebuilt from results/"],
        ["Figures 2 and 5 redrawn with larger text (tree labels shown at the root node); file names no longer split "
         "across lines in Appendix A", "Legibility after external review", "Yes; all data outputs byte-identical, only 2 figure files changed"],
        ["Added tests/member_rerun.py; each member re-ran the pipeline and committed the result from their own account",
         "Independent reproduction; individual accountability", "No result changed; logs in verification/"],
    ]


# ======================================================================= REPORT
REPORT_TOC = [
    (1, "Executive summary"), (1, "1. Problem statement and task framing"),
    (1, "2. Data provenance, inclusion logic and validity risk"), (1, "3. Representation and preprocessing"),
    (1, "4. Baseline and taught methods"), (1, "5. Evaluation protocol"), (1, "6. Results"),
    (2, "6.1 Development nested cross-validation"), (2, "6.2 Paired comparison and model selection"),
    (2, "6.3 Hyperparameter stability"), (2, "6.4 Sensitivity to the cross-validation seed"),
    (2, "6.5 Threshold selection on development evidence"), (2, "6.6 Locked-test evaluation"),
    (2, "6.7 Supporting analysis: K-means structure"),
    (1, "7. Interpretation"), (1, "8. Bounded conclusions"), (1, "9. Limitations and failure modes"),
    (1, "10. Reproducibility record"), (1, "11. AI use and accountability"), (1, "12. References"),
    (1, "Appendix A. Claim-to-evidence matrix"), (1, "Appendix B. Contribution ledger and defence preparation"),
    (1, "Appendix C. Gap and leakage audit; change control"), (1, "Appendix D. Verification outputs"),
    (1, "Appendix E. Team identification and milestones"),
]


def build_report(pages):
    D = Doc("Technical Report  ·  Track S")
    D.toc_plan = REPORT_TOC
    D.cover("Course Project — Technical Report",
            [("Project track", "Track S – supervised classification"), ("Repository", REPO + " (private); full contents in the submitted zip")])
    D.contents(pages)

    D.h1("Executive summary")
    D.p("This project studies a supervised binary classification problem using the Breast Cancer Wisconsin "
        "(Diagnostic) dataset. The objective is to test whether 30 numerical features extracted from fine-needle-"
        "aspirate (FNA) images can support flagging records labelled malignant for **prioritised expert review**.")
    D.p(f"Following Track S, a majority-class baseline is compared with two CSE383 methods, a CART decision tree "
        f"and an ordered rule-list classifier. All three use the same repeated, stratified, nested cross-validation "
        f"protocol on a {card['n_dev']}-record development set. A separately reserved {card['n_test']}-record test "
        f"set is kept for the final evaluation. MCC is the primary metric, supported by recall, specificity, precision, F1, "
        f"balanced accuracy and ROC AUC, with fold variability and bootstrap uncertainty reported.")
    D.callout("Key findings", [
        f"**Both taught methods beat the baseline on all 50 folds:** development MCC {cv.loc[TREE,'MCC']} (tree) and "
        f"{cv.loc[RULES,'MCC']} (rule list) versus {cv.loc[BASE,'MCC']}.",
        f"**Neither taught method is shown to be better.** The rule list is ahead by only {abs(pdiff.mean_diff_MCC):.4f} MCC, and the "
        f"ranking reverses under a second CV seed. The rule list became the final candidate by the pre-declared "
        f"development-set rule.",
        f"**Locked test (final candidate, t = {thr:.2f}):** MCC {tf.MCC:.3f} (95% bootstrap CI "
        f"{ci.loc['MCC','ci2.5']:.3f}–{ci.loc['MCC','ci97.5']:.3f}), recall {tf['Recall (sensitivity)']:.3f}, specificity "
        f"{tf.Specificity:.3f}, with {int(tf.FN)} false negatives and {int(tf.FP)} false positives out of {card['n_test']} records.",
        "**Scope:** the results describe predictive performance on one historical dataset. They do not establish clinical "
        "validity, causation or transfer to other settings.",
    ])
    D.p("A supporting K-means analysis on development rows (diagnosis used only after fitting) provides LO3 evidence. "
        "All evidence is reproducible from the repository, and automated checks for leakage, reproducibility and "
        "number tracing pass (Appendix D).", after=0)

    # 1 ---------------------------------------------------------------
    D.h1("1. Problem statement and task framing")
    D.table(["Element", "Final specification (frozen at M1)"], [
        ["Field problem", "Prioritising FNA records labelled malignant for expert review."],
        ["Track", "Track S – supervised binary classification."],
        ["Unit of analysis", "One dataset record representing an FNA sample, described by 30 numerical features."],
        ["Target", "Diagnosis."],
        ["Positive / negative class", "Malignant (1) / benign (0). The scikit-learn coding (0 = malignant) is recoded explicitly in src/run_all.py."],
        ["Decision supported", "A review-priority flag, not a medical diagnosis; a clinician decides."],
        ["Primary metric", f"Matthews correlation coefficient: it uses all four confusion counts and is not inflated by the "
                           f"{1-card['prevalence_malignant']:.1%} benign majority (Lecture 6)."],
        ["Cost assumption", "A false negative costs 5 times a false positive (FN:FP = 5:1), with 2:1 and 10:1 sensitivity analyses. This is an **experimental "
                            "assumption**, not a clinically established cost estimate (Lecture 9)."],
    ], [1.75, 4.52], bold_first=True)
    D.caption("Table", "Task framing.")

    # 2 ---------------------------------------------------------------
    D.h1("2. Data provenance, inclusion logic and validity risk")
    D.h2("2.1 Provenance")
    D.p("**Original source:** UCI Machine Learning Repository, Breast Cancer Wisconsin (Diagnostic), created by Dr William "
        "H. Wolberg, W. Nick Street and Olvi L. Mangasarian (University of Wisconsin), donated November 1995. "
        f"**Distribution used:** the copy bundled with scikit-learn {card['sklearn_version']} "
        "(sklearn.datasets.load_breast_cancer), identified by the SHA-256 hash below. The features were computed from "
        "digitised FNA images: for ten nucleus properties (radius, texture, perimeter, area, smoothness, compactness, "
        "concavity, concave points, symmetry, fractal dimension), the mean, standard error and 'worst' value (mean of the "
        "three largest) were recorded.")
    D.h2("2.2 Data card")
    D.table(["Property", "Value (results/data_card.json)"], [
        ["Records / features", f"{card['n_rows']} / {card['n_features']} numeric"],
        ["Malignant / benign", f"{card['n_malignant_pos']} / {card['n_benign_neg']} (prevalence {card['prevalence_malignant']:.1%})"],
        ["Missing values  ·  duplicate rows  ·  negative values", f"{card['missing_values']}  ·  {card['exact_duplicate_feature_rows']}  ·  {card['negative_values']}"],
        ["Exact zeros", f"{n_zero[0]} records have 0 in all six concavity / concave-point features"],
        ["Development / locked test", f"{card['n_dev']} ({card['n_dev_pos']} malignant) / {card['n_test']} ({card['n_test_pos']} malignant)"],
        ["Data identity (SHA-256)", card["sha256_X_plus_target"]],
    ], [2.3, 3.97], bold_first=True)
    D.caption("Table", "Data card.")
    D.h2("2.3 Inclusion and exclusion logic")
    D.p(f"All records were kept after the missing-value, duplicate-row and value-range checks in the data card. The "
        f"{n_zero[0]} records with zeros in all six concavity and concave-point features were kept rather than treated as "
        "missing, because zero concavity describes a smooth contour. No outliers were removed: large 'worst' values are "
        "expected in malignant masses, and dropping them would discard the cases the flag exists to find. The dataset has "
        "no patient identifiers, so patient-level independence between partitions cannot be verified (Section 9).")
    D.h2("2.4 Material validity risk")
    D.callout("Spectrum and selection bias", [
        f"The records come from one clinical centre in the early 1990s, with nuclei outlined by an operator on selected images. "
        f"Malignant prevalence ({card['prevalence_malignant']:.1%}) is far above that of a screening population. Precision and "
        "the false-alarm burden would therefore change at a different prevalence, and performance on other laboratories, "
        "staining protocols or imaging systems is unknown. The 30 features were also designed by the data creators with the full "
        "dataset in view, which may make every model look optimistic. This pipeline cannot remove that historical choice.",
    ], fill="FFF8EC", edge=GOLD)

    # 3 ---------------------------------------------------------------
    D.h1("3. Representation and preprocessing")
    D.p("Every feature is a continuous ratio-scale measurement, so it is represented as a numeric column without encoding "
        "(Lecture 2: preserve meaning before transforming scale).")
    D.table(["Step", "Decision", "Justification", "Fitted on"], [
        ["Encoding", "None", "All fields are numeric.", "–"],
        ["Scaling (tree, rules)", "None", "Single-feature threshold splits are unaffected by monotone rescaling.", "–"],
        ["Imputation", "None", f"{card['missing_values']} missing values.", "–"],
        ["Outliers", "Kept", "Clinically meaningful extremes; trees are robust to them (Lecture 3).", "–"],
        ["Rule-list discretisation", "9 quantile cut points / feature", "Candidate thresholds for rule conditions.", "Training rows of each fit (check 5)"],
        ["Feature selection", "Only inside the models", "Splits and rule conditions choose features internally.", "Training rows of each fit"],
        ["Hyperparameters", "Grid search on MCC", "Inner 3-fold CV inside each outer training fold.", "Outer-training rows (check 4)"],
        ["Decision threshold", "Cost-minimising", "Chosen on out-of-fold development scores.", "Development (check 6)"],
        ["Scaling (K-means)", "z-score", "Euclidean distance depends on units (Lecture 11).", "Development (check 7)"],
    ], [1.35, 1.3, 2.25, 1.37], bold_first=True)
    D.caption("Table", "Representation decisions and the leakage firewall. Check numbers refer to tests/check_leakage.py (Appendix D).")
    D.p("All data-dependent operations are restricted to their training or development partitions. The locked test "
        "partition is excluded from preprocessing, feature selection, hyperparameter optimisation, threshold selection and "
        "K-means scaling. Rule-list discretisation boundaries are calculated inside fit() from the rows of that fit. Seven "
        "automated checks confirm these boundaries using saved artefacts and fitted objects; all seven pass (Appendix D).")

    # 4 ---------------------------------------------------------------
    D.h1("4. Baseline and taught methods")
    D.table(["Method", "Course source", "Configuration and search grid"], [
        ["Majority-class baseline", "Lecture 1 (baseline before modelling); Lecture 5", "Always predicts benign (DummyClassifier, most_frequent)."],
        ["CART decision tree (Gini)", "Lecture 4", "max_depth in {1, 2, 3, 4, 5, None}; min_samples_leaf in {1, 5, 10}; random_state 383."],
        ["Ordered rule list (sequential covering)", "Lecture 4: rule-based classifiers, coverage, precision, rule order",
         "max_rules in {1, 2, 3, 5}; max_conditions in {1, 2, 3}; 9 quantile cuts; minimum coverage 5."],
    ], [1.7, 2.0, 2.57], bold_first=True)
    D.caption("Table", "Compared methods.")
    D.p("**Ordered rule list (src/rule_list.py).** The classifier implements sequential covering. Each rule describes records "
        "that satisfy its conditions and predicts malignant. The records a rule covers are removed before the next rule is "
        "learned. Rules are applied in order, so the first matching rule decides; records no rule covers get the default "
        "benign prediction. Conditions (x ≤ c or x > c) are added greedily to maximise Laplace-smoothed precision "
        "(TP + 1) / (covered + 2). The smoothing is an implementation detail that stops rules covering very few records from "
        "looking perfect.")
    D.p("The value attached to a fired rule is that rule's **training precision estimate**, called the rule precision score "
        "in this report. It is a ranking score, **not a calibrated probability**: 0.989 does not mean a 98.9% risk "
        "of malignancy (Lecture 9). Thresholding it is an operational decision rule, not probability calibration.")

    # 5 ---------------------------------------------------------------
    D.h1("5. Evaluation protocol")
    D.table(["Stage", "Purpose", "Data"], [
        ["Outer nested CV", "Estimate and compare development performance; apply the selection rule", "Development set (455)"],
        ["Threshold selection", "Choose the operating threshold of the selected method", "Out-of-fold development scores"],
        ["Final evaluation", "Single confirmatory evaluation of the frozen candidate", "Locked test set (114)"],
    ], [1.5, 3.17, 1.6], bold_first=True)
    D.caption("Table", "Three evaluation stages and the data each may use.")
    D.table(["Component", "Setting"], [
        ["Locked test", "Stratified 20% hold-out, seed 383, separated before any learning step; indices in results/test_indices.txt."],
        ["Fair comparison", "Outer RepeatedStratifiedKFold, 5 folds x 10 repeats = 50 folds; the **same** folds for all three "
                            "methods (results/cv_outer_folds_validation_rows.csv), so differences are paired (Lecture 8)."],
        ["Tuning", "Inner stratified 3-fold grid search on MCC inside each outer training fold (nested CV)."],
        ["Metrics", "MCC (primary), recall, specificity, precision, F1, balanced accuracy, accuracy, ROC AUC."],
        ["Selection rule", "Final method = highest mean development MCC, declared before the first run."],
        ["Threshold", "Out-of-fold rule precision scores from a 5-fold development CV; minimise 5·FN + 1·FP over thresholds "
                      "0.00–1.00 (step 0.01); ties go to the threshold closest to 0.50."],
        ["Uncertainty", "Fold SD and paired fold differences (development); 2,000-resample bootstrap 95% intervals (test)."],
        ["Sensitivity", "Outer-CV seed 383 vs 2026; cost ratios 2:1, 5:1, 10:1; supporting K-means stability."],
    ], [1.5, 4.77], bold_first=True)
    D.caption("Table", "Protocol settings (frozen at M2).")
    D.p("The final candidate was chosen with the pre-declared highest-mean-development-MCC rule. The locked test set was not "
        "used to choose the algorithm, hyperparameters, preprocessing or threshold. The fold SD describes resampling "
        "variability across 50 overlapping folds; it is **not** a confidence interval from independent samples. The "
        "development score of the selected method is also slightly optimistic, because it was the winner among the methods compared.")
    D.p("**Test-pass disclosure.** The script's single test pass scores the frozen final candidate and, in the same pass, "
        "the baseline and the tree. Those two are reported in Section 6.6 for transparency only and were not used for any "
        "decision. The pipeline was executed several times during development and for the reproducibility checks; each "
        "execution recomputes the identical test pass. No method, grid, split, seed or threshold was changed after test "
        "results were first seen (change log, Appendix C).")

    # 6 ---------------------------------------------------------------
    D.h1("6. Results")
    D.h2("6.1 Development nested cross-validation")
    cols = ["MCC", "Recall (sensitivity)", "Specificity", "Precision", "F1", "Balanced accuracy", "ROC AUC"]
    D.table(["Method", "MCC", "Recall", "Specificity", "Precision", "F1", "Bal. acc.", "ROC AUC"],
            [[short(m)] + [cv.loc[m, c].replace(" ± ", "\n± ") for c in cols] for m in [BASE, TREE, RULES]],
            [1.17] + [0.73] * 7, size=8, bold_first=True)
    D.caption("Table", f"Mean ± SD over 50 outer folds at threshold 0.5 (results/cv_summary.csv). The baseline's accuracy is "
                       f"{mean.loc[BASE,'Accuracy']:.3f}, yet its MCC and recall are 0.")
    D.figure(FIG / "fig1_cv_mcc_boxplot.png", "MCC on each held-out outer fold (results/cv_fold_metrics.csv).", 5.4)
    D.h2("6.2 Paired comparison and model selection")
    D.table(["Comparison (A minus B)", "Mean MCC difference", "SD", "Folds A better / tie / B better"],
            [[r.comparison.replace(" (CART, Gini)", "").replace(" (seq. covering)", "").replace(" (majority class)", ""),
              f"{r.mean_diff_MCC:+.4f}", f"{r.sd_diff:.4f}", f"{r.folds_A_better} / {r.folds_tied} / {r.folds_B_better}"]
             for r in paired.itertuples()], [2.87, 1.0, 0.8, 1.6], align_right=(1, 2))
    D.caption("Table", "Fold-wise paired differences (results/cv_paired_differences.csv).")
    D.p(f"Both taught methods beat the baseline on all 50 folds. The rule list's mean development MCC is slightly higher "
        f"than the tree's, but the difference ({pdiff.mean_diff_MCC:+.4f}, SD {pdiff.sd_diff:.4f}) is small relative to "
        f"fold-to-fold variability, and each method wins a similar number of folds ({pdiff.folds_A_better} vs "
        f"{pdiff.folds_B_better}). The results therefore do **not** establish that either classifier consistently outperforms "
        f"the other. The rule list is the final candidate because of the pre-declared rule. The two methods also trade off "
        f"differently: the tree has higher mean recall ({mean.loc[TREE,'Recall (sensitivity)']:.3f} vs "
        f"{mean.loc[RULES,'Recall (sensitivity)']:.3f}), and the rule list higher specificity "
        f"({mean.loc[RULES,'Specificity']:.3f} vs {mean.loc[TREE,'Specificity']:.3f}).")
    D.h2("6.3 Hyperparameter stability")
    top = hp.groupby("method").head(3)
    D.table(["Method", "Selected setting", "Outer folds (of 50)"],
            [[short(r.method), r.params.replace('"', "").strip("{}"), r.n_outer_folds] for r in top.itertuples()],
            [1.8, 3.07, 1.4], align_right=(2,))
    D.caption("Table", "Three most frequently selected settings per method (results/cv_selected_hyperparams.csv).")
    depths = sorted({str(x) for x in tr_depths}, key=lambda s: (s == "None", s))
    D.p(f"The tree's selected depth varies across folds ({depths[0]} to {'unrestricted' if 'None' in depths else depths[-1]}), "
        f"so its structure is sensitive to the training sample. The rule list chose 5 rules in {n5} of 50 folds, with "
        f"at most 2 conditions per rule in {n5_12} of them.")
    D.h2("6.4 Sensitivity to the cross-validation seed")
    D.table(["Outer-CV seed", "Method", "MCC", "Recall", "Specificity", "ROC AUC"],
            [[r.outer_cv_seed, short(r.method), r.MCC, r._4, r.Specificity, r._6] for r in sens.itertuples()],
            [0.9, 1.22, 1.03, 1.03, 1.03, 1.06], size=8)
    D.caption("Table", "The whole nested CV re-run with a different fold seed (results/sensitivity_cv_seed.csv).")
    D.p(f"With seed 2026 the ranking reverses (tree MCC {s2.loc[TREE,'MCC']}, rule list {s2.loc[RULES,'MCC']}), "
        "which confirms that the ordering of the two taught methods is within resampling noise.")
    D.h2("6.5 Threshold selection on development evidence")
    D.figure(FIG / "fig2_threshold_cost_dev.png", "Total cost of the final method's out-of-fold development scores "
             "(results/threshold_curve_dev_oof.csv; scores in results/threshold_oof_scores.csv).", 5.4)
    D.p(f"Under the 5:1 assumption, every threshold from {plateau.min():.2f} to {plateau.max():.2f} gives the same minimum "
        f"cost of {int(dev_at.cost_FN5_FP1)} units ({int(dev_at.FN)} FN and {int(dev_at.FP)} FP out of fold). All three cost "
        f"ratios were evaluated on the same out-of-fold development scores and select "
        + ", ".join(f"t = {r.chosen_threshold:.2f} ({r.cost_ratio.split('= ')[1]})" for r in thr_sens.itertuples()) + ".")
    D.callout("How to read this result", [
        "The threshold sensitivity analysis selected the same operating threshold under all three specified FN:FP cost ratios. "
        "This happened because the ordered rule list produces only a few distinct scores, so whole intervals of thresholds "
        "give identical decisions. The selected threshold therefore reflects the pre-defined tie-break, not evidence of a "
        "uniquely optimal clinical threshold.",
    ])
    D.h2("6.6 Locked-test evaluation")
    D.table(["Metric (final rule list, t = %.2f)" % thr, "Point estimate", "95% bootstrap interval"],
            [[m, f3(ci.loc[m, "point"]), f"{ci.loc[m,'ci2.5']:.3f} – {ci.loc[m,'ci97.5']:.3f}"]
             for m in ["MCC", "Recall (sensitivity)", "Specificity", "Precision", "F1", "Balanced accuracy", "ROC AUC"]],
            [2.8, 1.4, 2.07], align_right=(1,), bold_first=True)
    D.caption("Table", f"Confirmatory test result of the frozen candidate (results/test_metrics.csv; percentile bootstrap, "
                       f"{int(ci.loc['MCC','n_boot'])} resamples of the {card['n_test']} test records, seed 383, "
                       f"results/test_bootstrap_ci.csv).")
    D.figure(FIG / "fig3_test_confusion.png", f"Final candidate on the locked test set: {int(tf.TP)} TP, {int(tf.FN)} FN, "
             f"{int(tf.FP)} FP, {int(tf.TN)} TN.", 2.6)
    D.p("**Disclosure: other models scored in the same test pass (not used for any decision).**", size=9.5, keep=True, after=2)
    D.table(["Method", "Threshold", "MCC", "Recall", "Specificity", "TP / FP / FN / TN"],
            [[short(r.method), f"{r.threshold:.2f}", f3(r.MCC), f3(r["Recall (sensitivity)"]), f3(r.Specificity),
              f"{int(r.TP)} / {int(r.FP)} / {int(r.FN)} / {int(r.TN)}"] for _, r in ctx.iterrows()],
            [1.5, 0.85, 0.8, 0.8, 0.9, 1.42], size=8, align_right=(2, 3, 4))
    D.caption("Table", "Context rows from results/test_metrics.csv. These are not claims and not a basis for re-selection: "
                       "switching to the tree after seeing them would be selection on the test set.")
    D.h2("6.7 Supporting analysis: K-means structure")
    D.p("This analysis provides LO3 evidence and changes no Track S decision. The development rows were z-scored (scaler "
        "fitted on development only), Euclidean K-means was run for K = 2–6 with 10 starts, and the diagnosis was used only "
        "after fitting, as a diagnostic.")
    D.table(["K", "SSE", "Average Silhouette", "Cluster sizes", "Single-start runs within 0.1% of best SSE"],
            [[r.K, f"{r.SSE:.1f}", f"{r.avg_silhouette:.3f}", r.cluster_sizes, f"{kinit.loc[r.K,'runs_within_0.1pct_of_best']} of 20"]
             for r in ksel.itertuples()], [0.4, 0.95, 1.25, 1.9, 1.77], align_right=(1, 2))
    D.caption("Table", "K selection and initialisation sensitivity (results/kmeans_k_selection.csv, kmeans_init_sensitivity.csv).")
    D.figure(FIG / "fig5_kmeans_k_selection.png", "SSE falls steadily with K, while average Silhouette is highest at K = 2.", 4.8)
    raw = kscal.iloc[0]
    var_share = re.search(r"\(([\d.]+%)", raw.note)[1]
    D.p(f"SSE alone cannot choose K because it always falls as K grows (Lecture 12). Among the evaluated candidates, "
        f"**K = {kbest}** is preferred because it has the highest average Silhouette ({kb.avg_silhouette:.3f}, a "
        f"weak-to-moderate structure), with cluster sizes {kb.cluster_sizes}. K = 2 and K = 3 are reached by all 20 "
        f"single-start runs; K ≥ 4 depends on initialisation.")
    D.p(f"**Data sensitivity.** Refitting on 20 random 80% sub-samples gives Silhouette {ksub.silhouette_mean:.3f} ± "
        f"{ksub.silhouette_sd:.3f} and a smaller cluster of {int(ksub.smaller_cluster_min)}–{int(ksub.smaller_cluster_max)} "
        f"records, and {ksub.same_assignment_share_min:.1%}–100% of development records are assigned to the same group as "
        f"in the full fit. **Label alignment:** cluster numbers are arbitrary, so before counting agreement the two labels "
        f"of each K = 2 fit are matched to the full fit by taking the better of the two possible matchings (identity or swap).")
    D.p(f"**Scaling sensitivity.** Without scaling, the Silhouette rises to {raw.avg_silhouette_in_own_space:.3f} only "
        f"because one feature, worst area, holds {var_share} of the total variance and dominates the distance. The sizes "
        f"become {raw.cluster_sizes}, and {raw.same_assignment_share_raw_vs_z:.1%} of records keep the same group. "
        "Silhouette values from different representations are therefore not comparable.")
    D.p(f"**Post-hoc diagnostic only.** One cluster holds {kct.iloc[0]['malignant']} malignant and {kct.iloc[0]['benign']} "
        f"benign records; the other holds {kct.iloc[1]['benign']} benign and {kct.iloc[1]['malignant']} malignant. The "
        "unsupervised structure partly aligns with the diagnosis, but it does not prove that two natural tumour subtypes exist.")

    # 7 ---------------------------------------------------------------
    D.h1("7. Interpretation")
    D.p("Three kinds of information are kept separate below: **training rule coverage** and **training rule precision** "
        "are descriptive properties of the fitted model; only the **locked-test results** (Section 6.6) are independent evidence.")
    D.h2("7.1 Final rule list (fitted on all development rows)")
    D.code([l.replace("Laplace precision", "rule precision score") for l in rules_txt])
    D.caption("Table", "Final ordered rule list (results/final_rule_list.txt). Coverage and precision are training figures "
                       "(Lecture 4): they do not establish future accuracy.")
    D.h2("7.2 Comparison tree and feature importance")
    D.figure(FIG / "fig4_final_tree.png", "Decision tree refitted on development rows (results/final_tree_rules.txt). Field labels shown at the root (gini, samples, value = [benign, malignant], class) apply to every node in the same order.", TEXT_W)
    D.p(f"The tree splits first on worst perimeter (Gini importance {imp.iloc[0].gini_importance:.2f}), while the rule list's "
        "first rule uses worst radius. The two are geometrically linked, so both models rely on the same size signal. "
        "Importance values describe how a fitted model uses its inputs when splitting; **they do not show that any "
        "measurement causes malignancy.** Correlated geometric features (radius, perimeter, area) can substitute for one "
        "another, which also spreads importance across them.")
    D.h2("7.3 Failure-mode analysis")
    D.table(["Dataset row", "True", "Predicted", "Rule score", "Worst radius", "Worst concave pts", "Worst texture"],
            [[r.dataset_row, r.true, r.pred, f"{r.score:.3f}", r._5, r._6, r._9] for r in errs.itertuples()],
            [0.85, 0.9, 0.9, 0.85, 0.9, 1.0, 0.87], size=8, align_right=(3, 4, 5, 6))
    D.caption("Table", "All final-candidate errors on the locked test set (results/test_errors_final.csv).")
    near_txt = "; ".join(f"row {r}: {f} {v:g} vs R{i}'s {c:g}" for r, f, v, i, c in near)
    n_near = len({r for r, *_ in near})
    D.p(f"All {len(fn)} false negatives received the default score ({default_score:.3f}), so no rule fired for them. "
        f"{n_near} of them lie within 10% below a single-condition rule cut-off ({near_txt}). The {len(fp)} false positives have scores "
        f"{fp.score.min():.3f}–{fp.score.max():.3f}, which means they were flagged by the later, narrow rules "
        f"R{fp_rules[0]}–R{fp_rules[-1]} (each learned from only {min(fp_cov)}–{max(fp_cov)} training records), not by the broad "
        "rules R1–R2. These errors show the limits of fixed single-feature thresholds and the need for expert review: records "
        "near a cut-off, or flagged only by the narrow rules, deserve less trust.")

    # 8 ---------------------------------------------------------------
    D.h1("8. Bounded conclusions")
    D.table(["What the evidence supports", "What the evidence does not prove"], [
        ["Both taught methods achieved higher development MCC than the majority baseline (50 of 50 paired folds).",
         "That the ordered rule list is generally better than the decision tree, or the reverse."],
        ["The rule list had the highest mean development MCC, so it was selected under the pre-declared rule.",
         "That the model is clinically validated or suitable for autonomous diagnosis."],
        ["The tree–rule-list difference is small and sensitive to the CV seed.",
         "That the learned thresholds are medically established boundaries."],
        [f"On the locked test the final rule list reached MCC {tf.MCC:.3f} [{ci.loc['MCC','ci2.5']:.3f}, "
         f"{ci.loc['MCC','ci97.5']:.3f}], recall {tf['Recall (sensitivity)']:.3f} and specificity {tf.Specificity:.3f}.",
         "That feature importance, rules or clusters show causation."],
        ["K-means found a candidate two-cluster structure with the highest average Silhouette among K = 2–6.",
         "That two natural tumour subtypes exist."],
        ["Size and concavity features are strongly associated with the malignant label in these data.",
         "That the performance transfers to other hospitals, populations, imaging systems or prevalence levels."],
    ], [3.13, 3.14])
    D.caption("Table", "Bounded conclusions.")
    D.p("The results should be read as an evaluation of predictive and exploratory data-mining methods on one historical "
        "dataset, not as evidence of a clinically deployable diagnostic system.")

    # 9 ---------------------------------------------------------------
    D.h1("9. Limitations and failure modes")
    for t in [
        "**Single-source, historical data** (Section 2.4): results may not generalise to other prevalences, sites or eras.",
        "**Patient-level independence:** the data have no patient identifiers, so partitions cannot be grouped by patient, and "
        "the study cannot confirm that records in different partitions come from different patients.",
        f"**Small locked test:** {card['n_test_pos']} malignant test records, so one error moves recall by about "
        f"{1/card['n_test_pos']:.3f}; the bootstrap intervals are wide.",
        "**Dependent folds:** the 50 repeated-CV folds reuse the same 455 records; their SD is not an independent-sample interval.",
        "**Coarse rule scores:** the threshold step could not trade recall for specificity (Section 6.5).",
        "**Brittle thresholds:** records near a rule cut-off flip class, and narrow late rules cause the false alarms (Section 7.3).",
        "**Historical feature engineering** on the full dataset may bias every model optimistically.",
        "**Custom rule learner:** our own implementation of the Lecture 4 concept, covered by the leakage and reproducibility "
        "checks but not compared with an external reference implementation.",
    ]:
        D.bullet(t, 10)

    # 10 --------------------------------------------------------------
    D.h1("10. Reproducibility record")
    D.kv([
        ("Dataset", f"sklearn.datasets.load_breast_cancer(), scikit-learn {card['sklearn_version']}; SHA-256 "
                    f"{card['sha256_X_plus_target']}"),
        ("Repository", f"{REPO} (private); its full contents are in the submitted zip. Submitted version: the latest commit on branch main. Code and results last "
                       f"changed at commit {last_code_commit}; checks in Appendix D ran at commit {commit_code}."),
        ("Dependencies", "requirements.txt (pinned versions)"),
        ("Environment", f"Python {rec['python']}; scikit-learn {rec['scikit-learn']}, numpy {rec['numpy']}, pandas "
                        f"{rec['pandas']}, matplotlib {rec['matplotlib']}; {rec['platform']}"),
        ("Randomness", "Seed 383 for the split, CV, models, threshold CV, bootstrap and K-means; seed 2026 for the CV-seed re-run."),
        ("Data partition", "results/test_indices.txt (locked test rows); all other rows are development."),
        ("Cross-validation", "results/cv_outer_folds_validation_rows.csv (50 outer folds); inner StratifiedKFold(3, shuffle, 383); "
                             "threshold folds in results/threshold_oof_scores.csv."),
        ("Preprocessing", "Section 3 table; no transform fitted outside its partition (leakage checks 4–7)."),
        ("Final model", f"{final}: {rec['final_params'].replace(chr(34), '').strip('{}')}, n_cuts 9, min_coverage 5; "
                        f"threshold {thr:.2f}; positive class malignant."),
        ("Results", f"results/ ({n_hashes} hashed output files; figures in results/figures/)."),
        ("Clean-run evidence", " ".join(repro_log[2:3]) + " (verification/reproducibility_check.txt)."),
        *([("Member re-runs", "Each member re-ran the pipeline in their own GitHub Codespace (verification/rerun_*.txt): "
            + next(iter(RERUNS.values()))["same"] + " committed outputs byte-identical; the differing files are the figure "
            "images, whose bytes depend on the rendering machine.")] if ALL_RERUN else []),
        ("Entry points", "src/run_all.py → tests/check_leakage.py → tests/check_reproducibility.sh → report/build_docs.py "
                         "→ tests/check_report_numbers.py"),
    ], widths=(1.55, 4.72), size=9)

    # 11 --------------------------------------------------------------
    D.h1("11. AI use and accountability")
    D.p("Material AI use is disclosed here, as the project rules require. The team used **Claude (Anthropic), an AI assistant, "
        "through Claude Code**, on 16 December 2026. The team confirmed with the course instructor that this level of AI "
        "use is acceptable for the project.")
    D.table(["Activity", "Who", "Status"], [
        ["Dataset choice (Breast Cancer Wisconsin, Diagnostic)", "Team, before the AI-assisted session", "Done"],
        ["Course materials supplied (brief, tracker, template, lectures) and scope set", "Team", "Done"],
        ["Approval of the level of AI use", "Team, with the course instructor", "Confirmed"],
        ["Track and evaluation protocol within the CSE383 syllabus", "AI-assisted; accepted by the team", "Done"],
        ["Code: run_all.py, rule_list.py, supporting_kmeans.py, tests, build_docs.py", "AI-written", "Done; reviewed by automated checks"],
        ["Report, evidence matrix, ledger, defence questions", "AI-drafted", "Done"],
        ["Two external reviews of the drafts; fixes requested", "Team", "Done; fixes in change control"],
        ["Submission decisions: team details, cover date, sign-off statement", "Team", "Done"],
        ["Execution and automated verification (Appendix D)", "Run in the AI session", "Done"],
        ["Independent re-run of the pipeline and leakage checks (Appendix D)", "Each member, from their own GitHub account", "Done" if ALL_RERUN else "Pending"],
        ["Separate human-verification sign-offs", "–", "Not required by the course instructor; none recorded"],
        ["Understanding and defence of owned files", "Each member", "At the demo (pending)"],
    ], [3.0, 1.85, 1.42])
    D.caption("Table", "Separation of AI-assisted work, execution and human accountability.")
    D.p(f"**How numbers enter the report.** Most numbers are inserted by report/build_docs.py directly from results/; a few in "
        f"prose are derived in that script. tests/check_report_numbers.py then checks every decimal and percentage in the "
        f"final report against results/: {trace_head.split(': ', 1)[1]}. A match shows that a value exists in the outputs; "
        "the trace log lists every matching file so a reviewer can confirm the right source. AI output is not evidence by "
        "itself; the reproducible run is. The team remains responsible for methodology, provenance, correctness and "
        "reproducibility.")
    D.callout("Human verification", [
        "Separate human-verification sign-offs were not required by the course instructor, so this report records none. "
        + (f"Each member then re-ran the full pipeline and the leakage checks independently in their own GitHub Codespace "
           f"and committed the result from their own account ({', '.join(r['commit'] for r in RERUNS.values())}; Appendix D): "
           f"{next(iter(RERUNS.values()))['leak'].lower()} in both re-runs, and the same final test result. "
           if ALL_RERUN else "The automated checks in Appendix D were executed in the AI-assisted session. ")
        + "Both members remain accountable for the work and must be able to explain, "
        "interpret and modify their owned elements at the demo (Appendix B).",
    ])

    # 12 --------------------------------------------------------------
    D.h1("12. References")
    for t in [
        "W.N. Street, W.H. Wolberg and O.L. Mangasarian, \"Nuclear feature extraction for breast tumor diagnosis,\" IS&T/SPIE "
        "Int. Symp. on Electronic Imaging: Science and Technology, vol. 1905, pp. 861–870, 1993.",
        "W.H. Wolberg, W.N. Street and O.L. Mangasarian, \"Machine learning techniques to diagnose breast cancer from "
        "fine-needle aspirates,\" Cancer Letters, vol. 77, pp. 163–171, 1994.",
        "O.L. Mangasarian, W.N. Street and W.H. Wolberg, \"Breast cancer diagnosis and prognosis via linear programming,\" "
        "Operations Research, vol. 43, no. 4, pp. 570–577, 1995.",
        f"UCI Machine Learning Repository, Breast Cancer Wisconsin (Diagnostic), as documented in the scikit-learn "
        f"{card['sklearn_version']} dataset description.",
        "F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine Learning Research, vol. 12, "
        "pp. 2825–2830, 2011.",
        "P.J. Rousseeuw, \"Silhouettes: a graphical aid to the interpretation and validation of cluster analysis,\" Journal of "
        "Computational and Applied Mathematics, vol. 20, pp. 53–65, 1987 (cited in Lecture 12).",
        "A. Ayoub, CSE383 Data Mining lecture notes, Fall 2026/S91, MSA University: Lectures 1–6 and 8–12.",
    ]:
        D.bullet(t, 9.5)

    # appendices -------------------------------------------------------
    D.page_break()
    D.h1("Appendix A. Claim-to-evidence matrix")
    D.p(f"'Verified' means confirmed in this repository by an automated check, a regenerated output file or code/report "
        f"inspection, at code commit {commit_code}. Every row still needs the team's own confirmation before submission.", size=9.5)
    D.table(["ID", "Requirement / claim", "Artifact (repository path)", "Verification evidence", "Status", "Residual risk"],
            evidence_rows(), [0.38, 1.04, 1.85, 1.3, 0.7, 1.0], size=7.5, status_col=4)
    D.caption("Table", "Claim-to-evidence matrix (same content as the tracker).")

    D.h1("Appendix B. Contribution ledger and defence preparation")
    D.table(["Member", "Owned task", "Files / evidence", "Must be able to defend"], ledger_rows(),
            [1.1, 1.75, 1.92, 1.5], size=8, bold_first=True)
    D.caption("Table", "Contribution ledger. Ownership is individual: each member must be able to run, explain and modify their files.")
    D.table(["Member", "Type (CLO)", "Question", "Answer pointers"], defence_rows(), [0.9, 1.15, 2.07, 2.15], size=7.5)
    D.caption("Table", "Defence preparation (explain · interpret · modify). CLOs as in the project brief: LO1 preprocessing/"
                       "representation, LO2 classifier evaluation, LO3 unsupervised performance, LO4 field problem.")

    D.h1("Appendix C. Gap and leakage audit; change control")
    D.table(["Area", "Finding", "Risk", "Action"], audit_rows(), [1.0, 2.35, 0.9, 2.02], size=7.5, bold_first=True)
    D.caption("Table", "Open gaps and residual risks.")
    D.table(["Change after the first full run", "Reason", "Evidence regenerated?"], change_rows(), [3.27, 1.5, 1.5], size=8)
    D.caption("Table", "Change control. All changes were made after test results had first been seen; none altered the method, "
                       "grid, split, seed or threshold.")

    D.h1("Appendix D. Verification outputs")
    D.p("Verbatim outputs of the automated checks (files in verification/).", size=9.5)
    D.p("**tests/check_leakage.py**", size=9.5, after=2, keep=True)
    D.code(leak_log, size=7.5)
    D.p("**tests/check_reproducibility.sh**", size=9.5, after=2, keep=True)
    D.code(repro_log, size=7.5)
    for _name, r in RERUNS.items():
        D.p(f"**tests/member_rerun.py** by {_name} (commit {r['commit']}, GitHub account {r['account']})", size=9.5, after=2, keep=True)
        D.code(r["lines"], size=7.5)
    D.p("**tests/check_report_numbers.py** (full per-value log in verification/number_trace.txt)", size=9.5, after=2, keep=True)
    D.code([trace_head], size=7.5)

    D.h1("Appendix E. Team identification and milestones")
    D.kv(team_rows(), size=9.5)
    D.p("", after=4)
    D.table(["Checkpoint", "Target", "Evidence produced", "Status"], milestone_rows(),
            [0.95, 1.55, 3.0, 0.77], size=8.5, status_col=3, bold_first=True)
    D.caption("Table", "Milestone status (same as the tracker). *The tracker lists M6 in W14; the brief puts the demo in W15.")
    return D


# ====================================================================== TRACKER
TRACKER_TOC = [(1, "Team identification"), (1, "Milestones"), (1, "Claim-to-evidence matrix"),
               (1, "Contribution ledger"), (1, "Defence preparation"), (1, "Gap and leakage audit"),
               (1, "Pre-submission checklist"), (1, "Change control")]


def build_tracker(pages):
    D = Doc("Milestone & Evidence Tracker")
    D.toc_plan = TRACKER_TOC
    D.cover("Course Project — Milestone & Evidence Tracker",
            [("Project track", "Track S – supervised classification"), ("Repository", REPO + " (private); full contents in the submitted zip")])
    D.contents(pages)
    D.p(f"Team working document, updated at every checkpoint. Statuses reflect the evidence on 16 December 2026.", 9.5,
        italic=True, before=12, color=GREY)

    D.h1("Team identification")
    D.kv(team_rows(), size=9.5)
    D.p("", after=4)
    D.h1("Milestones")
    D.table(["Checkpoint", "Target", "Evidence produced", "Status"], milestone_rows(),
            [0.95, 1.55, 3.0, 0.77], size=8.5, status_col=3, bold_first=True)
    D.caption("Table", "*The tracker lists M6 in W14; the project brief puts the demo in W15. Confirm with the TA.")

    D.h1("Claim-to-evidence matrix")
    D.p(f"'Verified' = confirmed in the repository by an automated check, regenerated output or inspection at code commit "
        f"{commit_code}. Every row still needs the team's own confirmation.", size=9.5)
    D.table(["ID", "Requirement / claim", "Artifact (repository path)", "Verification evidence", "Status", "Residual risk"],
            evidence_rows(), [0.38, 1.04, 1.85, 1.3, 0.7, 1.0], size=7.5, status_col=4)
    D.caption("Table", "Claim-to-evidence matrix.")

    D.h1("Contribution ledger")
    D.table(["Member", "Owned task", "Files / evidence", "Must be able to defend"], ledger_rows(),
            [1.1, 1.75, 1.92, 1.5], size=8, bold_first=True)
    D.caption("Table", "Contribution ledger. Commit links are added by each member from their own account.")

    D.h1("Defence preparation")
    D.table(["Member", "Type (CLO)", "Question", "Answer pointers"], defence_rows(), [0.9, 1.15, 2.07, 2.15], size=7.5)
    D.caption("Table", "Explain · interpret · modify questions per member.")

    D.h1("Gap and leakage audit")
    D.table(["Area", "Finding", "Risk", "Action"], audit_rows(), [1.0, 2.35, 0.9, 2.02], size=7.5, bold_first=True)
    D.caption("Table", "Open gaps and residual risks.")

    D.h1("Pre-submission checklist")
    D.p("'Automated evidence' shows what this repository already demonstrates; the team must still tick each item themselves.", size=9.5)
    chk = [
        ("A. Code and leakage", [
            ("Run the complete pipeline from the documented setup", "README; verification/reproducibility_check.txt; verification/rerun_*.txt"),
            ("Dataset SHA-256 identity matches", "results/data_card.json"),
            ("Development/test indices disjoint", "leakage check 1"),
            ("All 50 outer folds use development rows only", "leakage check 2"),
            ("Inner CV runs inside outer training partitions", "leakage check 4"),
            ("Rule-list cut points fitted inside each training partition", "leakage check 5"),
            ("Threshold chosen on development out-of-fold scores only", "leakage check 6"),
            ("K-means scaler fitted on development rows only", "leakage check 7")]),
        ("B. Results", [
            ("Baseline and both classifiers reproduce", "results/cv_summary.csv; hashes"),
            ("Paired differences and seed sensitivity reproduce", "cv_paired_differences.csv; sensitivity_cv_seed.csv"),
            ("All three cost-ratio threshold runs reproduce", "threshold_cost_sensitivity.csv"),
            ("Test confusion matrix, metrics and bootstrap intervals reproduce", "test_metrics.csv; test_bootstrap_ci.csv"),
            ("K-means SSE, Silhouette, sizes and stability reproduce", "kmeans_*.csv"),
            ("Rule thresholds and coverage values match", "final_rule_list.txt")]),
        ("C. Report and evidence", [
            ("Every number in the report traces to an output", "verification/number_trace.txt"),
            ("Every figure matches its data", "results/figures/ regenerated by run_all.py"),
            ("Test-pass disclosure wording reviewed", "Report §5, §6.6"),
            ("Submitted commit and member-commit status recorded", "Report §10; Appendix B"),
            ("References and lecture attributions checked", "Report §12")]),
        ("D. Final gate and defence", [
            ("Exact submitted commit reproduces from a clean environment", "– (team, own machines)"),
            ("No placeholder remains in the submitted documents", "grep of the built PDFs (no placeholders)"),
            ("Each member can explain and modify one bounded element", "Defence preparation"),
            ("Frozen demonstration prepared", "– (team)")]),
    ]
    rows = []
    for grp, items in chk:
        rows.append([f"**{grp}**", "", ""])
        rows += [[it, ev, "☐"] for it, ev in items]
    D.table(["Item", "Automated evidence", "Team ☐"], rows, [3.2, 2.47, 0.6], size=8)
    D.caption("Table", "Checklist for the final submission gate.")

    D.h1("Change control")
    D.p("After M5 the scope is frozen. A change is accepted only when it removes a demonstrated correctness or "
        "reproducibility risk and the affected evidence is regenerated.", size=9.5)
    D.table(["Change after the first full run", "Reason", "Evidence regenerated?"], change_rows(), [3.27, 1.5, 1.5], size=8)
    D.caption("Table", "Change log. None of these changes altered the method, grid, split, seed or threshold.")
    return D


# ======================================================================= build (two-pass for page numbers)
def soffice_cmd():
    if os.environ.get("SOFFICE"):
        return shlex.split(os.environ["SOFFICE"])
    exe = shutil.which("soffice") or shutil.which("libreoffice")
    return [exe] if exe else None


def to_pdf(docx_path):
    cmd = soffice_cmd()
    if not cmd:
        return None
    subprocess.run(cmd + ["--headless", "--convert-to", "pdf", "--outdir", str(docx_path.parent), str(docx_path)],
                   check=True, capture_output=True)
    pdf = docx_path.with_suffix(".pdf")
    return pdf if pdf.exists() else None


def page_map(pdf, toc):
    if not pdf or not shutil.which("pdftotext"):
        return {}
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    pages = text.split("\f")
    norm = lambda s: re.sub(r"\s+", " ", s)
    found = {}
    for _, heading in toc:
        h = norm(heading).strip()
        for i, pg in enumerate(pages[2:], start=3):  # skip cover and contents
            lines = [norm(l).strip() for l in pg.splitlines()]
            if any(l == h or (l.startswith(h[:38]) and len(l) <= len(h) + 2) for l in lines):
                found[heading] = i  # heading must stand on its own line
                break
    return found


def build(builder, toc, name):
    out = ROOT / "report" / f"{name}.docx"
    with tempfile.TemporaryDirectory() as tmp:
        first = Path(tmp) / out.name
        builder({}).save(first)
        pages = page_map(to_pdf(first), toc)
    builder(pages).save(out)
    pdf = to_pdf(out)
    print(f"wrote {out.relative_to(ROOT)}" + (f" and {pdf.relative_to(ROOT)}" if pdf else " (no PDF: LibreOffice not found)")
          + f"; contents page numbers for {len(pages)}/{len(toc)} headings")


if __name__ == "__main__":
    build(build_report, REPORT_TOC, "CSE383_Project_Technical_Report")
    build(build_tracker, TRACKER_TOC, "CSE383_Project_Milestone_Evidence_Tracker")
