"""Traceability check: every decimal number and percentage in the report must come from results/.

    python tests/check_report_numbers.py report/CSE383_Project_Technical_Report.docx

Limitation: a match shows the value EXISTS in results/; a coincidental match in another file is
possible, so the log lists every file containing the value for a human to confirm the right one.
A value passes if it equals (at the precision printed) a number found in any file in results/,
its complement (1 - x), or x * 100 for percentages. The few values that are protocol constants
or simple derivations are listed in ALLOWED with the reason. Writes verification/number_trace.txt
and exits non-zero if any value cannot be traced.
"""
import re
import sys
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%|(?<![\w.])-?\d+\.\d+(?![\d.%])")
REF = re.compile(r"(Sections?|§|Table|Figure|Appendix|Lectures?|L)\s?\d+(\.\d+)?(\s?[–-]\s?\d+(\.\d+)?)?")
VERSION = re.compile(r"\d+\.\d+\.\d+")

# protocol constants and simple derivations that are not stored as numbers in results/
ALLOWED = {
    "0.50": "decision threshold (config / tie-break target)", "0.5": "decision threshold (config)",
    "0.00": "start of threshold grid (config THRESHOLDS)", "1.00": "end of threshold grid (config THRESHOLDS)",
    "0.01": "threshold grid step (config THRESHOLDS)", "0.1%": "tolerance used in kmeans_init_sensitivity.csv column name",
    "80%": "sub-sample fraction (config) / development share", "20%": "locked-test share (config TEST_SIZE)",
    "95%": "bootstrap interval level (config)", "100%": "maximum same-assignment share (kmeans_subsample_sensitivity.csv max = 1.0)",
    "0.024": "1 / 42 malignant test records, computed in build_docs.py",
}


def report_text(path):
    d = Document(path)
    parts = []
    for p in d.paragraphs:
        if p.style.name.startswith("Heading") or re.search(r"\t\d*$", p.text):
            continue  # headings and contents-page entries (text, tab, page number)
        parts.append(p.text)
    for t in d.tables:
        for row in t.rows:
            for c in row.cells:
                parts.append(c.text)
    text = "\n".join(parts)
    text = VERSION.sub(" ", text)  # software versions are checked against run_record.json separately
    return REF.sub(" ", text)


def pool():
    vals = {}
    for f in sorted(RES.rglob("*")):
        if f.suffix not in {".csv", ".txt", ".json"}:
            continue
        for m in re.finditer(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", f.read_text()):
            try:
                v = float(m.group())
            except ValueError:
                continue
            if abs(v) > 1e6:  # hashes, long integers: not report values
                continue
            for x in (v, 1 - v):
                vals.setdefault(x, set()).add(f.relative_to(ROOT).as_posix())
    return vals


def matches(tok, vals):
    pct = tok.endswith("%")
    s = tok.rstrip("%")
    dec = len(s.split(".")[1]) if "." in s else 0
    target = Decimal(s)
    q = Decimal(1).scaleb(-dec)
    found = set()
    for v, src in vals.items():
        for cand in ((v * 100, v) if pct else (v,)):
            dv = Decimal(repr(cand))
            if dv.quantize(q, ROUND_HALF_UP) == target or dv.quantize(q, ROUND_HALF_EVEN) == target:
                found |= src
    return "; ".join(sorted(found)) if found else None


def main(path):
    text = report_text(path)
    toks = sorted({m.group() for m in NUM.finditer(text)}, key=lambda t: float(t.rstrip("%")))
    vals = pool()
    lines, bad = [], []
    traced = allowed = 0
    for t in toks:
        if t in ALLOWED:
            allowed += 1
            lines.append(f"{t:>10}  CONSTANT  {ALLOWED[t]}")
            continue
        src = matches(t, vals)
        if src:
            traced += 1
            lines.append(f"{t:>10}  traced    {src}")
        else:
            bad.append(t)
            lines.append(f"{t:>10}  UNTRACED")
    head = (f"Number trace for {Path(path).name}: {len(toks)} distinct decimal/percentage values; "
            f"{traced} traced to results/, {allowed} protocol constants, {len(bad)} untraced")
    out = ROOT / "verification"
    out.mkdir(exist_ok=True)
    (out / "number_trace.txt").write_text(head + "\n" + "\n".join(lines) + "\n")
    print(head)
    if bad:
        print("UNTRACED:", ", ".join(bad))
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
