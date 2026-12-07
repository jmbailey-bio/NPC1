"""Typeset the local NPC1 manuscript with headless Chrome, then render every page for inspection."""

import base64
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import markdown
import pymupdf

ROOT = Path(__file__).resolve().parent
STEM = "NPC1_Translational_Pharmacology_Preprint"
TITLE = "Niemann-Pick disease type C: functional genomics, alternating-access sterol-tunnel SASA, and lysosomal-pH oxysterol design"
SUBJECT = "Niemann-Pick disease type C translational pharmacology: 2024-2026 human functional genomics audit, 960-point NPC1/NPC2 SASA analysis, and dual-pH oxysterol vector design"
CSS = """
@page {
  size: letter; margin: 0.60in 0.72in 0.63in;
  @bottom-left { content: "BAILEY   /   NPC1 TRANSLATIONAL PHARMACOLOGY"; font: 7pt Arial; color: #586c73; }
  @bottom-right { content: counter(page); font: 8pt Arial; color: #586c73; }
}
* {box-sizing: border-box}
html {font-family: Georgia, serif; font-size: 10.3pt; line-height: 14.25pt; color: #172c35}
body {margin: 0}
h1,h2,h3,.byline,.meta,th {font-family: Arial, sans-serif}
h1 {font-size: 20.5pt; line-height: 1.12; letter-spacing: -.4pt; color:#103a42; margin: 5pt 0 10pt}
h2 {font-size: 14.8pt; line-height:1.16; margin: 12pt 0 7pt; color: #154950}
h2,h3 {break-after: avoid; page-break-after: avoid}
h3 + p, .table-note {break-after: avoid; page-break-after: avoid}
.table-note {margin: 2pt 0 5pt; font: 8.8pt/1.32 Arial, sans-serif; color: #425b64}
h3 {font-size: 11pt; margin:11pt 0 3pt; color:#19565b}
p {margin:5pt 0 7pt; orphans: 2; widows: 2}
ul {padding-left: 16pt; margin: 5pt 0 8pt}
ul li {margin: 0 0 4pt; break-inside: avoid}
hr {border: none; border-top: 1px solid #d4e0e2; margin: 8pt 0 10pt}
.byline {font-size: 11.4pt; font-weight: bold; margin:0}
.meta {font-size: 8.8pt; line-height:1.45; color:#52656e; margin:3pt 0 12pt}
a {color:#105c67; text-decoration:none; hyphens: none}
table {border-collapse:collapse; width:100%; margin:7pt 0; font: 8.2pt/1.28 Arial,sans-serif}
.keep-table {break-inside: avoid; page-break-inside: avoid}
thead {display:table-header-group}
tr {break-inside:avoid; page-break-inside:avoid}
th {text-align:left; color:#164c52; background:#e6efed; border-bottom:1px solid #70a098}
td, th {padding:3.4pt 4.5pt; vertical-align:top}
td {border-bottom:.5pt solid #dae2e4}
figure {margin:8pt 0 7pt; break-inside:avoid}
figure img {display:block;width:100%;height:auto}
figure.chemistry img {width:100%;margin:0 auto}
figcaption {font:8.8pt/1.32 Arial,sans-serif; color:#425b64; margin:4pt 0}
code {font-size:8pt;hyphens: none}
.nowrap,sup,sub {white-space: nowrap}
sup,sub {line-height: 0}
ol {padding-left: 18pt; margin:5pt 0; font-size:8.6pt; line-height:1.23}
ol li {margin:0 0 1.8pt; break-inside:avoid}
"""


def embed(match):
    name = match[1]
    path = (ROOT / name).resolve()
    if ROOT not in path.parents or not path.is_file():
        raise ValueError(name)
    encoded = base64.b64encode(path.read_bytes()).decode()
    return f'src="data:image/png;base64,{encoded}"'


_SUP_TRANS = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "−0123456789")
_MONTHS = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
)
_NOWRAP_RE = re.compile(
    r"(?:"
    # 1. Statistical equalities/inequalities with optional range or scientific notation
    r"\b(?:MW\s+p|[pq](?:_panel)?|mw_q|ρ|r)\s*(?:&lt;|&gt;|[=<>≤≥])\s*[+−-]?\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?|\s*×\s*10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)?"
    # 2. Standalone scientific notation
    r"|[+−-]?\d+(?:\.\d+)?\s*×\s*10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+"
    # 3. Sample sizes / denominators
    r"|\b(?:m_panel|[Nnm])\s*=\s*\d+(?:,\d+)*(?:\s+vs\s+\d+(?:,\d+)*)?"
    # 3b. Panel q shorthand without =, and ray-clearance / log2 / contrast expressions
    r"|\bq_panel\s+[+−-]?\d+(?:\.\d+)?(?:\s*×\s*10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)?"
    r"|\bd\d+\s*=\s*\d+(?:\.\d+)?\s*Å"
    r"|\blog₂\(count \+ 1\)"
    r"|\bm_g\s*[−-]\s*nt_mean\b"
    r"|[+−-]?\d+(?:\.\d+)?\s*→\s*[+−-]?\d+(?:\.\d+)?"
    r"|\b(?:NPC\+FTY\s+vs\s+(?:NPC|CTRL)|LLOMe\s+vs\s+DMSO)\b"
    r"|\b\d+(?:\.\d+)?×\s+6W5T\b"
    r"|\b\d+(?:,\d+)*-residue\b"
    r"|\b\d+-(?:mo|wk|yr)\b"
    # 4. Full and abbreviated dates
    r"|\b\d{1,2}\s+" + _MONTHS + r"(?:\s+\d{4})?\b"
    r"|\b" + _MONTHS + r"\s+\d{4}\b"
    # 5. Descriptor comparisons
    r"|\b(?:TPSA|MW|cLogP|charge|HBD|HBA)\s+[+−-]?\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?)?\s+vs\s+[+−-]?\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?)?(?:\s*Å²)?"
    # 5b. Single descriptor pairs
    r"|\b(?:TPSA|MW|cLogP|charge|HBD|HBA)\s+[+−-]?\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?)?(?:\s*Å²)?"
    # 6. Preposition or delta + inequality + number + unit
    r"|(?:ΔSASA|Δ)\s*(?:&lt;|&gt;|[≤≥<>])\s*[+−-]?\d+(?:\.\d+)?(?:\s*Å²)?"
    r"|(?:\bat\s+)?(?:&lt;|&gt;|[≤≥<>])\s*[+−-]?\d+(?:,\d+)*(?:\.\d+)?(?:\s*(?:mg/kg/day|mg/kg|mg|g/day|nM|mM|µM|µg/mL|g/L|Å²?|%|days|weeks|wk|months|mo|years|yr|h))?"
    # 6b. "vs median" comparisons
    r"|\bvs\s+median\s+[+−-]?\d+(?:\.\d+)?%?"
    # 7. Delta / change values
    r"|(?:\bdelta|ΔSASA|Δ)\s*[+−-]?\d+(?:\.\d+)?(?:\s*Å²)?"
    # 8. Plus-minus estimates
    r"|(?<![\w.])[+−-]?\d+(?:\.\d+)?\s*±\s*\d+(?:\.\d+)?(?:\s*(?:g/L|µM|points|pts/yr))?"
    # 9. Numeric vs comparisons
    r"|(?<![\w.])[+−-]?\d+(?:,\d+)*(?:\.\d+)?%?\s+vs\s+[+−-]?\d+(?:,\d+)*(?:\.\d+)?%?(?:\s*(?:Å²?|µM|nM|mM|g/L|mg|mg/kg|hours|h))?"
    # 10. Confidence intervals and numeric ranges with units
    r"|(?:95% CI\s+)?[+−-]?\d+(?:\.\d+)?(?:\s*[–]\s*|\s+to\s+)[+−-]?\d+(?:\.\d+)?(?:\s*(?:percentage points|Å²?|%|pp|nM|mM|µM|g/day|mg/kg/day|mg/kg|mg|µg/mL|hours|h|days|weeks|wk|months|mo|years|yr|log₂\s+units))?"
    # 11. Numbers with units and N-fold tokens
    r"|(?<![\w.])\d+(?:\.\d+)?-fold\b"
    r"|(?<![\w.])[+−-]?\d+(?:,\d+)*(?:\.\d+)?\s*(?:log₂\s+units|percentage points|pts/yr|g/day|mg/kg/day|mg/kg|mg|nM|mM|µM|µg/mL|g/L|Å²?|hours|h|days|weeks|wk|months|mo|years|seconds|s|yr|pp)\b"
    # 12. Strict identifiers and compound/table/figure tokens
    r"|NPC1-OPT-\d+(?:–\d+)?"
    r"|\benableIndirect:\s+false\b"
    r"|\bpH\s+\d+(?:\.\d+)?"
    r"|\b(?:PMID|DOI|PDB|GSE|NCT|ISRCTN|Table|Figure)\s+[A-Za-z0-9._/()-]+"
    # 13. Chemical and hyphenated named tokens that must never split across lines
    r"|\b(?:Niemann-Pick|5α-25-HC|5α-cholestane-3β,25-diol|25-hydroxycholesterol|24\(S\)-hydroxycholesterol|3β-hydroxyl|Oxygen-nitrogen_single_bond|2-hydroxyacetamido|2-aminoacetamido|\(2-amino-2-oxoethyl\)amino|sulfamoylamino|sulfamoyloxy|bromo-itraconazole|bis-sterol|alternating-access|coordinate-matched|coordinate-completeness-matched|dual-pH|lysosomal-pH|IB1001-301|NPC-002|VTS-270|U18666A|JM046|C26–H262|O1–HO1|O2–HO2|C3–H3|O1–H1|5DNPCCSS|R4DNPCCSS|17D-NPC-CSS|4D-NPC-SS|5D-NPC-SS|NPC-SS|X-ray|cryo-EM|non-vesicular|post-hoc|loop-1|loop-2|8-site|dimorphite-dl)\b"
    r")"
)


def _format_sub_sup(text):
    text = re.sub(
        r"(\d+(?:\.\d+)?)\s*×\s*10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        lambda m: f"{m.group(1)} × 10<sup>{m.group(2).translate(_SUP_TRANS)}</sup>",
        text,
    )
    text = text.replace("log₂", "log<sub>2</sub>").replace("log₁₀", "log<sub>10</sub>")
    text = re.sub(r"\bq_panel\b", "q<sub>panel</sub>", text)
    text = re.sub(r"\bm_panel\b", "m<sub>panel</sub>", text)
    text = re.sub(r"\bmw_q\b", "q<sub>MW</sub>", text)
    text = text.replace("⁻/⁻", "<sup>−/−</sup>")
    return text


def _wrap_nowrap(match):
    return f'<span class="nowrap">{_format_sub_sup(match.group(0))}</span>'


def main():
    md = (ROOT / (STEM + ".md")).read_text(encoding="utf-8")
    rendered = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists"])
    rendered = re.sub(r'src="(figures/[^"]+)"', embed, rendered)
    # Keep Table 4 (Data and code availability) intact on a single page
    rendered = re.sub(
        r"(<h3>Table 4\.[^<]*</h3>\s*(?:<p class=\"table-note\">.*?</p>\s*)?<table>.*?</table>)",
        r'<div class="keep-table">\1</div>',
        rendered,
        flags=re.DOTALL,
    )
    # Also fix <em>Npc1</em><sup>−/−</sup> formatting cleanly
    rendered = rendered.replace("<em>Npc1</em>⁻/⁻", '<span class="nowrap"><em>Npc1</em><sup>−/−</sup></span>')

    # Pass 1: glue inline bracket citations to the preceding token via &nbsp;
    bits = re.split(r"(<[^>]*>)", rendered)
    for i in range(0, len(bits), 2):
        bits[i] = re.sub(
            r"(\S+)\s+(\[\d+(?:(?:\s*,\s*|[–\-])\d+)*\][.,;:]?)",
            r'\1&nbsp;<span class="nowrap">\2</span>',
            bits[i],
        )
    rendered = "".join(bits)

    # Pass 2: wrap prioritized non-breaking scientific spans in a single pass per text node
    bits = re.split(r"(<[^>]*>)", rendered)
    in_code = False
    for i, chunk in enumerate(bits):
        if i % 2 == 1:
            low = chunk.lower()
            if low.startswith("<code"):
                in_code = True
            elif low.startswith("</code"):
                in_code = False
            continue
        if in_code or not chunk:
            continue
        out = []
        pos = 0
        for m in _NOWRAP_RE.finditer(chunk):
            if m.start() > pos:
                out.append(_format_sub_sup(chunk[pos : m.start()]))
            out.append(_wrap_nowrap(m))
            pos = m.end()
        if pos < len(chunk):
            out.append(_format_sub_sup(chunk[pos:]))
        bits[i] = "".join(out)

    doc = (
        '<!doctype html><html><head><meta charset="utf-8"><meta name="author" content="Jacob M. Bailey"><title>'
        + TITLE
        + "</title><style>"
        + CSS
        + "</style></head><body>"
        + "".join(bits)
        + "</body></html>"
    )
    chrome = (
        os.environ.get("CHROME_BIN")
        or shutil.which("google-chrome")
        or shutil.which("chromium")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    dest = ROOT / (STEM + ".pdf")
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="npc1-print-") as tmp:
        page = Path(tmp) / "preprint.html"
        page.write_text(doc, encoding="utf-8")
        pdf = Path(tmp) / "preprint.pdf"
        subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                "--disable-extensions",
                "--user-data-dir=" + tmp + "/profile",
                "--print-to-pdf=" + str(pdf),
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
        if not pdf.exists():
            raise RuntimeError("Chrome did not produce a PDF")
        shutil.copyfile(pdf, dest)

    audit = ROOT / ".cache" / "rendered"
    audit.mkdir(parents=True, exist_ok=True)
    for old in audit.glob("page-*.png"):
        old.unlink()
    with pymupdf.open(dest) as pdf:
        meta = dict(pdf.metadata)
        meta["author"] = "Jacob M. Bailey"
        meta["title"] = TITLE
        meta["subject"] = SUBJECT
        pdf.set_metadata(meta)
        pdf.saveIncr()
        for i, page in enumerate(pdf, 1):
            txt = page.get_text().strip()
            if len(txt) < 60:
                raise ValueError(f"Empty page {i}")
            if "class=" in txt or "<span" in txt:
                raise ValueError(f"Raw HTML leaked onto page {i}")
            page.get_pixmap(dpi=150, alpha=False).save(audit / f"page-{i:02}.png")
        print(f"{len(pdf)} PDF pages rendered at 150 dpi.")


if __name__ == "__main__":
    main()
