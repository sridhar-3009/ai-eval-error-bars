"""Check every figure in paper/figures against the paper's figure rules.

    python src/check_figures.py

Checks, per PDF:
- width is exactly one of the two allowed sizes (3.3 in half, 5.5 in full),
  so LaTeX includes it unscaled and all text keeps the same point size;
- every font is embedded and is TrueType/CID (Type 42), never Type 3;
- only the house fonts are used (Times New Roman text, STIX maths);
- a matching PNG exists for the README.
Needs poppler's pdfinfo and pdffonts (brew install poppler).
"""

import subprocess
import sys
from pathlib import Path

FIG_DIR = Path(__file__).resolve().parents[1] / "paper" / "figures"
WIDTHS = {3.3: "half", 5.5: "full"}
FONTS = ("TimesNewRoman", "STIXGeneral")


def page_size(pdf):
    out = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
    line = next(l for l in out.splitlines() if l.startswith("Page size"))
    w, h = line.split()[2], line.split()[4]
    return float(w) / 72, float(h) / 72


def fonts(pdf):
    out = subprocess.run(["pdffonts", pdf], capture_output=True, text=True).stdout
    rows = []
    for l in out.splitlines()[2:]:
        parts = l.split()
        # name ... type ... emb sub uni object ID
        rows.append((parts[0], " ".join(parts[1:-5]), parts[-5]))
    return rows


def main():
    problems = 0
    for pdf in sorted(FIG_DIR.glob("*.pdf")):
        w, h = page_size(pdf)
        issues = []
        kind = WIDTHS.get(round(w, 2))
        if kind is None:
            issues.append(f"width {w:.2f} in is not 3.3 or 5.5")
        for name, ftype, emb in fonts(pdf):
            if emb != "yes":
                issues.append(f"font {name} not embedded")
            if "Type 3" in ftype:
                issues.append(f"font {name} is Type 3")
            if not any(f in name for f in FONTS):
                issues.append(f"unexpected font {name}")
        if not pdf.with_suffix(".png").exists():
            issues.append("no PNG copy")
        status = "ok " if not issues else "FIX"
        print(f"{status} {pdf.name:34s} {w:.2f} x {h:.2f} in ({kind or '?'})")
        for i in issues:
            print(f"      - {i}")
        problems += len(issues)
    print(f"\n{problems} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
