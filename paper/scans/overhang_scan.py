"""Overhang scan of a two-column PDF: horizontal rules (tables) and text lines that leave the text block or their column.

Usage: python overhang_scan.py paper.pdf [tolerance_pt=1.5]
The text block and the gutter are measured from the body text itself (the most common left and right edges of text lines).
Reports, per page, every table rule (longer than 180 pt, at least three of the same extent on the page) and every text line that ends outside the block, or that belongs
to one column and crosses into the gutter. Exit code 1 if anything is flagged.
"""
import sys
from collections import Counter
import pymupdf as fitz

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
pdf = sys.argv[1]; tol = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
doc = fitz.open(pdf)
lefts, rights, lefts_r, rights_l = Counter(), Counter(), Counter(), Counter()
for pg in doc:
    for b in pg.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            x0, y0, x1, y1 = l["bbox"]
            if y1 < 60 or y0 > pg.rect.height - 45 or not (200 < x1 - x0 < 260):          # full lines of body text in one column
                continue
            if x0 < pg.rect.width / 2 - 100:
                lefts[round(x0)] += 1; rights_l[round(x1)] += 1
            else:
                lefts_r[round(x0)] += 1; rights[round(x1)] += 1
W = doc[0].rect.width; mid = W / 2
L0 = lefts.most_common(1)[0][0]; R1 = rights.most_common(1)[0][0]; L1 = rights_l.most_common(1)[0][0]; R0 = lefts_r.most_common(1)[0][0]
print(f"text block {L0}-{R1} pt; left column ends {L1}, right column starts {R0}; page {W:.0f} pt")
flags = 0
for i, pg in enumerate(doc):
    H = pg.rect.height; rules = []
    for d in pg.get_drawings():
        for it in d["items"]:
            if it[0] == "l":
                p, q = it[1], it[2]
                if abs(p.y - q.y) < 0.5 and abs(p.x - q.x) > 180:
                    rules.append((min(p.x, q.x), max(p.x, q.x), p.y))
            elif it[0] == "re":
                r = it[1]
                if r.height < 1.5 and r.width > 180:
                    rules.append((r.x0, r.x1, r.y0))
    seen = set(); cnt = Counter((round(x0), round(x1)) for x0, x1, y in rules)       # a table has at least three rules of the same extent; the frame of a plot has two
    for x0, x1, y in sorted(rules, key=lambda r: r[2]):
        key = (round(x0), round(x1))
        if key in seen or y < 60 or y > H - 45 or cnt[key] < 3:
            continue
        seen.add(key); wide = x0 < mid - 20 and x1 > mid + 20; msg = []
        if x0 < L0 - tol: msg.append(f"{L0 - x0:.0f} pt past the left margin")
        if x1 > R1 + tol: msg.append(f"{x1 - R1:.0f} pt past the right margin")
        if not wide and x1 <= mid + 20 and x1 > L1 + tol: msg.append(f"{x1 - L1:.0f} pt into the gutter")
        if not wide and x0 >= mid - 20 and x0 < R0 - tol: msg.append(f"{R0 - x0:.0f} pt into the gutter")
        if msg:
            flags += 1; print(f"p{i + 1:02d} rule {x0:.1f}-{x1:.1f} at y={y:.0f}: " + "; ".join(msg))
    for b in pg.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            x0, y0, x1, y1 = l["bbox"]; s = "".join(sp["text"] for sp in l["spans"]).strip()
            if not s or y1 < 60 or y0 > H - 45:
                continue
            if x1 > R1 + 3 * tol or x0 < L0 - 3 * tol:
                flags += 1; print(f"p{i + 1:02d} text {x0:.0f}-{x1:.0f} at y={y0:.0f}: '{s[:60]}'")
print(f"pages {len(doc)}; flagged {flags}")
sys.exit(1 if flags else 0)
