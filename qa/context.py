"""Build a compact, citable context for one question from its source files.

Non-generative only: parsing, keyword retrieval and schema summaries. Every snippet
carries the source ID and an original locator (sheet+cell, row number, page, feature).
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import sqlite3
import zipfile
from functools import lru_cache

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
STOP = set("""the and for with that this from what which into than then their there these those have has had
were was are is be been being does did done each other about after before between both could would should
using use used give gives given please check how many much more less most least only also just same
whether within without your our you can may might must per any all not but its it's they them we i a an of to in on at by
or as if so do is our out over under year years total value values file files source sources workbook dataset""".split())

GUIDE_HINT = re.compile(r"(guide|readme|analysis|note|attribution|derivation|metadata|catalogue|catalog|projection|record|publisher|dictionary)", re.I)
MAX_FILE_CHARS = 5000


def manifest():
    rows = list(csv.DictReader(open(DATA / "SourceManifest.csv", encoding="utf-8")))
    return {r["Source_ID"]: r for r in rows}


MANIFEST = manifest()


def tokens(text: str) -> list[str]:
    """Identifiers and content words from the question, most specific first."""
    ids = re.findall(r"[A-Za-z]*\d[\w./-]*|[A-Z]{2,}\w*", text)
    words = [w for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", text) if w.lower() not in STOP]
    seen, out = set(), []
    for t in ids + words:
        k = t.lower().strip("./-")
        if k and k not in seen and len(k) >= 2:
            seen.add(k)
            out.append(k)
    return out[:40]


def score(line: str, toks: list[str]) -> int:
    low = line.lower()
    return sum((3 if any(c.isdigit() for c in t) else 1) for t in toks if t in low)


def path_of(sid: str) -> pathlib.Path:
    return DATA / MANIFEST[sid]["File"]


# ---------- readers (cached per file) ----------

@lru_cache(maxsize=64)
def text_of(p: str) -> str:
    path = pathlib.Path(p)
    raw = path.read_bytes()
    txt = raw.decode("utf-8", errors="replace")
    if path.suffix.lower() in (".html", ".htm", ".xml", ".xsd", ".gml"):
        txt = re.sub(r"<script.*?</script>|<style.*?</style>", " ", txt, flags=re.S)
        if path.suffix.lower() in (".html", ".htm"):
            txt = re.sub(r"<[^>]+>", " ", txt)
        txt = re.sub(r"[ \t]+", " ", txt)
    return txt


@lru_cache(maxsize=32)
def pdf_pages(p: str) -> tuple[str, ...]:
    from pypdf import PdfReader
    try:
        return tuple((pg.extract_text() or "") for pg in PdfReader(p).pages)
    except Exception:
        return ()


def col_letter(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


@lru_cache(maxsize=16)
def sheet_lines(p: str) -> tuple[str, ...]:
    """Every non-empty row of every sheet as 'Sheet!A1=..; B1=..' lines."""
    import pandas as pd
    engine = "odf" if p.lower().endswith(".ods") else None
    try:
        book = pd.read_excel(p, sheet_name=None, header=None, engine=engine)
    except Exception as e:
        return (f"[unreadable spreadsheet: {e}]",)
    out = []
    for name, df in book.items():
        for r in range(len(df)):
            cells = []
            for c in range(df.shape[1]):
                v = df.iat[r, c]
                if v is None or (isinstance(v, float) and v != v):
                    continue
                cells.append(f"{col_letter(c)}{r + 1}={v}")
            if cells:
                out.append(f"sheet {name} row {r + 1}: " + "; ".join(cells))
    return tuple(out)


def csv_snippet(path: pathlib.Path, toks: list[str], budget: int) -> str:
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        header = f.readline().rstrip("\n")
        best, n, first = [], 0, []
        for n, line in enumerate(f, start=2):
            if n <= 6:
                first.append((n, line.rstrip("\n")))
            s = score(line, toks)
            if s:
                best.append((s, n, line.rstrip("\n")))
                if len(best) > 400:
                    best.sort(key=lambda x: -x[0])
                    best = best[:80]
    best.sort(key=lambda x: -x[0])
    rows = [(n, l) for _, n, l in best[:40]] or first
    body = "\n".join(f"row {n}: {l[:400]}" for n, l in sorted(rows))
    return f"columns: {header[:1500]}\ndata rows: {max(n - 1, 0)}\n{body}"[:budget]


def json_snippet(path: pathlib.Path, toks: list[str], budget: int) -> str:
    if path.stat().st_size > 60_000_000:
        return f"[large JSON {path.stat().st_size // 1_000_000} MB; not loaded in baseline]"
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return text_of(str(path))[:budget]
    feats = obj.get("features") if isinstance(obj, dict) else None
    if isinstance(feats, list):
        keys = sorted({k for f in feats[:500] for k in (f.get("properties") or {})})
        scored = []
        for i, f in enumerate(feats):
            props = json.dumps(f.get("properties") or {}, ensure_ascii=False)
            s = score(props, toks)
            if s:
                scored.append((s, i, props))
        scored.sort(key=lambda x: -x[0])
        pick = scored[:25] or [(0, i, json.dumps(f.get("properties") or {}, ensure_ascii=False)) for i, f in enumerate(feats[:5])]
        geom = {(f.get("geometry") or {}).get("type") for f in feats[:200]}
        crs = obj.get("crs")
        lines = [f"FeatureCollection: {len(feats)} features; geometry types {sorted(g for g in geom if g)}; crs {json.dumps(crs)[:200]}",
                 f"property keys: {keys[:80]}"]
        lines += [f"feature[{i}] properties: {p[:500]}" for _, i, p in sorted(pick, key=lambda x: x[1])]
        return "\n".join(lines)[:budget]
    txt = json.dumps(obj, ensure_ascii=False, indent=0)
    return focus(txt, toks, budget)


def focus(txt: str, toks: list[str], budget: int) -> str:
    if len(txt) <= budget:
        return txt
    lines = txt.splitlines()
    scored = sorted(((score(l, toks), i) for i, l in enumerate(lines)), reverse=True)
    keep = set(range(min(15, len(lines))))
    for s, i in scored[:60]:
        if s:
            keep.update(range(max(0, i - 1), min(len(lines), i + 2)))
    out, last = [], -2
    for i in sorted(keep):
        if i != last + 1:
            out.append("…")
        out.append(f"L{i + 1}: {lines[i][:400]}")
        last = i
    return "\n".join(out)[:budget]


def sqlite_snippet(path: pathlib.Path, toks: list[str], budget: int) -> str:
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        out = []
        for (name, sql) in con.execute("select name, sql from sqlite_master where type='table'"):
            if name.startswith(("sqlite_", "rtree_", "gpkg_")):
                continue
            n = con.execute(f'select count(*) from "{name}"').fetchone()[0]
            cols = [r[1] for r in con.execute(f'pragma table_info("{name}")')]
            out.append(f"table {name}: {n} rows; columns {cols[:40]}")
            rows = con.execute(f'select * from "{name}" limit 3').fetchall()
            out += [f"  sample: {tuple(str(v)[:60] for v in r)}" for r in rows]
        return "\n".join(out)[:budget]
    except Exception as e:
        return f"[sqlite unreadable: {e}]"


def zip_snippet(path: pathlib.Path, budget: int) -> str:
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            return f"zip with {len(names)} entries: {names[:40]}"[:budget]
    except Exception as e:
        return f"[zip unreadable: {e}]"


def file_block(sid: str, toks: list[str], budget: int) -> str:
    m = MANIFEST[sid]
    path = path_of(sid)
    ext = path.suffix.lower()
    try:
        if ext == ".csv":
            body = csv_snippet(path, toks, budget)
        elif ext in (".json", ".geojson"):
            body = json_snippet(path, toks, budget)
        elif ext in (".xlsx", ".xls", ".ods"):
            body = "\n".join(l for l in sheet_lines(str(path)))
            body = focus(body, toks, budget)
        elif ext == ".pdf":
            pages = pdf_pages(str(path))
            ranked = sorted(range(len(pages)), key=lambda i: -score(pages[i], toks))[:3]
            body = "\n".join(f"PAGE {i + 1}:\n{pages[i][:budget // 3]}" for i in sorted(ranked))
        elif ext in (".txt", ".md", ".html", ".htm", ".xml", ".xsd", ".gml", ".ifc"):
            if path.stat().st_size > 40_000_000:
                body = f"[large text file {path.stat().st_size // 1_000_000} MB]"
            else:
                body = focus(text_of(str(path)), toks, budget)
        elif ext in (".sqlite", ".gpkg", ".db"):
            body = sqlite_snippet(path, toks, budget)
        elif ext == ".zip":
            body = zip_snippet(path, budget)
        else:
            body = f"[binary {ext} file, {path.stat().st_size} bytes; not read by baseline]"
    except Exception as e:
        body = f"[error reading: {e}]"
    return f"=== {sid} · {m['Original_File']} · publisher {m['Publisher']}\n{body}"


def build(question: str, context: str, source_ids: list[str], max_chars: int = 26000) -> str:
    toks = tokens(question + " " + context)
    guides = [s for s in source_ids if GUIDE_HINT.search(MANIFEST[s]["Original_File"])]
    data = [s for s in source_ids if s not in guides]
    per_guide = 2500
    per_data = max(1500, (max_chars - per_guide * len(guides)) // max(1, len(data)))
    parts = [file_block(s, toks, per_guide) for s in guides] + [file_block(s, toks, min(per_data, MAX_FILE_CHARS * 2)) for s in data]
    return "\n\n".join(parts)[:max_chars]
