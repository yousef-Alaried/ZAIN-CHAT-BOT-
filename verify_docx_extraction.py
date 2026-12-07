"""
verify_docx_extraction.py
─────────────────────────────────────────────────────────────────────────────
Checks that what your RAG pipeline extracts from each .docx matches the
actual content of the original Word document.

HOW TO RUN
──────────────────────────────────────────────────────────────────────────────
    pip install python-docx langchain-community unstructured rich

    python verify_docx_extraction.py                    # scans ./documents/
    python verify_docx_extraction.py --dir /path/docs   # custom folder
    python verify_docx_extraction.py --file plan.docx   # single file
    python verify_docx_extraction.py --save report.txt  # save report to file

OUTPUT
──────────────────────────────────────────────────────────────────────────────
For each .docx file you get:
  ✅ PASS   — extracted text covers ≥ 90 % of the original content
  ⚠️  WARN   — 70–90 % coverage (some content may be missing)
  ❌ FAIL   — < 70 % coverage (significant data loss)

Then a detailed diff showing exactly what is MISSING from the extraction.
"""

import argparse
import os
import sys
import re
import glob
from pathlib import Path
from difflib import SequenceMatcher

# ── optional rich for coloured output ────────────────────────────────────────
try:
    from rich.console import Console
    from rich.table   import Table
    from rich.panel   import Panel
    from rich         import print as rprint
    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    console  = None


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — Read the ORIGINAL .docx (ground truth) via python-docx
# ══════════════════════════════════════════════════════════════════════════════
def read_original_docx(filepath: str) -> dict:
    """
    Extracts content directly from the docx XML using python-docx.
    Returns:
        {
            "paragraphs": [...],   # list of paragraph strings
            "tables":     [...],   # list of table strings (rows joined)
            "full_text":  str,     # everything concatenated
            "word_count": int,
            "char_count": int,
        }
    """
    try:
        from docx import Document
        from docx.oxml.ns import qn
    except ImportError:
        print("ERROR: pip install python-docx")
        sys.exit(1)

    doc        = Document(filepath)
    paragraphs = []
    tables     = []

    # ── Paragraphs ────────────────────────────────────────────────────────────
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)

    # ── Tables ────────────────────────────────────────────────────────────────
    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            rows.append(" | ".join(cells))
        table_text = "\n".join(rows)
        if table_text.strip():
            tables.append(table_text)

    # ── Headers / Footers ─────────────────────────────────────────────────────
    header_texts = []
    footer_texts = []
    for section in doc.sections:
        for hdr_para in section.header.paragraphs:
            t = hdr_para.text.strip()
            if t:
                header_texts.append(t)
        for ftr_para in section.footer.paragraphs:
            t = ftr_para.text.strip()
            if t:
                footer_texts.append(t)

    full_text = "\n".join(paragraphs + tables + header_texts + footer_texts)
    return {
        "paragraphs"  : paragraphs,
        "tables"      : tables,
        "headers"     : header_texts,
        "footers"     : footer_texts,
        "full_text"   : full_text,
        "word_count"  : len(full_text.split()),
        "char_count"  : len(full_text),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — Read what the RAG loader actually extracts
# ══════════════════════════════════════════════════════════════════════════════
def read_via_langchain(filepath: str) -> dict:
    """
    Mimics the exact loading code used in zain_rag_server_v3.py.
    Returns the same structure as read_original_docx.
    """
    try:
        from langchain_community.document_loaders import UnstructuredWordDocumentLoader
    except ImportError:
        print("ERROR: pip install langchain-community unstructured")
        sys.exit(1)

    try:
        docs = UnstructuredWordDocumentLoader(
            filepath, mode="elements", strategy="hi_res"
        ).load()
    except Exception as e:
        print(f"  hi_res failed ({e}), falling back to fast strategy")
        docs = UnstructuredWordDocumentLoader(filepath, mode="elements").load()

    full_text = "\n\n".join(
        doc.page_content for doc in docs if doc.page_content.strip()
    )
    return {
        "full_text" : full_text,
        "word_count": len(full_text.split()),
        "char_count": len(full_text),
        "elements"  : len(docs),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — Compare & find missing content
# ══════════════════════════════════════════════════════════════════════════════
def _normalize(text: str) -> str:
    """Lowercase + collapse whitespace for fuzzy comparison."""
    return re.sub(r'\s+', ' ', text.lower()).strip()


def coverage_score(original: str, extracted: str) -> float:
    """
    What fraction of the original content is present in the extraction?
    Uses token-level overlap (Jaccard similarity on word sets).
    """
    orig_words = set(_normalize(original).split())
    extr_words = set(_normalize(extracted).split())
    if not orig_words:
        return 1.0
    return len(orig_words & extr_words) / len(orig_words)


def find_missing_paragraphs(original: dict, extracted_text: str) -> list:
    """
    Returns a list of paragraphs/table rows from the original that are
    NOT present (or poorly represented) in the extracted text.
    """
    missing = []
    ext_norm = _normalize(extracted_text)

    all_original_chunks = original["paragraphs"] + original["tables"] + \
                          original["headers"]     + original["footers"]

    for chunk in all_original_chunks:
        if not chunk.strip():
            continue
        chunk_norm = _normalize(chunk)
        # Check if at least 60% of the chunk's words appear in the extraction
        chunk_words = set(chunk_norm.split())
        if not chunk_words:
            continue
        matched = sum(1 for w in chunk_words if w in ext_norm)
        ratio   = matched / len(chunk_words)
        if ratio < 0.6:
            missing.append({
                "original_text" : chunk,
                "match_ratio"   : ratio,
                "type"          : "table" if "|" in chunk else "paragraph",
            })

    return missing


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 4 — Report
# ══════════════════════════════════════════════════════════════════════════════
PASS_THRESHOLD = 0.90
WARN_THRESHOLD = 0.70


def status_label(score: float) -> str:
    if score >= PASS_THRESHOLD:
        return "✅ PASS"
    elif score >= WARN_THRESHOLD:
        return "⚠️  WARN"
    else:
        return "❌ FAIL"


def verify_file(filepath: str, verbose: bool = True) -> dict:
    filename = Path(filepath).name
    print(f"\n{'─'*70}")
    print(f"📄 {filename}")
    print(f"{'─'*70}")

    # Read both sources
    original  = read_original_docx(filepath)
    extracted = read_via_langchain(filepath)

    # Score
    score   = coverage_score(original["full_text"], extracted["full_text"])
    status  = status_label(score)
    missing = find_missing_paragraphs(original, extracted["full_text"])

    print(f"  Original  : {original['word_count']:,} words  |  {original['char_count']:,} chars")
    print(f"  Extracted : {extracted['word_count']:,} words  |  {extracted['char_count']:,} chars  |  {extracted['elements']} elements")
    print(f"  Coverage  : {score*100:.1f}%   {status}")

    if missing:
        print(f"\n  🔴 {len(missing)} chunks missing or poorly extracted:")
        for i, m in enumerate(missing[:20], 1):   # cap at 20 lines
            label = "[TABLE] " if m["type"] == "table" else "[TEXT]  "
            ratio = m["match_ratio"]
            preview = m["original_text"][:120].replace("\n", " ")
            print(f"    {i:2}. {label}({ratio*100:.0f}% matched)  {preview}")
        if len(missing) > 20:
            print(f"    ... and {len(missing) - 20} more (use --verbose for all)")
    else:
        print("  ✅ All paragraphs and tables are present in the extraction.")

    return {
        "file"     : filename,
        "score"    : score,
        "status"   : status,
        "missing"  : missing,
        "original" : original,
        "extracted": extracted,
    }


def print_summary(results: list, save_path: str = None):
    lines = []
    lines.append("\n" + "═"*70)
    lines.append("  SUMMARY")
    lines.append("═"*70)

    passed = sum(1 for r in results if r["score"] >= PASS_THRESHOLD)
    warned = sum(1 for r in results if WARN_THRESHOLD <= r["score"] < PASS_THRESHOLD)
    failed = sum(1 for r in results if r["score"] < WARN_THRESHOLD)

    lines.append(f"  Total files : {len(results)}")
    lines.append(f"  ✅ PASS      : {passed}")
    lines.append(f"  ⚠️  WARN      : {warned}")
    lines.append(f"  ❌ FAIL      : {failed}")
    lines.append("")

    for r in sorted(results, key=lambda x: x["score"]):
        bar_len = int(r["score"] * 20)
        bar     = "█" * bar_len + "░" * (20 - bar_len)
        lines.append(f"  {r['status']}  {r['score']*100:5.1f}%  [{bar}]  {r['file']}")

    lines.append("")

    # Recommendations
    if failed > 0 or warned > 0:
        lines.append("  📋 RECOMMENDATIONS:")
        for r in results:
            if r["score"] < PASS_THRESHOLD:
                lines.append(f"\n  ➤ {r['file']}")
                if r["extracted"]["word_count"] == 0:
                    lines.append("    • Loader returned EMPTY — file may be corrupt or protected.")
                    lines.append("    • Try opening in Word and re-saving as .docx.")
                else:
                    missing_tables = [m for m in r["missing"] if m["type"] == "table"]
                    missing_text   = [m for m in r["missing"] if m["type"] == "paragraph"]
                    if missing_tables:
                        lines.append(f"    • {len(missing_tables)} TABLE(S) missing from extraction.")
                        lines.append("      → Add table extraction via python-docx in your ingest pipeline.")
                        lines.append("      → See the fix below (add_docx_table_extraction).")
                    if missing_text:
                        lines.append(f"    • {len(missing_text)} TEXT PARAGRAPH(S) missing.")
                        lines.append("      → May be inside text boxes, shapes, or headers.")
                        lines.append("      → Consider switching to python-docx extractor (fix below).")

    output = "\n".join(lines)
    print(output)

    if save_path:
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(output)
        print(f"\n  📝 Report saved to: {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  BONUS: Drop-in python-docx extractor for your server
#  (Use this in ingest_documents if Unstructured is dropping content)
# ══════════════════════════════════════════════════════════════════════════════
REPLACEMENT_EXTRACTOR = '''
# ─────────────────────────────────────────────────────────────────────────────
#  DROP-IN FIX for zain_rag_server_v3.py
#  Replace the DOCX block in ingest_documents() with this if
#  UnstructuredWordDocumentLoader drops content.
# ─────────────────────────────────────────────────────────────────────────────

def extract_docx_text(filepath: str) -> str:
    """
    Extracts ALL content from a .docx using python-docx:
      - Paragraphs (preserves headings and body text)
      - Tables (converted to markdown-style rows)
      - Headers and footers
    This is more reliable than UnstructuredWordDocumentLoader for Arabic
    content and complex table layouts.
    """
    from docx import Document
    doc   = Document(filepath)
    parts = []

    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            parts.append(" | ".join(cells))

    for section in doc.sections:
        for p in section.header.paragraphs:
            if p.text.strip():
                parts.append(p.text.strip())
        for p in section.footer.paragraphs:
            if p.text.strip():
                parts.append(p.text.strip())

    return "\\n\\n".join(parts)


# THEN replace the DOCX block in ingest_documents() with:

    for fp in glob.glob(os.path.join(directory, "**/*.docx"), recursive=True):
        print(f"  [DOCX] {fp}")
        full_text = extract_docx_text(fp)
        if full_text:
            docx_plan_name = _plan_name_from_source(fp)
            l1_all.extend(build_hierarchical_chunks(
                text=full_text, source_path=fp,
                embed_model=embed_model, llm=llm, lookup=lookup,
                extra_base={"plan_name": docx_plan_name} if docx_plan_name else None,
            ))
'''


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Verify .docx extraction fidelity for the Zain RAG pipeline."
    )
    parser.add_argument("--dir",     default="./documents", help="Folder with .docx files")
    parser.add_argument("--file",    default=None,          help="Single .docx file to check")
    parser.add_argument("--save",    default=None,          help="Save report to this .txt file")
    parser.add_argument("--fix",     action="store_true",   help="Print the drop-in server fix")
    args = parser.parse_args()

    if args.fix:
        print(REPLACEMENT_EXTRACTOR)
        return

    if args.file:
        filepaths = [args.file]
    else:
        filepaths = glob.glob(os.path.join(args.dir, "**/*.docx"), recursive=True)
        if not filepaths:
            print(f"No .docx files found in '{args.dir}'")
            return

    results = []
    for fp in filepaths:
        result = verify_file(fp)
        results.append(result)

    print_summary(results, save_path=args.save)

    # Print the fix tip at the end if anything failed
    if any(r["score"] < PASS_THRESHOLD for r in results):
        print("\n  💡 TIP: Run with --fix to print the drop-in python-docx extractor")
        print("         that you can paste into zain_rag_server_v3.py\n")


if __name__ == "__main__":
    main()
