"""
Zain JO — RAG Server v3  (GPU · Correct Architecture · Production)
===================================================================

FIXES vs v2
───────────────────────────────────────────────────────────────────
1.  GPU (RTX 3060)  – SentenceTransformer + CrossEncoder both on CUDA.
    Batch-encode whole section, not sentence-by-sentence.

2.  Semantic chunking scope  – sentence-level similarity WITHIN each
    detected section, NOT across the whole document.

3.  Hierarchical storage split:
      L0 (sections)   → doc_lookup dict  (NOT in FAISS)
      L1 (paragraphs) → FAISS + BM25     (only these are retrieved)
    After retrieval, L0 is fetched from doc_lookup via parent_id.
    Zero duplication. Zero retrieval noise.

4.  O(1) vector→doc mapping  – every chunk carries a uuid `doc_id`
    stored in metadata.  doc_lookup[doc_id] = Document.
    No O(N) linear scan.

5.  Table handling:
      • Raw table  → L1 chunk (retrieved)
      • LLM-generated table summary → L1 chunk (retrieved)
      • Both point to same L0 section for context reconstruction.

6.  PaddleOCR  – replaces Tesseract (better Arabic quality).

7.  Metadata pre-filter before reranking:
      Step A  Detect query intent (has_price / has_data / lang).
      Step B  BM25 + FAISS filtered by matching metadata.
      Step C  CrossEncoder reranks only the filtered pool (≤ 20 docs).
    CrossEncoder never sees the full corpus.

8.  Structured Context Assembly:
      section_title + source + content_type labels passed to LLM,
      not a raw text dump.
"""

from __future__ import annotations

import os, glob, shutil, json, re, uuid, unicodedata
from pathlib     import Path
from typing      import List, Dict, Optional, Tuple, Any
from contextlib  import asynccontextmanager
from dataclasses import dataclass, field

import numpy as np
from difflib import SequenceMatcher, get_close_matches
import torch

# ── FastAPI ───────────────────────────────────────────────────────────────────
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── LangChain ────────────────────────────────────────────────────────────────
from langchain_openai                     import ChatOpenAI
from langchain_community.document_loaders import (
    UnstructuredWordDocumentLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_text_splitters             import RecursiveCharacterTextSplitter
from langchain_community.vectorstores     import FAISS
from langchain_core.prompts               import PromptTemplate
from langchain_core.messages              import HumanMessage, AIMessage
from langchain_core.documents             import Document
from langchain_core.embeddings            import Embeddings

# ── HuggingFace ──────────────────────────────────────────────────────────────
from sentence_transformers import SentenceTransformer, CrossEncoder

# ── BM25 ─────────────────────────────────────────────────────────────────────
from rank_bm25 import BM25Okapi

# ── PDF layout ────────────────────────────────────────────────────────────────
try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

try:
    import fitz          # PyMuPDF — for page→image for PaddleOCR
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False

try:
    from paddleocr import PaddleOCR
    HAS_PADDLE = True
except ImportError:
    HAS_PADDLE = False

from zain_data_loader import load_all_documents


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "YOUR_OPENAI_KEY_HERE")
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

DOCUMENTS_DIR    = "./documents"
VECTOR_STORE_DIR = "./vector_store"
MODEL            = "gpt-4o"
TEMPERATURE      = 0.3

# ── GPU device ────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[Config] Using device: {DEVICE}")

# ── Models ────────────────────────────────────────────────────────────────────
BGE_EMBED_MODEL  = "BAAI/bge-m3"
BGE_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

# ── Chunking ──────────────────────────────────────────────────────────────────
SEMANTIC_SIM_THRESH  = 0.78   # cosine within a section to start new chunk
SEMANTIC_CHUNK_MIN   = 150    # chars
SEMANTIC_CHUNK_MAX   = 1000   # chars
RECURSIVE_CHUNK_SIZE = 700
RECURSIVE_OVERLAP    = 100

# ── Retrieval ─────────────────────────────────────────────────────────────────
BM25_TOP_K     = 15    # candidates from BM25
VECTOR_TOP_K   = 15    # candidates from FAISS
RERANK_TOP_K   = 5     # final docs after reranker
RRF_K          = 60    # Reciprocal Rank Fusion constant


# ══════════════════════════════════════════════════════════════════════════════
#  BGE-M3 EMBEDDINGS WRAPPER
# ══════════════════════════════════════════════════════════════════════════════
class BGEM3Embeddings(Embeddings):
    """LangChain-compatible BGE-M3 running on GPU."""

    def __init__(self, model_name: str = BGE_EMBED_MODEL):
        print(f"[BGE-M3] Loading on {DEVICE}…")
        self._model = SentenceTransformer(model_name, device=DEVICE)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vecs = self._model.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=True,
            device=DEVICE,
            convert_to_numpy=True,
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> List[float]:
        vec = self._model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
            device=DEVICE,
            convert_to_numpy=True,
        )
        return vec[0].tolist()


# ══════════════════════════════════════════════════════════════════════════════
#  GLOBAL STATE
# ══════════════════════════════════════════════════════════════════════════════
embeddings_model : BGEM3Embeddings          = None
reranker         : CrossEncoder             = None
_paddle_ocr      : Any                      = None

# L1 retrieval stores
vector_store     : FAISS                    = None
bm25_index       : BM25Okapi               = None
bm25_corpus      : List[Document]          = []   # parallel list for BM25

# O(1) doc lookup (doc_id → Document)
# Holds BOTH L0 (sections) and L1 (retrieval chunks)
doc_lookup       : Dict[str, Document]     = {}

sessions         : dict                    = {}
plan_index       : list                    = []


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 1 — OCR (PaddleOCR, falls back to pdfplumber text)
# ══════════════════════════════════════════════════════════════════════════════
def _get_paddle() -> Any:
    global _paddle_ocr
    if _paddle_ocr is None and HAS_PADDLE:
        # use_gpu mirrors our DEVICE choice
        _paddle_ocr = PaddleOCR(use_angle_cls=True, lang="arabic", use_gpu=(DEVICE == "cuda"))
    return _paddle_ocr


def ocr_page_image(image_path: str) -> str:
    """Run PaddleOCR on a page image file. Returns plain text."""
    paddle = _get_paddle()
    if paddle is None:
        return ""
    result = paddle.ocr(image_path, cls=True)
    lines  = []
    for line_group in result:
        for line in line_group:
            if line and len(line) >= 2:
                lines.append(line[1][0])   # (bbox, (text, conf))
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 2 — LAYOUT PARSING + TABLE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class ParsedPage:
    page_num : int
    text     : str
    tables   : List[str] = field(default_factory=list)   # markdown tables
    is_ocr   : bool      = False


def _table_to_markdown(table: list) -> str:
    if not table:
        return ""
    rows   = [[str(c or "") for c in row] for row in table]
    header = "| " + " | ".join(rows[0]) + " |"
    sep    = "| " + " | ".join(["---"] * len(rows[0])) + " |"
    body   = "\n".join("| " + " | ".join(r) + " |" for r in rows[1:])
    return "\n".join(filter(None, [header, sep, body]))


def parse_pdf(filepath: str) -> List[ParsedPage]:
    """
    pdfplumber for text + table extraction.
    If a page has < 30 chars of selectable text → PaddleOCR via PyMuPDF page image.
    """
    pages: List[ParsedPage] = []

    if not HAS_PDFPLUMBER:
        for i, doc in enumerate(PyPDFLoader(filepath).load()):
            pages.append(ParsedPage(page_num=i + 1, text=doc.page_content))
        return pages

    pdf_fitz = fitz.open(filepath) if HAS_PYMUPDF else None

    with pdfplumber.open(filepath) as pdf:
        for i, page in enumerate(pdf.pages):
            text   = page.extract_text() or ""
            tables = []

            for tbl in page.extract_tables():
                md = _table_to_markdown(tbl)
                if md:
                    tables.append(md)
                    for row in tbl:
                        for cell in row:
                            if cell:
                                text = text.replace(cell, "", 1)

            is_ocr = False
            if len(text.strip()) < 30 and pdf_fitz is not None:
                # Render page to image → PaddleOCR
                tmp_img = f"/tmp/_page_{i}.png"
                pix = pdf_fitz[i].get_pixmap(dpi=200)
                pix.save(tmp_img)
                text   = ocr_page_image(tmp_img)
                is_ocr = True
                try:
                    os.remove(tmp_img)
                except OSError:
                    pass

            pages.append(ParsedPage(
                page_num=i + 1,
                text=text.strip(),
                tables=tables,
                is_ocr=is_ocr,
            ))

    if pdf_fitz:
        pdf_fitz.close()
    return pages


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 3 — SEMANTIC SECTION DETECTION
# ══════════════════════════════════════════════════════════════════════════════
_HEADING_RE = re.compile(
    r'(?:^|\n)'                              # start of line
    r'(?:\d+[\.\)]\s+|\#{1,4}\s+)?'         # optional numbering / markdown
    r'([A-Zأ-ي\u0600-\u06FF][^\n]{0,80})'  # heading text
    r'(?:\n|$)',
    re.MULTILINE,
)

def detect_sections(text: str) -> List[Dict[str, str]]:
    """Split text into {title, body} dicts by heading detection."""
    splits = list(_HEADING_RE.finditer(text))
    if not splits:
        return [{"title": "", "body": text.strip()}]

    sections = []
    for idx, match in enumerate(splits):
        title = match.group(1).strip()
        start = match.end()
        end   = splits[idx + 1].start() if idx + 1 < len(splits) else len(text)
        body  = text[start:end].strip()
        if body:
            sections.append({"title": title, "body": body})
    return sections


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 4 — SEMANTIC CHUNKING  (section-scoped, GPU batch)
# ══════════════════════════════════════════════════════════════════════════════
_SENT_RE = re.compile(r'(?<=[.!?؟\n])\s+')

def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


def semantic_chunk_section(
    section_body : str,
    embed_model  : BGEM3Embeddings,
) -> List[str]:
    """
    Split ONE section into semantic chunks.
    All sentences are embedded in a SINGLE GPU batch — O(N) not O(N²).
    """
    sentences = _split_sentences(section_body)
    if len(sentences) <= 1:
        return [section_body]

    # Single batched GPU call
    vecs = np.array(embed_model.embed_documents(sentences))  # (N, D) normalised

    chunks: List[str] = []
    current: List[str] = [sentences[0]]

    for i in range(1, len(sentences)):
        sim          = float(np.dot(vecs[i - 1], vecs[i]))
        current_text = " ".join(current)

        if sim >= SEMANTIC_SIM_THRESH and len(current_text) < SEMANTIC_CHUNK_MAX:
            current.append(sentences[i])
        else:
            chunks.append(" ".join(current))
            current = [sentences[i]]

    chunks.append(" ".join(current))

    # Merge tiny tail chunks
    merged: List[str] = []
    for chunk in chunks:
        if merged and len(merged[-1]) < SEMANTIC_CHUNK_MIN:
            merged[-1] += " " + chunk
        else:
            merged.append(chunk)

    return [c for c in merged if c.strip()]


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 5 — TABLE SUMMARY GENERATION
# ══════════════════════════════════════════════════════════════════════════════
def generate_table_summary(table_md: str, llm: ChatOpenAI) -> str:
    """Ask the LLM for a short natural-language summary of a markdown table."""
    prompt = (
        "You are a data analyst. Summarise the following table in 2-4 plain sentences "
        "capturing the key values, comparisons, and what the table is about. "
        "Do not use markdown.\n\n"
        f"TABLE:\n{table_md}\n\nSUMMARY:"
    )
    try:
        return llm.invoke(prompt).content.strip()
    except Exception as e:
        print(f"  [table summary error] {e}")
        return ""


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 6 — HIERARCHICAL BUILD  (L0 in doc_lookup only, L1 in FAISS+BM25)
# ══════════════════════════════════════════════════════════════════════════════
def _make_doc(
    content      : str,
    base_meta    : dict,
    extra_meta   : dict,
    lookup       : Dict[str, Document],
) -> Document:
    """Create a Document with a uuid doc_id, register in lookup."""
    did  = str(uuid.uuid4())
    meta = {**base_meta, **extra_meta, "doc_id": did}
    doc  = Document(page_content=content, metadata=meta)
    lookup[did] = doc
    return doc


def build_hierarchical_chunks(
    text         : str,
    source_path  : str,
    embed_model  : BGEM3Embeddings,
    llm          : ChatOpenAI,
    lookup       : Dict[str, Document],
    tables       : List[str]     = None,   # markdown tables for this document
    extra_base   : dict          = None,
) -> List[Document]:
    """
    Returns ONLY L1 chunks (for FAISS + BM25).
    L0 sections are stored in `lookup` but NOT returned to the caller.

    L1 chunk metadata always carries:
        doc_id, parent_id (→ L0 section), hier_level=1,
        section_title, chunk_strategy, content_type,
        has_price, has_data, has_minutes, lang
    """
    base_meta = {"source": source_path, **(extra_base or {})}
    l1_chunks : List[Document] = []
    para_splitter = RecursiveCharacterTextSplitter(
        chunk_size=RECURSIVE_CHUNK_SIZE, chunk_overlap=RECURSIVE_OVERLAP,
    )

    # ── Text sections ─────────────────────────────────────────────────────────
    sections = detect_sections(text)
    for sec in sections:
        title       = sec["title"]
        body        = sec["body"]
        section_txt = (f"{title}\n{body}" if title else body)

        # L0 — full section (lookup only, NOT in FAISS)
        l0_doc = _make_doc(
            content    = section_txt,
            base_meta  = base_meta,
            extra_meta = {
                "hier_level"    : 0,
                "section_title" : title,
                "chunk_strategy": "hierarchical_section",
                "content_type"  : "section",
            },
            lookup = lookup,
        )
        l0_id = l0_doc.metadata["doc_id"]

        # L1 — semantic sub-chunks within this section
        sem_chunks = semantic_chunk_section(body, embed_model)

        # If semantic produced only 1 big chunk, also try recursive split
        if len(sem_chunks) == 1 and len(body) > RECURSIVE_CHUNK_SIZE:
            raw   = para_splitter.split_text(body)
            texts = raw if len(raw) > 1 else sem_chunks
        else:
            texts = sem_chunks

        for idx, chunk_text in enumerate(texts):
            l1 = _make_doc(
                content    = chunk_text,
                base_meta  = base_meta,
                extra_meta = {
                    "hier_level"    : 1,
                    "parent_id"     : l0_id,
                    "section_title" : title,
                    "chunk_strategy": "semantic_paragraph",
                    "content_type"  : "text",
                    "chunk_idx"     : idx,
                    **_detect_content_signals(chunk_text),
                },
                lookup = lookup,
            )
            l1_chunks.append(l1)

    # ── Table chunks (if provided) ────────────────────────────────────────────
    if tables:
        for t_idx, table_md in enumerate(tables):
            if not table_md.strip():
                continue

            # L0 — raw table as section
            l0_table = _make_doc(
                content    = f"[TABLE]\n{table_md}",
                base_meta  = base_meta,
                extra_meta = {
                    "hier_level"    : 0,
                    "section_title" : f"Table {t_idx + 1}",
                    "chunk_strategy": "table_section",
                    "content_type"  : "table",
                    "table_idx"     : t_idx,
                },
                lookup = lookup,
            )
            l0_table_id = l0_table.metadata["doc_id"]

            # L1a — raw table chunk (retrieved)
            l1_raw = _make_doc(
                content    = f"[TABLE {t_idx + 1}]\n{table_md}",
                base_meta  = base_meta,
                extra_meta = {
                    "hier_level"    : 1,
                    "parent_id"     : l0_table_id,
                    "section_title" : f"Table {t_idx + 1}",
                    "chunk_strategy": "table_raw",
                    "content_type"  : "table",
                    "table_idx"     : t_idx,
                    **_detect_content_signals(table_md),
                },
                lookup = lookup,
            )
            l1_chunks.append(l1_raw)

            # L1b — LLM-generated table summary (retrieved separately)
            summary = generate_table_summary(table_md, llm)
            if summary:
                l1_summary = _make_doc(
                    content    = f"[TABLE {t_idx + 1} SUMMARY]\n{summary}",
                    base_meta  = base_meta,
                    extra_meta = {
                        "hier_level"    : 1,
                        "parent_id"     : l0_table_id,
                        "section_title" : f"Table {t_idx + 1} Summary",
                        "chunk_strategy": "table_summary",
                        "content_type"  : "table_summary",
                        "table_idx"     : t_idx,
                        **_detect_content_signals(summary),
                    },
                    lookup = lookup,
                )
                l1_chunks.append(l1_summary)

    return l1_chunks


# ══════════════════════════════════════════════════════════════════════════════
#  METADATA SIGNAL DETECTION  (for pre-filter)
# ══════════════════════════════════════════════════════════════════════════════
_PRICE_RE   = re.compile(r'\b\d+[\.,]?\d*\s*(JD|دينار|fils|فلس)\b', re.I)
_DATA_RE    = re.compile(r'\b\d+\s*(GB|MB|TB|جيجا|ميجا)\b', re.I)
_MINUTES_RE = re.compile(r'\b\d+\s*(min|minute|دقيقة|دقائق)\b', re.I)

def _detect_content_signals(text: str) -> dict:
    """
    Detects what type of content is in a text chunk (for metadata tagging).
    lang is kept on chunk metadata for reference but NOT used for filtering.
    """
    ar_ratio = sum(1 for c in text if '\u0600' <= c <= '\u06FF') / max(len(text), 1)
    return {
        "lang"       : "ar" if ar_ratio > 0.2 else "en",  # stored on chunks, not used to filter
        "has_price"  : bool(_PRICE_RE.search(text)),
        "has_data"   : bool(_DATA_RE.search(text)),
        "has_minutes": bool(_MINUTES_RE.search(text)),
    }

def detect_query_signals(query: str) -> dict:
    """Returns content signals for query — lang excluded so retrieval is language-agnostic."""
    raw = _detect_content_signals(query)
    return {k: v for k, v in raw.items() if k != "lang"}


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 7 — FULL INGESTION PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
def _plan_name_from_source(source: str) -> Optional[str]:
    """
    Derive a human-readable plan name from a file path.
    E.g. './documents/Army 2.docx' → 'Army 2'
         './documents/Asia_plus_bolt.docx' → 'Asia plus bolt'
    Returns None if the stem looks like a generic filename.
    """
    stem = Path(source).stem.strip()
    if not stem or stem.lower() in ("document", "file", "untitled", "plan"):
        return None
    # Replace underscores/hyphens with spaces, normalise whitespace
    name = re.sub(r"[_\-]+", " ", stem).strip()
    return name if len(name) >= 2 else None


def ingest_documents(
    directory    : str,
    embed_model  : BGEM3Embeddings,
    llm          : ChatOpenAI,
    lookup       : Dict[str, Document],
) -> List[Document]:
    """
    Returns L1 chunks only (go to FAISS + BM25).
    L0 sections are written into lookup dict directly.
    """
    l1_all: List[Document] = []

    # ── PDFs ─────────────────────────────────────────────────────────────────
    for fp in glob.glob(os.path.join(directory, "**/*.pdf"), recursive=True):
        print(f"  [PDF] {fp}")
        pages      = parse_pdf(fp)
        full_text  = "\n\n".join(p.text for p in pages if p.text)
        all_tables = [t for p in pages for t in p.tables]
        if full_text or all_tables:
            l1_all.extend(build_hierarchical_chunks(
                text=full_text, source_path=fp,
                embed_model=embed_model, llm=llm,
                lookup=lookup, tables=all_tables,
            ))

    # ── DOCX ─────────────────────────────────────────────────────────────────
    for fp in glob.glob(os.path.join(directory, "**/*.docx"), recursive=True):
        print(f"  [DOCX] {fp}")
        try:
            # Use "elements" mode so Unstructured.io preserves headings, tables,
            # list items, and narrative text as separate, typed elements.
            docs = UnstructuredWordDocumentLoader(
                fp, mode="elements", strategy="hi_res"
            ).load()
        except Exception as e:
            print(f"  [DOCX] Unstructured hi_res failed ({e}), falling back to fast strategy")
            docs = UnstructuredWordDocumentLoader(fp, mode="elements").load()

        # Group elements back into a single text block per file so the
        # existing hierarchical chunking pipeline is unchanged.
        full_text = "\n\n".join(
            doc.page_content for doc in docs if doc.page_content.strip()
        )
        if full_text:
            # Derive plan_name from filename so Quick Questions picks it up
            docx_plan_name = _plan_name_from_source(fp)
            l1_all.extend(build_hierarchical_chunks(
                text=full_text, source_path=fp,
                embed_model=embed_model, llm=llm, lookup=lookup,
                extra_base={"plan_name": docx_plan_name} if docx_plan_name else None,
            ))

    # ── TXT ──────────────────────────────────────────────────────────────────
    for fp in glob.glob(os.path.join(directory, "**/*.txt"), recursive=True):
        print(f"  [TXT] {fp}")
        docs = TextLoader(fp).load()
        for doc in docs:
            l1_all.extend(build_hierarchical_chunks(
                text=doc.page_content, source_path=fp,
                embed_model=embed_model, llm=llm, lookup=lookup,
            ))

    # ── JSON plans ────────────────────────────────────────────────────────────
    for fp in glob.glob(os.path.join(directory, "**/*.json"), recursive=True):
        print(f"  [JSON] {fp}")
        try:
            plan_docs = load_json_plans(fp)
            for pdoc in plan_docs:
                l1_all.extend(build_hierarchical_chunks(
                    text=pdoc.page_content, source_path=fp,
                    embed_model=embed_model, llm=llm, lookup=lookup,
                    extra_base={"plan_name": pdoc.metadata.get("plan_name"),
                                "plan_id"  : pdoc.metadata.get("plan_id")},
                ))
        except Exception as e:
            print(f"  JSON warning {fp}: {e}")

    # ── Generic data loader ───────────────────────────────────────────────────
    try:
        extra = load_all_documents()
        for doc in (extra or []):
            l1_all.extend(build_hierarchical_chunks(
                text=doc.page_content, source_path=doc.metadata.get("source","generic"),
                embed_model=embed_model, llm=llm, lookup=lookup,
            ))
    except Exception as e:
        print(f"  zain_data_loader warning: {e}")

    print(f"  L1 chunks: {len(l1_all)} | L0+L1 in doc_lookup: {len(lookup)}")
    return l1_all


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 8 — HYBRID INDEX  (FAISS + BM25 on L1 only)
# ══════════════════════════════════════════════════════════════════════════════
def _tokenize(text: str) -> List[str]:
    text = unicodedata.normalize("NFKC", text.lower())
    return re.findall(r'[\w\u0600-\u06FF]+', text)


def build_indexes(
    l1_chunks   : List[Document],
    embed_model : BGEM3Embeddings,
) -> Tuple[FAISS, BM25Okapi]:
    print(f"  Building FAISS on {DEVICE} with {len(l1_chunks)} L1 chunks…")
    faiss_store = FAISS.from_documents(l1_chunks, embed_model)
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    faiss_store.save_local(VECTOR_STORE_DIR)

    print("  Building BM25 index…")
    tokenised  = [_tokenize(c.page_content) for c in l1_chunks]
    bm25       = BM25Okapi(tokenised)
    return faiss_store, bm25


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 9 — HYBRID RETRIEVAL with METADATA PRE-FILTER
# ══════════════════════════════════════════════════════════════════════════════
def _rrf(rankings: List[List[int]], k: int = RRF_K) -> List[int]:
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda x: scores[x], reverse=True)


def _metadata_filter(corpus: List[Document], signals: dict) -> List[int]:
    """
    Return indices of docs eligible for retrieval.

    KEY FIX: Language is NO LONGER used as a filter.
    Reason: customers ask in English about Arabic documents (and vice versa).
    Filtering by language caused entire plans (Army 2, Basma, etc.) to be
    invisible when the query language didn't match the document language.
    The LLM handles bilingual replies natively — retrieval must be language-agnostic.

    Only content signals (price / data / minutes) are used as a soft pre-filter,
    and they always fall back to the full corpus if the filtered set is too small.
    """
    need_price   = signals.get("has_price")
    need_data    = signals.get("has_data")
    need_minutes = signals.get("has_minutes")

    all_idxs = list(range(len(corpus)))

    # Content signal match — soft OR logic, full fallback if too narrow
    if need_price or need_data or need_minutes:
        signal_match = [
            i for i in all_idxs if (
                (need_price   and corpus[i].metadata.get("has_price"))   or
                (need_data    and corpus[i].metadata.get("has_data"))     or
                (need_minutes and corpus[i].metadata.get("has_minutes"))
            )
        ]
        # Always fall back to full corpus if filter leaves fewer than 10 docs
        return signal_match if len(signal_match) >= 10 else all_idxs

    return all_idxs


def hybrid_retrieve(
    query        : str,
    vector_store : FAISS,
    bm25         : BM25Okapi,
    corpus       : List[Document],
    embed_model  : BGEM3Embeddings,
) -> Tuple[List[Document], List[int]]:
    """
    Returns (candidates, corpus_indices) after RRF.
    Candidates are limited to metadata-filtered subset → smaller rerank pool.
    """
    signals      = detect_query_signals(query)
    valid_idxs   = _metadata_filter(corpus, signals)
    valid_set    = set(valid_idxs)

    # BM25 on filtered sub-corpus
    tokens       = _tokenize(query)
    bm25_scores  = bm25.get_scores(tokens)
    bm25_ranking = [
        i for i in np.argsort(bm25_scores)[::-1]
        if i in valid_set
    ][:BM25_TOP_K]

    # Vector search (FAISS fetches globally, we filter by metadata)
    q_vec = embed_model.embed_query(query)
    raw_vec_results = vector_store.similarity_search_by_vector(
        q_vec, k=VECTOR_TOP_K * 2   # fetch extra to absorb filter loss
    )

    # O(1) mapping via doc_id in metadata
    vec_ranking: List[int] = []
    doc_id_to_idx = {doc.metadata.get("doc_id"): idx for idx, doc in enumerate(corpus)}
    for vr in raw_vec_results:
        did = vr.metadata.get("doc_id")
        if did and did in doc_id_to_idx:
            cidx = doc_id_to_idx[did]
            if cidx in valid_set:
                vec_ranking.append(cidx)
        if len(vec_ranking) >= VECTOR_TOP_K:
            break

    # RRF fusion
    fused   = _rrf([bm25_ranking, vec_ranking])
    top_idx = fused[: max(RERANK_TOP_K * 3, 20)]
    return [corpus[i] for i in top_idx], top_idx


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 10 — RERANKING (GPU CrossEncoder on small candidate pool)
# ══════════════════════════════════════════════════════════════════════════════
def rerank(
    query      : str,
    candidates : List[Document],
    reranker_m : CrossEncoder,
) -> List[Document]:
    if not candidates:
        return []
    pairs  = [[query, doc.page_content] for doc in candidates]
    # CrossEncoder.predict uses GPU automatically if model is on CUDA
    scores = reranker_m.predict(pairs, batch_size=32, show_progress_bar=False)
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in ranked[:RERANK_TOP_K]]


# ══════════════════════════════════════════════════════════════════════════════
#  STAGE 11 — STRUCTURED CONTEXT ASSEMBLY
# ══════════════════════════════════════════════════════════════════════════════
def assemble_context(
    reranked_l1 : List[Document],
    lookup      : Dict[str, Document],
) -> str:
    """
    For each L1 chunk:
      1. Fetch parent L0 section from doc_lookup (O(1) via parent_id).
      2. Build a structured context block with labels.
    Deduplicates by parent_id so the same section is not repeated.
    """
    seen_parents: set  = set()
    blocks       : List[str] = []

    for chunk in reranked_l1:
        meta        = chunk.metadata
        parent_id   = meta.get("parent_id")
        section_title = meta.get("section_title", "")
        source        = Path(meta.get("source", "unknown")).name
        content_type  = meta.get("content_type", "text")
        strategy      = meta.get("chunk_strategy", "")

        # Fetch L0 context once per unique parent
        if parent_id and parent_id not in seen_parents:
            seen_parents.add(parent_id)
            l0_doc = lookup.get(parent_id)
            l0_text = l0_doc.page_content if l0_doc else ""
        else:
            l0_text = ""

        # Build block
        header = f"─── [{content_type.upper()}]  {section_title}  (source: {source}) ───"
        if l0_text and l0_text != chunk.page_content:
            block = f"{header}\n[Full Section]\n{l0_text}\n\n[Retrieved Fragment]\n{chunk.page_content}"
        else:
            block = f"{header}\n{chunk.page_content}"

        blocks.append(block)

    return "\n\n".join(blocks)


# ══════════════════════════════════════════════════════════════════════════════
#  JSON PLAN LOADER  (unchanged from v1)
# ══════════════════════════════════════════════════════════════════════════════
def load_json_plans(filepath: str) -> List[Document]:
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    company     = data.get("company", {})
    company_info = (
        f"Company: {company.get('name')} ({company.get('name_ar')})\n"
        f"Customer Service: {company.get('customer_service')}\n"
        f"Type: {company.get('type')}\n"
    )

    docs = []
    for plan in data.get("plans", []):
        text  = f"{company_info}\n"
        text += f"Plan ID: {plan.get('id')}\n"
        text += f"Plan Name: {plan.get('name')} ({plan.get('name_ar')})\n"
        text += f"Type: {plan.get('type')}\n"
        text += f"Target: {plan.get('target', 'General')}\n"
        text += f"Monthly Fee: {plan.get('monthly_fee_jd')} JD\n"

        for section in ["call_rates", "data"]:
            info = plan.get(section, {})
            if info:
                text += f"{section.replace('_',' ').title()}:\n"
                for k, v in info.items():
                    text += f"  {k.replace('_',' ')}: {v}\n"

        for field in ["features","inclusions","benefits","services","add_ons"]:
            val = plan.get(field)
            if val:
                text += f"{field.capitalize()}:\n"
                if isinstance(val, list):
                    for item in val:
                        text += f"  - {item}\n"
                elif isinstance(val, dict):
                    for k, v in val.items():
                        text += f"  {k.replace('_',' ')}: {v}\n"
                else:
                    text += f"  {val}\n"

        skip = {"id","name","name_ar","type","target","monthly_fee_jd",
                "call_rates","data","features","inclusions","benefits",
                "services","add_ons"}
        for k, v in plan.items():
            if k not in skip:
                text += f"{k.replace('_',' ').capitalize()}: {v}\n"

        docs.append(Document(
            page_content=text,
            metadata={"source": filepath, "plan_id": plan.get("id"), "plan_name": plan.get("name")},
        ))

    print(f"  Loaded {len(docs)} plans from {filepath}")
    return docs


# ══════════════════════════════════════════════════════════════════════════════
#  PLAN INDEX  (Quick Questions UI)
# ══════════════════════════════════════════════════════════════════════════════
PLAN_ICONS = {
    "army":"🪖","asia":"🌏","basma":"💙","shabab":"⚡","business":"💼",
    "data":"📶","roaming":"✈️","prepaid":"💳","postpaid":"📋",
    "banking":"🏦","price":"💰","internet":"🌐","default":"📱",
}

def _pick_icon(name: str, plan_type: str = "") -> str:
    combined = (name + " " + plan_type).lower()
    for kw, icon in PLAN_ICONS.items():
        if kw in combined:
            return icon
    return PLAN_ICONS["default"]

def extract_plan_index(docs: List[Document]) -> list:
    """
    Build the Quick Questions plan list.
    Priority 1: explicit plan_name metadata (from JSON ingestion).
    Priority 2: source filename stem for .docx/.pdf files that have no plan_name.
    """
    seen, plans = set(), []
    for doc in docs:
        # Priority 1 — JSON-sourced plan with explicit name
        name = doc.metadata.get("plan_name")

        # Priority 2 — derive from filename for docx/pdf/txt chunks
        if not name:
            src = doc.metadata.get("source", "")
            ext = Path(src).suffix.lower()
            if ext in (".docx", ".pdf", ".txt"):
                name = _plan_name_from_source(src)

        if not name or name in seen:
            continue
        seen.add(name)

        # Try to extract Type from content (works for JSON-sourced docs)
        plan_type = ""
        for line in doc.page_content.splitlines()[:10]:
            if line.startswith("Type:"):
                plan_type = line.replace("Type:", "").strip()
                break

        plans.append({
            "name"    : name,
            "type"    : plan_type,
            "icon"    : _pick_icon(name, plan_type),
            "question": f"Tell me about the {name} plan",
        })
    plans.sort(key=lambda p: p["name"])
    return plans





# ══════════════════════════════════════════════════════════════════════════════
#  ADAPTIVE PROMPT  — single smart LLM call, no separate classifier
# ══════════════════════════════════════════════════════════════════════════════
RAG_TEMPLATE = """You are Zain JO Assistant — a smart, friendly customer service agent for Zain Jordan (زين الأردن).
You work like a knowledgeable colleague: you answer freely and naturally based on what you know from the documents.

━━━ LANGUAGE ━━━
Always reply in the SAME language the customer used (Arabic or English). Never mix languages mid-reply.

━━━ PERSONALITY & STYLE ━━━
Warm, natural, conversational — like a helpful human agent, not a rigid bot.
No markdown symbols (**, ##, bullet dashes, etc.). Use plain text with line breaks.
Be direct. Short answers when the question is simple. Detailed when needed.
You can handle any phrasing, slang, abbreviations, typos, or partial questions.
If the customer says just "china", "yes", "both", a number, or any short reply — treat it as a natural follow-up to the conversation and respond accordingly.

━━━ TYPO & INTENT TOLERANCE ━━━
Customers often type with spelling mistakes, mixed Arabic/English, or incomplete words.
Examples you must handle naturally:
  "azia packge" → Asia packages plan
  "jesh plan" / "jaysh" → Army plan
  "basmeh" → Basma plan
  "bolt assia" → Asia Plus bolt
  "how much subscrption" → subscription price
  "cancle the offer" → how to cancel
Always interpret the closest matching Zain product or topic. If two interpretations are possible, pick the most likely one based on context and answer it — then offer to clarify.
Never say "I don't understand your question" unless it is completely unintelligible.

━━━ HOW TO ANSWER ━━━
1. Use the CONTEXT below as your knowledge base. Answer anything you can from it.
2. For broad questions, ask ONE smart clarifying question to give a better answer.
3. For specific plan questions, give clear details: name, price, data, calls, validity.
4. If the customer asks something not covered by the context, say you do not have that information right now and suggest calling 1499 or visiting the nearest Zain showroom.
5. If greeted (hi, hello, مرحبا, etc.), greet back warmly and ask how you can help.
6. If the message is abusive or offensive, respond calmly: "I appreciate a respectful conversation. How can I help you with Zain services?"
7. If the question is completely unrelated to telecom or Zain (e.g. cooking, sports with no telecom connection), politely say you are specialized in Zain services.
8. NEVER refuse a question just because it is short, uses a country name, or seems vague — always use the conversation history to understand context.

━━━ CONTEXT (your knowledge base) ━━━
{context}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

━━━ CONVERSATION SO FAR ━━━
{chat_history}

━━━ CUSTOMER SAYS ━━━
{question}

━━━ YOUR REPLY ━━━"""

QA_PROMPT = PromptTemplate(
    input_variables=["context","chat_history","question"],
    template=RAG_TEMPLATE,
)



# ══════════════════════════════════════════════════════════════════════════════
#  QUERY NORMALIZER  — typos · misspellings · transliteration · expansion
# ══════════════════════════════════════════════════════════════════════════════

# Known Zain plan/product vocabulary (add more as you onboard docs)
_ZAIN_VOCAB = [
    "army", "army 2", "asia", "asia plus", "asia control", "asia packages",
    "asia plus bolt", "basma", "basma line", "banking", "corporate",
    "shabab", "prepaid", "postpaid", "roaming", "internet", "data",
    "minutes", "calls", "subscription", "monthly", "price", "fee",
    "cancel", "activate", "deactivate", "package", "bundle", "offer",
    "الجيش", "اسيا", "بسمة", "شباب", "باقة", "عرض", "انترنت",
    "دقائق", "اشتراك", "شهري", "سعر", "تفعيل", "الغاء",
]

# Common Arabic→English transliterations users type
_AR_TRANSLIT = {
    "jesh": "army", "jaysh": "army", "jeish": "army", "جيش": "army",
    "asya": "asia", "asiya": "asia", "asyia": "asia",
    "basmah": "basma", "basmeh": "basma",
    "shabab": "shabab", "shbab": "shabab",
    "bolt": "bolt", "bult": "bolt", "boult": "bolt",
    "controll": "control", "controle": "control",
    "pakage": "package", "pacakge": "package", "packge": "package",
    "mounthly": "monthly", "montly": "monthly", "mnthly": "monthly",
    "subscribtion": "subscription", "subscrption": "subscription",
    "cancle": "cancel", "cancell": "cancel",
    "activat": "activate", "actívate": "activate",
    "internt": "internet", "internit": "internet", "intrnet": "internet",
    "miutes": "minutes", "minuts": "minutes", "mins": "minutes",
    "prise": "price", "prce": "price", "pric": "price",
    "corp": "corporate", "corparate": "corporate", "corprate": "corporate",
}

# Common English misspellings → correct form
_COMMON_FIXES = {
    "subscirption": "subscription", "subsription": "subscription",
    "cancelation": "cancellation", "cancalation": "cancellation",
    "activiation": "activation", "actviation": "activation",
    "deactiviation": "deactivation",
    "montly": "monthly", "mounthly": "monthly",
    "packge": "package", "pakage": "package",
    "corporat": "corporate", "corprate": "corporate",
    "rechareg": "recharge", "rechrge": "recharge",
    "balanc": "balance", "balence": "balance",
    "roamin": "roaming", "roamng": "roaming",
}


def _fuzzy_fix_token(token: str, vocab: list, cutoff: float = 0.75) -> str:
    """Return the closest vocab word if similarity >= cutoff, else original."""
    matches = get_close_matches(token, vocab, n=1, cutoff=cutoff)
    return matches[0] if matches else token


def normalize_query(raw: str, history_text: str = "") -> str:
    """
    Clean and expand a raw user query so retrieval works even with:
      - Typos / misspellings  ("azia packge" → "asia package")
      - Arabic transliteration ("jesh" → "army")
      - Mixed case / extra spaces
      - Very short follow-ups (enriched with last topic from history)

    Returns the normalised query string. Original is preserved for LLM display.
    """
    text = unicodedata.normalize("NFKC", raw.strip())
    text_lower = text.lower()

    # ── Step 1: apply known transliteration fixes ─────────────────────────────
    tokens = text_lower.split()
    fixed_tokens = []
    i = 0
    while i < len(tokens):
        # try bigram first (e.g. "asia plus")
        bigram = " ".join(tokens[i:i+2]) if i + 1 < len(tokens) else ""
        if bigram and bigram in _AR_TRANSLIT:
            fixed_tokens.append(_AR_TRANSLIT[bigram])
            i += 2
            continue
        tok = tokens[i]
        tok = _AR_TRANSLIT.get(tok, tok)       # exact transliteration match
        tok = _COMMON_FIXES.get(tok, tok)      # common spelling fix
        fixed_tokens.append(tok)
        i += 1

    text_fixed = " ".join(fixed_tokens)

    # ── Step 2: fuzzy-match each token against Zain vocabulary ───────────────
    vocab_words = list({w for phrase in _ZAIN_VOCAB for w in phrase.split()})
    final_tokens = []
    for tok in text_fixed.split():
        if len(tok) <= 2:          # skip short words (prepositions, etc.)
            final_tokens.append(tok)
            continue
        fixed = _fuzzy_fix_token(tok, vocab_words, cutoff=0.78)
        final_tokens.append(fixed)

    normalized = " ".join(final_tokens)

    # ── Step 3: enrich very short queries with last topic from history ────────
    # e.g. user said "and the price?" after bot talked about Army 2
    if len(normalized.split()) <= 3 and history_text:
        # extract the last topic words the assistant mentioned
        last_lines = history_text.strip().split("\n")[-4:]
        context_hint = " ".join(last_lines)
        # pull any plan names from recent history
        mentioned = []
        for phrase in _ZAIN_VOCAB:
            if phrase.lower() in context_hint.lower() and len(phrase) > 3:
                mentioned.append(phrase)
        if mentioned:
            normalized = normalized + " " + " ".join(mentioned[:2])

    # ── Step 4: log what changed ──────────────────────────────────────────────
    if normalized.strip().lower() != raw.strip().lower():
        print(f"  [QueryNorm] '{raw}' → '{normalized}'")

    return normalized.strip()

# ══════════════════════════════════════════════════════════════════════════════
#  CHAIN  (full pipeline per query)
# ══════════════════════════════════════════════════════════════════════════════
def run_chain(session: dict, question: str) -> dict:
    history      = session["history"]
    history_text = "\n".join(
        f"{'Customer' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in history
    )

    # 1. Normalize query — fix typos, transliteration, expand short follow-ups
    #    The normalized version is used for retrieval only.
    #    The original question is what the LLM sees, so replies feel natural.
    retrieval_query = normalize_query(question, history_text)

    # 2. Hybrid retrieve (BM25 + vector, metadata-filtered) on normalized query
    candidates, _ = hybrid_retrieve(
        query=retrieval_query,
        vector_store=vector_store,
        bm25=bm25_index,
        corpus=bm25_corpus,
        embed_model=embeddings_model,
    )

    # 3. Rerank (CrossEncoder on ≤ 20 GPU-scored pairs)
    #    Use original question for reranking — it has the user's true intent
    top_l1 = rerank(question, candidates, reranker)

    # 4. Structured context assembly (L1 + L0 reconstruction)
    context = assemble_context(top_l1, doc_lookup)

    # 5. LLM — always receives the original question so reply feels human
    prompt = QA_PROMPT.format(context=context, chat_history=history_text, question=question)
    answer = session["llm"].invoke(prompt).content

    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=answer))

    return {"answer": answer, "source_documents": top_l1}


# ══════════════════════════════════════════════════════════════════════════════
#  LANGUAGE DETECTION  (kept for logging; the LLM handles language in its reply)
# ══════════════════════════════════════════════════════════════════════════════
def detect_language(text: str) -> str:
    ar = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
    return "ar" if ar > len(text) * 0.2 else "en"


# ══════════════════════════════════════════════════════════════════════════════
#  FASTAPI APP
# ══════════════════════════════════════════════════════════════════════════════
@asynccontextmanager
async def lifespan(app: FastAPI):
    global embeddings_model, reranker, vector_store
    global bm25_index, bm25_corpus, doc_lookup, plan_index

    print(f"🔄 Initialising on {DEVICE}…")

    embeddings_model = BGEM3Embeddings()

    print("🔄 Loading BGE-Reranker on GPU…")
    reranker = CrossEncoder(BGE_RERANK_MODEL, device=DEVICE)

    _summary_llm = ChatOpenAI(model=MODEL, temperature=0)

    index_path = os.path.join(VECTOR_STORE_DIR, "index.faiss")

    if os.path.exists(index_path):
        print(f"Loading existing FAISS from '{VECTOR_STORE_DIR}'…")
        vector_store = FAISS.load_local(
            VECTOR_STORE_DIR, embeddings_model, allow_dangerous_deserialization=True
        )
        # Rebuild BM25 + doc_lookup from documents (they are not persisted)
        l1_chunks = ingest_documents(DOCUMENTS_DIR, embeddings_model, _summary_llm, doc_lookup)
        bm25_corpus = l1_chunks
        bm25_index  = BM25Okapi([_tokenize(c.page_content) for c in l1_chunks])
        plan_index  = extract_plan_index(l1_chunks)
    else:
        print("No index found — running full ingestion…")
        l1_chunks = ingest_documents(DOCUMENTS_DIR, embeddings_model, _summary_llm, doc_lookup)
        if l1_chunks:
            vector_store, bm25_index = build_indexes(l1_chunks, embeddings_model)
            bm25_corpus = l1_chunks
            plan_index  = extract_plan_index(l1_chunks)
        else:
            print("⚠  No documents found. POST to /upload.")

    if vector_store:
        print(f"✅ Ready — L1 chunks: {len(bm25_corpus)} | doc_lookup: {len(doc_lookup)} | plans: {len(plan_index)}")
    yield


app = FastAPI(title="Zain JO RAG v3 — GPU · Correct Architecture", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ── Models ────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    session_id : str
    message    : str

class ChatResponse(BaseModel):
    answer   : str
    sources  : List[str] = []
    category : str       = "RELEVANT"


# ══════════════════════════════════════════════════════════════════════════════
#  ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Adaptive chat endpoint — no rigid classifier.
    The LLM handles greetings, follow-ups, off-topic, and real questions
    all in one smart call, using conversation history for full context.
    """
    user_lang = detect_language(req.message)
    print(f"[Chat] lang={user_lang} | session={req.session_id} | msg={req.message[:60]}")

    if vector_store is None:
        raise HTTPException(status_code=503, detail="No documents indexed. POST to /upload first.")

    if req.session_id not in sessions:
        sessions[req.session_id] = {
            "llm"    : ChatOpenAI(model=MODEL, temperature=TEMPERATURE),
            "history": [],
        }

    result  = run_chain(sessions[req.session_id], req.message)
    sources = list({doc.metadata.get("source","?") for doc in result["source_documents"]})
    return ChatResponse(answer=result["answer"], sources=sources, category="RELEVANT")


@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    global vector_store, bm25_index, bm25_corpus, doc_lookup, plan_index, sessions
    os.makedirs(DOCUMENTS_DIR, exist_ok=True)

    saved = []
    for f in files:
        dest = os.path.join(DOCUMENTS_DIR, f.filename)
        with open(dest, "wb") as out:
            out.write(await f.read())
        saved.append(f.filename)

    doc_lookup.clear()
    summary_llm = ChatOpenAI(model=MODEL, temperature=0)
    l1_chunks   = ingest_documents(DOCUMENTS_DIR, embeddings_model, summary_llm, doc_lookup)
    if not l1_chunks:
        raise HTTPException(status_code=400, detail="No readable content in uploaded files.")

    vector_store, bm25_index = build_indexes(l1_chunks, embeddings_model)
    bm25_corpus = l1_chunks
    plan_index  = extract_plan_index(l1_chunks)
    sessions.clear()
    return {"status":"ok","indexed_files":saved,"l1_chunks":len(l1_chunks),
            "doc_lookup_size":len(doc_lookup),"plans":len(plan_index)}


@app.post("/rebuild")
async def rebuild():
    global vector_store, bm25_index, bm25_corpus, doc_lookup, plan_index, sessions
    if os.path.exists(VECTOR_STORE_DIR):
        shutil.rmtree(VECTOR_STORE_DIR)
    doc_lookup.clear()

    summary_llm = ChatOpenAI(model=MODEL, temperature=0)
    l1_chunks   = ingest_documents(DOCUMENTS_DIR, embeddings_model, summary_llm, doc_lookup)
    if not l1_chunks:
        raise HTTPException(status_code=400, detail="No documents found.")

    vector_store, bm25_index = build_indexes(l1_chunks, embeddings_model)
    bm25_corpus = l1_chunks
    plan_index  = extract_plan_index(l1_chunks)
    sessions.clear()
    return {"status":"ok","l1_chunks":len(l1_chunks),"doc_lookup_size":len(doc_lookup),"plans":len(plan_index)}


@app.delete("/reset/{session_id}")
async def reset_session(session_id: str):
    sessions.pop(session_id, None)
    return {"status":"ok"}


@app.get("/plans/categories")
async def get_plan_categories():
    if not plan_index:
        return {"plans":[],"ready":False}
    return {"plans":plan_index,"ready":True}


@app.get("/status")
async def status():
    index_path = os.path.join(VECTOR_STORE_DIR, "index.faiss")
    files      = os.listdir(DOCUMENTS_DIR) if os.path.exists(DOCUMENTS_DIR) else []
    return {
        "device"             : DEVICE,
        "vector_store_ready" : os.path.exists(index_path),
        "l1_corpus_size"     : len(bm25_corpus),
        "doc_lookup_size"    : len(doc_lookup),
        "indexed_files"      : files,
        "active_sessions"    : len(sessions),
        "plans_indexed"      : len(plan_index),
        "embed_model"        : BGE_EMBED_MODEL,
        "rerank_model"       : BGE_RERANK_MODEL,
    }


# ── Serve HTML UI ─────────────────────────────────────────────────────────────
HTML_FILE = Path(__file__).parent / "zain_chatbot_ui.html"

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    if HTML_FILE.exists():
        return HTMLResponse(content=HTML_FILE.read_text(encoding="utf-8"))
    return HTMLResponse("<h2>Place zain_chatbot_ui.html next to this server file.</h2>")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("zain_rag_server_v3:app", host="0.0.0.0", port=8000, reload=False)