"""
Zain JO — Universal Data Source Loader
=======================================
Supports four source types controlled by the DATA_SOURCE env variable:

  DATA_SOURCE=postgres   → PostgreSQL / MySQL database
  DATA_SOURCE=api        → REST API endpoint returning JSON plans
  DATA_SOURCE=s3         → Amazon S3 bucket (JSON, PDF, DOCX, TXT)
  DATA_SOURCE=url        → Remote URL returning a JSON plans file
  DATA_SOURCE=local      → Local ./documents/ folder (original behaviour)

All sources funnel into the same list[Document] that the RAG chain uses.
Only one env variable changes — the rest of the code is identical.

Install extras only for what you use:
  pip install psycopg2-binary          # postgres
  pip install boto3                    # s3
  pip install requests                 # api / url  (usually already present)
"""

import os
import io
import json
import glob
import tempfile
from typing import List

import requests
from langchain_core.documents             import Document
from langchain_community.document_loaders import (
    UnstructuredWordDocumentLoader,
    PyPDFLoader,
    TextLoader,
)


# ══════════════════════════════════════════════════════════════════════════════
#  SOURCE CONFIGURATION  (set via environment variables or edit directly)
# ══════════════════════════════════════════════════════════════════════════════

DATA_SOURCE = os.getenv("DATA_SOURCE", "local")   # postgres | api | s3 | url | local

# ── PostgreSQL / MySQL ────────────────────────────────────────────────────────
DB_HOST     = os.getenv("DB_HOST",     "localhost")
DB_PORT     = os.getenv("DB_PORT",     "5432")          # 3306 for MySQL
DB_NAME     = os.getenv("DB_NAME",     "zain_db")
DB_USER     = os.getenv("DB_USER",     "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_TABLE    = os.getenv("DB_TABLE",    "plans")         # table that holds plan rows
DB_TYPE     = os.getenv("DB_TYPE",     "postgres")      # "postgres" or "mysql"

# ── REST API ──────────────────────────────────────────────────────────────────
API_URL     = os.getenv("API_URL",     "https://your-backend.com/api/plans")
API_KEY     = os.getenv("API_KEY",     "")              # sent as Bearer token if set
API_TIMEOUT = int(os.getenv("API_TIMEOUT", "15"))

# ── Amazon S3 ─────────────────────────────────────────────────────────────────
S3_BUCKET        = os.getenv("S3_BUCKET",        "zain-plans-bucket")
S3_PREFIX        = os.getenv("S3_PREFIX",        "documents/")   # folder inside bucket
AWS_ACCESS_KEY   = os.getenv("AWS_ACCESS_KEY_ID",     "")
AWS_SECRET_KEY   = os.getenv("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION       = os.getenv("AWS_REGION",            "me-south-1")

# ── Remote JSON URL ───────────────────────────────────────────────────────────
REMOTE_JSON_URL  = os.getenv("REMOTE_JSON_URL",  "https://your-server.com/all_plans.json")

# ── Local fallback ────────────────────────────────────────────────────────────
DOCUMENTS_DIR    = os.getenv("DOCUMENTS_DIR",    "./documents")


# ══════════════════════════════════════════════════════════════════════════════
#  SHARED PLAN → DOCUMENT CONVERTER  (same logic for all sources)
# ══════════════════════════════════════════════════════════════════════════════

def _plan_to_text(plan: dict, company_info: str = "") -> str:
    """Serialize one plan dict into a readable text block for embedding."""
    text  = f"{company_info}\n" if company_info else ""
    text += f"Plan ID: {plan.get('id', '')}\n"
    text += f"Plan Name: {plan.get('name', '')} ({plan.get('name_ar', '')})\n"
    text += f"Type: {plan.get('type', '')}\n"
    text += f"Target: {plan.get('target', 'General')}\n"
    text += f"Monthly Fee: {plan.get('monthly_fee_jd', plan.get('price', ''))} JD\n"

    for key in ("call_rates", "data"):
        val = plan.get(key, {})
        if val and isinstance(val, dict):
            text += f"{key.replace('_', ' ').capitalize()}:\n"
            for k, v in val.items():
                text += f"  {k.replace('_', ' ')}: {v}\n"

    for field in ("features", "inclusions", "benefits", "services", "add_ons"):
        val = plan.get(field)
        if val:
            text += f"{field.capitalize()}:\n"
            if isinstance(val, list):
                for item in val:
                    text += f"  - {item}\n"
            elif isinstance(val, dict):
                for k, v in val.items():
                    text += f"  {k.replace('_', ' ')}: {v}\n"
            else:
                text += f"  {val}\n"

    skip = {"id","name","name_ar","type","target","monthly_fee_jd","price",
             "call_rates","data","features","inclusions","benefits","services","add_ons"}
    for k, v in plan.items():
        if k not in skip:
            text += f"{k.replace('_', ' ').capitalize()}: {v}\n"

    return text


def _plans_json_to_docs(data: dict, source_label: str) -> List[Document]:
    """Convert the standard all_plans.json structure into LangChain Documents."""
    company      = data.get("company", {})
    company_info = (
        f"Company: {company.get('name', '')} ({company.get('name_ar', '')})\n"
        f"Customer Service: {company.get('customer_service', '1499')}\n"
        f"Type: {company.get('type', '')}\n"
    )
    docs = []
    for plan in data.get("plans", []):
        docs.append(Document(
            page_content=_plan_to_text(plan, company_info),
            metadata={
                "source"   : source_label,
                "plan_id"  : plan.get("id"),
                "plan_name": plan.get("name"),
            }
        ))
    print(f"  Parsed {len(docs)} plans from {source_label}")
    return docs


# ══════════════════════════════════════════════════════════════════════════════
#  SOURCE 1 — PostgreSQL / MySQL
# ══════════════════════════════════════════════════════════════════════════════

def load_from_database() -> List[Document]:
    """
    Fetch rows from a plans table and convert each row to a Document.

    Expected table columns (add/remove to match your schema):
      id, name, name_ar, type, target, monthly_fee_jd,
      data_gb, local_minutes, int_minutes, sms_count, features (JSON text)

    Works with both PostgreSQL (psycopg2) and MySQL (mysql-connector-python).
    """
    print(f"  Connecting to {DB_TYPE} database '{DB_NAME}' on {DB_HOST}:{DB_PORT}...")

    if DB_TYPE == "mysql":
        import mysql.connector
        conn   = mysql.connector.connect(
            host=DB_HOST, port=int(DB_PORT),
            database=DB_NAME, user=DB_USER, password=DB_PASSWORD
        )
        cursor = conn.cursor(dictionary=True)
    else:
        import psycopg2
        import psycopg2.extras
        conn   = psycopg2.connect(
            host=DB_HOST, port=int(DB_PORT),
            dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD
        )
        cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    cursor.execute(f"SELECT * FROM {DB_TABLE} WHERE active = TRUE ORDER BY id")
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    print(f"  Fetched {len(rows)} rows from table '{DB_TABLE}'")

    docs = []
    for row in rows:
        plan = dict(row)

        # If your DB stores features as a JSON string, parse it
        for field in ("features", "inclusions", "benefits", "data", "call_rates"):
            if isinstance(plan.get(field), str):
                try:
                    plan[field] = json.loads(plan[field])
                except (json.JSONDecodeError, TypeError):
                    pass

        docs.append(Document(
            page_content=_plan_to_text(plan, ""),
            metadata={
                "source"   : f"database:{DB_TABLE}",
                "plan_id"  : plan.get("id"),
                "plan_name": plan.get("name"),
            }
        ))

    print(f"  Converted {len(docs)} database rows to Documents")
    return docs


# ══════════════════════════════════════════════════════════════════════════════
#  SOURCE 2 — REST API
# ══════════════════════════════════════════════════════════════════════════════

def load_from_api() -> List[Document]:
    """
    GET {API_URL} → expects JSON in one of two shapes:
      Shape A: { "company": {...}, "plans": [...] }   ← same as all_plans.json
      Shape B: [ { plan }, { plan }, ... ]            ← plain array of plans
    """
    print(f"  Fetching plans from API: {API_URL}")

    headers = {"Accept": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    response = requests.get(API_URL, headers=headers, timeout=API_TIMEOUT)
    response.raise_for_status()
    data = response.json()

    # Normalise to Shape A
    if isinstance(data, list):
        data = {"company": {}, "plans": data}

    return _plans_json_to_docs(data, source_label=API_URL)


# ══════════════════════════════════════════════════════════════════════════════
#  SOURCE 3 — Amazon S3
# ══════════════════════════════════════════════════════════════════════════════

def load_from_s3() -> List[Document]:
    """
    List all objects under S3_PREFIX in S3_BUCKET.
    Supports .json (plans format), .pdf, .docx, .txt files.
    Downloads each to a temp file, processes it, then deletes it.
    """
    import boto3

    print(f"  Connecting to S3 bucket '{S3_BUCKET}' prefix '{S3_PREFIX}'...")
    s3 = boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY     or None,
        aws_secret_access_key=AWS_SECRET_KEY or None,
        # If running on EC2/ECS with an IAM role, omit the keys above
        # and boto3 picks up the role credentials automatically.
    )

    paginator = s3.get_paginator("list_objects_v2")
    pages     = paginator.paginate(Bucket=S3_BUCKET, Prefix=S3_PREFIX)

    docs = []
    for page in pages:
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue                         # skip folder entries

            ext = os.path.splitext(key)[1].lower()
            print(f"  Downloading s3://{S3_BUCKET}/{key}")

            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                s3.download_fileobj(S3_BUCKET, key, tmp)
                tmp_path = tmp.name

            try:
                if ext == ".json":
                    with open(tmp_path, encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, list):
                        data = {"company": {}, "plans": data}
                    docs.extend(_plans_json_to_docs(data, source_label=f"s3://{S3_BUCKET}/{key}"))

                elif ext == ".pdf":
                    docs.extend(PyPDFLoader(tmp_path).load())

                elif ext == ".docx":
                    docs.extend(UnstructuredWordDocumentLoader(
                        tmp_path, mode="elements"
                    ).load())

                elif ext == ".txt":
                    docs.extend(TextLoader(tmp_path, encoding="utf-8").load())

                else:
                    print(f"  Skipped unsupported file type: {key}")

            except Exception as e:
                print(f"  Warning — could not process {key}: {e}")
            finally:
                os.unlink(tmp_path)

    print(f"  Total {len(docs)} Documents loaded from S3")
    return docs


# ══════════════════════════════════════════════════════════════════════════════
#  SOURCE 4 — Remote JSON URL
# ══════════════════════════════════════════════════════════════════════════════

def load_from_remote_url() -> List[Document]:
    """
    Download all_plans.json from any public or authenticated HTTPS URL.
    Same JSON shape as the local file.
    """
    print(f"  Fetching JSON from URL: {REMOTE_JSON_URL}")

    headers  = {"Accept": "application/json"}
    if API_KEY:                                  # reuse API_KEY if the URL is protected
        headers["Authorization"] = f"Bearer {API_KEY}"

    response = requests.get(REMOTE_JSON_URL, headers=headers, timeout=API_TIMEOUT)
    response.raise_for_status()
    data = response.json()

    if isinstance(data, list):
        data = {"company": {}, "plans": data}

    return _plans_json_to_docs(data, source_label=REMOTE_JSON_URL)


# ══════════════════════════════════════════════════════════════════════════════
#  SOURCE 5 — Local folder (original behaviour)
# ══════════════════════════════════════════════════════════════════════════════

def load_from_local(directory: str = DOCUMENTS_DIR) -> List[Document]:
    """Load .docx / .pdf / .txt / .json files from a local folder."""
    docs = []

    for pattern, Cls in [("**/*.docx", lambda fp: UnstructuredWordDocumentLoader(fp, mode="elements")),
                          ("**/*.pdf",  PyPDFLoader),
                          ("**/*.txt",  TextLoader)]:
        for fp in glob.glob(os.path.join(directory, pattern), recursive=True):
            try:
                docs.extend(Cls(fp).load())
                print(f"  Loaded: {fp}")
            except Exception as e:
                print(f"  Warning — could not load {fp}: {e}")

    for fp in glob.glob(os.path.join(directory, "**/*.json"), recursive=True):
        try:
            with open(fp, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                data = {"company": {}, "plans": data}
            docs.extend(_plans_json_to_docs(data, source_label=fp))
        except Exception as e:
            print(f"  Warning — could not load {fp}: {e}")

    print(f"  Total {len(docs)} Documents loaded from local folder")
    return docs


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN ENTRY POINT — call this from your backend / server
# ══════════════════════════════════════════════════════════════════════════════

def load_all_documents() -> List[Document]:
    """
    Single function to call from zain_rag_backend.py and zain_rag_server.py.
    Reads DATA_SOURCE env variable and dispatches to the right loader.

    Usage:
        from zain_data_loader import load_all_documents
        docs = load_all_documents()
    """
    source = DATA_SOURCE.strip().lower()
    print(f"\n[DataLoader] Source = '{source}'")

    if source == "postgres" or source == "mysql":
        return load_from_database()
    elif source == "api":
        return load_from_api()
    elif source == "s3":
        return load_from_s3()
    elif source == "url":
        return load_from_remote_url()
    else:                                        # "local" or anything unrecognised
        return load_from_local()
