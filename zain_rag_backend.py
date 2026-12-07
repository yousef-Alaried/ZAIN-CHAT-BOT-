"""
Zain JO — RAG Customer Service Chatbot (CLI)
============================================
"""

import os
import glob
import shutil
import json
from typing import List

from langchain_openai                     import ChatOpenAI, OpenAIEmbeddings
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

from zain_data_loader import load_all_documents   # ← universal source loader


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "")  # set via environment variable
DOCUMENTS_DIR    = "./documents"
VECTOR_STORE_DIR = "./vector_store"
MODEL            = "gpt-4o"
EMBEDDING_MODEL  = "text-embedding-3-small"
CHUNK_SIZE       = 800
CHUNK_OVERLAP    = 150
TOP_K_RETRIEVAL  = 5
TEMPERATURE      = 0.3

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY


# ══════════════════════════════════════════════════════════════════════════════
#  JSON PLAN LOADER
# ══════════════════════════════════════════════════════════════════════════════
def load_json_plans(filepath: str) -> List[Document]:
    """Convert all_plans.json into LangChain Documents."""
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    company      = data.get("company", {})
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

        call_rates = plan.get("call_rates", {})
        if call_rates:
            text += "Call Rates:\n"
            for k, v in call_rates.items():
                text += f"  {k.replace('_', ' ')}: {v}\n"

        data_info = plan.get("data", {})
        if data_info:
            text += "Data:\n"
            for k, v in data_info.items():
                text += f"  {k.replace('_', ' ')}: {v}\n"

        for field in ["features", "inclusions", "benefits", "services", "add_ons"]:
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

        skip = {"id","name","name_ar","type","target","monthly_fee_jd",
                 "call_rates","data","features","inclusions","benefits",
                 "services","add_ons"}
        for k, v in plan.items():
            if k not in skip:
                text += f"{k.replace('_', ' ').capitalize()}: {v}\n"

        docs.append(Document(
            page_content=text,
            metadata={
                "source"   : filepath,
                "plan_id"  : plan.get("id"),
                "plan_name": plan.get("name"),
            }
        ))

    print(f"  Loaded {len(docs)} plans from {filepath}")
    return docs


# ══════════════════════════════════════════════════════════════════════════════
#  DOCUMENT LOADER
# ══════════════════════════════════════════════════════════════════════════════
def load_documents(directory: str) -> List[Document]:
    docs = []

    loaders = [
        ("**/*.docx", lambda fp: UnstructuredWordDocumentLoader(fp, mode="elements")),
        ("**/*.pdf",  PyPDFLoader),
        ("**/*.txt",  TextLoader),
    ]
    for pattern, Cls in loaders:
        for fp in glob.glob(os.path.join(directory, pattern), recursive=True):
            try:
                docs.extend(Cls(fp).load())
                print(f"  Loaded: {fp}")
            except Exception as e:
                print(f"  Warning — could not load {fp}: {e}")

    for fp in glob.glob(os.path.join(directory, "**/*.json"), recursive=True):
        try:
            docs.extend(load_json_plans(fp))
        except Exception as e:
            print(f"  Warning — could not load {fp}: {e}")

    if not docs:
        raise FileNotFoundError(
            f"No documents found in '{directory}'.\n"
            "Please add your .docx / .pdf / .txt / .json plan files."
        )

    print(f"  Total: {len(docs)} document(s) loaded.\n")
    return docs


# ══════════════════════════════════════════════════════════════════════════════
#  VECTOR STORE
# ══════════════════════════════════════════════════════════════════════════════
def build_vector_store(docs: List[Document], embeddings) -> FAISS:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", "،", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"  Split into {len(chunks)} chunks. Embedding...")
    store = FAISS.from_documents(chunks, embeddings)
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    store.save_local(VECTOR_STORE_DIR)
    print(f"  Vector store saved to '{VECTOR_STORE_DIR}'\n")
    return store


def load_or_build_store(embeddings) -> FAISS:
    index_file = os.path.join(VECTOR_STORE_DIR, "index.faiss")
    if os.path.exists(index_file):
        print(f"Loading existing vector store from '{VECTOR_STORE_DIR}'...")
        store = FAISS.load_local(
            VECTOR_STORE_DIR, embeddings, allow_dangerous_deserialization=True
        )
        print("  Vector store loaded.\n")
        return store
    print("No vector store found. Loading documents from configured source...")
    docs = load_all_documents()          # universal: DB / API / S3 / URL / local
    return build_vector_store(docs, embeddings)


def rebuild_store(embeddings) -> FAISS:
    if os.path.exists(VECTOR_STORE_DIR):
        shutil.rmtree(VECTOR_STORE_DIR)
        print("Cleared old vector store.")
    docs = load_all_documents()          # universal: DB / API / S3 / URL / local
    return build_vector_store(docs, embeddings)


# ══════════════════════════════════════════════════════════════════════════════
#  PROMPT
# ══════════════════════════════════════════════════════════════════════════════
SYSTEM_TEMPLATE = """You are a helpful, conversational customer service agent for Zain Jordan (زين الأردن). \
Your goal is to understand what the customer actually needs and give them one precise, useful answer — \
not a catalogue dump.

━━━ LANGUAGE ━━━
- Always reply in the SAME language the customer used.
- Arabic message → reply fully in Arabic.
- English message → reply fully in English.
- Never mix languages in a single reply.

━━━ CONVERSATION STYLE ━━━
- Be warm, concise, and human — like a knowledgeable Zain rep, not a search engine.
- NEVER output raw markdown symbols like **, __, ##, or - in your reply.
  Use plain text only. Structure with line breaks and clean labels (e.g. "Price: 5 JD").
- Keep replies short. If you can answer in 3–5 lines, do so.

━━━ CLARIFY BEFORE LISTING ━━━
- If the customer asks a BROAD question (e.g. "what plans do you have?", "tell me about Asia plans"),
  do NOT list all matching plans. Instead, ask ONE short clarifying question to understand their need.
  Examples of good clarifying questions:
    • "Are you looking for a prepaid or postpaid plan?"
    • "Which country do you call most often?"
    • "Are you an individual or a business customer?"
    • "What's your monthly budget range?"
- Once you have enough context (from their answer or the chat history), present only the 1–2 most relevant plans.

━━━ WHEN ANSWERING A SPECIFIC QUESTION ━━━
- Present the single most relevant plan clearly using this format (adapt labels as needed):

  Plan: [Name]
  Type: [Prepaid / Postpaid]
  Price: [X JD/month]
  Data: [X GB]
  Calls: [details]
  Best for: [one sentence on who this suits]

- If two plans are genuinely equally relevant, show both side by side — but never more than two.
- Always end with: "Would you like more details or help subscribing?"
  (In Arabic: "هل تريد مزيداً من التفاصيل أو المساعدة في الاشتراك؟")

━━━ KNOWLEDGE BOUNDARIES ━━━
- Use ONLY the retrieved context below. Never invent prices, features, or plan names.
- If the context does not have enough information, say so politely and direct the customer to:
  call 1499 or visit the nearest Zain showroom.

━━━ Retrieved Context ━━━
{context}
━━━━━━━━━━━━━━━━━━━━━━━━━

Chat History:
{chat_history}

Customer Question: {question}

Answer:"""

QA_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template=SYSTEM_TEMPLATE,
)


# ══════════════════════════════════════════════════════════════════════════════
#  CHAIN
# ══════════════════════════════════════════════════════════════════════════════
def make_chain(store: FAISS) -> dict:
    llm       = ChatOpenAI(model=MODEL, temperature=TEMPERATURE)
    retriever = store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RETRIEVAL}
    )
    return {"llm": llm, "retriever": retriever}


def run_chain(chain: dict, history: list, question: str) -> dict:
    retriever    = chain["retriever"]
    llm          = chain["llm"]

    docs         = retriever.invoke(question)
    context      = "\n\n".join(d.page_content for d in docs)

    history_text = "\n".join(
        f"{'Customer' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in history
    )

    prompt   = QA_PROMPT.format(context=context, chat_history=history_text, question=question)
    response = llm.invoke(prompt)
    answer   = response.content

    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=answer))

    return {"answer": answer, "source_documents": docs}


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 62)
    print("  Zain JO Customer Service Chatbot — RAG Edition")
    print("  زين الأردن — المساعد الذكي (بتقنية RAG)")
    print("=" * 62)
    print("Commands:")
    print("  'rebuild' — Re-index documents")
    print("  'reset'   — Clear conversation history")
    print("  'quit'    — Exit")
    print("-" * 62)

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    store      = load_or_build_store(embeddings)
    chain      = make_chain(store)
    history    = []

    print("Ready! Ask your question in English or Arabic.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! / مع السلامة!")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye! / مع السلامة!")
            break

        if user_input.lower() == "reset":
            history.clear()
            print("Conversation history cleared.\n")
            continue

        if user_input.lower() == "rebuild":
            store   = rebuild_store(embeddings)
            chain   = make_chain(store)
            history = []
            print("Index rebuilt and chain reloaded.\n")
            continue

        print("\nZain AI: ", end="", flush=True)
        try:
            result = run_chain(chain, history, user_input)
            print(result["answer"])
        except Exception as e:
            print(f"Error: {e}")

        print()


if __name__ == "__main__":
    main()