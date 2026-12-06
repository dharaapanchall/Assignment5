#!/usr/bin/env python3
# llm_ocr_rag.py
"""
Retrieval-Augmented Generation (RAG) for noisy receipt OCR.

Pipeline
  1. Knowledge source : true_receipt_contents.txt (hand transcription of the receipts)
  2. Vector database  : Chroma (persistent, local). The reference text is split into
                        overlapping chunks of receipt lines and embedded with Chroma's
                        default embedding model (all-MiniLM-L6-v2, runs locally).
  3. Retrieval        : the noisy OCR text (extracted_receipt_contents.txt, produced by
                        text_extraction.py) or the user's question is used as the query;
                        the most similar reference chunks are retrieved.
  4. Generation       : the gpt-oss LLM hosted on the NRP Nautilus Hypercluster
                        (OpenAI-compatible API) receives the OCR text + retrieved chunks
                        and identifies / corrects the purchased items.

Setup
  pip install chromadb openai
  set NRP_API_KEY=<your token from https://nrp-portal.pages.dev/llmtoken>   (Windows cmd)
  $env:NRP_API_KEY="<your token>"                                   (PowerShell)

Usage
  python llm_ocr_rag.py                       # interactive chat (for screenshots)
  python llm_ocr_rag.py --query "List all purchased items on receipt 3.jpg with prices"
  python llm_ocr_rag.py --batch               # extract items of every receipt, with RAG
  python llm_ocr_rag.py --batch --no-rag      # same prompt WITHOUT retrieval (baseline)
  python llm_ocr_rag.py --batch --dry-run     # show retrieval + prompts, no LLM call
"""

import argparse
import csv
import os
import re
import sys
from collections import Counter

import chromadb

DEFAULT_BASE_URL = "https://ellm.nrp-nautilus.io/v1"
DEFAULT_MODEL = "gpt-oss"
COLLECTION = "true_receipts"
KEY_FILE = "nrp_key.txt"   # optional: paste the API key here (this file is git-ignored)

SYSTEM_PROMPT = (
    "You are a receipt-processing assistant. You receive text produced by an OCR engine "
    "(Tesseract) from photos of shopping receipts. OCR text is noisy: characters can be "
    "misread (5<->6, 0<->O, 1<->l, @ -> 8), words can be split or merged, and lines can be "
    "missing. When REFERENCE excerpts from the verified receipt database are provided, use "
    "them to correct item names and prices. Only report items that were actually purchased: "
    "ignore subtotal, tax, total, payment, change, card and barcode lines. A voided entry or "
    "coupon is a negative amount. Never invent items that are in neither the OCR text nor "
    "the reference."
)

EXTRACT_INSTRUCTIONS = (
    "Identify the store and list every purchased item on this receipt with its price.\n"
    "Answer in exactly this format and nothing else:\n"
    "STORE: <store name>\n"
    "<item name> | <price as a number, negative for voids/coupons/discounts>\n"
    "<item name> | <price>\n"
    "...\n"
    "TOTAL | <sum of the item prices>"
)


# ---------------------------------------------------------------- data loading
def split_receipts(path):
    """Return {receipt file name: text} for a file with '===== Receipt: X =====' headers."""
    sections, cur = {}, None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            m = re.match(r"=+\s*Receipt:\s*(.+?)\s*=+\s*$", line.strip())
            if m:
                cur = m.group(1)
                sections[cur] = []
            elif cur is not None:
                sections[cur].append(line.rstrip("\n"))
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def chunk_receipt(text, size=8, overlap=3):
    """Overlapping windows of receipt lines (small chunks => precise retrieval)."""
    lines = [l for l in text.splitlines() if l.strip()]
    chunks, step = [], max(1, size - overlap)
    for start in range(0, max(1, len(lines) - overlap), step):
        chunk = lines[start:start + size]
        if chunk:
            chunks.append("\n".join(chunk))
    return chunks


# ---------------------------------------------------------------- vector db
def build_vector_db(reference_path, db_dir, rebuild=False):
    """Create (or reuse) a persistent Chroma collection with the reference receipts."""
    client = chromadb.PersistentClient(path=db_dir)
    if rebuild:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    col = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    if col.count() > 0:
        return col

    receipts = split_receipts(reference_path)
    ids, docs, metas = [], [], []
    for fname, text in receipts.items():
        lines = [l for l in text.splitlines() if l.strip()]
        store = next((l.strip() for l in lines if re.search(r"wal.?mart|trader joe", l, re.I)), lines[0])
        for i, chunk in enumerate(chunk_receipt(text)):
            ids.append(f"{fname}-{i}")
            # store + receipt id in the chunk text so they survive retrieval
            docs.append(f"[Receipt {fname} | {store}]\n{chunk}")
            metas.append({"receipt": fname, "store": store, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    print(f"[RAG] Indexed {len(docs)} chunks from {len(receipts)} reference receipts into Chroma ({db_dir})")
    return col


def retrieve(col, query_text, k=6):
    """Return the k most similar reference chunks for query_text."""
    res = col.query(query_texts=[query_text], n_results=min(k, col.count()))
    return [
        {"text": d, "receipt": m["receipt"], "distance": dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def retrieve_for_ocr_receipt(col, ocr_text, k=8):
    """
    A whole receipt is longer than the embedding model's input window, so query with
    several OCR windows, vote for the best-matching reference receipt and then return
    that receipt's chunks (plus any other strongly matching chunks).
    """
    hits = []
    for window in chunk_receipt(ocr_text, size=8, overlap=2):
        hits.extend(retrieve(col, window, k=3))
    if not hits:
        return [], None
    votes = Counter()
    for h in hits:
        votes[h["receipt"]] += 1.0 - h["distance"]
    best = votes.most_common(1)[0][0]
    best_chunks = col.get(where={"receipt": best})
    order = sorted(zip(best_chunks["metadatas"], best_chunks["documents"]), key=lambda x: x[0]["chunk"])
    chunks = [d for _, d in order]
    return chunks[:k] if k else chunks, best


# ---------------------------------------------------------------- LLM
def make_llm_client(args):
    from openai import OpenAI
    key = args.api_key
    if not key and os.path.exists(KEY_FILE):
        # key pasted into nrp_key.txt (git-ignored); drop any spaces/line breaks from copying
        key = re.sub(r"\s+", "", open(KEY_FILE, encoding="utf-8-sig").read())
    if not key:
        key = re.sub(r"\s+", "", os.environ.get("NRP_API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
    if not key:
        sys.exit(f"No API key. Paste your NRP key into {KEY_FILE}, set NRP_API_KEY, or pass --api-key.")
    return OpenAI(api_key=key, base_url=args.base_url)


def ask_llm(client, model, user_prompt, temperature=0.0):
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user_prompt}],
    )
    text = resp.choices[0].message.content or ""
    # LLMs sometimes emit typographic spaces/dashes; normalise them for console + parsing
    for bad, good in {" ": " ", " ": " ", " ": " ", "‑": "-", "–": "-", "—": "-", "−": "-"}.items():
        text = text.replace(bad, good)
    return text.strip()


def build_prompt(question, ocr_text=None, context_chunks=None):
    parts = []
    if context_chunks:
        parts.append("REFERENCE (verified receipt text retrieved from the vector database):\n"
                     + "\n---\n".join(context_chunks))
    if ocr_text:
        parts.append("OCR TEXT (noisy, extracted by Tesseract):\n" + ocr_text)
    parts.append("TASK:\n" + question)
    return "\n\n".join(parts)


# ---------------------------------------------------------------- output parsing
def parse_llm_items(answer):
    store, items = None, []
    for line in answer.splitlines():
        line = line.strip().strip("*").strip()
        if line.upper().startswith("STORE:"):
            store = line.split(":", 1)[1].strip()
            continue
        if "|" not in line:
            continue
        name, _, price = line.rpartition("|")
        name = name.strip().strip("|").strip()
        m = re.search(r"-?\$?-?\d+(?:\.\d+)?", price.replace(",", ""))
        if not name or not m or name.upper() == "TOTAL" or set(name) <= set("-: "):
            continue
        val = float(m.group(0).replace("$", ""))
        if "-" in price and val > 0:
            val = -val
        items.append((name, round(val, 2)))
    return store, items


def fmt_amount(v):
    return f"-${abs(v):.2f}" if v < 0 else f"${v:.2f}"


# ---------------------------------------------------------------- modes
def run_batch(args, col):
    ocr = split_receipts(args.ocr)
    client = None if args.dry_run else make_llm_client(args)
    tag = "norag" if args.no_rag else "rag"
    log_path = f"llm_{tag}_results.txt"
    csv_path = f"llm_{tag}_shopping_summary.csv"
    rows, log = [], []
    for fname, ocr_text in ocr.items():
        chunks, matched = (None, None) if args.no_rag else retrieve_for_ocr_receipt(col, ocr_text, k=0)
        prompt = build_prompt(EXTRACT_INSTRUCTIONS, ocr_text=ocr_text, context_chunks=chunks)
        header = f"===== {fname}  (RAG: {'off' if args.no_rag else 'on, matched reference ' + str(matched)}) ====="
        print(header)
        if args.dry_run:
            print(prompt[:1500] + ("\n...[truncated]" if len(prompt) > 1500 else ""))
            continue
        answer = ask_llm(client, args.model, prompt)
        print(answer + "\n")
        log.append(f"{header}\n{answer}\n")
        store, items = parse_llm_items(answer)
        store = store or "Unknown Store"
        for name, price in items:
            rows.append({"store": store, "item": name, "amount": fmt_amount(price)})
        rows.append({"store": store, "item": "Total", "amount": fmt_amount(round(sum(p for _, p in items), 2))})
    if args.dry_run:
        return
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(log))
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["store", "item", "amount"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved LLM answers to {log_path} and items to {csv_path}")
    print(f"Score it:  python evaluate_ocr.py --csv {csv_path}")


def answer_question(args, col, client, question):
    """Free-form query: retrieve reference chunks for the question + whole OCR file."""
    ocr_text = open(args.ocr, encoding="utf-8").read()
    receipt_ids = re.findall(r"\b(\d+\.jpg)\b", question)
    ocr_sections = split_receipts(args.ocr)
    if receipt_ids:   # focus on the receipt(s) the user asked about
        ocr_text = "\n\n".join(f"===== Receipt: {r} =====\n{ocr_sections.get(r, '')}" for r in receipt_ids)
    chunks = []
    if not args.no_rag:
        seen = set()
        for r in receipt_ids:
            c, _ = retrieve_for_ocr_receipt(col, ocr_sections.get(r, ""), k=0)
            for x in c:
                if x not in seen:
                    seen.add(x)
                    chunks.append(x)
        for h in retrieve(col, question, k=args.k):
            if h["text"] not in seen:
                seen.add(h["text"])
                chunks.append(h["text"])
    prompt = build_prompt(question, ocr_text=ocr_text, context_chunks=chunks)
    if args.show_context:
        print("\n----- retrieved context -----\n" + "\n---\n".join(chunks) + "\n-----------------------------\n")
    if args.dry_run:
        return prompt
    return ask_llm(client, args.model, prompt)


def run_chat(args, col):
    client = None if args.dry_run else make_llm_client(args)
    print(f"RAG receipt assistant  (model={args.model}, RAG={'off' if args.no_rag else 'on'})")
    print("Ask about the receipts, e.g. 'List all purchased items on receipt 3.jpg with prices'.")
    print("Type 'exit' to quit.\n")
    while True:
        try:
            q = input("Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break
        print("\n" + answer_question(args, col, client, q) + "\n")


def main():
    # Windows consoles default to cp1252; never crash on a character the LLM returns
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="RAG over receipt OCR text with gpt-oss (NRP Nautilus) + Chroma")
    ap.add_argument("--reference", default="true_receipt_contents.txt", help="ground-truth knowledge source")
    ap.add_argument("--ocr", default="extracted_receipt_contents.txt", help="Tesseract output from text_extraction.py")
    ap.add_argument("--db-dir", default="chroma_db", help="Chroma persistence folder")
    ap.add_argument("--rebuild", action="store_true", help="re-index the reference file")
    ap.add_argument("--model", default=os.environ.get("NRP_MODEL", DEFAULT_MODEL))
    ap.add_argument("--base-url", default=os.environ.get("NRP_BASE_URL", DEFAULT_BASE_URL))
    ap.add_argument("--api-key", default=None, help="defaults to $NRP_API_KEY")
    ap.add_argument("--k", type=int, default=6, help="chunks retrieved for a free-form question")
    ap.add_argument("--query", default=None, help="ask one question and exit")
    ap.add_argument("--batch", action="store_true", help="extract items from every OCR'd receipt")
    ap.add_argument("--no-rag", action="store_true", help="disable retrieval (baseline comparison)")
    ap.add_argument("--dry-run", action="store_true", help="show retrieval/prompt without calling the LLM")
    ap.add_argument("--show-context", action="store_true", help="print the retrieved chunks")
    args = ap.parse_args()

    for p in (args.reference, args.ocr):
        if not os.path.exists(p):
            sys.exit(f"Missing {p}. Run text_extraction.py first / create true_receipt_contents.txt.")

    col = build_vector_db(args.reference, args.db_dir, rebuild=args.rebuild)

    if args.batch:
        run_batch(args, col)
    elif args.query:
        client = None if args.dry_run else make_llm_client(args)
        print(answer_question(args, col, client, args.query))
    else:
        run_chat(args, col)


if __name__ == "__main__":
    main()
