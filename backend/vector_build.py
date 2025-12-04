# backend/vector_build.py
"""
Builds a FAISS index from all .txt and .pdf files in data/reference/.
For PDFs we extract text page-by-page and record page numbers in metadata.
Produces:
 - backend_index.faiss
 - backend_index_meta.json
"""
from pathlib import Path
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import PyPDF2
import math

BASE = Path(__file__).resolve().parent.parent
REF_DIR = BASE / "data" / "reference"
INDEX_PATH = BASE / "backend_index.faiss"
META_PATH = BASE / "backend_index_meta.json"

MODEL_NAME = "all-MiniLM-L6-v2"
MODEL = SentenceTransformer(MODEL_NAME)

# Simple text chunker with optional overlap
def chunk_text(text, max_chars=800, overlap=100):
    text = text.replace("\r\n", " ").replace("\n", " ")
    words = text.split()
    if not words:
        return []
    chunks = []
    cur = []
    cur_len = 0
    for w in words:
        cur.append(w)
        cur_len += len(w) + 1
        if cur_len >= max_chars:
            chunks.append(" ".join(cur))
            # start new chunk with overlap
            if overlap > 0:
                cur = cur[-max(1, overlap//5):]  # keep last few words as approximate overlap
            else:
                cur = []
            cur_len = sum(len(x)+1 for x in cur)
    if cur:
        chunks.append(" ".join(cur))
    return chunks

def extract_text_from_pdf(path: Path):
    pages = []
    try:
        with open(path, "rb") as fh:
            reader = PyPDF2.PdfReader(fh)
            for pnum, page in enumerate(reader.pages, start=1):
                try:
                    txt = page.extract_text() or ""
                    pages.append((pnum, txt))
                except Exception:
                    pages.append((pnum, ""))
    except Exception as e:
        print(f"PDF read error for {path}: {e}")
    return pages

def collect_documents(ref_dir: Path):
    docs = []  # list of dicts: {'text','source','page'}
    for p in sorted(ref_dir.glob("*")):
        if p.suffix.lower() == ".txt":
            try:
                txt = p.read_text(encoding="utf-8")
            except Exception:
                txt = p.read_text(encoding="latin-1")
            chunks = chunk_text(txt)
            for i, c in enumerate(chunks):
                docs.append({"text": c, "source": str(p.name), "page": None, "chunk_id": len(docs)})
        elif p.suffix.lower() == ".pdf":
            pages = extract_text_from_pdf(p)
            for page_num, page_text in pages:
                # skip empty pages quickly
                if not (page_text and page_text.strip()):
                    continue
                chunks = chunk_text(page_text)
                for c in chunks:
                    docs.append({"text": c, "source": str(p.name), "page": page_num, "chunk_id": len(docs)})
        else:
            # ignore other files
            continue
    return docs

def build_index(docs):
    if len(docs) == 0:
        print("No documents found to index.")
        return None, None
    texts = [d["text"] for d in docs]
    print(f"Encoding {len(texts)} chunks with model {MODEL_NAME}...")
    embeddings = MODEL.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    embeddings = embeddings.astype("float32")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_PATH))
    # Build metadata as dict with numeric keys (stringified) for easy JSON indexing
    meta = {str(i): {"text": docs[i]["text"], "source": docs[i]["source"], "page": docs[i].get("page"), "chunk_id": i} for i in range(len(docs))}
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("Index and metadata saved to", INDEX_PATH, META_PATH)
    return index, meta

def main():
    print("Collecting reference documents from", REF_DIR)
    docs = collect_documents(REF_DIR)
    print("Total chunks to index:", len(docs))
    build_index(docs)

if __name__ == "__main__":
    main()
