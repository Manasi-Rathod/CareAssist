# backend/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from pathlib import Path
import json, os, datetime, logging
from .tools import get_patient_by_name, log
import faiss, numpy as np
from sentence_transformers import SentenceTransformer
from duckduckgo_search import DDGS
from dotenv import load_dotenv

# Load .env if present (optional)
BASE = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=BASE / ".env")

# Logging config (structured JSON lines)
LOG_DIR = BASE / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "interactions.log"
logging.basicConfig(filename=str(LOG_FILE), level=logging.INFO, format='%(message)s')

# File paths
REF_DIR = BASE / "data" / "reference"
INDEX_PATH = BASE / "backend_index.faiss"
META_PATH = BASE / "backend_index_meta.json"

app = FastAPI(title='Post-Discharge POC API')

class NameIn(BaseModel):
    name: str

class ClinicalQuery(BaseModel):
    name: str
    question: str

# Load model once
MODEL_NAME = 'all-MiniLM-L6-v2'
MODEL = SentenceTransformer(MODEL_NAME)

# Load FAISS index + metadata (if available)
def load_index_and_meta():
    if not INDEX_PATH.exists() or not META_PATH.exists():
        log('Vector index or metadata not found. Please run vector_build.py first.')
        return None, None
    index = faiss.read_index(str(INDEX_PATH))
    with open(META_PATH, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    return index, meta

INDEX, META = load_index_and_meta()

# Urgent phrases detector
URGENT_KEYWORDS = [
    "very low urine", "no urine", "no pee", "no urine output",
    "chest pain", "severe shortness", "fainting", "severe confusion",
    "unresponsive", "difficulty breathing", "shortness of breath"
]
def is_urgent(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in URGENT_KEYWORDS)

# DuckDuckGo web-fallback helper
def web_search_fallback(query: str, top_k: int = 3):
    """
    Use DuckDuckGo (duckduckgo-search) to fetch top_k results.
    Returns list of dicts: {'title','link','snippet'}.
    """
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=top_k)
            output = []
            for r in results:
                output.append({
                    "title": r.get("title"),
                    "link": r.get("href"),
                    "snippet": r.get("body")
                })
            return output
    except Exception as e:
        logging.warning(json.dumps({"time": datetime.datetime.utcnow().isoformat(), "type": "web_search_error", "error": str(e)}))
        return []

@app.post('/api/receptionist')
def receptionist(payload: NameIn):
    p = get_patient_by_name(payload.name)
    if 'error' in p:
        if p['error'] == 'not_found':
            raise HTTPException(status_code=404, detail='Patient not found')
        else:
            raise HTTPException(status_code=400, detail='Multiple patients found, please be specific')
    resp = {
        'message': f"Hi {p['patient_name']}! I found your discharge record from {p['discharge_date']}. How are you feeling today? Are you following your medication schedule?",
        'patient_record': p
    }
    # structured log for receptionist lookup
    log_entry = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "handler": "receptionist",
        "patient_id": p.get("patient_id"),
        "patient_name": p.get("patient_name"),
        "action": "lookup",
    }
    logging.info(json.dumps(log_entry))
    return resp

@app.post('/api/clinical')
def clinical(payload: ClinicalQuery):
    # Validate patient exists
    p = get_patient_by_name(payload.name)
    if 'error' in p:
        raise HTTPException(status_code=404, detail='Patient not found')

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail='Empty question')

    if INDEX is None or META is None:
        raise HTTPException(status_code=500, detail='Vector index missing. Run vector_build.py')

    # Encode query and search
    qvec = MODEL.encode([question], convert_to_numpy=True).astype('float32')
    k = 5
    D, I = INDEX.search(qvec, k=k)

    # Collect hits
    hits = []
    for idx in I[0]:
        if str(idx) in META:
            item = META[str(idx)]
            hits.append({
                "chunk_id": item.get("chunk_id"),
                "text": item.get("text"),
                "source_file": item.get("source"),
                "page": item.get("page")
            })

    # Simple retrieval-quality proxy (L2 distance: lower is better)
    avg_dist = float(D[0].mean()) if (D is not None and D.size) else 1e9
    # Tune threshold as needed. Start with 1.0 for this model + chunking.
    RETRIEVAL_THRESHOLD = 1.0

    # If user explicitly asks for recent research, force web fallback
    explicit_recent = any(w in question.lower() for w in ["latest", "recent", "research", "new studies", "today", "2024", "2025", "recently"])

    fallback_to_web = (avg_dist > RETRIEVAL_THRESHOLD) or explicit_recent
    web_results = []
    if fallback_to_web:
        web_results = web_search_fallback(question, top_k=3)

    # Compose answer
    if (not fallback_to_web) and len(hits) > 0:
        combined_text = "\n\n".join([h['text'] for h in hits[:3]])
        guidance = (
            "Short guidance (educational only):\n"
            "- Monitor urine amount and timing; seek urgent care if urine is very low or absent for many hours.\n"
            "- Check daily weight; >1-2 kg gain in 24-48 hrs suggests fluid retention.\n"
            "- Continue prescribed medications and avoid NSAIDs without consulting your clinician.\n"
        )
        answer_text = f"Based on the reference material:\n\n{combined_text}\n\n{guidance}\n\nDisclaimer: This is educational only and not a substitute for medical advice."
    else:
        if web_results:
            pieces = []
            for r in web_results:
                title = r.get('title') or 'Result'
                snippet = r.get('snippet') or ''
                link = r.get('link') or ''
                pieces.append(f"{title}\n{snippet}\n{link}")
            answer_text = "I couldn't find a confident match in local references. Here are recent web results:\n\n" + "\n\n---\n\n".join(pieces)
        else:
            answer_text = "I couldn't find recent references online and local references were not confident. Please consult your clinician."

    # Urgent detection
    urgent_flag = is_urgent(question)

    # Structured log
    log_obj = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "handler": "clinical",
        "patient_id": p.get("patient_id"),
        "patient_name": p.get("patient_name"),
        "query": question,
        "avg_distance": avg_dist,
        "fallback_to_web": bool(fallback_to_web),
        "urgent": bool(urgent_flag),
        "retrieved": [{"source_file": h["source_file"], "page": h["page"], "chunk_id": h["chunk_id"]} for h in hits],
        "web_results": web_results
    }
    logging.info(json.dumps(log_obj))

    response = {
        "answer": answer_text,
        "sources": hits,
        "web_results": web_results,
        "patient": p,
        "fallback_to_web": bool(fallback_to_web),
        "urgent": bool(urgent_flag)
    }
    return response
