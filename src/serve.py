from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import faiss
import os
from sentence_transformers import SentenceTransformer
import numpy as np
from transformers import pipeline
import torch

app = FastAPI(title="mlproject API")

class QARequest(BaseModel):
    query: str
    k: int = 3

# Lazy-loaded components
_index = None
_model = None
_mapping = None
_generator = None


def load_index(index_path='models/faiss.index'):
    global _index, _model, _mapping
    if _index is None:
        if not os.path.exists(index_path):
            raise RuntimeError('Index not found. Run src/embed.py to build index')
        _index = faiss.read_index(index_path)
        _model = SentenceTransformer('all-MiniLM-L6-v2')
        # lazy-load a small text-generation model for RAG synthesis
        global _generator
        if _generator is None:
            device = 0 if torch.cuda.is_available() else -1
            try:
                _generator = pipeline('text2text-generation', model='google/flan-t5-small', device=device)
            except Exception:
                # fallback: CPU without device flag
                _generator = pipeline('text2text-generation', model='google/flan-t5-small')
        mapping_path = index_path + '.meta'
        _mapping = []
        with open(mapping_path, 'r', encoding='utf-8') as f:
            for line in f:
                _mapping.append(line.strip().split('\t', 1)[1])
    return _index, _model, _mapping


def load_doc_texts(docs_dir='data/docs'):
    texts = {}
    for fname in os.listdir(docs_dir):
        if fname.endswith('.txt'):
            with open(os.path.join(docs_dir, fname), 'r', encoding='utf-8') as f:
                texts[fname] = f.read()
    return texts


@app.post('/qa')
async def qa(req: QARequest):
    index, emb_model, mapping = load_index()
    q_emb = emb_model.encode([req.query])
    D, I = index.search(np.array(q_emb).astype('float32'), req.k)
    docs = load_doc_texts()
    results = []
    for idx in I[0]:
        docname = mapping[idx]
        results.append({'doc': docname, 'text': docs.get(docname, '')})
    # Build a context string and generate a concise answer using the small generator
    context = '\n\n'.join([r['text'] for r in results])
    prompt = f"Use the following context to answer the question.\nContext:\n{context}\nQuestion: {req.query}\nAnswer:"
    # attempt generation; if generator missing, fall back to concatenation
    try:
        gen = _generator(prompt, max_length=256, do_sample=False)
        generated = gen[0].get('generated_text') or gen[0].get('text')
    except Exception:
        generated = '\n---\n'.join([r['text'] for r in results])

    return {'query': req.query, 'answer': generated, 'sources': [r['doc'] for r in results]}


@app.get('/health')
async def health():
    return {'status': 'ok'}
