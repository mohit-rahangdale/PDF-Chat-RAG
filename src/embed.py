import argparse
from sentence_transformers import SentenceTransformer
import os
import faiss
import glob


def load_docs(docs_dir):
    docs = []
    paths = glob.glob(os.path.join(docs_dir, '*.txt'))
    for p in paths:
        with open(p, 'r', encoding='utf-8') as f:
            docs.append({'id': os.path.basename(p), 'text': f.read()})
    return docs


def build_index(docs_dir, index_path, model_name='all-MiniLM-L6-v2'):
    docs = load_docs(docs_dir)
    texts = [d['text'] for d in docs]
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, show_progress_bar=True)
    d = emb.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(emb)
    faiss.write_index(index, index_path)
    # save mapping
    mapping_path = index_path + '.meta'
    with open(mapping_path, 'w', encoding='utf-8') as f:
        for i, doc in enumerate(docs):
            f.write(f"{i}\t{doc['id']}\n")
    print(f"Index saved to {index_path} and mapping to {mapping_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--docs_dir', type=str, default='data/docs')
    parser.add_argument('--index_path', type=str, default='models/faiss.index')
    args = parser.parse_args()
    build_index(args.docs_dir, args.index_path)
