import json
import pickle
import re
import os
from sentence_transformers import SentenceTransformer
import chromadb
from rank_bm25 import BM25Okapi

ARTIFACTS_DIR = "artifacts"
CHUNKS_FILE = os.path.join(ARTIFACTS_DIR, "chunks.jsonl")
BM25_FILE = os.path.join(ARTIFACTS_DIR, "bm25_index.pkl")

def build_index():
    if not os.path.exists(CHUNKS_FILE):
        print("Error: chunks.jsonl not found. Run ingest.py first.")
        return

    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=os.path.join(ARTIFACTS_DIR, "chroma_db"))
    
    try: client.delete_collection("course_docs")
    except: pass
    collection = client.create_collection("course_docs")

    max_batch = client.get_max_batch_size()
    print(f"ChromaDB max batch size: {max_batch}")
    
    batch_texts, batch_ids, batch_metas = [], [], []
    all_chunks_for_bm25 = []
    
    def flush_batch():
        if not batch_texts: return
        embeddings = embed_model.encode(batch_texts, batch_size=32).tolist()
        collection.add(
            embeddings=embeddings, 
            documents=batch_texts, 
            ids=batch_ids, 
            metadatas=batch_metas
        )
        batch_texts.clear()
        batch_ids.clear()
        batch_metas.clear()

    print("Processing chunks and building index...")
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            batch_texts.append(chunk["text"])
            batch_ids.append(chunk["id"])
            batch_metas.append({"source": chunk["source"], "page": chunk["page"]})
            all_chunks_for_bm25.append(chunk)
            
            if len(batch_texts) >= max_batch:
                flush_batch()
                
    flush_batch()

    print("Building BM25 Index...")
    texts = [c["text"] for c in all_chunks_for_bm25]
    tokenized_corpus = [re.findall(r'\w+', doc.lower()) for doc in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    chunk_dict = {c["id"]: c for c in all_chunks_for_bm25}
    chunk_ids = [c["id"] for c in all_chunks_for_bm25]
    
    with open(BM25_FILE, "wb") as f:
        pickle.dump({"bm25": bm25, "chunk_dict": chunk_dict, "chunk_ids": chunk_ids}, f)
    print("Index built successfully!")

if __name__ == "__main__":
    build_index()