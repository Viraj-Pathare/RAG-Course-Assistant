import os
import re
import json
import pymupdf
import pytesseract
from PIL import Image
import io
import gc

DATA_DIR = "data"
ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(ARTIFACTS_DIR, "chunks.jsonl")

def ocr_page(page):
    pix = page.get_pixmap(dpi=150)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img)

def split_into_chunks(text, chunk_size=500, overlap=50):
    paragraphs = text.split("\n\n")
    chunks = []
    current, current_len = [], 0
    
    for para in paragraphs:
        para = para.strip()
        if not para: continue
        para_len = len(para.split())
        
        if current_len + para_len <= chunk_size:
            current.append(para)
            current_len += para_len
        else:
            if current: chunks.append("\n\n".join(current))
            if para_len > chunk_size:
                sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s', para)
                curr_sent_chunk, curr_sent_len = [], 0
                for sent in sentences:
                    sent_len = len(sent.split())
                    if curr_sent_len + sent_len > chunk_size and curr_sent_chunk:
                        chunks.append(" ".join(curr_sent_chunk))
                        overlap_words = " ".join(curr_sent_chunk).split()[-overlap:]
                        curr_sent_chunk = [" ".join(overlap_words), sent]
                        curr_sent_len = len(overlap_words) + sent_len
                    else:
                        curr_sent_chunk.append(sent)
                        curr_sent_len += sent_len
                if curr_sent_chunk:
                    current = [" ".join(curr_sent_chunk)]
                    current_len = curr_sent_len
            else:
                prev_text = chunks[-1] if chunks else ""
                overlap_words = prev_text.split()[-overlap:]
                current = [" ".join(overlap_words), para] if overlap_words else [para]
                current_len = len(overlap_words) + para_len
    if current: chunks.append("\n\n".join(current))
    return chunks

def extract_and_chunk():
    if not os.path.exists(DATA_DIR): return

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f_out:
        for fname in os.listdir(DATA_DIR):
            if not fname.lower().endswith(".pdf"): continue
            filepath = os.path.join(DATA_DIR, fname)
            
            with pymupdf.open(filepath) as doc:
                print(f"Processing {fname} ({len(doc)} pages)...")
                
                for page_num, page in enumerate(doc):
                    if page_num % 25 == 0:
                        print(f"  -> Parsing page {page_num + 1}/{len(doc)}...")
                        pymupdf.TOOLS.store_shrink(100) 
                        gc.collect()
                        
                    text = page.get_text("text")
                    if not text or len(text.strip()) < 50:
                        text = ocr_page(page)
                    if not text or len(text.strip()) < 10: continue
                        
                    text = re.sub(r'[ \t]+', ' ', text).strip()
                    raw_chunks = split_into_chunks(text)
                    
                    for i, chunk_text in enumerate(raw_chunks):
                        header = f"[Document: {fname} | Page: {page_num + 1}]\n"
                        chunk_id = f"{fname}_p{page_num+1}_c{i}"
                        record = {"id": chunk_id, "text": header + chunk_text, "source": fname, "page": page_num + 1}
                        f_out.write(json.dumps(record) + "\n")
                        
    print(f"\nSuccess! Extracted chunks to {OUTPUT_FILE}.")

if __name__ == "__main__":
    extract_and_chunk()