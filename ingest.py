import os
from docx import Document
import chromadb
from chromadb.utils import embedding_functions
import re
import uuid

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DB_DIR = os.path.join(os.path.dirname(__file__), "db")
COLLECTION_NAME = "transneft_kb"

def load_text_from_docx(path):
    doc = Document(path)
    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paras)

def chunk_text(text, max_len=800, overlap=100):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+max_len]
        chunks.append(" ".join(chunk))
        i += max_len - overlap
        if i <= 0:
            break
    return chunks

def main():
    client = chromadb.PersistentClient(path=DB_DIR)
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    coll = client.get_or_create_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)

    if coll.count() > 0:
        print("⚠️ Collection already has data. Skipping re-ingest to avoid duplicates.")
        print("If you want to re-ingest, delete the 'db' directory and run again.")
        return

    for fname in os.listdir(DATA_DIR):
        if not fname.lower().endswith((".docx", ".txt")):
            continue
        path = os.path.join(DATA_DIR, fname)
        print(f"Reading {path} ...")
        if fname.lower().endswith(".docx"):
            text = load_text_from_docx(path)
        else:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()

        text = re.sub(r"\n{2,}", "\n", text).strip()
        chunks = chunk_text(text, max_len=220, overlap=40)
        print(f"→ Split into {len(chunks)} chunks")

        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [{"source": fname, "chunk": i} for i in range(len(chunks))]
        coll.add(documents=chunks, ids=ids, metadatas=metadatas)

    print("✅ Ingest complete. KB stored in ./db")

if __name__ == "__main__":
    main()
