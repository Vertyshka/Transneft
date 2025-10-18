from flask import Flask, render_template, request, jsonify
import chromadb
from chromadb.utils import embedding_functions
import os
import re

DB_DIR = os.path.join(os.path.dirname(__file__), "db")
COLLECTION_NAME = "transneft_kb"

app = Flask(__name__)

client = chromadb.PersistentClient(path=DB_DIR)
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
try:
    collection = client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)
except Exception:
    collection = None

def short_answer_from_chunk(query, chunk):
    sentences = re.split(r'(?<=[.!?])\s+', chunk)
    q_tokens = [t.lower() for t in re.findall(r'\w+', query) if len(t) > 2]
    scored = []
    for s in sentences:
        s_low = s.lower()
        score = sum(1 for t in q_tokens if t in s_low)
        scored.append((score, s.strip()))
    scored.sort(key=lambda x: (-x[0], len(x[1])))
    selected = [s for (_, s) in scored[:2] if s]
    if not selected:
        selected = sentences[:2]
    ans = " ".join(selected).strip()
    if len(ans) > 350:
        ans = ans[:347].rstrip() + "…"
    return ans

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    user_message = data.get("message", "").strip()
    if not user_message:
        return jsonify({"reply": "Пожалуйста, задайте вопрос."})

    if collection is None or collection.count() == 0:
        return jsonify({"reply": "База знаний не инициализирована. Запустите ingest.py для индексации data/data.docx."})

    result = collection.query(query_texts=[user_message], n_results=3)
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]

    if not docs:
        return jsonify({"reply": "В документе нет информации по этому вопросу."})

    best_chunk = docs[0]
    answer = short_answer_from_chunk(user_message, best_chunk)

    source = metas[0].get("source", "data.docx") if metas else "data.docx"
    reply = answer
    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(debug=True)
