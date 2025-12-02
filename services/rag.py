from services.pdf_reader import extract_pdf_text
from services.embeddings import get_embedding
from services.vectorstore import VectorStore
import requests
import textwrap

OLLAMA_URL = "http://localhost:11434/api/generate"

def chunk_text(text, max_length=500):
    paragraphs = text.split("\n")
    chunks = []
    current = ""
    
    for para in paragraphs:
        if len(current) + len(para) > max_length:
            chunks.append(current)
            current = ""
        current += para + " "

    if current.strip():
        chunks.append(current)
    
    return chunks


class RAGPipeline:
    def __init__(self):
        self.vs = VectorStore()

    def process_pdf(self, filename, file_bytes):
        text = extract_pdf_text(file_bytes)
        chunks = chunk_text(text)

        for chunk in chunks:
            emb = get_embedding(chunk)
            self.vs.add(emb, chunk)

    def answer(self, query):
        query_embedding = get_embedding(query)
        results = self.vs.search(query_embedding)

        context = "\n\n".join([r["text"] for r in results])

        prompt = f"""
You are a helpful AI assistant. Answer the question strictly using the context below.

Context:
{context}

Question: {query}

Answer:
"""

        payload = {
            "model": "llama3.1",
            "prompt": prompt,
            "stream": False
        }

        res = requests.post(OLLAMA_URL, json=payload).json()
        answer = res["response"]

        return answer, results
