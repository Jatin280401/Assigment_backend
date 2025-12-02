import requests
import json

OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"

def get_embedding(text: str):
    payload = {
        "model": "nomic-embed-text",
        "input": text
    }
    response = requests.post(OLLAMA_EMBED_URL, json=payload)
    return response.json()["embeddings"][0]
