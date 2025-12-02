import faiss
import numpy as np
import json
import os

class VectorStore:
    def __init__(self, index_path="data/faiss_index.bin", meta_path="data/docs.json"):
        self.index_path = index_path
        self.meta_path = meta_path

        self.dimension = 768  # nomic-embed-text output size
        self.index = faiss.IndexFlatL2(self.dimension)

        self.metadata = []

        if os.path.exists(index_path):
            self.load()

    def add(self, embedding, chunk):
        vector = np.array(embedding).astype("float32")
        self.index.add(np.array([vector]))
        self.metadata.append({"text": chunk})
        self.save()

    def search(self, query_embedding, top_k=3):
        q = np.array(query_embedding).astype("float32")
        D, I = self.index.search(np.array([q]), top_k)
        return [self.metadata[i] for i in I[0]]

    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w") as f:
            json.dump(self.metadata, f)

    def load(self):
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, "r") as f:
            self.metadata = json.load(f)
