import json
import os
import faiss
import numpy as np


def load_embeddings_and_chunks(embeddings_path, metadata_path):
    embeddings = np.load(embeddings_path)

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    chunks = metadata["chunks"]
    return embeddings, chunks


def build_faiss_index(embeddings):
    embeddings = embeddings.astype("float32")
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index


if __name__ == "__main__":
    embeddings_file = "embeddings.npy"
    metadata_file = "chunks_metadata.json"
    index_file = "faiss_index.bin"

    if not os.path.exists(embeddings_file) or not os.path.exists(metadata_file):
        print("Embeddings files not found. Run embeddings.py first.")
    else:
        embeddings, chunks = load_embeddings_and_chunks(embeddings_file, metadata_file)
        index = build_faiss_index(embeddings)

        faiss.write_index(index, index_file)

        print(f"Loaded {len(chunks)} chunks")
        print(f"Embedding shape: {embeddings.shape}")
        print(f"FAISS index built with {index.ntotal} vectors")
        print(f"Saved FAISS index to {index_file}")
