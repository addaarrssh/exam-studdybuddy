import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer


def load_chunks_from_file(path):
    with open(path, "r", encoding="utf-8") as file:
        content = file.read()

    raw_chunks = content.split("--- Chunk ")
    chunks = []

    for raw_chunk in raw_chunks:
        raw_chunk = raw_chunk.strip()

        if not raw_chunk:
            continue

        lines = raw_chunk.splitlines()
        chunk_text = "\n".join(lines[1:]).strip()

        if chunk_text:
            chunks.append(chunk_text)

    return chunks


def create_embeddings(chunks, model_name="all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)
    embeddings = model.encode(chunks, convert_to_numpy=True)
    return embeddings, model_name


if __name__ == "__main__":
    chunks_file = "chunks.txt"
    embeddings_file = "embeddings.npy"
    metadata_file = "chunks_metadata.json"

    if not os.path.exists(chunks_file):
        print("chunks.txt not found. Run chunker.py first.")
    else:
        chunks = load_chunks_from_file(chunks_file)
        print(f"Loaded {len(chunks)} chunks")

        embeddings, model_name = create_embeddings(chunks)

        np.save(embeddings_file, embeddings)

        metadata = {
            "model_name": model_name,
            "num_chunks": len(chunks),
            "embedding_shape": list(embeddings.shape),
            "chunks": chunks,
        }

        with open(metadata_file, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, ensure_ascii=False)

        print(f"Embedding model used: {model_name}")
        print(f"Embeddings shape: {embeddings.shape}")
        print(f"Saved embeddings to {embeddings_file}")
        print(f"Saved chunk metadata to {metadata_file}")
