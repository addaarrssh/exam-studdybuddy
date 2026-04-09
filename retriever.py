import json
import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def load_metadata(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_index(path):
    return faiss.read_index(path)


def embed_query(query, model_name):
    model = SentenceTransformer(model_name)
    query_vector = model.encode([query], convert_to_numpy=True)
    return query_vector.astype("float32")


def search_chunks(query, index, chunks, model_name, top_k=3):
    query_vector = embed_query(query, model_name)
    distances, indices = index.search(query_vector, top_k)

    results = []
    for rank, chunk_index in enumerate(indices[0], start=1):
        results.append(
            {
                "rank": rank,
                "chunk": chunks[chunk_index],
                "distance": float(distances[0][rank - 1]),
            }
        )

    return results


if __name__ == "__main__":
    metadata_file = "chunks_metadata.json"
    index_file = "faiss_index.bin"

    if not os.path.exists(metadata_file) or not os.path.exists(index_file):
        print("Required files not found. Run embeddings.py and faiss_store.py first.")
    else:
        metadata = load_metadata(metadata_file)
        chunks = metadata["chunks"]
        model_name = metadata["model_name"]
        index = load_index(index_file)

        query = input("Ask a question about your notes: ").strip()

        if not query:
            print("Please enter a question.")
        else:
            results = search_chunks(query, index, chunks, model_name, top_k=3)

            print("\nTop matching chunks:\n")

            for result in results:
                print(f"Rank {result['rank']} | Distance: {result['distance']:.4f}")
                print(result["chunk"])
                print("\n" + "=" * 80 + "\n")
