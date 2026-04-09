import json
import os
import faiss
from groq import Groq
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


def retrieve_chunks(query, index, chunks, model_name, top_k=4):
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


def build_context(retrieved_chunks):
    context_parts = []

    for item in retrieved_chunks:
        context_parts.append(f"Chunk {item['rank']}:\n{item['chunk']}")

    return "\n\n".join(context_parts)


def ask_llm(question, context):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment variables.")

    client = Groq(api_key=api_key)

    prompt = f"""
You are an AI Study Buddy helping a student answer questions from their uploaded notes.

Answer using only the retrieved notes context below.
If the notes do not state the answer word-for-word but strongly imply it, give a short cautious answer and say it is inferred from the notes.
If the notes truly do not contain enough information, say:
"I could not find that clearly in the uploaded notes."

Keep the answer simple, student-friendly, and focused on the notes.

Retrieved notes:
{context}

Student question:
{question}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=500,
    )

    return response.choices[0].message.content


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

        question = input("Ask a question about your notes: ").strip()

        if not question:
            print("Please enter a question.")
        else:
            retrieved_chunks = retrieve_chunks(question, index, chunks, model_name, top_k=4)
            context = build_context(retrieved_chunks)
            answer = ask_llm(question, context)

            print("\nAnswer:\n")
            print(answer)

            print("\n" + "=" * 80)
            print("Retrieved chunks used:\n")

            for item in retrieved_chunks:
                print(f"Rank {item['rank']} | Distance: {item['distance']:.4f}")
                print(item["chunk"])
                print("\n" + "-" * 80 + "\n")
