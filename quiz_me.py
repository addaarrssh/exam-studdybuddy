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


def retrieve_chunks(query, index, chunks, model_name, top_k=5):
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


def generate_quiz(topic, num_questions, context):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment variables.")

    client = Groq(api_key=api_key)

    prompt = f"""
You are creating a study quiz from a student's uploaded notes.

Use only the notes context below.
Generate exactly {num_questions} multiple-choice questions.

Rules:
- Keep the questions clear and student-friendly.
- Each question must have 4 options: A, B, C, D.
- After each question, show the correct answer.
- Give a one-line explanation based on the notes.
- If the notes are not sufficient for {num_questions} strong questions, still do your best using only the notes.

Quiz topic:
{topic}

Notes context:
{context}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
        max_tokens=1200,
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

        topic = input("Enter a quiz topic from your notes: ").strip()
        num_questions_text = input("How many questions do you want? ").strip()

        if not topic:
            print("Please enter a topic.")
        elif not num_questions_text.isdigit():
            print("Please enter a valid number of questions.")
        else:
            num_questions = int(num_questions_text)
            retrieved_chunks = retrieve_chunks(topic, index, chunks, model_name, top_k=5)
            context = build_context(retrieved_chunks)
            quiz = generate_quiz(topic, num_questions, context)

            print("\nQuiz:\n")
            print(quiz)

            print("\n" + "=" * 80)
            print("Retrieved chunks used:\n")

            for item in retrieved_chunks:
                print(f"Rank {item['rank']} | Distance: {item['distance']:.4f}")
                print(item["chunk"])
                print("\n" + "-" * 80 + "\n")
