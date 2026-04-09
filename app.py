import base64
import hashlib
import io
import os
import re
import tempfile

import faiss
import fitz
import streamlit as st
from groq import Groq
from PIL import Image
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
VISION_MODEL_NAME = "meta-llama/llama-4-scout-17b-16e-instruct"
CHAT_MODEL_NAME = "llama-3.3-70b-versatile"
ANALYSIS_BATCH_SIZE = 8
CACHE_DIR = ".study_buddy_cache"


def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment variables.")

    return Groq(api_key=api_key)


@st.cache_resource
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def ensure_cache_dir():
    os.makedirs(CACHE_DIR, exist_ok=True)


def file_hash_from_bytes(file_bytes):
    return hashlib.md5(file_bytes).hexdigest()


def cached_text_path(file_hash, prefix):
    ensure_cache_dir()
    return os.path.join(CACHE_DIR, f"{prefix}_{file_hash}.txt")


def page_to_base64(page):
    pix = page.get_pixmap(dpi=150)
    img_bytes = pix.tobytes("png")
    return base64.b64encode(img_bytes).decode("utf-8")


def transcribe_page_with_ai(client, page_b64):
    response = client.chat.completions.create(
        model=VISION_MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{page_b64}"},
                    },
                    {
                        "type": "text",
                        "text": (
                            "This is a page of handwritten study notes. "
                            "Please transcribe all the text you can see as accurately as possible. "
                            "Preserve structure. If something is unclear, make your best guess."
                        ),
                    },
                ],
            }
        ],
        max_tokens=1000,
    )
    return response.choices[0].message.content


def extract_text_from_pdf(uploaded_file):
    file_bytes = uploaded_file.getvalue()
    file_hash = file_hash_from_bytes(file_bytes)
    cache_path = cached_text_path(file_hash, "pdf")

    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as file:
            return file.read()

    client = get_groq_client()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        doc = fitz.open(temp_path)
        full_text = ""

        progress_bar = st.progress(0, text="Starting PDF transcription...")
        status_box = st.empty()

        for page_num, page in enumerate(doc):
            status_box.info(f"Reading page {page_num + 1} of {len(doc)}. Handwritten OCR can take time on the first run.")
            page_b64 = page_to_base64(page)
            try:
                page_text = transcribe_page_with_ai(client, page_b64)
            except Exception as error:
                page_text = f"[Could not read page {page_num + 1}: {error}]"
            full_text += f"\n--- Page {page_num + 1} ---\n{page_text}"

            progress = int(((page_num + 1) / len(doc)) * 100)
            progress_bar.progress(progress, text=f"Transcribing page {page_num + 1} of {len(doc)}")

        progress_bar.empty()
        status_box.empty()

        with open(cache_path, "w", encoding="utf-8") as file:
            file.write(full_text)

        return full_text
    finally:
        os.remove(temp_path)


def image_file_to_base64(uploaded_image):
    image = Image.open(io.BytesIO(uploaded_image.getvalue())).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def extract_text_from_pyq_images(uploaded_images):
    combined_bytes = b"".join(image.getvalue() for image in uploaded_images)
    file_hash = file_hash_from_bytes(combined_bytes)
    cache_path = cached_text_path(file_hash, "pyq")

    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as file:
            return file.read()

    client = get_groq_client()
    full_text = ""
    progress_bar = st.progress(0, text="Starting PYQ analysis...")
    status_box = st.empty()

    for image_num, uploaded_image in enumerate(uploaded_images, start=1):
        status_box.info(f"Reading PYQ page {image_num} of {len(uploaded_images)}")
        page_b64 = image_file_to_base64(uploaded_image)
        try:
            page_text = transcribe_page_with_ai(client, page_b64)
        except Exception as error:
            page_text = f"[Could not read PYQ page {image_num}: {error}]"
        full_text += f"\n--- PYQ Page {image_num} ---\n{page_text}"

        progress = int((image_num / len(uploaded_images)) * 100)
        progress_bar.progress(progress, text=f"Reading PYQ page {image_num} of {len(uploaded_images)}")

    progress_bar.empty()
    status_box.empty()

    with open(cache_path, "w", encoding="utf-8") as file:
        file.write(full_text)

    return full_text


def split_into_paragraphs(text):
    cleaned_text = text.replace("\r\n", "\n")
    paragraphs = re.split(r"\n\s*\n", cleaned_text)
    return [paragraph.strip() for paragraph in paragraphs if paragraph.strip()]


def chunk_text(text, chunk_size=700, overlap=120):
    paragraphs = split_into_paragraphs(text)
    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:
        candidate = paragraph if not current_chunk else f"{current_chunk}\n\n{paragraph}"

        if len(candidate) <= chunk_size:
            current_chunk = candidate
            continue

        if current_chunk:
            chunks.append(current_chunk)
            overlap_text = current_chunk[-overlap:].strip()
            current_chunk = f"{overlap_text}\n\n{paragraph}".strip()
        else:
            start = 0
            while start < len(paragraph):
                end = start + chunk_size
                piece = paragraph[start:end].strip()

                if piece:
                    chunks.append(piece)

                start += chunk_size - overlap

            current_chunk = ""

        while len(current_chunk) > chunk_size:
            chunks.append(current_chunk[:chunk_size].strip())
            current_chunk = current_chunk[chunk_size - overlap:].strip()

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def build_vector_store(chunks):
    model = get_embedding_model()
    embeddings = model.encode(chunks, convert_to_numpy=True).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index


def retrieve_chunks(query, index, chunks, top_k=4):
    model = get_embedding_model()
    query_vector = model.encode([query], convert_to_numpy=True).astype("float32")
    distances, indices = index.search(query_vector, top_k)

    results = []
    for rank, chunk_index in enumerate(indices[0], start=1):
        results.append(
            {
                "rank": rank,
                "distance": float(distances[0][rank - 1]),
                "chunk": chunks[chunk_index],
            }
        )

    return results


def build_context(retrieved_chunks):
    return "\n\n".join(f"Chunk {item['rank']}:\n{item['chunk']}" for item in retrieved_chunks)


def answer_with_rag(question, context):
    client = get_groq_client()

    prompt = f"""
You are an AI Study Buddy helping a student answer questions from uploaded study notes.

Use only the retrieved notes below.
If the notes strongly imply the answer, you may answer carefully and mention it is inferred from the notes.
If the notes do not clearly support the answer, say:
"I could not find that clearly in the uploaded notes."

Keep the answer simple, accurate, and student-friendly.

Retrieved notes:
{context}

Student question:
{question}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=500,
    )
    return response.choices[0].message.content


def generate_quiz(topic, num_questions, context):
    client = get_groq_client()

    prompt = f"""
You are creating a study quiz from a student's uploaded notes.

Use only the notes context below.
Generate exactly {num_questions} multiple-choice questions about: {topic}

Rules:
- Each question must have options A, B, C, D
- Show the correct answer after each question
- Give a one-line explanation based on the notes
- Keep the questions clear, practical, and student-friendly

Notes context:
{context}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
        max_tokens=1200,
    )
    return response.choices[0].message.content


def split_chunks_for_analysis(chunks, batch_size=ANALYSIS_BATCH_SIZE):
    batches = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        batches.append(batch)

    return batches


def analyze_chunk_batch(batch_chunks, batch_number):
    client = get_groq_client()
    batch_text = "\n\n".join(
        f"Chunk {index + 1}:\n{chunk}" for index, chunk in enumerate(batch_chunks)
    )

    prompt = f"""
You are helping a student prepare for a mid-semester exam from handwritten class notes.

Analyze the notes batch below and extract only useful exam-prep material.

Return clean markdown with these sections:
## Important Topics
## One-Liners
## 3-Mark Questions
## 5-Mark Questions
## Numericals

Rules:
- Focus on topics that look central, repeated, definitional, formula-based, or likely to be examined.
- One-Liners should be very short answer-style revision points.
- 3-Mark Questions should be medium-depth conceptual questions.
- 5-Mark Questions should be longer explanation or derivation style questions.
- Numericals should include:
  - problem statement
  - final answer if present in notes
  - if no final answer is present but enough data exists, solve it briefly
  - if the notes are too unclear to solve, say that clearly
- Stay grounded in the notes only.
- If something is inferred rather than directly written, label it as inferred.
- Remove repetition and keep the output organized.

This is batch {batch_number}.

Notes batch:
{batch_text}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=1400,
    )
    return response.choices[0].message.content


def generate_exam_pack(chunks, focus_topic=""):
    client = get_groq_client()
    batches = split_chunks_for_analysis(chunks)
    batch_summaries = []
    progress_bar = st.progress(0, text="Analyzing notes for exam preparation...")

    for batch_number, batch in enumerate(batches, start=1):
        batch_summary = analyze_chunk_batch(batch, batch_number)
        batch_summaries.append(batch_summary)
        progress = int((batch_number / len(batches)) * 100)
        progress_bar.progress(progress, text=f"Analyzing batch {batch_number} of {len(batches)}")

    progress_bar.empty()

    combined_summary = "\n\n".join(
        f"Batch {index + 1} summary:\n{summary}" for index, summary in enumerate(batch_summaries)
    )

    final_prompt = f"""
You are preparing a final mid-semester exam revision pack from multiple note analyses.

Combine the batch summaries below into one polished, non-repetitive, student-friendly markdown document.

Use this exact structure:
# Mid-Sem Exam Prep Pack
## Most Important Topics
## Important One-Liners
## Likely 3-Mark Questions
## Likely 5-Mark Questions
## Important Numericals
## Last-Minute Revision Notes

Rules:
- Merge duplicate points.
- Prioritize the most exam-relevant ideas.
- Keep wording clear and simple.
- For numericals, include final answers where available.
- If you solve a numerical from given data, mention it is solved from the notes.
- Do not invent facts not supported by the notes.
- Do not miss important points that appear in the notes summaries.
- Cover the full notes, not just one narrow part.
- Organize the output so a student can revise directly from it.
- If a focus topic is provided, emphasize it more, but still include other important topics from the notes.

Optional focus topic:
{focus_topic or "None"}

Batch summaries:
{combined_summary}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL_NAME,
        messages=[{"role": "user", "content": final_prompt}],
        temperature=0.2,
        max_tokens=1800,
    )
    return response.choices[0].message.content


def analyze_pyq_text(pyq_text):
    client = get_groq_client()

    prompt = f"""
You are analyzing previous year question papers for a mid-semester exam.

Read the PYQ text below and extract exam pattern insights.

Return clean markdown with these sections:
## Repeated Topics
## Likely Important Areas
## Common Question Styles
## Numericals Seen In PYQ
## Revision Priority

Rules:
- Focus on patterns that are genuinely visible in the PYQ text.
- Mention repeated themes and question types.
- If the PYQ text is noisy, still infer cautiously from what is readable.
- Do not invent patterns that are not supported by the PYQ.

PYQ text:
{pyq_text}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=1200,
    )
    return response.choices[0].message.content


def generate_exam_pack_with_pyq(chunks, pyq_analysis, focus_topic=""):
    client = get_groq_client()
    batches = split_chunks_for_analysis(chunks)
    batch_summaries = []
    progress_bar = st.progress(0, text="Combining notes with PYQ patterns...")

    for batch_number, batch in enumerate(batches, start=1):
        batch_summary = analyze_chunk_batch(batch, batch_number)
        batch_summaries.append(batch_summary)
        progress = int((batch_number / len(batches)) * 100)
        progress_bar.progress(progress, text=f"Analyzing notes batch {batch_number} of {len(batches)}")

    progress_bar.empty()

    combined_summary = "\n\n".join(
        f"Batch {index + 1} summary:\n{summary}" for index, summary in enumerate(batch_summaries)
    )

    final_prompt = f"""
You are preparing a final mid-semester exam revision pack using:
1. class notes
2. previous year question paper analysis

Combine both intelligently into one polished markdown document.
Use the PYQ analysis to prioritize what is more likely to matter in the exam.

Use this exact structure:
# Mid-Sem Exam Prep Pack
## Most Important Topics
## Important One-Liners
## Likely 3-Mark Questions
## Likely 5-Mark Questions
## Important Numericals
## PYQ-Based Exam Signals
## Last-Minute Revision Notes

Rules:
- Give higher priority to topics supported by both notes and PYQ patterns.
- Merge duplicates and remove repetition.
- For numericals, include final answers where available.
- If a numerical is solved from the notes, mention that clearly.
- If a prediction is based on PYQ pattern rather than direct note emphasis, say it is PYQ-informed.
- Do not invent facts unsupported by the notes or PYQ analysis.
- Do not miss important points that appear in the notes analysis.
- Cover the full notes, not just the PYQ-supported parts.
- If a focus topic is provided, emphasize it more, but still include other important topics from the notes.

Optional focus topic:
{focus_topic or "None"}

PYQ analysis:
{pyq_analysis}

Notes analysis:
{combined_summary}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL_NAME,
        messages=[{"role": "user", "content": final_prompt}],
        temperature=0.2,
        max_tokens=2200,
    )
    return response.choices[0].message.content


def initialize_session_state():
    defaults = {
        "extracted_text": "",
        "chunks": [],
        "index": None,
        "chat_history": [],
        "last_retrieved_chunks": [],
        "quiz_output": "",
        "exam_pack_output": "",
        "processed_file_name": "",
        "pyq_text": "",
        "pyq_analysis_output": "",
        "pyq_file_count": 0,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def process_uploaded_pdf(uploaded_file):
    extracted_text = extract_text_from_pdf(uploaded_file)
    chunks = chunk_text(extracted_text)
    index = build_vector_store(chunks)

    st.session_state.extracted_text = extracted_text
    st.session_state.chunks = chunks
    st.session_state.index = index
    st.session_state.chat_history = []
    st.session_state.last_retrieved_chunks = []
    st.session_state.quiz_output = ""
    st.session_state.exam_pack_output = ""
    st.session_state.processed_file_name = uploaded_file.name


st.set_page_config(page_title="AI Study Buddy", page_icon="📘", layout="wide")
initialize_session_state()

st.title("AI Study Buddy")
st.caption("Upload handwritten notes, chat with them using RAG, and generate quizzes from your own material.")

with st.sidebar:
    st.header("Build Knowledge Base")
    uploaded_file = st.file_uploader("Upload a PDF of your notes", type=["pdf"])
    uploaded_pyq_images = st.file_uploader(
        "Upload previous year paper images (up to 10 pages)",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    if st.button("Process PDF", use_container_width=True):
        if uploaded_file is None:
            st.error("Please upload a PDF first.")
        else:
            try:
                process_uploaded_pdf(uploaded_file)
                st.success(f"Processed {uploaded_file.name}")
            except Exception as error:
                st.error(f"Processing failed: {error}")

    if st.session_state.chunks:
        st.metric("Chunks ready", len(st.session_state.chunks))
        st.metric("Characters extracted", len(st.session_state.extracted_text))
        st.write(f"Current notes: `{st.session_state.processed_file_name}`")

    if uploaded_pyq_images and len(uploaded_pyq_images) > 10:
        st.error("Please upload at most 10 PYQ pages.")
    elif st.button("Analyze PYQ Pages", use_container_width=True):
        if not uploaded_pyq_images:
            st.error("Please upload at least one PYQ image.")
        elif len(uploaded_pyq_images) > 10:
            st.error("Please upload at most 10 PYQ pages.")
        else:
            try:
                pyq_text = extract_text_from_pyq_images(uploaded_pyq_images)
                st.session_state.pyq_text = pyq_text
                st.session_state.pyq_analysis_output = analyze_pyq_text(pyq_text)
                st.session_state.pyq_file_count = len(uploaded_pyq_images)
                st.success(f"Analyzed {len(uploaded_pyq_images)} PYQ page(s)")
            except Exception as error:
                st.error(f"PYQ analysis failed: {error}")

    if st.session_state.pyq_analysis_output:
        st.metric("PYQ pages analyzed", st.session_state.pyq_file_count)

chat_col, quiz_col = st.columns([1.4, 1])

with chat_col:
    st.subheader("Chat With Notes")

    if not st.session_state.chunks:
        st.info("Upload and process a PDF to start chatting with your notes.")
    else:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input("Ask a question from your notes")

        if question:
            st.session_state.chat_history.append({"role": "user", "content": question})

            with st.chat_message("user"):
                st.markdown(question)

            retrieved_chunks = retrieve_chunks(question, st.session_state.index, st.session_state.chunks)
            context = build_context(retrieved_chunks)
            answer = answer_with_rag(question, context)

            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.session_state.last_retrieved_chunks = retrieved_chunks

            with st.chat_message("assistant"):
                st.markdown(answer)

        if st.session_state.last_retrieved_chunks:
            with st.expander("See retrieved chunks used for the last answer"):
                for item in st.session_state.last_retrieved_chunks:
                    st.markdown(f"**Rank {item['rank']} | Distance: {item['distance']:.4f}**")
                    st.write(item["chunk"])

with quiz_col:
    st.subheader("Exam Prep")

    if not st.session_state.chunks:
        st.info("Process notes first to generate exam preparation material.")
    else:
        exam_topic = st.text_input(
            "Optional focus area",
            placeholder="Leave blank for full-notes analysis, or enter a topic like viscosity",
        )
        quiz_count = st.slider("Optional quiz questions", min_value=2, max_value=6, value=3)

        if st.button("Generate Exam Prep Pack", use_container_width=True):
            try:
                chunks_for_pack = st.session_state.chunks

                if st.session_state.pyq_analysis_output:
                    st.session_state.exam_pack_output = generate_exam_pack_with_pyq(
                        chunks_for_pack,
                        st.session_state.pyq_analysis_output,
                        focus_topic=exam_topic.strip(),
                    )
                else:
                    st.session_state.exam_pack_output = generate_exam_pack(
                        chunks_for_pack,
                        focus_topic=exam_topic.strip(),
                    )
            except Exception as error:
                st.error(f"Exam pack generation failed: {error}")

        if st.button("Generate Topic Quiz", use_container_width=True):
            if not exam_topic.strip():
                st.error("Enter a topic if you want a quiz.")
            else:
                retrieved_chunks = retrieve_chunks(exam_topic, st.session_state.index, st.session_state.chunks, top_k=5)
                context = build_context(retrieved_chunks)
                st.session_state.last_retrieved_chunks = retrieved_chunks
                st.session_state.quiz_output = generate_quiz(exam_topic, quiz_count, context)

        if st.session_state.exam_pack_output:
            st.markdown(st.session_state.exam_pack_output)

        if st.session_state.quiz_output:
            st.markdown("---")
            st.markdown("### Topic Quiz")
            st.markdown(st.session_state.quiz_output)

with st.expander("Preview extracted text"):
    if st.session_state.extracted_text:
        st.text_area("Extracted text preview", st.session_state.extracted_text[:4000], height=240)
    else:
        st.write("No extracted text yet.")

with st.expander("Preview chunks"):
    if st.session_state.chunks:
        for index, chunk in enumerate(st.session_state.chunks[:5], start=1):
            st.markdown(f"**Chunk {index}**")
            st.write(chunk)
    else:
        st.write("No chunks yet.")

with st.expander("Preview PYQ analysis"):
    if st.session_state.pyq_analysis_output:
        st.markdown(st.session_state.pyq_analysis_output)
    else:
        st.write("No PYQ analysis yet.")
