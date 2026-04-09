# AI Study Buddy

AI Study Buddy is an exam-focused RAG project built while learning by building.

Instead of making just another "chat with PDF" app, this project is designed for students who want help turning handwritten notes into practical exam preparation material.

## Final Idea

The app lets a student:

- upload handwritten class notes as a PDF
- optionally upload up to 10 pages of previous year question papers as images
- extract text from handwritten pages using a vision-capable LLM
- organize the notes into a searchable knowledge base using chunking, embeddings, and FAISS
- chat with the notes using RAG
- generate an exam prep pack with:
  - most important topics
  - important one-liners
  - likely 3-mark questions
  - likely 5-mark questions
  - important numericals
  - last-minute revision notes
- use PYQ analysis to prioritize likely exam topics when previous year papers are uploaded

## Why I Built This

I am a data science student learning RAG, LLMs, and agentic AI concepts by building real projects instead of only watching tutorials.

While building this project, I wanted to understand:

- how a RAG pipeline works end to end
- how embeddings and vector search improve retrieval
- how LLMs can be grounded in uploaded study material
- how vision models can be used when notes are handwritten
- how to turn AI features into a student-focused product, not just a demo

## What I Learned

This project helped me learn:

- the difference between OCR-style extraction and vision LLM transcription
- why chunking is needed before embeddings
- how embeddings convert text into semantic vectors
- how FAISS enables fast similarity search
- how retrieval and generation work together in RAG
- how prompt design affects grounded answers
- how previous year papers can be used as a prioritization signal for exam prep
- how to build an AI workflow into a usable Streamlit app

## How The System Works

### 1. Handwritten Notes Extraction

Uploaded PDF pages are converted to images and passed to a Groq-hosted vision model to transcribe handwritten notes into text.

### 2. Chunking

The extracted text is split into smaller passages so the system can search and analyze the notes more effectively.

### 3. Embeddings

Each chunk is converted into a vector using `sentence-transformers`.

### 4. FAISS Index

The chunk embeddings are stored in a FAISS vector index for semantic retrieval.

### 5. RAG Chat

When the user asks a question, the app retrieves the most relevant chunks and uses them as context for answer generation.

### 6. Exam Prep Generation

The app analyzes the full notes and creates a structured revision pack. If PYQs are uploaded, the app also analyzes repeated question patterns and uses them to prioritize likely important areas.

## Project Files

- `app.py`: main Streamlit app
- `pdf_loader.py`: handwritten PDF extraction using Groq vision
- `chunker.py`: chunking logic
- `embeddings.py`: converts chunks into embeddings
- `faiss_store.py`: builds the FAISS vector index
- `retriever.py`: retrieves top chunks for a question
- `rag_chat.py`: terminal-based RAG Q&A
- `quiz_me.py`: terminal-based quiz generation

## Tech Stack

- Python
- Streamlit
- Groq API
- PyMuPDF
- Pillow
- sentence-transformers
- FAISS

## How To Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your Groq API key

```bash
export GROQ_API_KEY="your_key_here"
```

### 3. Run the app

```bash
streamlit run app.py
```

## Notes

- The first run can be slow because handwritten notes are transcribed page by page using a vision model.
- The app caches extracted note text and PYQ text to avoid repeating expensive transcription work.
- PYQ upload is optional. The app works with notes alone and uses PYQ only as an extra exam-priority signal.

## Future Improvements

- downloadable exam prep sheet
- cleaner Streamlit UI and chat history handling
- improved handwritten transcription quality checks
- deployment on Streamlit Cloud
- GitHub-ready sample screenshots and demo video

## Learning-First Approach

This project was built step by step to understand the logic behind RAG and LLM systems, not just copy-paste code.

The goal was to be able to explain the full system clearly:

> handwritten notes -> text extraction -> chunking -> embeddings -> FAISS retrieval -> grounded LLM output -> exam prep assistant
