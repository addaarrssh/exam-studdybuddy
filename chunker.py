import os
import re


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


if __name__ == "__main__":
    input_file = "extracted_text.txt"
    output_file = "chunks.txt"

    if not os.path.exists(input_file):
        print("extracted_text.txt not found. Run pdf_loader.py first.")
    else:
        with open(input_file, "r", encoding="utf-8") as file:
            text = file.read()

        chunks = chunk_text(text)

        print(f"Total chunks created: {len(chunks)}")

        if chunks:
            print("\nFirst chunk:\n")
            print(chunks[0])

            if len(chunks) > 1:
                print("\nSecond chunk:\n")
                print(chunks[1])

        with open(output_file, "w", encoding="utf-8") as file:
            for index, chunk in enumerate(chunks, start=1):
                file.write(f"--- Chunk {index} ---\n")
                file.write(chunk + "\n\n")

        print(f"\nSaved chunks to {output_file}")
