import fitz
import base64
import io
from PIL import Image
from groq import Groq
import os

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in environment variables.")

client = Groq(api_key=api_key)

def page_to_base64(page):
    pix = page.get_pixmap(dpi=200)
    img_bytes = pix.tobytes("png")
    return base64.b64encode(img_bytes).decode("utf-8")

def read_page_with_ai(page_b64):
    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{page_b64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": "This is a page of handwritten study notes. Please transcribe ALL the text you can see as accurately as possible. Preserve the structure. If something is unclear, make your best guess."
                    }
                ]
            }
        ],
        max_tokens=1000
    )
    return response.choices[0].message.content

def load_pdf_with_ai(path):
    doc = fitz.open(path)
    full_text = ""
    for page_num, page in enumerate(doc):
        print(f"Reading page {page_num + 1} of {len(doc)}...")
        page_b64 = page_to_base64(page)
        text = read_page_with_ai(page_b64)
        full_text += f"\n--- Page {page_num + 1} ---\n{text}"
    return full_text
if __name__ == "__main__":
    if os.path.exists("extracted_text.txt"):
        print("Text already extracted! Loading from file...")
        with open("extracted_text.txt", "r") as f:
            text = f.read()
    else:
        print("Extracting text from PDF (this runs only once)...")
        text = load_pdf_with_ai("test.pdf")
        with open("extracted_text.txt", "w") as f:
            f.write(text)
        print("Saved to extracted_text.txt!")
    
    print(text[:2000])
    print(f"\nTotal characters: {len(text)}")
