import pdfplumber
import re
import json
import os
from tqdm import tqdm

# -----------------------------
# 📘 Config
# -----------------------------
PDF_FILE = "./pdfs/97_genr.pdf"
OUTPUT_FILE = "./chunks/97_genr_cleaned_split.json"
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)


# -----------------------------
# 🧹 Cleaners
# -----------------------------
def remove_footer(text):
    """Remove footer like 'General Science - 51'."""
    return re.sub(r"General Science\s*-\s*\d+", "", text, flags=re.IGNORECASE).strip()

def normalize_spaces(text):
    """Flatten line breaks and excessive spaces."""
    return re.sub(r"\s+", " ", text).strip()


# -----------------------------
# 🔍 Extractor
# -----------------------------
def extract_individual_questions(text):
    """
    Extract each question-answer block (Short Answer or MCQ) separately.
    """
    # Pattern for one question at a time: GENR-xx; ... ANSWER: ...
    pattern = r"(GENR-\d+;.*?ANSWER:.*?)(?=(?:GENR-\d+;)|\Z)"
    matches = re.findall(pattern, text, flags=re.DOTALL)

    extracted = []

    for match in matches:
        qtype = "Unknown"
        if "Short Answer:" in match:
            qtype = "Short Answer"
        elif "Multiple Choice:" in match:
            qtype = "Multiple Choice"

        flat_text = normalize_spaces(match)
        extracted.append({
            "pdf_name": os.path.basename(PDF_FILE),
            "page": None,  # will add later
            "type": qtype,
            "text": flat_text,
            "unit": "",
            "subheading": ""
        })
    return extracted


# -----------------------------
# 📄 Process PDF
# -----------------------------
all_chunks = []

with pdfplumber.open(PDF_FILE) as pdf:
    for i, page in enumerate(tqdm(pdf.pages, desc="📖 Processing pages")):
        text = page.extract_text()
        if not text:
            continue
        text = remove_footer(text)
        questions = extract_individual_questions(text)

        # Add page number
        for q in questions:
            q["page"] = i + 1
        all_chunks.extend(questions)

# -----------------------------
# 💾 Save JSON
# -----------------------------
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(all_chunks, f, ensure_ascii=False, indent=2)

print(f"\n✅ Extracted {len(all_chunks)} total questions (MCQ + Short Answer)")
print(f"📁 Saved to: {OUTPUT_FILE}")
