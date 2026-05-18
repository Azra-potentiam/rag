import pdfplumber
import json
import re
from tqdm import tqdm
import os

PDF_FILE = "./pdfs/quiz-scitechnology.pdf"
OUTPUT_FILE = "./chunks/quiz_scitechnology_cleaned.json"

# -----------------------------
# Extract text from both columns
# -----------------------------
def extract_two_column_text(pdf):
    text = ""
    for page in tqdm(pdf.pages, desc="Processing pages"):
        width, height = page.width, page.height
        left = page.crop((0, 0, width / 2, height))
        right = page.crop((width / 2, 0, width, height))
        left_text = left.extract_text() or ""
        right_text = right.extract_text() or ""
        text += left_text + "\n" + right_text + "\n"
    return text

# -----------------------------
# Extract MCQs using regex
# -----------------------------
def extract_mcqs(text):
    pattern = r'(\d+)\.\s*(.*?)\s*a\)\s*(.*?)\s*b\)\s*(.*?)\s*c\)\s*(.*?)\s*d\)\s*(.*?)(?=\d+\.|$)'
    mcqs = re.findall(pattern, text, flags=re.DOTALL)
    
    results = []
    for mcq in mcqs:
        q_no, question, opt_a, opt_b, opt_c, opt_d = mcq[:6]
        results.append({
            "question_number": int(q_no),
            "question": question.strip(),
            "options": {
                "a": opt_a.strip(),
                "b": opt_b.strip(),
                "c": opt_c.strip(),
                "d": opt_d.strip()
            }
        })
    return results

# -----------------------------
# Extract answer key from last page
# -----------------------------
def extract_answer_key_from_last_page(pdf):
    last_page = pdf.pages[-1]
    text = last_page.extract_text() or ""
    answers = dict(re.findall(r"(\d+)\.\s*([A-Da-d])", text))
    return {int(k): v.upper() for k, v in answers.items()}

# -----------------------------
# Clean unwanted extra lines in options
# -----------------------------
def clean_options(mcqs):
    for q in mcqs:
        if q["question_number"] in [7, 14]:
            # Keep only first line of option 'd'
            q["options"]["d"] = q["options"]["d"].split("\n")[0].strip()
    return mcqs

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    os.makedirs("chunks", exist_ok=True)
    
    with pdfplumber.open(PDF_FILE) as pdf:
        full_text = extract_two_column_text(pdf)
        mcqs = extract_mcqs(full_text)
        answer_key = extract_answer_key_from_last_page(pdf)

    # Merge answers
    for mcq in mcqs:
        mcq['correct_answer'] = answer_key.get(mcq['question_number'], "N/A")

    # Clean unwanted extra content
    mcqs = clean_options(mcqs)

    # Save JSON
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(mcqs, f, indent=4, ensure_ascii=False)

    print(f"✅ Extracted and cleaned {len(mcqs)} MCQs with answers saved to: {OUTPUT_FILE}")
