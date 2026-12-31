import io, re, fitz, pytesseract
from PIL import Image

PATTERNS = {
    "nitrogen": r"(?:nitrogen|\bN\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "phosphorus": r"(?:phosphorus|\bP\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "potassium": r"(?:potassium|\bK\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "ph": r"(?:\bpH\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "ec": r"(?:\bEC\b|conductivity)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "organic_carbon": r"(?:organic\s*carbon|\bOC\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
}

def extract_soil_values(file_bytes: bytes, filename: str) -> dict:
    text = ""
    if filename.lower().endswith(".pdf"):
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page in doc:
            t = page.get_text().strip()
            if t: text += "\n" + t
            else:
                pix = page.get_pixmap(dpi=220)
                text += "\n" + pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))))
    else:
        text = pytesseract.image_to_string(Image.open(io.BytesIO(file_bytes)))
    extracted = {k: (float(m.group(1)) if (m := re.search(pat, text, re.I)) else None) for k, pat in PATTERNS.items()}
    return {"extracted": extracted, "raw_text": text[:2000]}
