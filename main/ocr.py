import re
from datetime import datetime
import cv2
import numpy as np
import pytesseract
from django.conf import settings

if getattr(settings, "TESSERACT_CMD", None):
    pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

TOTAL_WORDS = ("итого", "итог", "к оплате", "сумма", "всего", "total")
SKIP_WORDS = ("кассовый", "товарный", "чек", "добро пожаловать")

ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
DATE_RE = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4}|\d{2})\b")
AMOUNT_RE = re.compile(
    r"(?<![\d.,])(?:\d{1,3}(?: \d{3})+|\d+)[.,]\d{2}(?!\d)(?![.,]\d)"
)


def load_gray(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Не удалось открыть изображение")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = 1800 / gray.shape[1]
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interp)


def variants(gray):
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    adaptive = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 11)
    return [clahe, otsu, adaptive]


def ocr_with_score(img, psm):
    data = pytesseract.image_to_data(
        img,
        lang="rus+eng",
        config=f"--oem 1 --psm {psm}",
        output_type=pytesseract.Output.DICT,
    )
    lines = {}
    score = 0.0
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        conf = float(data["conf"][i])
        if conf >= 60:
            score += conf
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
    text = "\n".join(" ".join(words) for words in lines.values())
    return text, score


def recognize_text(path):
    gray = load_gray(path)
    best_text, best_score = "", -1.0
    for img in variants(gray):
        for psm in (6, 4):
            text, score = ocr_with_score(img, psm)
            if score > best_score:
                best_text, best_score = text, score
    return best_text


def extract_receipt(path):
    text = recognize_text(path)
    return {
        "store": parse_store(text),
        "date": parse_date(text),
        "total": parse_total(text),
        "raw_text": text,
    }


def to_number(value):
    return float(value.replace(" ", "").replace(",", "."))


def parse_date(text):
    m = ISO_DATE_RE.search(text)
    if m:
        y, mo, d = map(int, m.groups())
        try:
            return datetime(y, mo, d).date().isoformat()
        except ValueError:
            pass
    for d, mo, y in DATE_RE.findall(text):
        y = int(y)
        if y < 100:
            y += 2000
        try:
            return datetime(y, int(mo), int(d)).date().isoformat()
        except ValueError:
            continue
    return None


def parse_total(text):
    candidates = []
    for line in text.splitlines():
        low = line.lower()
        if any(word in low for word in TOTAL_WORDS):
            candidates += [to_number(a) for a in AMOUNT_RE.findall(line)]
    if candidates:
        return max(candidates)
    amounts = [to_number(a) for a in AMOUNT_RE.findall(text)]
    return max(amounts) if amounts else None


def parse_store(text):
    for line in text.splitlines()[:8]:
        line = line.strip()
        low = line.lower()
        letters = re.findall(r"[A-Za-zА-Яа-яЁё]", line)
        if len(letters) >= 3 and not any(w in low for w in SKIP_WORDS):
            return line
    return None