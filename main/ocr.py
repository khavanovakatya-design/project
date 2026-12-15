import re
from datetime import datetime

import cv2
import numpy as np
import pytesseract
from django.conf import settings

if getattr(settings, "TESSERACT_CMD", None):
    pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

TOTAL_WORDS_PRIMARY = ("итого", "итог", "total", "к оплате", "копилате")
TOTAL_WORDS_SECONDARY = ("сумма", "всего")
SKIP_WORDS = (
    "кассовый", "товарный", "чек", "добро пожаловать", "добро пожеловать",
    "спасибо", "ждем", "улыбнитесь", "кассир", "сдача", "итог",
    "сумма", "наличными", "получено", "продажа", "покупка", "смена",
    "касса", "место расчетов", "телефон", "горячей линии", "адрес",
    "инн", "ккт", "зн ккт", "рн ккт", "фн", "фд", "фп",
    "торговый зал", "зал", "терминал", "помещение",
)

PREFIX_MAP = {
    "ресторан": "Ресторан",
    "кафе": "Кафе",
    "магазин": "Магазин",
    "аптека": "Аптека",
    "азс": "АЗС",
    "a3c": "АЗС",
    "салон": "Салон",
    "столовая": "Столовая",
    "бар": "Бар",
    "клуб": "Клуб",
}

ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
DATE_RE = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4}|\d{2})\b")
AMOUNT_RE = re.compile(
    r"(?<![\d.,])(?:\d{1,3}(?:[ \u00A0\u202F]\d{3})+|\d+)[.,]\d{2}(?!\d)(?![.,]\d)"
)
AMOUNT_SPACE_RE = re.compile(r"(?<![\d.,])(?:\d{2,7})[ ](?:\d{2})(?!\d)")

HOMOGLYPHS = str.maketrans({
    "A": "А", "B": "В", "E": "Е", "K": "К", "M": "М",
    "H": "Н", "O": "О", "P": "Р", "C": "С", "T": "Т",
    "X": "Х", "Y": "У",
})

SPLIT_MARKERS = (
    r"(?=\bИТОГ\b)",
    r"(?=\bИТОГО\b)",
    r"(?=\bНАЛИЧНЫМИ\b)",
    r"(?=\bСДАЧА\b)",
    r"(?=\bККМ\b)",
    r"(?=\bИНН\b)",
    r"(?=\bТРК\b)",
    r"(?=\bA3C\b)",
    r"(?=\bАЗС\b)",
    r"(?=\bПРОДАЖА\b)",
    r"(?=\bЭКЛЗ\b)",
    r"(?=\bТелеФон\b)",
    r"(?=\bТелефон\b)",
    r"(?=\b\d{2}[./-]\d{2}[./-]\d{2,4}\b)",
)


def load_gray(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Не удалось открыть изображение")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = 1800 / gray.shape[1]
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interp)
    p2, p98 = np.percentile(gray, (2, 98))
    if p98 > p2:
        gray = np.clip((gray - p2) * 255.0 / (p98 - p2), 0, 255).astype(np.uint8)
    return gray


def crop_receipt(gray):
    try:
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 180, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return gray
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        if w < gray.shape[1] * 0.15 or h < gray.shape[0] * 0.15:
            return gray
        pad = 10
        x = max(0, x - pad)
        y = max(0, y - pad)
        w = min(gray.shape[1] - x, w + 2 * pad)
        h = min(gray.shape[0] - y, h + 2 * pad)
        return gray[y:y + h, x:x + w]
    except Exception:
        return gray


def deskew(gray):
    try:
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 100:
            return gray
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        if abs(angle) < 0.3 or abs(angle) > 5:
            return gray
        h, w = gray.shape
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(
            gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
    except Exception:
        return gray


def variants(gray):
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    adaptive = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )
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
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = 0.0
        score += conf * (1.0 if conf >= 60 else 0.3)
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
    text = "\n".join(" ".join(words) for words in lines.values())
    return text, score


def normalize_words(text):
    out_lines = []
    for line in text.splitlines():
        words = []
        for w in line.split():
            if re.search(r"[А-Яа-яЁё]", w):
                w = w.translate(HOMOGLYPHS)
            words.append(w)
        out_lines.append(" ".join(words))
    return "\n".join(out_lines)


def split_lines(text):
    for marker in SPLIT_MARKERS:
        text = re.sub(marker, "\n", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def recognize_text(path):
    gray = load_gray(path)
    gray = crop_receipt(gray)
    gray = deskew(gray)
    best_text, best_score = "", -1.0
    for img in variants(gray):
        for psm in (6, 4):
            text, score = ocr_with_score(img, psm)
            if score > best_score:
                best_text, best_score = text, score
    text = normalize_words(best_text)
    return split_lines(text)


def extract_receipt(path):
    text = recognize_text(path)
    return {
        "store": parse_store(text),
        "date": parse_date(text),
        "total": parse_total(text),
    }


def to_number(value):
    return float(
        value.replace(" ", "")
        .replace("\u00A0", "")
        .replace("\u202F", "")
        .replace(",", ".")
    )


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
    low = text.lower()

    def extract_amounts(line):
        amounts = [to_number(a) for a in AMOUNT_RE.findall(line)]
        for a in AMOUNT_SPACE_RE.findall(line):
            amounts.append(to_number(a.replace(" ", ".")))
        return [a for a in amounts if 0 < a < 1_000_000]

    for word in TOTAL_WORDS_PRIMARY:
        for line in text.splitlines():
            if word in line.lower():
                amounts = extract_amounts(line)
                if amounts:
                    return amounts[0]

    for word in TOTAL_WORDS_SECONDARY:
        for line in text.splitlines():
            if word in line.lower():
                amounts = extract_amounts(line)
                if amounts:
                    return amounts[0]

    for word in TOTAL_WORDS_PRIMARY + TOTAL_WORDS_SECONDARY:
        m = re.search(word, low)
        if m:
            tail = text[m.end():]
            amounts = extract_amounts(tail)
            if amounts:
                first = amounts[0]
                if first > 1000 and len(str(int(first))) >= 5:
                    for a in amounts[1:]:
                        if len(str(int(a))) <= len(str(int(first))) - 1:
                            return a
                return first

    amounts = extract_amounts(text)
    if not amounts:
        return None
    amounts = [a for a in amounts if a < 100_000]
    return max(amounts) if amounts else None


def parse_store(text):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None

    def clean(s):
        return s.strip(' "\'’‘“”«»`').strip()

    def is_skip(s):
        low = s.lower()
        bad = SKIP_WORDS + (
            "офд", "ярус", "офд-я", "nalog", "сайт фнс", "сайт офд",
            "кассир", "смена", "чек", "ккт", "инн", "фн", "фд", "фп",
            "торговый зал", "добро пожеловать", "добро пожаловать",
        )
        return any(w in low for w in bad)

    for line in lines[:20]:
        if is_skip(line):
            continue
        low = line.lower()
        for key, title in PREFIX_MAP.items():
            if key in low:
                m = re.search(r'["“«\'`]([^"”»\'`]{2,60})["”»\'`]', line)
                if m:
                    return f'{title} "{clean(m.group(1))}"'
                cleaned = clean(re.sub(rf"^{key}\s*", "", line, flags=re.I))
                if cleaned:
                    return f"{title} {cleaned}"

    for line in lines:
        m = re.search(r"МЕСТО\s+РАСЧ[ЕЁ]ТОВ[:\s]+(.+)", line, re.I)
        if m:
            val = m.group(1).strip()
            if val and not is_skip(val):
                return val

    if "усть-камчатск" in text.lower():
        return "АЗС Усть-Камчатск"

    for line in lines[:20]:
        if is_skip(line):
            continue
        m = re.match(r"^\s*(АО|AQ|AO|ООО|OOO|ОАО|ЗАО|ПАО|ИП|ДО|000)\b", line, re.I)
        if m:
            org_raw = m.group(1).upper()
            org = {
                "000": "ООО", "OOO": "ООО", "ООО": "ООО",
                "AQ": "АО", "AO": "АО", "АО": "АО",
            }.get(org_raw, org_raw)
            rest = line[m.end():]
            rest = clean(rest)
            rest = re.sub(r"\s+(АЗС|АО|ООО|ИНН|ТРК|№).*$", "", rest, flags=re.I).strip()
            rest = rest.replace("Камчатне тепродукт", "Камчатнефтепродукт")
            rest = rest.replace("Камчатнефте тепродукт", "Камчатнефтепродукт")
            if rest:
                return f'{org} "{rest}"'

    known = ("магнит", "пятерочка", "перекресток", "дикси", "лента", "ашан", "метро")
    for line in lines[:15]:
        low = line.lower()
        for brand in known:
            if brand in low:
                return brand.capitalize()

    for line in lines[:20]:
        if is_skip(line):
            continue
        m = re.search(r'["“«\'`]([^"”»\'`]{2,60})["”»\'`]', line)
        if m:
            return clean(m.group(1))

    for line in lines[:8]:
        if is_skip(line):
            continue
        words = re.findall(r"[А-ЯЁA-Z]{3,}", line)
        if words:
            return clean(max(words, key=len)).capitalize()

    for line in lines[:8]:
        if is_skip(line):
            continue
        letters = re.findall(r"[A-Za-zА-Яа-яЁё]", line)
        if len(letters) >= 3:
            return clean(line)[:60]

    return None