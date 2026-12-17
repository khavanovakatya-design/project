import re
from datetime import date
from difflib import SequenceMatcher
import cv2
import numpy as np
import pytesseract
from django.conf import settings

if getattr(settings, "TESSERACT_CMD", None):
    pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

OCR_LANGS = "rus+eng"
TARGET_WIDTH = 1800
MIN_CONFIDENCE = 60
NOISE_CONFIDENCE = 50

ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
DATE_RE = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4}|\d{2})\b")

AMOUNT_RE = re.compile(
    r"(?<![\d.,])(?:\d{1,3}(?:[ \u00A0\u202F]\d{3})+|\d+)[.,]\d{2}(?!\d)(?![.,]\d)"
)

TOTAL_PATTERNS = (
    re.compile(r"к\s*оплате", re.I),
    re.compile(r"\bитого?\b", re.I),
    re.compile(r"\bсумма\b|\bвсего\b", re.I),
)
SUBTOTAL_RE = re.compile(r"промежуточн", re.I)
VAT_RE = re.compile(r"ндс", re.I)
CASH_RE = re.compile(r"\bналичными\b|сдача|получено", re.I)

SKIP_RE = re.compile(
    r"\b(?:кассовый|товарный|чек|добро\s+пожаловать|спасибо|кассир|смена|сдача|"
    r"наличными|безналичными|продажа|приход|покупка|ккт|ккм|инн|офд|фн|фд|фп|"
    r"эклз|телефон|тел|адрес|сайт|www|http|итого?|сумма|касса|терминал|"
    r"\w*банк\w*|мерчант|оплата|одобрено|комисси\w*|подпись|клиента|литер|"
    r"mir|visa|mastercard|rrn)\b",
    re.I,
)
GREETINGS = ("добро пожаловать", "приветствуем вас", "рады вас видеть")
GREETING_MATCH = 0.75

ADDRESS_RE = re.compile(
    r"\b(?:ул|улица|пр-кт|проспект|шоссе|пер|дом|д|корп|стр)\b.*\d", re.I
)

ORG_RE = re.compile(
    r"^\s*(ООО|ОАО|ЗАО|ПАО|АО|ИП|AO|OOO|000)(?=[\s\"«“'])[\s.:]*(.+)",
    re.I,
)
ORG_FIX = {"000": "ООО", "OOO": "ООО", "AO": "АО"}
QUOTED_RE = re.compile(r"[«\"“'`]([^«»\"”'`]{2,60})[»\"”'`]")
LETTERS_RE = re.compile(r"[A-Za-zА-Яа-яЁё]")

BRANDS = (
    ("магнит", "Магнит"),
    ("пятерочка", "Пятёрочка"),
    ("перекресток", "Перекрёсток"),
    ("дикси", "Дикси"),
    ("лента", "Лента"),
    ("ашан", "Ашан"),
    ("вкусвилл", "ВкусВилл"),
    ("азбука вкуса", "Азбука вкуса"),
    ("билла", "Билла"),
    ("spar", "Spar"),
    ("fix price", "Fix Price"),
    ("mcdonald", "McDonald's"),
    ("burger king", "Burger King"),
    ("kfc", "KFC"),
    ("starbucks", "Starbucks"),
)
BRAND_PATTERNS = [
    (re.compile(rf"\b{re.escape(key)}\b"), title) for key, title in BRANDS
]

HOMOGLYPHS = str.maketrans({
    "A": "А", "B": "В", "E": "Е", "K": "К", "M": "М", "H": "Н", "O": "О",
    "P": "Р", "C": "С", "T": "Т", "X": "Х", "Y": "У",
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
})

SPLIT_RE = re.compile(
    r"(?=\b(?:итого?|к\s+оплате|наличными|безналичными|сдача|инн)\b)"
    r"|(?=\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b)",
    re.I,
)


def load_gray(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Не удалось открыть изображение")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    scale = TARGET_WIDTH / gray.shape[1]
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interpolation)

    low, high = np.percentile(gray, (2, 98))
    if high > low:
        gray = np.clip((gray - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)
    return gray


def crop_receipt(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray

    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    height, width = gray.shape
    if w < width * 0.15 or h < height * 0.15:
        return gray

    pad = 10
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(width, x + w + pad), min(height, y + h + pad)
    return gray[y0:y1, x0:x1]


def deskew(gray):
    small = cv2.resize(gray, None, fx=0.33, fy=0.33, interpolation=cv2.INTER_AREA)
    binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    height, width = binary.shape
    center = (width // 2, height // 2)

    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-5.0, 5.01, 0.5):
        matrix = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rotated = cv2.warpAffine(binary, matrix, (width, height), flags=cv2.INTER_NEAREST)
        score = float(np.var(rotated.sum(axis=1, dtype=np.float64)))
        if score > best_score:
            best_angle, best_score = float(angle), score

    if best_angle == 0.0:
        return gray

    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D((width // 2, height // 2), best_angle, 1.0)
    return cv2.warpAffine(
        gray, matrix, (width, height),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )


def safe_step(step, gray):
    try:
        return step(gray)
    except cv2.error:
        return gray


def variants(gray):
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    block = (gray.shape[1] // 40) | 1
    adaptive = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 10
    )
    return [clahe, otsu, adaptive]


def ocr_with_score(img, psm):
    data = pytesseract.image_to_data(
        img,
        lang=OCR_LANGS,
        config=f"--oem 1 --psm {psm}",
        output_type=pytesseract.Output.DICT,
    )
    lines = {}
    score = 0.0
    for i, word in enumerate(data["text"]):
        word = word.strip()
        if not word:
            continue
        confidence = float(data["conf"][i])
        if confidence >= MIN_CONFIDENCE:
            score += confidence
        if confidence < NOISE_CONFIDENCE and not any(ch.isdigit() for ch in word):
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
    text = "\n".join(" ".join(words) for words in lines.values())
    return text, score


def normalize_words(text):
    lines = []
    for line in text.splitlines():
        words = []
        for word in line.split():
            if re.search(r"[А-Яа-яЁё]", word):
                word = word.translate(HOMOGLYPHS)
            words.append(word)
        lines.append(" ".join(words))
    return "\n".join(lines)


def split_lines(text):
    text = SPLIT_RE.sub("\n", text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def recognize_text(path):
    gray = load_gray(path)
    gray = safe_step(crop_receipt, gray)
    gray = safe_step(deskew, gray)

    best_text, best_score = "", -1.0
    for img in variants(gray):
        for psm in (6, 4):
            text, score = ocr_with_score(img, psm)
            if score > best_score:
                best_text, best_score = text, score

    return split_lines(normalize_words(best_text))


def to_number(value):
    cleaned = value.replace(" ", "").replace("\u00A0", "").replace("\u202F", "")
    return float(cleaned.replace(",", "."))


def clean(value):
    return value.strip(" \"'’‘“”«»`.,:;|*_-")


def parse_date(text):
    candidates = []
    for year, month, day in ISO_DATE_RE.findall(text):
        candidates.append((int(year), int(month), int(day)))
    for day, month, year in DATE_RE.findall(text):
        year = int(year)
        if year < 100:
            year += 2000
        candidates.append((year, int(month), int(day)))

    today = date.today()
    for year, month, day in candidates:
        try:
            value = date(year, month, day)
        except ValueError:
            continue
        if value <= today:
            return value.isoformat()
    return None


def find_amounts(text):
    return [to_number(a) for a in AMOUNT_RE.findall(text)]


def parse_total(text):
    lines = text.splitlines()

    for group, pattern in enumerate(TOTAL_PATTERNS):
        for i, line in enumerate(lines):
            if not pattern.search(line) or SUBTOTAL_RE.search(line):
                continue
            if group == 2 and VAT_RE.search(line):
                continue
            amounts = find_amounts(" ".join(lines[i:i + 2]))
            if amounts:
                return amounts[0]

    amounts = find_amounts("\n".join(ln for ln in lines if not CASH_RE.search(ln)))
    return max(amounts) if amounts else None


def is_greeting(line):
    low = line.lower()
    for phrase in GREETINGS:
        if SequenceMatcher(None, low[:len(phrase)], phrase).ratio() >= GREETING_MATCH:
            return True
    return False


def looks_like_text(line):
    letters = LETTERS_RE.findall(line)
    total = len(re.sub(r"\s", "", line))
    distinct = {ch.lower() for ch in letters}
    return len(distinct) >= 3 and len(letters) / total >= 0.6


def store_from_line(line):
    match = ORG_RE.match(line)
    if match:
        form = match.group(1).upper()
        form = ORG_FIX.get(form, form)
        name = clean(match.group(2))
        if name:
            return f"{form} {name}"[:60]

    match = QUOTED_RE.search(line)
    if match:
        return clean(match.group(1))

    if looks_like_text(line):
        return clean(line)[:60]
    return None


def parse_store(text):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    for line in lines[:12]:
        low = line.lower().replace("ё", "е")
        for pattern, title in BRAND_PATTERNS:
            if pattern.search(low):
                return title

    cut = next(
        (i for i, ln in enumerate(lines) if DATE_RE.search(ln) or ISO_DATE_RE.search(ln)),
        len(lines),
    )
    top = lines[:cut] or lines

    header = [
        ln for ln in top[:15]
        if not SKIP_RE.search(ln) and not ADDRESS_RE.search(ln) and not is_greeting(ln)
    ]

    for line in header[:8]:
        name = store_from_line(line)
        if name:
            return name

    return None


def extract_receipt(path):
    text = recognize_text(path)
    return {
        "store": parse_store(text),
        "date": parse_date(text),
        "total": parse_total(text),
    }