#!/usr/bin/env python3
# text_extraction.py
"""
Receipt OCR extraction using Tesseract (pytesseract) with improved heuristics.

Usage:
    python text_extraction.py --zip receipts.zip --out shopping_summary.csv
    python text_extraction.py --folder ./receipts --conf 50 --max-item 150

Outputs:
    shopping_summary.csv           store,item,amount (one "Total" row per receipt)
    extracted_receipt_contents.txt raw OCR text of every receipt (input for llm_ocr_rag.py)

Only uses pytesseract/Tesseract; tune --conf and --max-item for your data.
"""

import argparse
import os
import re
import csv
import shutil
import zipfile
from pathlib import Path
from statistics import median
from difflib import SequenceMatcher
from PIL import Image
import cv2
import numpy as np
import pytesseract

# Tesseract executable path override (if needed)
_DEFAULT_TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(_DEFAULT_TESS):
    pytesseract.pytesseract.tesseract_cmd = _DEFAULT_TESS
elif shutil.which("tesseract"):
    pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract")

# ---------- constants & regex ----------
PRICE_RE = re.compile(r'\$?\s*\d{1,3}(?:[.,]\d{1,2})?$')
# A receipt price: 1-4 digits, a decimal separator and exactly two decimals,
# optionally followed by a trailing minus sign (voids / coupons, e.g. "1.00-").
STRICT_PRICE_RE = re.compile(r'(?<![\d.,])\$?(\d{1,4})[.,](\d{2})(-?)(?![\d])')
ANY_NUM_RE = re.compile(r'[\d\.,]+')
PHONE_RE = re.compile(r'(\+?\d[\d\-\s().]{6,}\d)')
PHONE_STRICT_RE = re.compile(r'(?:\+?1[\s\-.])?\(?\s*\d{3}\s*\)?\s*[\-.\s]\s*\d{3}\s*[\-.]\s*\d{4}\b')
LONG_INT_ONLY_RE = re.compile(r'^\d{6,}$')
UPC_RE = re.compile(r'\b[0-9OoIlCDQ]{7,}[A-Z]{0,2}\b')       # item barcodes printed next to names (OCR may turn 0 into O/C/D/Q)
QTY_UNIT_RE = re.compile(r'(^\s*\d+\s*(?:EA|LB|OZ)\b)|(/\s*(?:EA|LB|OZ)\b)', re.IGNORECASE)
QTY_AT_RE = re.compile(r'(\d+(?:[.,]\d+)?)\s*(?:EA|LB|OZ|lb|oz|ea)?\s*@\s*\$?(\d+[.,]\d{2})')
SURVEY_FOOTERS = ['survey', 'visit', 'www', 'http', 'feedback', 'give us', 'thank you', 'receipt id', 'ref', 'approval', 'terminal', 'tc#', 'trans id', 'merchant', 'card', 'visa', 'mastercard', 'amex', 'transaction']
TOTAL_KEYWORDS = ['total', 'amount due', 'grand total', 'subtotal', 'balance', 'amount']
COMMON_STORES = ['walmart', 'trader', 'trader joe', 'whole foods', 'safeway', 'target', 'cvs', 'walgreens', 'aldi', 'sprouts']

# Pretty names for the stores we can recognise (key = letters-only lowercase)
STORE_DISPLAY = {
    'walmart': 'Walmart', 'trader joe': "Trader Joe's", 'trader': "Trader Joe's",
    'whole foods': 'Whole Foods', 'safeway': 'Safeway', 'target': 'Target', 'cvs': 'CVS',
    'walgreens': 'Walgreens', 'aldi': 'Aldi', 'sprouts': 'Sprouts',
}
GENERIC_HEADER_WORDS = ['receipt', 'invoice', 'customer copy', 'open', 'hours', 'daily', 'store #',
                        'manager', 'mgr', 'supercenter', 'save money', 'low prices', 'always']
# Lines carrying a number that is NOT a purchased item
NON_ITEM_KEYWORDS = ['tax ', 'tend', 'change', 'cash', 'debit', 'credit', 'visa', 'items sold',
                     'purchase', 'you saved', 'was ', 'st#', 'op#', 'tr#', 'te#', 'aid ', 'aac ',
                     'network', 'appr', 'pay from', 'eft', 'items ']
NEGATIVE_KEYWORDS = ['discount', 'coupon']
FUZZY_KEYWORDS = ['subtotal', 'total', 'balance', 'change', 'cash', 'tend', 'visa', 'debit']

# ---------- filesystem helpers ----------
def extract_zip_to_folder(zip_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(out_dir)
    return out_dir

def list_images(folder):
    exts = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')
    files = [str(p) for p in Path(folder).rglob('*') if p.suffix.lower() in exts]
    return sorted(files)

# ---------- image preprocessing ----------
def _order_corners(pts):
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)

def crop_and_deskew(gray):
    """
    Photos of receipts contain background (table, hand) and are often rotated.
    Find the bright paper region (largest contour), then warp it to an upright
    rectangle. Returns the original image when no clear receipt outline is found
    (e.g. flat scans where the paper fills the whole frame).
    """
    h, w = gray.shape[:2]
    small_scale = 800.0 / max(h, w) if max(h, w) > 800 else 1.0
    small = cv2.resize(gray, None, fx=small_scale, fy=small_scale) if small_scale != 1.0 else gray
    blur = cv2.GaussianBlur(small, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray
    c = max(contours, key=cv2.contourArea)
    area_frac = cv2.contourArea(c) / float(small.shape[0] * small.shape[1])
    if area_frac < 0.15 or area_frac > 0.92:
        return gray  # no separate paper region (scan) or nothing sensible found

    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    if len(approx) == 4:
        src = _order_corners(approx / small_scale)
    else:
        src = _order_corners(cv2.boxPoints(cv2.minAreaRect(c)) / small_scale)
    tl, tr, br, bl = src
    out_w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    out_h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if out_w < 50 or out_h < 50:
        return gray
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(gray, M, (out_w, out_h), flags=cv2.INTER_CUBIC, borderValue=255)
    if out_w > out_h * 1.3:   # receipts are tall; fix a sideways warp
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    return warped

def deskew_text(gray, max_angle=6.0, step=0.5):
    """
    Estimate the small residual rotation of the text lines with a projection
    profile: rotate the binarised image by candidate angles and keep the angle
    whose horizontal row sums have the highest variance (crisp text rows
    separated by blank gaps). Then rotate the grayscale image by that angle.
    """
    h, w = gray.shape[:2]
    scale = 600.0 / max(h, w) if max(h, w) > 600 else 1.0
    small = cv2.resize(gray, None, fx=scale, fy=scale) if scale != 1.0 else gray
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    sh, sw = bw.shape
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + 1e-6, step):
        M = cv2.getRotationMatrix2D((sw / 2, sh / 2), angle, 1.0)
        rot = cv2.warpAffine(bw, M, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        score = float(np.var(rot.sum(axis=1, dtype=np.float64)))
        if score > best_score:
            best_angle, best_score = float(angle), score
    if abs(best_angle) < 0.25:
        return gray
    M = cv2.getRotationMatrix2D((w / 2, h / 2), best_angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)

def preprocess(img_bgr, target_w=1200, crop=True):
    """
    Preprocess BGR image (numpy array) into a thresholded grayscale image suitable for OCR.
      - convert to grayscale
      - (extra) crop the receipt out of the photo and straighten it
      - resize to target_w preserving aspect ratio (upscaling small receipts helps Tesseract)
      - normalise uneven lighting, apply blur and Otsu thresholding
      - small morphological closing to join broken characters
    """
    if img_bgr.ndim == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr.copy()
    if crop:
        gray = crop_and_deskew(gray)
        gray = deskew_text(gray)

    h, w = gray.shape[:2]
    if target_w and w != target_w:
        scale = target_w / float(w)
        interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        gray = cv2.resize(gray, (target_w, max(1, int(round(h * scale)))), interpolation=interp)

    # Even out uneven lighting / shadows (photos of receipts) by dividing by a
    # heavily blurred background estimate before global thresholding.
    bg = cv2.medianBlur(gray, 31)
    norm = cv2.divide(gray, bg, scale=255)

    blur = cv2.GaussianBlur(norm, (3, 3), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Text is black on white: closing on the inverted image joins broken strokes
    kernel = np.ones((2, 2), np.uint8)
    inv = cv2.bitwise_not(thresh)
    inv = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel, iterations=1)
    return cv2.bitwise_not(inv)

# ---------- OCR wrapper (defined and used consistently) ----------
def run_tesseract_image_to_data(img_gray, psm=6, oem=3):
    """Return pytesseract.image_to_data dict for the provided grayscale image (numpy array)."""
    pil_img = Image.fromarray(img_gray)
    cfg = f'--oem {oem} --psm {psm} -c preserve_interword_spaces=1'
    return pytesseract.image_to_data(pil_img, output_type=pytesseract.Output.DICT, config=cfg)

# ---------- utilities ----------
def _to_float(x, default=-1.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default

def normalize_price_token(tok):
    """
    Normalize price-like token into float (rounded to 2 dp), or return None if invalid.
      - strip currency symbols and whitespace
      - normalize common OCR confusions (O->0, o->0, l/I->1, S->5)
      - convert commas to dots when appropriate
      - remove non-numeric characters, parse float, round to 2 decimals
    A trailing '-' (void / coupon) makes the value negative.
    """
    if tok is None:
        return None
    s = str(tok).strip()
    if not s:
        return None
    negative = s.endswith('-') or s.startswith('-')
    s = s.replace('$', '').replace(' ', '')
    s = s.translate(str.maketrans({'O': '0', 'o': '0', 'D': '0', 'l': '1', 'I': '1', 'S': '5'}))
    s = s.replace(',', '.')
    m = STRICT_PRICE_RE.search(s)
    if m:
        val = float(f"{m.group(1)}.{m.group(2)}")
        negative = negative or m.group(3) == '-'
    else:
        digits = re.sub(r'[^0-9.]', '', s)
        if not digits or digits.count('.') > 1 or digits == '.':
            return None
        try:
            val = float(digits)
        except ValueError:
            return None
    val = round(val, 2)
    return -val if negative else val

def token_looks_like_price(token):
    """Heuristic: does this token look like a receipt price (e.g. 1.59, $38.68, 5.88-0, 1.00-)?"""
    if not token:
        return False
    t = str(token).strip()
    if LONG_INT_ONLY_RE.match(t.replace('-', '')):
        return False
    t = t.translate(str.maketrans({'O': '0', 'o': '0'}))
    return bool(STRICT_PRICE_RE.search(t.replace(',', '.')))

def is_footer_line(line_text):
    """Return True if line_text looks like a footer (survey, website, phone, etc)."""
    if not line_text:
        return False
    low = line_text.lower()
    if any(k in low for k in SURVEY_FOOTERS):
        return True
    # phone numbers have separators (555-123-4567, (555) 123 4567); a bare 12-digit
    # run is an item barcode (UPC), which must NOT be treated as a footer
    if PHONE_STRICT_RE.search(line_text):
        return True
    return False

def _letters_only(s):
    return re.sub(r'[^a-z ]', '', s.lower().replace('*', ''))

# Slogans / web addresses printed on receipts: they OCR much more reliably than
# stylised logos, so they are a useful secondary clue for the store name.
STORE_HINTS = {
    'alwayslowprices': 'Walmart', 'savemoneylivebetter': 'Walmart', 'lowpricesyoucantrust': 'Walmart',
    'walmartcom': 'Walmart', 'supercenter': 'Walmart', 'traderjoescom': "Trader Joe's",
    'thankyouforshoppingattrader': "Trader Joe's",
}

def _find_known_store(line):
    compact = re.sub(r'[^a-z]', '', line.lower())
    spaced = re.sub(r'\s+', ' ', _letters_only(line)).strip()
    # longest names first so "trader joe" wins over "trader"
    for store in sorted(COMMON_STORES, key=len, reverse=True):
        if store.replace(' ', '') in compact or store in spaced:
            return STORE_DISPLAY.get(store, store.title())
    for hint, store in STORE_HINTS.items():
        if hint in compact:
            return store
    # fuzzy: OCR often mangles logo fonts ("JVARADER JOn'S", "Walmaere"); accept a
    # long common substring with a known store name
    for store in sorted(COMMON_STORES, key=len, reverse=True):
        target = store.replace(' ', '') + ('s' if store == 'trader joe' else '')
        if len(target) < 6:
            continue
        m = SequenceMatcher(None, compact, target).find_longest_match(0, len(compact), 0, len(target))
        if m.size >= 5:
            return STORE_DISPLAY.get(store, store.title())
    return None

def pick_store_name(top_lines):
    """
    Choose most likely store name from the top lines of the receipt.
      - prefer known common stores found in COMMON_STORES
      - ignore generic words like 'receipt'/'invoice' etc.
      - prefer lines with letters and not many digits
      - fallback to first non-empty line or 'Unknown Store'
    """
    lines = [l.strip() for l in top_lines if l and l.strip()]
    for line in lines:
        known = _find_known_store(line)
        if known:
            return known
    best, best_score = None, -1e9
    for i, line in enumerate(lines):
        low = line.lower()
        if any(g in low for g in GENERIC_HEADER_WORDS) or is_footer_line(line):
            continue
        letters = sum(c.isalpha() for c in line)
        digits = sum(c.isdigit() for c in line)
        if letters < 3:
            continue
        score = letters - 3 * digits - 2 * i + (5 if line.isupper() else 0)
        if score > best_score:
            best, best_score = line, score
    if best:
        return re.sub(r'\s+', ' ', best)
    return lines[0] if lines else 'Unknown Store'

# ---------- token -> lines clustering ----------
USE_TESSERACT_LINE_IDS = True
def cluster_tokens_into_lines(data):
    """
    Cluster Tesseract token dict into spatially grouped text lines.
    Input: data dict as returned by pytesseract Output.DICT with keys like 'text','left','top','height','conf'
    Output: list of {'tokens': [...], 'line_text': '...'} sorted top->bottom
    """
    tokens = []
    n = len(data.get('text', []))
    for i in range(n):
        text = str(data['text'][i]).strip()
        if not text:
            continue
        tok = {
            'text': text,
            'left': int(_to_float(data['left'][i], 0)),
            'top': int(_to_float(data['top'][i], 0)),
            'width': int(_to_float(data.get('width', [0] * n)[i], 0)),
            'height': max(1, int(_to_float(data['height'][i], 1))),
            'conf': _to_float(data['conf'][i], -1),
        }
        tok['cy'] = tok['top'] + tok['height'] / 2.0
        tokens.append(tok)
    if not tokens:
        return []

    # Preferred: Tesseract's own line segmentation (block/paragraph/line ids).
    # It copes with tightly packed or slightly curved lines better than a pure
    # y-coordinate rule. Falls back to geometric clustering when ids are missing.
    keys = None
    if USE_TESSERACT_LINE_IDS and all(k in data for k in ('block_num', 'par_num', 'line_num')):
        keys = []
        for i in range(n):
            if str(data['text'][i]).strip():
                keys.append((data['block_num'][i], data['par_num'][i], data['line_num'][i]))
        if len(set(keys)) <= 1:
            keys = None
    if keys is not None:
        groups = {}
        for tok, k in zip(tokens, keys):
            groups.setdefault(k, []).append(tok)
        lines = []
        for toks in groups.values():
            toks.sort(key=lambda t: t['left'])
            cy = sum(t['cy'] for t in toks) / len(toks)
            lines.append({'tokens': toks, 'line_text': ' '.join(t['text'] for t in toks), 'cy': cy})
        lines.sort(key=lambda l: l['cy'])
        return lines

    med_h = median(t['height'] for t in tokens)
    tol = max(4.0, 0.6 * med_h)
    tokens.sort(key=lambda t: (t['cy'], t['left']))

    buckets = []
    for tok in tokens:
        if buckets and abs(tok['cy'] - buckets[-1]['cy']) <= tol:
            b = buckets[-1]
            b['tokens'].append(tok)
            b['cy'] = sum(t['cy'] for t in b['tokens']) / len(b['tokens'])
        else:
            buckets.append({'tokens': [tok], 'cy': tok['cy']})

    lines = []
    for b in buckets:
        toks = sorted(b['tokens'], key=lambda t: t['left'])
        lines.append({'tokens': toks, 'line_text': ' '.join(t['text'] for t in toks), 'cy': b['cy']})
    lines.sort(key=lambda l: l['cy'])
    return lines

# ---------- line parsing ----------
def _clean_item_name(name):
    name = UPC_RE.sub(' ', name)                         # drop barcodes
    name = re.sub(r'\s[A-Z0-9]{1,2}$', '', name.strip())  # drop trailing tax flags (F, N, X, T, O ...)
    name = re.sub(r'[^A-Za-z0-9&\'%/.,\- #]', ' ', name)
    name = re.sub(r'\s+', ' ', name).strip(" .,-/#'")
    return name

def parse_line_for_item(line_obj, conf_threshold, max_item_price):
    """
    Parse a clustered line for an item / price / whether it's a total line.
    Returns: (item_name or None, price or None, is_total_flag)
      - detect qty @ unit patterns (e.g., '3 @ 0.29')  -> returned with name '@QTY'
      - collect numeric candidates in the line, prefer rightmost candidate with sufficient conf
      - filter out phone-like or long-int tokens
      - normalize chosen candidate to a float price
      - item name = text left of chosen token, cleaned up
      - mark is_total if line contains TOTAL_KEYWORDS
    """
    text = line_obj['line_text']
    low = text.lower()
    tokens = line_obj['tokens']

    is_total = any(re.search(r'\b' + re.escape(k) + r'\b', low) for k in TOTAL_KEYWORDS)
    # fuzzy keyword on the first word: OCR turns CHANGE into "SHANGE", TOTAL into "T0TAL"
    first = re.sub(r'[^a-z]', '', low.split()[0]) if low.split() else ''
    fuzzy_kw = None
    if len(first) >= 4:
        for kw in FUZZY_KEYWORDS:
            if SequenceMatcher(None, first, kw).ratio() >= 0.8:
                fuzzy_kw = kw
                break
    if fuzzy_kw in ('total', 'subtotal', 'balance'):
        is_total = True

    # price candidates (index into tokens)
    cands = []
    for idx, tok in enumerate(tokens):
        t = tok['text']
        if LONG_INT_ONLY_RE.match(t) or (PHONE_RE.fullmatch(t) and not token_looks_like_price(t)):
            continue
        if token_looks_like_price(t):
            cands.append(idx)
    if not cands:
        return (None, None, is_total)

    good = [i for i in cands if tokens[i]['conf'] >= conf_threshold]
    if not good:
        good = [i for i in cands if tokens[i]['conf'] >= conf_threshold / 2.0]
    if not good:
        return (None, None, is_total)
    chosen = good[-1]
    price = normalize_price_token(tokens[chosen]['text'])
    # trailing "-" may have been split into its own token
    if price is not None and price > 0 and chosen + 1 < len(tokens) and tokens[chosen + 1]['text'].startswith('-'):
        price = -price
    if price is None:
        return (None, None, is_total)

    if is_total:
        return (None, price, True)

    if '@' in text or QTY_AT_RE.search(text) or QTY_UNIT_RE.search(text):
        return ('@QTY', price, False)

    if fuzzy_kw or any(k in low + ' ' for k in NON_ITEM_KEYWORDS) or is_footer_line(text):
        return (None, None, False)
    if abs(price) > max_item_price or price == 0:
        return (None, None, False)

    name = _clean_item_name(' '.join(t['text'] for t in tokens[:chosen]))
    if sum(c.isalpha() for c in name) < 2:
        return (None, price, False)  # bare number line, handled by caller as continuation

    if any(k in low for k in NEGATIVE_KEYWORDS) and price > 0:
        price = -price
    return (name, price, False)

# ---------- process a single file ----------
def _ocr_lines(path, args):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"cannot read image {path}")
    proc = preprocess(img, target_w=getattr(args, 'target_width', 1200), crop=not getattr(args, 'no_crop', False))
    if getattr(args, 'debug_dir', None):
        os.makedirs(args.debug_dir, exist_ok=True)
        cv2.imwrite(os.path.join(args.debug_dir, 'pre_' + os.path.basename(path)), proc)
    data = run_tesseract_image_to_data(proc, psm=getattr(args, 'psm', 6))
    return cluster_tokens_into_lines(data)

def process_image_file(path, args, return_lines=False):
    """
    Process a single image file path:
      read -> preprocess -> tesseract -> cluster lines -> store name -> parse items
    Returns: (store, items_list, computed_total, printed_total)
    (plus the OCR text lines when return_lines=True)
    """
    lines = _ocr_lines(path, args)
    line_texts = [l['line_text'] for l in lines]
    store = pick_store_name(line_texts[:8])
    if store == 'Unknown Store' or not _find_known_store(store):
        # store logo may be OCR'd badly at the top; look anywhere for a known chain name
        for t in line_texts:
            known = _find_known_store(t)
            if known:
                store = known
                break

    items = []
    printed_total = None
    pending_name = None       # item name seen on a line without a price (e.g. Walmart weighed produce)
    for line in lines:
        name, price, is_total = parse_line_for_item(line, args.conf, args.max_item)
        text_low = line['line_text'].lower()
        if is_total:
            pending_name = None
            if price is not None and re.search(r'\btotal\b', text_low) and 'sub' not in text_low:
                printed_total = abs(price)
            continue
        if name == '@QTY':
            # quantity / weight detail line: its price belongs to the previous unpriced item
            if pending_name:
                items.append((pending_name, price))
                pending_name = None
            continue
        if name:
            items.append((name, price))
            pending_name = None
            continue
        # no item parsed: remember possible item name for a following quantity line
        cleaned = _clean_item_name(line['line_text'])
        lowc = cleaned.lower()
        if (price is None and sum(c.isalpha() for c in cleaned) >= 3 and not is_footer_line(line['line_text'])
                and not any(k in lowc for k in NON_ITEM_KEYWORDS + GENERIC_HEADER_WORDS)):
            pending_name = cleaned
        else:
            pending_name = None

    computed_total = round(sum(p for _, p in items), 2)
    if return_lines:
        return store, items, computed_total, printed_total, line_texts
    return store, items, computed_total, printed_total

# ---------- CSV I/O ----------
def write_csv_rows(rows, out_path):
    """
    Write rows (list of dict with keys 'store','item','amount') to CSV file with header.
    """
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['store','item','amount'])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

def _fmt_amount(v):
    return f'-${abs(v):.2f}' if v < 0 else f'${v:.2f}'

# ---------- CLI entry ----------
def main():
    parser = argparse.ArgumentParser(description='Receipt OCR extractor (Tesseract only) with robust heuristics.')
    parser.add_argument('--zip', type=str, default=None, help='zip file with images')
    parser.add_argument('--folder', type=str, default='../datasets/receipts', help='folder with images')
    parser.add_argument('--out', type=str, default='shopping_summary.csv', help='output CSV')
    parser.add_argument('--text-out', type=str, default='extracted_receipt_contents.txt',
                        help='raw OCR text of all receipts (used by llm_ocr_rag.py)')
    parser.add_argument('--psm', type=int, default=6, help='tesseract PSM (page segmentation mode)')
    parser.add_argument('--conf', type=float, default=45.0, help='preferred min token confidence (0-100)')
    parser.add_argument('--max-item', type=float, default=200.0, help='max plausible per-item price (non-total)')
    parser.add_argument('--target-width', type=int, default=1200, help='preprocess resize width for OCR (higher = slower)')
    parser.add_argument('--no-crop', action='store_true', help='disable receipt crop/deskew (for comparison experiments)')
    parser.add_argument('--debug-dir', type=str, default=None, help='save preprocessed images here')
    args = parser.parse_args()

    if not args.zip and not args.folder:
        raise SystemExit('Provide --zip or --folder containing receipt images.')

    img_folder = None
    if args.zip:
        img_folder = 'extracted_receipts'
        extract_zip_to_folder(args.zip, img_folder)
    else:
        img_folder = args.folder

    files = list_images(img_folder)
    if not files:
        raise SystemExit('No images found in folder.')

    rows = []
    raw_sections = []
    for f in sorted(files):
        try:
            store, items, computed_total, printed_total, line_texts = process_image_file(f, args, return_lines=True)
        except Exception as e:
            print(f"[ERROR] processing {f}: {e}")
            continue
        raw_sections.append(f"===== Receipt: {os.path.basename(f)} =====\n" + '\n'.join(line_texts) + '\n')
        for name, price in items:
            rows.append({'store': store, 'item': name, 'amount': _fmt_amount(price)})
        rows.append({'store': store, 'item': 'Total', 'amount': _fmt_amount(computed_total)})
        if printed_total is not None:
            rows.append({'store': store, 'item': 'Receipt_Total', 'amount': _fmt_amount(printed_total)})
        pt = f"${printed_total:.2f}" if printed_total is not None else "n/a"
        print(f"{os.path.basename(f)}: {store:<14} items={len(items):<3} computed_total=${computed_total:.2f}  printed_total={pt}")

    write_csv_rows(rows, args.out)
    if args.text_out:
        with open(args.text_out, 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(raw_sections))
        print(f"Wrote raw OCR text to {args.text_out}")
    print(f"Wrote {len(rows)} rows to {args.out}")

if __name__ == '__main__':
    main()
