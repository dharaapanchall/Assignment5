#!/usr/bin/env python3
"""
evaluate_ocr.py - score shopping_summary.csv against the hand-made ground truth
(true_receipt_contents.txt).

An extracted item counts as correct when its price equals a ground-truth price on
the same receipt AND its name is similar (difflib ratio >= --name-sim).

Usage:
    python evaluate_ocr.py --csv shopping_summary.csv --truth true_receipt_contents.txt
"""
import argparse
import csv
import re
from difflib import SequenceMatcher

ITEM_RE = re.compile(r'^(?P<name>[A-Za-z0-9].*?)\s+(?:[0-9]{7,}[A-Z]{0,2}\s+)?(?:[FI]\s+)?\$?(?P<price>\d+\.\d{2})(?P<neg>-)?(?:\s*[A-Z])?$')
SKIP = ('subtotal', 'total', 'tax ', 'tend', 'cash', 'change', 'items sold', 'st#', 'tc#', 'you saved', 'purchase')


def load_truth(path):
    receipts, cur, pending = [], None, None
    for raw in open(path, encoding='utf-8'):
        line = raw.rstrip('\n')
        m = re.match(r'===== Receipt: (.+) =====', line)
        if m:
            cur = {'file': m.group(1), 'items': [], 'store': None}
            receipts.append(cur)
            pending = None
            continue
        if cur is None or not line.strip():
            continue
        s = line.strip()
        low = s.lower()
        if cur['store'] is None and ('walmart' in low.replace('*', '') or 'trader joe' in low):
            cur['store'] = "Trader Joe's" if 'trader' in low else 'Walmart'
        if '@' in s:
            mm = re.search(r'(\d+\.\d{2})\s*[A-Z]?$', s)
            if pending and mm:
                cur['items'].append((pending, float(mm.group(1))))
            pending = None
            continue
        if any(k in low for k in SKIP):
            pending = None
            continue
        m = ITEM_RE.match(s)
        if m:
            p = float(m.group('price'))
            if m.group('neg') or 'discount' in low:
                p = -p
            cur['items'].append((m.group('name').strip(), p))
            pending = None
        elif re.search(r'\d{7,}', s):
            pending = re.sub(r'\s+\d{7,}\S*', '', s).strip()
    return receipts


def load_csv(path):
    receipts, cur = [], {'store': None, 'items': []}
    with open(path, newline='', encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            amt = row['amount'].replace('$', '')
            val = float(amt) if amt not in ('', '-') else 0.0
            if row['item'] == 'Total':
                cur['store'] = row['store']
                cur['total'] = val
                receipts.append(cur)
                cur = {'store': None, 'items': []}
            elif row['item'] == 'Receipt_Total':
                receipts[-1]['printed_total'] = val
            else:
                cur['items'].append((row['item'], val))
    return receipts


def sim(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='shopping_summary.csv')
    ap.add_argument('--truth', default='true_receipt_contents.txt')
    ap.add_argument('--name-sim', type=float, default=0.6)
    args = ap.parse_args()

    truth, pred = load_truth(args.truth), load_csv(args.csv)
    T = P = C = PC = 0
    print(f"{'receipt':<8}{'store(pred)':<16}{'store ok':<9}{'truth':>6}{'pred':>6}{'correct':>8}{'price ok':>9}{'true sum':>10}{'pred sum':>10}")
    for t, p in zip(truth, pred):
        unused = list(t['items'])
        correct = price_ok = 0
        for name, price in p['items']:
            # price-only match (useful to see how many numbers were read right)
            if any(abs(price - tp) < 0.005 for _, tp in t['items']):
                price_ok += 1
            best = None
            for i, (tn, tp) in enumerate(unused):
                if abs(price - tp) < 0.005 and sim(name, tn) >= args.name_sim:
                    best = i
                    break
            if best is not None:
                correct += 1
                unused.pop(best)
        true_sum = round(sum(tp for _, tp in t['items']), 2)
        norm = lambda x: re.sub(r'[^a-z]', '', (x or '').lower())
        store_ok = norm(p['store']) == norm(t['store'])   # 'WAL*MART' == 'Walmart'
        print(f"{t['file']:<8}{(p['store'] or '')[:15]:<16}{str(store_ok):<9}{len(t['items']):>6}{len(p['items']):>6}{correct:>8}{price_ok:>9}{true_sum:>10.2f}{p['total']:>10.2f}")
        T += len(t['items']); P += len(p['items']); C += correct; PC += price_ok
    print('-' * 82)
    print(f"Ground-truth items: {T}   extracted rows: {P}   correct (name+price): {C}   price-only matches: {PC}")
    print(f"Recall    = {C / T:.1%}   (share of real items extracted correctly)")
    print(f"Precision = {C / max(P, 1):.1%}   (share of extracted rows that are correct)")


if __name__ == '__main__':
    main()
