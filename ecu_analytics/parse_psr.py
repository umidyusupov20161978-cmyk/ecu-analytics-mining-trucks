"""Parse Cat Electronic Technician Product Status Reports (text exported with `pdftotext -layout`).

Each logged diagnostic or event code becomes one row with module, code, description,
occurrence count, first and last service meter hour and the module diagnostic clock.
"""
import re
import sys
import csv

SECTION = re.compile(r'^Logged (Diagnostic|Event) Codes \[.*?= (\d+) hours\] - (.+)$')
ROW = re.compile(r'^(E?\d+\s*-\s*\d+|E\d+ \(\d\))\s+(.+?)\s+(\d+)\s+(\d+)\s+(\d+)\s*$')
STOP = re.compile(r'^(Active|Configuration|Current Totals|Counters|Shift Count|Logged|Histogram)')


def parse_psr(text):
    truck = re.search(r'Product ID\s+(\S+)', text).group(1)
    rows, cur = [], None
    for line in text.splitlines():
        m = SECTION.match(line)
        if m:
            cur = dict(kind=m.group(1), clock=int(m.group(2)), module=m.group(3).strip())
            continue
        if cur and STOP.match(line):
            cur = None
            continue
        if cur:
            r = ROW.match(line)
            if r:
                code = r.group(1).replace(' ', '')
                rows.append(dict(truck=truck, module=cur['module'], kind=cur['kind'][0], code=code,
                                 description=r.group(2).strip(), occurrences=int(r.group(3)),
                                 first_h=int(r.group(4)), last_h=int(r.group(5)), clock_h=cur['clock']))
    return rows


def main(paths, out):
    rows = []
    for p in paths:
        rows += parse_psr(open(p, encoding='utf-8').read())
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f'{len(rows)} code records -> {out}')


if __name__ == '__main__':
    main(sys.argv[2:], sys.argv[1])
