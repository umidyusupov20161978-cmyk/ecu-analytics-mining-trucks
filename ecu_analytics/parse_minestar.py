"""Parse MineStar Health 'Event Detail' and 'Truck Payload' reports (pdftotext -layout output)."""
import re
import sys
import pandas as pd

EV = re.compile(r'^(\d\d/\d\d/\d{4} \d\d:\d\d:\d\d)\s+([\d.]+)\s+(\S+)\s+(.+?)\s{2,}(MID .+?)\s{2,}(\d)\s*$')
T = r'(\d\d:\d\d:\d\d)'
PL = re.compile(r'^(\d\d/\d\d/\d{4})\s+([\d.]+)\s+([\d.]+)\s+' + T + r'\s+([\d.]+)\s+' + T + r'\s+' + T + r'\s+' + T +
                r'\s+' + T + r'\s+([\d.]+)\s+' + T + r'\s+([\d.]+)\s+(\d+)\s+(\d+)\s+\S+\s+([\d.]+)')
TIME_LINE = re.compile(r'^(\d\d:\d\d:\d\d)\s*$')


def minutes(t):
    h, m, s = map(int, t.split(':'))
    return h * 60 + m + s / 60


def parse_events(text):
    rows = []
    for line in text.splitlines():
        m = EV.match(line)
        if m:
            ts, smh, code, desc, sysc, lvl = m.groups()
            rows.append(dict(time=pd.to_datetime(ts, dayfirst=True), smh=float(smh), code=code,
                             description=desc.strip(), system_code=sysc.strip(), level=int(lvl)))
    return pd.DataFrame(rows).sort_values('time').reset_index(drop=True)


def parse_payload(text):
    """The time of day is printed on the line after the date (sometimes after a page break)."""
    rows, pending = [], None
    for line in text.splitlines():
        s = line.strip()
        m = PL.match(s)
        if m:
            g = m.groups()
            pending = dict(date=g[0], smh=float(g[1]), payload_t=float(g[2]), empty_travel_min=minutes(g[3]),
                           empty_dist_km=float(g[4]), empty_stop_min=minutes(g[5]), load_min=minutes(g[6]),
                           load_stop_min=minutes(g[7]), loaded_travel_min=minutes(g[8]), loaded_dist_km=float(g[9]),
                           cycle_min=minutes(g[10]), total_dist_km=float(g[11]), passes=int(g[12]),
                           shift_count=int(g[13]), fuel_l=float(g[14]))
            rows.append(pending)
            continue
        t = TIME_LINE.match(s)
        if t and pending is not None and 'time' not in pending:
            pending['time'] = pd.to_datetime(pending['date'] + ' ' + t.group(1), dayfirst=True)
    df = pd.DataFrame(rows)
    df['time'] = df['time'].fillna(pd.to_datetime(df['date'], dayfirst=True))
    return df.drop(columns='date').sort_values('time').reset_index(drop=True)


if __name__ == '__main__':
    ev = parse_events(open(sys.argv[1], encoding='utf-8').read()); ev.to_csv(sys.argv[3], index=False)
    pl = parse_payload(open(sys.argv[2], encoding='utf-8').read()); pl.to_csv(sys.argv[4], index=False)
    print(len(ev), 'events;', len(pl), 'haul cycles')
