"""Kursdaten für das Training laden – inkrementell: vorhandene .npy-Dateien werden ergänzt, nicht neu geladen.
python download.py <datenordner>
Krypto: Binance Spot 5m (mit Käufer-Volumen) ab 2021 + 1d.  Aktien/ETFs/Rohstoffe/Indizes/Forex: Yahoo 1h (letzte 730 Tage) + 1d.
Weil Yahoo stündliche Kerzen nur 730 Tage zurück liefert, wächst die Stunden-Historie durch das Ergänzen mit jedem Lauf.
Spalten je Datei: t,o,h,l,c,v,tb (tb = aggressives Kaufvolumen, sonst NaN)."""
import io, os, sys, json, time, zipfile, datetime, urllib.request, urllib.error, concurrent.futures as cf
import numpy as np

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
UA = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'}
TODAY = datetime.datetime.now(datetime.timezone.utc).date()
STATS = {'ok': 0, 'fail': 0}

def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            if k == tries - 1: print('FAIL', url, e, flush=True); return None
        except Exception as e:
            if k == tries - 1: print('FAIL', url, e, flush=True); return None
        time.sleep(2 + 4 * k)

def load(name):
    f = os.path.join(OUT, name + '.npy')
    return np.load(f) if os.path.exists(f) else None

def save(name, rows, old=None):
    """rows: Liste von 7-Tupeln. Neue Werte überschreiben alte mit gleicher Zeit."""
    d = {}
    if old is not None:
        for r in old: d[float(r[0])] = tuple(float(x) for x in r)
    for r in rows:
        r = tuple(float(x) if x is not None else np.nan for x in r)
        if len(r) == 6: r = r + (np.nan,)
        d[r[0]] = r
    if not d: print('leer', name, flush=True); STATS['fail'] += 1; return
    a = np.array([d[k] for k in sorted(d)], dtype=np.float64)
    np.save(os.path.join(OUT, name + '.npy'), a); STATS['ok'] += 1
    print(f'{name}: {len(a):,} (+{len(a) - (0 if old is None else len(old)):,})', flush=True)

def parse7(raw):
    rows = []
    for line in raw.decode().splitlines():
        p = line.split(',')
        if not p[0][:1].isdigit(): continue
        t = int(p[0])
        if t > 10**14: t //= 1000
        if t > 10**11: t //= 1000
        rows.append((t, float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5]), float(p[9])))
    return rows

def zipget(url):
    b = get(url)
    if not b: return None
    z = zipfile.ZipFile(io.BytesIO(b)); return parse7(z.read(z.namelist()[0]))

COINS = ['BTC', 'ETH', 'SOL', 'BNB', 'XRP', 'DOGE', 'ADA', 'AVAX', 'LINK', 'LTC', 'TRX', 'DOT',
         'BCH', 'ETC', 'ATOM', 'NEAR', 'UNI', 'AAVE', 'FIL', 'APT', 'ARB', 'OP', 'INJ', 'SUI']

def crypto(coin):
    old = load(f'crypto_{coin}_5m')
    start = datetime.date(2021, 1, 1)
    if old is not None and len(old): start = datetime.datetime.fromtimestamp(old[-1, 0], datetime.timezone.utc).date().replace(day=1)
    rows, m = [], start
    base = f'https://data.binance.vision/data/spot'
    while m <= TODAY:
        nxt = (m.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)
        r = zipget(f'{base}/monthly/klines/{coin}USDT/5m/{coin}USDT-5m-{m:%Y-%m}.zip') if nxt <= TODAY else None
        if r is None:          # Monat noch nicht als Monatsdatei da -> Tagesdateien
            d = m
            while d < min(nxt, TODAY):
                rr = zipget(f'{base}/daily/klines/{coin}USDT/5m/{coin}USDT-5m-{d:%Y-%m-%d}.zip')
                if rr: rows += rr
                d += datetime.timedelta(days=1)
        else: rows += r
        m = nxt
    save(f'crypto_{coin}_5m', rows, old)
    old1 = load(f'crypto_{coin}_1d'); r1 = []
    st = int(old1[-1, 0] * 1000) - 5 * 86400000 if old1 is not None and len(old1) else 1500000000000
    while True:
        b = get(f'https://data-api.binance.vision/api/v3/klines?symbol={coin}USDT&interval=1d&limit=1000&startTime={st}')
        d = json.loads(b) if b else []
        if not d: break
        r1 += [(k[0] // 1000, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[9])) for k in d]
        st = d[-1][0] + 1
        if len(d) < 1000: break
    # letzte (noch laufende) Tageskerze weglassen
    now = time.time(); r1 = [r for r in r1 if r[0] + 86400 <= now]
    save(f'crypto_{coin}_1d', r1, old1)

TRAD = [('stock', s) for s in ['AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL', 'META', 'TSLA', 'AVGO', 'NFLX', 'AMD', 'ADBE', 'CSCO', 'INTC', 'QCOM', 'AMAT',
         'MU', 'LRCX', 'ASML', 'PANW', 'CRWD', 'PYPL', 'PLTR', 'COIN', 'MSTR', 'ARM', 'SMCI', 'HOOD', 'APP', 'ORCL', 'TSM', 'JPM', 'V', 'WMT',
         'XOM', 'LLY', 'UNH', 'BAC', 'DIS', 'UBER', 'COST', 'BABA', 'NVO', 'CRM', 'IBM', 'GS', 'KO', 'MCD', 'NKE', 'PFE', 'SHOP',
         'QQQ', 'SPY', 'IWM', 'SMH', 'XLE', 'TQQQ', 'GLD', 'SLV', 'GDX', 'EWJ', 'EWY', 'EWZ', 'FEZ']] + \
       [('cmd', s) for s in ['GC=F', 'SI=F', 'PL=F', 'PA=F', 'HG=F', 'CL=F', 'BZ=F', 'NG=F', '^GSPC', '^NDX', '^GDAXI', '^N225', '^HSI']] + \
       [('fx', s) for s in ['EURUSD=X', 'GBPUSD=X', 'USDJPY=X', 'USDCHF=X', 'AUDUSD=X', 'USDCAD=X', 'EURGBP=X', 'EURJPY=X', 'EURCHF=X', 'AUDJPY=X', 'NZDUSD=X', 'USDBRL=X']]

def yahoo(sym, q):
    for host in ('query1', 'query2'):
        b = get(f'https://{host}.finance.yahoo.com/v8/finance/chart/{urllib.request.quote(sym)}?{q}&includePrePost=false')
        if not b: continue
        try:
            r = json.loads(b)['chart']['result'][0]; ts, qq = r['timestamp'], r['indicators']['quote'][0]
        except Exception as e:
            print('yahoo parse', sym, q, e, flush=True); continue
        out = []
        for i, t in enumerate(ts):
            o, h, l, c, v = qq['open'][i], qq['high'][i], qq['low'][i], qq['close'][i], qq['volume'][i]
            if None in (o, h, l, c) or c <= 0: continue
            out.append((t, o, h, l, c, v or 0))
        return out
    return []

def trad(job):
    cls, sym = job
    n = sym.replace('^', 'IDX_').replace('=F', '_F').replace('=X', '')
    now = time.time()
    old = load(f'{cls}_{n}_1h')
    rng = 'range=730d' if old is None else f'period1={int(max(old[-1, 0] - 10 * 86400, now - 729 * 86400))}&period2={int(now)}'
    r = [x for x in yahoo(sym, 'interval=1h&' + rng) if x[0] + 3600 <= now]
    save(f'{cls}_{n}_1h', r, old)
    old = load(f'{cls}_{n}_1d')
    p1 = 0 if old is None else int(old[-1, 0] - 20 * 86400)
    r = [x for x in yahoo(sym, f'interval=1d&period1={p1}&period2={int(now)}') if x[0] + 86400 <= now]
    save(f'{cls}_{n}_1d', r, old)

if __name__ == '__main__':
    t0 = time.time()
    jobs = [(crypto, c) for c in COINS] + [(trad, j) for j in TRAD]
    with cf.ThreadPoolExecutor(int(os.environ.get('THREADS', 12))) as ex: list(ex.map(lambda j: j[0](j[1]), jobs))
    print(f'FERTIG in {(time.time() - t0) / 60:.1f} min: {STATS}', flush=True)
