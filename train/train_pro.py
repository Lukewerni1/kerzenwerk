"""Profi-KI: Walk-Forward-Training mit mehreren Exit-Taktiken, ehrlicher Test je Halbjahr, Endmodell für die Website.
python train_pro.py <datenordner> <ausgabeordner> <pro.js>

Umgebung:
  CHAMP=<pfad>   aktuelles Website-Modell: wird auf den Kursen NACH seinem Datenende getestet (echter Vorwärtstest)
  HIST=<pfad>    bisheriger Lern-Verlauf (models/lernen.json), wird ergänzt und nach <ausgabeordner>/lernen.json geschrieben
  CACHE=<pfad>   Ordner für den Datensatz-Zwischenspeicher (Standard: neben dem Datenordner)

Ablauf (jeder Lauf gleich, damit das Nachtraining automatisch laufen kann):
  1. Datensatz: Merkmale + Trade-Ergebnis jeder Exit-Taktik (pbe / trail / run) für Long und Short, mit DERSELBEN pro.js wie die Website.
  2. Walk-Forward: für jedes Halbjahr ab 2022 nur mit Daten davor trainieren, dann das Halbjahr handeln.
  3. Auswahl (Taktik je Häufigkeit, freigeschaltete Markt-Gruppen) NUR mit den älteren Halbjahren. Die zwei neuesten Halbjahre
     werden nicht zur Auswahl benutzt und zeigen ehrlich, wie gut die Auswahl auf Neuem ist.
  4. Endmodell mit allen Daten. Freigabe-Prüfung (gate.json): neues Modell nur übernehmen, wenn es die Mindestregeln erfüllt."""
import os, sys, json, time, struct, subprocess, datetime, hashlib
import numpy as np, lightgbm as lgb

DATA, OUT, PRO = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
t00 = time.time()
def log(*a): print(f'[{(time.time()-t00)/60:6.1f} min]', *a, flush=True)
def day(t): return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime('%d.%m.%Y')

# ---------- Datensatz (Zwischenspeicher, neu gebaut sobald sich Daten oder pro.js ändern) ----------
files = sorted(f for f in os.listdir(DATA) if f.endswith('.npy'))
sig = hashlib.md5((open(PRO, 'rb').read() + open(os.path.join(os.path.dirname(os.path.abspath(PRO)), 'features.js'), 'rb').read() +
                   open(os.path.join(here, 'build_pro.js'), 'rb').read() +
                   json.dumps([(f, os.path.getsize(os.path.join(DATA, f))) for f in files]).encode())).hexdigest()
CACHE = os.environ.get('CACHE') or os.path.join(os.path.dirname(os.path.abspath(DATA)), 'cache_pro')
mp = os.path.join(CACHE, 'meta.json')
if os.path.exists(mp) and json.load(open(mp, encoding='utf8')).get('sig') == sig:
    X = np.ascontiguousarray(np.load(os.path.join(CACHE, 'X.npy'))); Mt = np.load(os.path.join(CACHE, 'M.npy'))
    meta = json.load(open(mp, encoding='utf8')); log('Datensatz aus Zwischenspeicher')
else:
    proc = subprocess.Popen(['node', '--max-old-space-size=8000', os.path.join(here, 'build_pro.js'), DATA, PRO], stdout=subprocess.PIPE, bufsize=1 << 24)
    def rd(n):
        b = bytearray()
        while len(b) < n:
            c = proc.stdout.read(n - len(b))
            if not c: raise EOFError
            b += c
        return bytes(b)
    Xs, Ms = [], []
    while True:
        mc, n, f = struct.unpack('<3i', rd(12))
        if mc == 99: meta = json.loads(rd(n)); break
        Xs.append(np.frombuffer(rd(n * f * 4), dtype=np.float32).reshape(n, f))
        Ms.append(np.frombuffer(rd(n * mc * 8), dtype=np.float64).reshape(n, mc))
    if proc.wait() != 0: raise SystemExit('build_pro.js fehlgeschlagen')
    X = np.concatenate(Xs); del Xs
    Mt = np.concatenate(Ms); del Ms
    meta['sig'] = sig
    os.makedirs(CACHE, exist_ok=True); np.save(os.path.join(CACHE, 'X.npy'), X); np.save(os.path.join(CACHE, 'M.npy'), Mt)
    json.dump(meta, open(mp, 'w', encoding='utf8'))
MODES = meta['MODES']; NM = len(MODES)
SID, TFI, TT, CLS = (Mt[:, k] for k in range(4))
RR = np.stack([np.stack([Mt[:, 4 + 4 * k], Mt[:, 5 + 4 * k]]) for k in range(NM)])      # [Taktik, Seite(0=long,1=short), Zeile]
DD = np.stack([np.stack([Mt[:, 6 + 4 * k], Mt[:, 7 + 4 * k]]) for k in range(NM)])
CC = Mt[:, 4 + 4 * NM]
TFS = meta['TFS']; series = meta['series']; F = meta['F']
MKT = np.array([hash(series[int(s)]['cls'] + series[int(s)]['name']) % (1 << 30) for s in range(len(series))])[SID.astype(int)]
DATA_END = float(TT.max())
log(f'Datensatz: {len(X):,} Zeilen x {F} Merkmale, Taktiken {MODES}, Daten bis {day(DATA_END)}')
CLSN = ['crypto', 'stock', 'cmd', 'fx']
gkey = (CLS * 10 + TFI).astype(np.int16)
def gname(g): return f'{CLSN[g // 10]}|{["5m","15m","1h","4h","1d"][g % 10]}'
END = TT + DD.max(axis=(0, 1))
Y = np.clip(RR, -2, 4).astype(np.float32)
cnt = np.bincount(gkey, minlength=40).astype(float)
W = (np.sqrt(cnt.sum() / np.maximum(cnt, 1)))[gkey].astype(np.float32)

PARAMS = dict(objective='huber', alpha=1.5, learning_rate=0.05, num_leaves=31, min_data_in_leaf=3000, feature_fraction=0.7,
              bagging_fraction=0.5, bagging_freq=1, lambda_l2=20.0, max_bin=127, num_threads=os.cpu_count() or 4, verbose=-1, seed=11)
PARAMS.update(json.loads(os.environ.get('PARAMS', '{}')))
ROUNDS = int(os.environ.get('ROUNDS', 700))
LEVELS = {'selten': 0.015, 'mittel': 0.05, 'oft': 0.12}
FLOOR = {'selten': 0.15, 'mittel': 0.05, 'oft': 0.0}
VARIANTS = MODES + ['auto']          # feste Taktik oder „KI wählt je Trade“
MAXPOS, MAXCRYPTO = 6, 3

def ts(y, m): return datetime.datetime(y, m, 1, tzinfo=datetime.timezone.utc).timestamp()
FOLDS, y, m = [], 2022, 1
while ts(y, m) < DATA_END - 20 * 86400:
    a = ts(y, m); y, m = (y, 7) if m == 1 else (y + 1, 1); FOLDS.append((a, min(ts(y, m), DATA_END + 1)))

# Testmodell mit Stichtag: SELECT=<modell.json> übernimmt Taktik-/Marktauswahl (die nur aus älteren Halbjahren stammt),
# CUTOFF=<unix-zeit> = Endmodell nur mit Kursen davor -> danach im Browser auf wirklich ungesehenen Kursen testen.
SEL = os.environ.get('SELECT'); CUT = float(os.environ.get('CUTOFF', 0)) or None
if SEL: FOLDS = []
SIDES = ('long', 'short')
def fit(tr, va):
    """6 Modelle (Taktik x Seite). Der Datensatz wird nur einmal gebaut, danach nur die Zielwerte getauscht."""
    dtr = lgb.Dataset(X[tr], Y[0, 0, tr], weight=W[tr], free_raw_data=True, params=dict(PARAMS)).construct()
    dva = lgb.Dataset(X[va], Y[0, 0, va], weight=W[va], reference=dtr).construct()
    out = {}
    for k, md in enumerate(MODES):
        for s, side in enumerate(SIDES):
            dtr.set_label(Y[k, s, tr]); dva.set_label(Y[k, s, va])
            b = lgb.train(PARAMS, dtr, ROUNDS, valid_sets=[dva], callbacks=[lgb.early_stopping(60, verbose=False)])
            out[(md, side)] = (b, b.best_iteration or ROUNDS)
    del dtr, dva
    return out

def predict_all(md, rows):
    return np.stack([np.stack([md[(m, s)][0].predict(X[rows], num_iteration=md[(m, s)][1]) for s in SIDES]) for m in MODES])   # [Taktik, Seite, n]

def choose(P, variant):
    """-> q (erwartetes R), Seite (+1/-1), Taktik-Index je Zeile"""
    if variant == 'auto':
        flat = P.reshape(NM * 2, -1); k = flat.argmax(0); q = flat[k, np.arange(flat.shape[1])]
        return q, np.where(k % 2 == 0, 1, -1), k // 2
    k = MODES.index(variant); pl, ps = P[k, 0], P[k, 1]
    return np.maximum(pl, ps), np.where(pl >= ps, 1, -1), np.full(len(pl), k)

def thresholds(q, g):
    th = {}
    for lv, cov in LEVELS.items():
        th[lv] = {}
        glob = max(FLOOR[lv], float(np.quantile(q, 1 - cov))) if len(q) else 0.3
        for k in np.unique(g):
            m = g == k
            th[lv][gname(int(k))] = max(FLOOR[lv], float(np.quantile(q[m], 1 - cov))) if m.sum() >= 300 else glob
        th[lv]['*'] = glob
    return th

EMPTY = dict(ret=0.0, dd=0.0, trades=0, win=0.0, avgR=0.0, why={})
def portfolio(rows, q, side, mode, th, lv, enabled=None, risk=0.01):
    if not len(rows): return dict(EMPTY)
    thr = np.array([th[lv].get(gname(int(k)), th[lv]['*']) if (enabled is None or enabled[lv].get(gname(int(k)), False)) else 99.0 for k in gkey[rows]])
    sel = q >= thr; r = rows[sel]; sd = side[sel]; mo = mode[sel]
    if not len(r): return dict(EMPTY)
    o = np.argsort(TT[r], kind='stable'); r, sd, mo = r[o], sd[o], mo[o]
    eq, peak, dd = 1.0, 1.0, 0.0; busy = {}; openp = []; Rs = []; why = {}
    for i, s_, k in zip(r, sd, mo):
        t = TT[i]; still = []
        for (e, pnl, cr) in openp:
            if e <= t: eq += pnl; peak = max(peak, eq); dd = max(dd, 1 - eq / peak)
            else: still.append((e, pnl, cr))
        openp = still
        mk = int(MKT[i]); cr = CLS[i] == 0
        if busy.get(mk, -1) > t or len(openp) >= MAXPOS: continue
        if cr and sum(1 for x in openp if x[2]) >= MAXCRYPTO: continue
        si = 0 if s_ > 0 else 1; R = RR[k, si, i]; end = t + DD[k, si, i]
        rk = risk * (0.5 if eq < peak * 0.9 else 1.0)
        busy[mk] = end; openp.append((end, eq * rk * R, cr)); Rs.append(R); why[MODES[k]] = why.get(MODES[k], 0) + 1
    for (e, pnl, cr) in sorted(openp): eq += pnl; peak = max(peak, eq); dd = max(dd, 1 - eq / peak)
    Rs = np.array(Rs)
    return dict(ret=float(eq - 1), dd=float(dd), trades=int(len(Rs)), win=float((Rs > 0).mean()), avgR=float(Rs.mean()), why=why)

def buyhold(rows):
    out = []
    for s in np.unique(SID[rows]):
        m = rows[SID[rows] == s]
        if len(m) < 2: continue
        o = m[np.argsort(TT[m])]; out.append(CC[o[-1]] / CC[o[0]] - 1)
    return float(np.mean(out)) if out else 0.0

def evalsets(rows):
    sets = {}
    for k in np.unique(gkey[rows]): sets[gname(int(k))] = rows[gkey[rows] == k]
    sets['alle'] = rows
    return sets

# ---------- Walk-Forward ----------
folds = []
for a, b in FOLDS:
    lab = f'{datetime.datetime.fromtimestamp(a, datetime.timezone.utc):%Y-%m}'
    trm = END < a - 86400
    va = np.where(trm & (TT >= a - 120 * 86400))[0]; tr = np.where(trm & (TT < a - 123 * 86400))[0]
    te = np.where((TT >= a) & (TT < b))[0]
    if len(tr) < 50000 or len(te) < 1000 or len(va) < 5000: log('überspringe', lab); continue
    md = fit(tr, va)
    Pva, Pte = predict_all(md, va), predict_all(md, te)
    f = dict(a=a, b=b, lab=lab, te=te, var={})
    for v in VARIANTS:
        qv, _, _ = choose(Pva, v); q, sd, mo = choose(Pte, v)
        f['var'][v] = dict(q=q, side=sd, mode=mo, th=thresholds(qv, gkey[va]))
    folds.append(f)
    log(f'Halbjahr {lab}: Training {len(tr):,}, Test {len(te):,}, Bäume ' + ' '.join(f'{m}:{md[(m,"long")][1]}/{md[(m,"short")][1]}' for m in MODES))
    del md
for k, f in enumerate(folds): f['recent'] = k >= len(folds) - 2

def run_eval(v, enabled):
    res = []
    for f in folds:
        d = f['var'][v]; pos = np.full(len(X), -1, np.int64); pos[f['te']] = np.arange(len(f['te'])); out = {}
        for name, rows in evalsets(f['te']).items():
            if len(rows) < 200: continue
            ii = pos[rows]
            out[name] = {lv: portfolio(rows, d['q'][ii], d['side'][ii], d['mode'][ii], d['th'], lv, enabled) for lv in LEVELS}
            out[name]['bh'] = buyhold(rows)
        res.append(dict(a=f['a'], b=f['b'], lab=f['lab'], recent=f['recent'], sets=out))
    return res

def summarize(res, recent):
    sm = {}
    for n in sorted({n for r in res for n in r['sets']}):
        for lv in LEVELS:
            x = [r['sets'][n][lv] for r in res if n in r['sets'] and r['recent'] == recent]
            if not x: continue
            rets = [v['ret'] for v in x]; dds = [v['dd'] for v in x]
            sm.setdefault(n, {})[lv] = dict(median=float(np.median(rets)), mean=float(np.mean(rets)), pos=int(sum(v > 0 for v in rets)), n=len(rets), maxdd=float(max(dds)),
                                           trades=int(sum(v['trades'] for v in x)), goal=bool(np.median(rets) >= .10 and max(dds) < .15 and sum(v > 0 for v in rets) >= len(rets) * 2 / 3))
    return sm

R = {}
for v in VARIANTS:
    raw = run_eval(v, None); dev_raw = summarize(raw, False)
    en = {lv: {} for lv in LEVELS}
    for n, d in dev_raw.items():
        if n == 'alle': continue
        for lv, s in d.items(): en[lv][n] = s['median'] > 0 and s['mean'] > 0
    filt = run_eval(v, en)
    R[v] = dict(raw=raw, enabled=en, filt=filt, dev=summarize(filt, False), recent=summarize(filt, True))

# Taktik je Häufigkeit: bester Median der älteren Halbjahre (bei Gleichstand der Mittelwert) – die neuesten Halbjahre zählen NICHT
best = {}
for lv in LEVELS:
    sc = {v: (R[v]['dev'].get('alle', {}).get(lv, {}).get('median', -9), R[v]['dev'].get('alle', {}).get(lv, {}).get('mean', -9)) for v in VARIANTS}
    best[lv] = max(VARIANTS, key=lambda v: sc[v])

if SEL:
    sel = json.load(open(SEL, encoding='utf8')); best = sel['best']
    for v in VARIANTS: R[v].update(enabled=sel['enabled'][v], dev=sel['dev'][v], recent=sel['recent'][v], filt=[])
    log(f'Auswahl übernommen aus {SEL}: {best}')
def pct(x): return f'{x*100:+6.1f}%'
log('VERGLEICH DER EXIT-TAKTIKEN (nur freigeschaltete Gruppen, Portfolio „alle Märkte“):')
for lv in LEVELS:
    for v in VARIANTS:
        d, rc = R[v]['dev'].get('alle', {}).get(lv), R[v]['recent'].get('alle', {}).get(lv)
        if not d: continue
        log(f'  {lv:7s} {v:6s} ältere Halbjahre: Median {pct(d["median"])} Mittel {pct(d["mean"])} {d["pos"]}/{d["n"]} im Plus, DD {d["maxdd"]*100:4.1f}%, {d["trades"]} Trades'
            + (f'  | neueste 2: Mittel {pct(rc["mean"])} DD {rc["maxdd"]*100:4.1f}% {rc["trades"]} Trades' if rc else '') + ('   <- gewählt' if best[lv] == v else ''))
for lv in LEVELS:
    v = best[lv]; log(f'Halbjahre {lv} ({v}):')
    for r in R[v]['filt']:
        s = r['sets'].get('alle')
        if s: log(f'  {r["lab"]}{" (neu)" if r["recent"] else "      "} {pct(s[lv]["ret"])} DD {s[lv]["dd"]*100:4.1f}% {s[lv]["trades"]:4d} Trades {s[lv]["why"]}  Halten {pct(s["bh"])}')

# ---------- Vorwärtstest des bisherigen Website-Modells (Kurse nach seinem Datenende = wirklich ungesehen) ----------
def tpredict(mdl, Xs):
    out = np.full(len(Xs), mdl.get('init', 0.0))
    for t in mdl['trees']:
        f_, th_, l_, r_, v_ = np.array(t['f']), np.array(t['th'], dtype=np.float32), np.array(t['l']), np.array(t['r']), np.array(t['v'])
        nd = np.zeros(len(Xs), np.int64); act = np.arange(len(Xs))
        while len(act):
            n_ = nd[act]; nd[act] = np.where(Xs[act, f_[n_]] <= th_[n_], l_[n_], r_[n_]); act = act[nd[act] >= 0]
        out += v_[~nd]
    return out
fwd = None
CH = os.environ.get('CHAMP')
if CH and os.path.exists(CH):
    ch = json.load(open(CH, encoding='utf8'))
    cend = ch.get('dataEnd') or (ch['trainEnd'] + 153 * 86400)
    rows = np.where(TT > cend)[0]
    if len(rows) >= 200:
        if ch.get('v', 3) >= 4:
            P = np.stack([np.stack([tpredict(ch['models'][m][s], X[rows]) for s in SIDES]) for m in ch['modes']])
            lv = 'selten'; v = ch['best'][lv]
            # Taktik-Index auf die Reihenfolge dieses Laufs abbilden
            q, sd, mo = choose(P, v) if ch['modes'] == MODES else (None, None, None)
            th, en = ch['th'][v], ch['enabled'][v]
        else:
            pl, ps = tpredict(ch['long'], X[rows]), tpredict(ch['short'], X[rows])
            q, sd, mo, lv = np.maximum(pl, ps), np.where(pl >= ps, 1, -1), np.full(len(rows), MODES.index('pbe')), 'selten'
            th, en = ch['th'], {k: {g: True for g in ch['th'][k]} for k in ch['th']}
        if q is not None:
            pr = portfolio(rows, q, sd, mo, th, lv, en)
            fwd = dict(model=ch.get('at'), from_=cend, to=DATA_END, level=lv, **{k: pr[k] for k in ('ret', 'dd', 'trades', 'win', 'avgR')}, bh=buyhold(rows))
            log(f'Vorwärtstest bisheriges Modell ({day(cend)} – {day(DATA_END)}, Selten): {pct(pr["ret"])}, {pr["trades"]} Trades, Halten {pct(fwd["bh"])}')
    else: log(f'Vorwärtstest bisheriges Modell: noch zu wenig neue Kerzen seit {day(cend)}')

# ---------- Endmodell: alle Daten ----------
DE = CUT or DATA_END
trm = END < DE
va = np.where(trm & (TT >= DE - 150 * 86400))[0]; tr = np.where(trm & (TT < DE - 153 * 86400))[0]
log(f'Endmodell: Training {len(tr):,}, Validierung {len(va):,}')
md = fit(tr, va)
Pva = predict_all(md, va)
TH, EN = {}, {}
for v in VARIANTS:
    qv, _, _ = choose(Pva, v); th = thresholds(qv, gkey[va])
    for lv in LEVELS:
        for k in list(th[lv]):
            if k != '*' and not R[v]['enabled'][lv].get(k, False): th[lv][k] = 99.0
        th[lv]['*'] = 99.0
    TH[v] = th; EN[v] = R[v]['enabled']

def f32floor(x):
    t = np.float32(x)
    if float(t) > x: t = np.nextafter(t, np.float32(-np.inf), dtype=np.float32)
    return float(np.format_float_scientific(t, unique=True))
def export(b, it):
    d = b.dump_model(num_iteration=it); trees, init = [], 0.0
    for t in d['tree_info']:
        root = t['tree_structure']
        if 'leaf_value' in root: init += root['leaf_value']; continue
        f_, th_, l_, r_, nv_, v_ = [], [], [], [], [], []
        def walk(nd):
            if 'leaf_index' in nd:
                li = nd['leaf_index']
                while len(v_) <= li: v_.append(0.0)
                v_[li] = round(nd['leaf_value'], 6); return ~li
            i = nd['split_index']
            while len(f_) <= i: f_.append(0); th_.append(0.0); l_.append(0); r_.append(0); nv_.append(0.0)
            assert nd['decision_type'] == '<='
            f_[i] = nd['split_feature']; th_[i] = f32floor(nd['threshold']); nv_[i] = float('%.4g' % nd['internal_value'])
            l_[i] = walk(nd['left_child']); r_[i] = walk(nd['right_child']); return i
        assert walk(root) == 0
        trees.append(dict(f=f_, th=th_, l=l_, r=r_, v=v_, nv=nv_))
    return dict(F=F, init=init, trees=trees)
def slim(res): return [dict(from_=r['a'], to=r['b'], recent=r['recent'], sets=r['sets']) for r in res]
seen = {}
for g in np.unique(gkey[tr]):
    m = tr[gkey[tr] == g]; seen[gname(int(g))] = [float(TT[m].min()), float(TT[m].max())]
imp = np.zeros(F)
for b, it in md.values(): imp += b.feature_importance('gain', iteration=it)
imp = imp / max(imp.sum(), 1)
compare = {v: dict(dev=R[v]['dev'].get('alle', {}), recent=R[v]['recent'].get('alle', {})) for v in VARIANTS}
model = dict(v=4, F=F, names=meta['names'], M=meta['M'], TMAX=meta['TMAX'], modes=MODES,
             models={m: {s: export(md[(m, s)][0], md[(m, s)][1]) for s in SIDES} for m in MODES},
             best=best, th=TH, enabled=EN, compare=compare,
             wf={v: slim(R[v]['filt']) for v in VARIANTS}, dev={v: R[v]['dev'] for v in VARIANTS}, recent={v: R[v]['recent'] for v in VARIANTS},
             imp=imp.tolist(), seen=seen, trainEnd=float(TT[tr].max()), dataEnd=DE, cut=bool(CUT), rows=int(len(tr)),
             markets={c: len({s['name'] for s in series if s['cls'] == c}) for c in CLSN}, at=int(time.time()))
txt = json.dumps(model, separators=(',', ':')).replace('"from_"', '"from"')
open(os.path.join(OUT, 'pro_model.json'), 'w').write(txt)
k = va[:3000]
predict_all(md, k).astype(np.float64).tofile(os.path.join(OUT, 'chk_P.f64')); X[k].astype(np.float32).tofile(os.path.join(OUT, 'chk_X.f32'))
log(f'gespeichert: {os.path.getsize(os.path.join(OUT, "pro_model.json"))/1e6:.1f} MB')

# ---------- Freigabe + Lern-Verlauf ----------
d = R[best['selten']]['dev'].get('alle', {}).get('selten', {}); rc = R[best['selten']]['recent'].get('alle', {}).get('selten', {})
ok = d.get('median', -1) > 0 and d.get('mean', -1) > 0 and rc.get('mean', -1) > -0.05
why = 'ok' if ok else f'Mindestregel verfehlt (ältere Halbjahre Median {pct(d.get("median",0))}, neueste Mittel {pct(rc.get("mean",0))})'
json.dump(dict(ok=ok, why=why), open(os.path.join(OUT, 'gate.json'), 'w'))
hist = []
HP = os.environ.get('HIST')
if HP and os.path.exists(HP): hist = json.load(open(HP, encoding='utf8')).get('runs', [])
run = dict(at=int(time.time()), dataEnd=DATA_END, rows=int(len(tr)), best=best, deployed=ok, why=why,
           dev={lv: R[best[lv]]['dev'].get('alle', {}).get(lv) for lv in LEVELS}, recent={lv: R[best[lv]]['recent'].get('alle', {}).get(lv) for lv in LEVELS},
           recentFrom=folds[-2]['a'] if len(folds) >= 2 else None, fwd=fwd)
hist.append(run); hist = hist[-200:]
open(os.path.join(OUT, 'lernen.json'), 'w', encoding='utf8').write(json.dumps(dict(runs=hist), separators=(',', ':')).replace('"from_"', '"from"'))
log(f'Freigabe: {why}')
