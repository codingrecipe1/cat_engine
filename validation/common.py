"""Shared functions of the validation pipeline (Section V-A).

case: firm-year x domain with >= 8 mapped items and >= 100 complete responses; 50/50 split with
default_rng(42); keying on the calibration half; girth calibration; items with an unused category
excluded; EAP on the 161-point grid with an N(0, 1) prior.
"""
import os, sys, json, glob, re, unicodedata, warnings, hashlib, collections
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO, WORK
sys.path.insert(0, REPO)
HERE = WORK
from cat_engine.calibration import calibrate_domain
from cat_engine.irt_model import ItemBank
from cat_engine.keying import flips

SEED = 42
DOM_EN = {"태도와행동": "AB", "리더십": "LD", "조직문화": "OC", "윤리": "ET", "인사제도": "HR"}
DUPLICATE = "063_CompanyA_raw_2025.xlsx"   # copy of file 060 in the source data; skipped
NFC = lambda s: unicodedata.normalize("NFC", s)
_DM = None
def _dm():
    """{file: {column: domain}}"""
    global _DM
    if _DM is None:
        _DM = {NFC(k): v for k, v in json.load(open(os.path.join(WORK, "domain_map.json"), encoding="utf-8")).items()}
    return _DM


def parse(base):
    m = re.match(r"(\d+)_(.+?)_raw_(\d{4})", base)
    return m.group(2), int(m.group(3))


def company_codes(write=False):
    """Anonymous codes C01, C02, ... by sorted company name (the mapping stays in private/)."""
    names = sorted({parse(NFC(os.path.basename(f)))[0] for f in glob.glob(os.path.join(HERE, "raw_data", "*_raw_*.xlsx"))})
    mp = {n: f"C{i+1:02d}" for i, n in enumerate(names)}
    if write: json.dump(mp, open(os.path.join(HERE, "private", "company_codes.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    return mp


def files():
    out = []
    for f in sorted(glob.glob(os.path.join(HERE, "raw_data", "*_raw_*.xlsx"))):
        b = NFC(os.path.basename(f))
        if b == DUPLICATE: continue
        if b in _dm(): out.append((b, f))
    return out


def domains_of(base, df_cols=None):
    """{domain: columns} in survey order."""
    d = {}
    for c, a in _dm()[base].items():
        if df_cols is None or c in df_cols: d.setdefault(a, []).append(c)
    return d


_cache = {}
def load(f):
    if f not in _cache:
        df = pd.read_excel(f); df.columns = [str(c) for c in df.columns]; _cache.clear(); _cache[f] = df
    return _cache[f]


def complete(df, cols):
    m = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    m = m[(m >= 1).all(1) & (m <= 5).all(1)]
    return m.astype(int)


def split(mat, seed=SEED):
    n = len(mat); perm = np.random.default_rng(seed).permutation(n)
    return mat.iloc[perm[: n // 2]].copy(), mat.iloc[perm[n // 2:]].copy()


def calibrate(train_keyed, min_sample=50):
    """Item bank of the calibrated items with finite parameters, and diagnostics."""
    p = calibrate_domain(train_keyed, min_sample=min_sample)
    a = np.array(p["discrimination"], float); b = np.array(p["thresholds"], float)
    fin = np.isfinite(a) & np.isfinite(b).all(axis=1) & (a > 0.1) & (a < 10)
    ids = [p["item_ids"][i] for i in range(len(a)) if fin[i]]
    cat_min = train_keyed.apply(lambda s: s.value_counts().reindex([1, 2, 3, 4, 5], fill_value=0).min())
    diag = dict(n_items_raw=len(a), n_kept=int(fin.sum()), n_dropped=int((~fin).sum()),
                dropped_empty_cat=int(((~fin) & (cat_min.values == 0)).sum()),
                kept_with_empty_cat=int((fin & (cat_min.values == 0)).sum()))
    return ItemBank(ids, a[fin], b[fin]), diag


def prep_case(base, f, domain, seed=SEED, nmin=100):
    """Complete responses -> split -> keying -> calibration for one case."""
    df = load(f); cols = domains_of(base, set(df.columns)).get(domain, [])
    if len(cols) < 8: return None
    mat = complete(df, cols)
    if len(mat) < nmin: return dict(skip=f"N={len(mat)}<{nmin}", n_complete=len(mat), n_items_raw=len(cols))
    tr, te = split(mat, seed)
    rev = flips(tr)
    trk, tek = tr.copy(), te.copy()
    for c in rev: trk[c] = 6 - trk[c]; tek[c] = 6 - tek[c]
    bank, diag = calibrate(trk, min_sample=min(50, len(trk)))
    if bank.n_items() < 8: return dict(skip=f"kept={bank.n_items()}<8", n_complete=len(mat), n_items_raw=len(cols))
    ids = bank.item_ids
    return dict(bank=bank, diag=diag, rev=rev, cols=cols, n_complete=len(mat),
                train_raw=tr[ids].values, test_raw=te[ids].values,
                Rtr=trk[ids].values - 1, Rte=tek[ids].values - 1,
                rev_mask=np.array([c in rev for c in ids]), test_index=te.index.values, train_index=tr.index.values)


# scoring
def logprior(bank, mu=0.0, sd=1.0):
    g = bank.theta_grid; mu = np.atleast_1d(mu)[:, None]; sd = np.atleast_1d(sd)[:, None]
    return -0.5 * ((g[None, :] - mu) / sd) ** 2


def post_stats(lp, g):
    lp = lp - lp.max(1, keepdims=True); w = np.exp(lp); w /= w.sum(1, keepdims=True)
    th = w @ g; psd = np.sqrt(np.maximum(w @ g ** 2 - th ** 2, 0)); return th, psd, w


def eap_mask(bank, R, mask, mu=0.0, sd=1.0):
    """EAP over the items where mask is True; mask is (J,) or (N, J)."""
    N, J = R.shape; mask = np.broadcast_to(mask, (N, J))
    lp = np.broadcast_to(logprior(bank, mu, sd), (N, len(bank.theta_grid))).copy()
    LP = np.log(bank.probs)  # J,G,K
    for j in range(J):
        rows = np.where(mask[:, j])[0]
        if len(rows): lp[rows] += LP[j][:, R[rows, j]].T
    return post_stats(lp, bank.theta_grid)[:2]


def simulate(bank, R, k=1, m=3, sem=0.35, B=1, L=None, mu=0.0, sd=1.0, rng=None):
    """Vectorized version of CATSession for many respondents (same rule; see tests/test_engine.py).
    L gives a fixed test length instead of the posterior-SD rule."""
    N, J = R.shape; g = bank.theta_grid; LP = np.log(bank.probs); INFO = bank.info
    rng = rng or np.random.default_rng(0)
    lp = np.broadcast_to(logprior(bank, mu, sd), (N, len(g))).copy()
    th, psd, _ = post_stats(lp, g)
    if np.ndim(mu) == 0: th = np.full(N, float(mu))
    used = np.zeros((N, J), bool); order = np.full((N, J), -1); n = np.zeros(N, int); rounds = np.zeros(N, int)
    active = np.ones(N, bool); maxn = J if L is None else min(L, J)
    while active.any():
        rows = np.where(active)[0]
        gi = np.argmin(np.abs(g[None, :] - th[rows, None]), axis=1)
        info = INFO[:, gi].T.copy()
        picked = np.zeros((len(rows), J), bool)
        nb = np.minimum(B, maxn - n[rows])
        for b in range(int(nb.max())):
            cand = np.where(used[rows] | picked, -np.inf, info)
            go = (b < nb)
            if k == 1:
                j = np.argmax(cand, axis=1)
            else:
                srt = np.argsort(-cand, axis=1, kind="stable")[:, :k]
                avail = np.isfinite(np.take_along_axis(cand, srt, 1)).sum(1)
                pick = (rng.random(len(rows)) * np.maximum(avail, 1)).astype(int)
                j = srt[np.arange(len(rows)), pick]
            ok = go & np.isfinite(cand[np.arange(len(rows)), j])
            picked[np.where(ok)[0], j[ok]] = True
            order[rows[ok], n[rows[ok]] + picked[ok].sum(1) - 1] = j[ok]
        for jj in range(J):
            rr = np.where(picked[:, jj])[0]
            if len(rr): lp[rows[rr]] += LP[jj][:, R[rows[rr], jj]].T
        used[rows] |= picked; n[rows] += picked.sum(1); rounds[rows] += 1
        th[rows], psd[rows], _ = post_stats(lp[rows], g)
        if L is None:
            stop = (n[rows] >= m) & ((psd[rows] < sem) | (n[rows] >= maxn))
        else:
            stop = n[rows] >= maxn
        stop |= picked.sum(1) == 0
        active[rows[stop]] = False
    return dict(theta=th, psd=psd, n=n, used=used, order=order, rounds=rounds)


def seed_of(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def cases():
    out = []
    for b, f in files():
        for d in domains_of(b):
            if len(domains_of(b)[d]) >= 8: out.append((b, f, d))
    return out


# item identity across files
def norm_text(t):
    """Normalized item text, used to match items across files."""
    t = re.sub(r"\(.*?\)", "", str(t))
    return re.sub(r"[\s\.\,\'\"]+", "", t)


_TEXTS = {}
def item_texts(base, f):
    """{column: normalized item text}. Coded files (Q1, Q2, ...) take the text from the item sheet."""
    if base in _TEXTS: return _TEXTS[base]
    cols = [c for cs in domains_of(base).values() for c in cs]
    out = {}
    if cols and re.fullmatch(r"Q\d+", cols[0]):
        qm = {}
        xl = pd.ExcelFile(f)
        for s in xl.sheet_names[1:]:
            d2 = pd.read_excel(f, sheet_name=s, header=None)
            if d2.shape[1] >= 3:
                qm = {str(r[0]).strip(): r[2] for _, r in d2.iterrows() if re.match(r"^Q\d+$", str(r[0]).strip()) and pd.notna(r[2])}
                break
        out = {c: norm_text(qm[c]) for c in cols if c in qm}
    else:
        out = {c: norm_text(re.sub(r"^\d+\.\s*", "", c)) for c in cols}
    _TEXTS[base] = out
    return out


def item_key(text):
    """Hash of an item text, so that outputs never contain item wording."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:10]


def matched_items(b1, f1, cols1, b2, f2, cols2):
    """Column pairs of items with identical normalized text (texts repeated within a file are skipped)."""
    t1, t2 = item_texts(b1, f1), item_texts(b2, f2)
    c1 = [c for c in cols1 if c in t1]; c2 = [c for c in cols2 if c in t2]
    n1 = collections.Counter(t1[c] for c in c1); n2 = collections.Counter(t2[c] for c in c2)
    inv = {t2[c]: c for c in c2 if n2[t2[c]] == 1}
    return [(c, inv[t1[c]]) for c in c1 if n1[t1[c]] == 1 and t1[c] in inv]


def load_nocache(f):
    df = pd.read_excel(f); df.columns = [str(c) for c in df.columns]; return df
