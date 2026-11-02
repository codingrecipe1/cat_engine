"""DIF across organizations (Appendix B, Table 24): ordinal logistic regression (Zumbo, 1999) with the
Jodoin-Gierl effect-size classes and two-stage purification. Items are matched by text and stored as hashes.

python3 dif_between_orgs.py [seconds]; python3 dif_between_orgs.py summarize
"""
import os, sys, json, time, pickle, collections, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
warnings.filterwarnings("ignore")
import common as C
from cat_engine.keying import flips

MIN_FIRMYEARS_PER_ITEM = 10
MIN_COMMON_ITEMS = 8
MIN_N = 150
NEGLIGIBLE, MODERATE = 0.035, 0.070
OUT = os.path.join(C.HERE, "results", "dif_orgs.jsonl")
SUMMARY = os.path.join(C.HERE, "results", "appendixB_dif.json")
CACHE = os.path.join(C.HERE, "private", "dif_orgs_groups.pkl")


def nagelkerke(ll_model, ll_null, n):
    cox = 1.0 - np.exp(2.0 * (ll_null - ll_model) / n)
    denom = 1.0 - np.exp(2.0 * ll_null / n)
    return float(cox / denom) if denom > 0 else np.nan


def fit_ll(y, X):
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    try:
        if X is None:      # thresholds only
            cnt = np.bincount(y, minlength=y.max() + 1); pr = cnt / cnt.sum()
            return float((cnt[cnt > 0] * np.log(pr[pr > 0])).sum())
        return float(OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=0, maxiter=200).llf)
    except Exception:
        return np.nan


def dif_one_item(y, total, grp):
    """(dR2 total, dR2 uniform, dR2 non-uniform, p) for one item."""
    from scipy.stats import chi2
    n = len(y)
    if len(np.unique(y)) < 2: return None
    ll_null = fit_ll(y, None); ll0 = fit_ll(y, total.reshape(-1, 1))
    ll1 = fit_ll(y, np.column_stack([total, grp])); ll2 = fit_ll(y, np.column_stack([total, grp, total * grp]))
    if not all(np.isfinite([ll_null, ll0, ll1, ll2])): return None
    r0, r1, r2 = nagelkerke(ll0, ll_null, n), nagelkerke(ll1, ll_null, n), nagelkerke(ll2, ll_null, n)
    p = float(chi2.sf(max(2.0 * (ll2 - ll0), 0.0), 2))
    return (r2 - r0, r1 - r0, r2 - r1, p)


def classify(d):
    return "large" if d >= MODERATE else ("moderate" if d >= NEGLIGIBLE else "negligible")


def build_groups():
    """Keyed responses per domain and firm-year, and the reference firm-year of each domain."""
    if os.path.exists(CACHE): return pickle.load(open(CACHE, "rb"))
    fl = C.files()
    texts = {b: C.item_texts(b, f) for b, f in fl}
    dom_items = collections.defaultdict(lambda: collections.defaultdict(set))
    for b, f in fl:
        for d, cols in C.domains_of(b).items():
            for c in cols:
                if c in texts[b]: dom_items[d][texts[b][c]].add(b[:3])
    groups = {}
    for d in dom_items:
        common = {t for t, fs in dom_items[d].items() if len(fs) >= MIN_FIRMYEARS_PER_ITEM}
        if len(common) < MIN_COMMON_ITEMS: continue
        byfy = {}
        for b, f in fl:
            cols = {texts[b][c]: c for c in C.domains_of(b).get(d, []) if c in texts[b] and texts[b][c] in common}
            if len(cols) < MIN_COMMON_ITEMS: continue
            df = C.load(f)
            use = {t: c for t, c in cols.items() if c in df.columns}
            if len(use) < MIN_COMMON_ITEMS: continue
            mat = C.complete(df, list(use.values())); mat.columns = [C.item_key(t) for t in use]
            if len(mat) >= MIN_N: byfy[b[:3]] = mat
        if len(byfy) < 2: continue
        pool = pd.concat(list(byfy.values()), axis=0, ignore_index=True)
        rev = set(flips(pool.fillna(pool.mean())))
        for fy in byfy:
            for c in rev:
                if c in byfy[fy].columns: byfy[fy][c] = 6 - byfy[fy][c]
        ref = max(byfy, key=lambda x: len(byfy[x]))
        groups[d] = dict(ref=ref, data=byfy)
    pickle.dump(groups, open(CACHE, "wb"))
    return groups


def compare(arg):
    d, ref, foc, Rdf, Fdf = arg
    common = sorted(set(Rdf.columns) & set(Fdf.columns))
    if len(common) < MIN_COMMON_ITEMS: return []
    Y = np.vstack([Rdf[common].values, Fdf[common].values]); grp = np.r_[np.zeros(len(Rdf)), np.ones(len(Fdf))]
    flagged, res = set(), {}
    for stage in (1, 2):
        keep = [i for i in range(len(common)) if i not in flagged]; res = {}
        for i in range(len(common)):
            m = [j for j in keep if j != i]
            if len(m) < 4: continue
            tot = Y[:, m].sum(1).astype(float); tot = (tot - tot.mean()) / (tot.std() + 1e-9)
            r = dif_one_item(Y[:, i] - 1, tot, grp)
            if r: res[i] = r
        if stage == 1: flagged = {i for i, v in res.items() if v[0] >= NEGLIGIBLE}
    return [dict(domain=C.DOM_EN[d], ref=ref, focal=foc, item=common[i], n_ref=len(Rdf), n_foc=len(Fdf),
                 dR2_total=round(v[0], 4), dR2_uniform=round(v[1], 4), dR2_nonuniform=round(v[2], 4), p=round(v[3], 6),
                 **{"class": classify(v[0])}) for i, v in res.items()]


def run(budget):
    groups = build_groups()
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            x = json.loads(l); done.add((x["domain"], x["focal"]))
    jobs = [(d, g["ref"], fy, g["data"][g["ref"]], g["data"][fy]) for d, g in sorted(groups.items())
            for fy in sorted(g["data"]) if fy != g["ref"] and (C.DOM_EN[d], fy) not in done]
    t = time.time(); n = 0
    with Pool(4) as pool:
        for recs in pool.imap_unordered(compare, jobs):
            with open(OUT, "a", encoding="utf-8") as fo:
                for r in recs: fo.write(json.dumps(r) + "\n")
            n += 1
            if budget and time.time() - t > budget: break
    print("comparisons", len(jobs) + len(done), "written now", n, "remaining", len(jobs) - n, round(time.time() - t))


def summarize():
    recs = [json.loads(l) for l in open(OUT, encoding="utf-8") if l.strip()]
    S = {}
    for d in sorted({r["domain"] for r in recs}):
        rs = [r for r in recs if r["domain"] == d]; v = [r["dR2_total"] for r in rs]; cl = collections.Counter(r["class"] for r in rs)
        S[d] = dict(reference=rs[0]["ref"], n_focal=len({r["focal"] for r in rs}), n_items=len({r["item"] for r in rs}), n_tests=len(rs),
                    median_dR2=round(float(np.median(v)), 4), p90_dR2=round(float(np.percentile(v, 90)), 4), max_dR2=round(float(np.max(v)), 4),
                    negligible=cl["negligible"], moderate=cl["moderate"], large=cl["large"], pct_negligible=round(100 * cl["negligible"] / len(rs), 1))
    v = [r["dR2_total"] for r in recs]; cl = collections.Counter(r["class"] for r in recs)
    nn = [r for r in recs if r["class"] != "negligible"]
    from statsmodels.stats.multitest import multipletests
    sig = multipletests([r["p"] for r in recs], 0.05, "fdr_bh")[0]
    fl = collections.defaultdict(set); tested = collections.defaultdict(set)
    for r in recs:
        tested[(r["domain"], r["item"])].add(r["focal"])
        if r["class"] != "negligible": fl[(r["domain"], r["item"])].add(r["focal"])
    S["_overall"] = dict(n_tests=len(recs), n_items=len(tested), n_focal=len({r["focal"] for r in recs}),
                         n_reference=len({r["ref"] for r in recs}), median_dR2=round(float(np.median(v)), 4),
                         p90_dR2=round(float(np.percentile(v, 90)), 4), negligible=cl["negligible"], moderate=cl["moderate"],
                         large=cl["large"], pct_negligible=round(100 * cl["negligible"] / len(recs), 1),
                         fdr_sig_pct=round(100 * float(np.mean(sig)), 1), nonneg_uniform=sum(r["dR2_uniform"] > r["dR2_nonuniform"] for r in nn),
                         items_flagged=len(fl), items_flagged_single=sum(len(x) == 1 for x in fl.values()),
                         items_flagged_half=sum(len(x) >= len(tested[k]) / 2 for k, x in fl.items()),
                         n_ref_max=max(r["n_ref"] for r in recs))
    json.dump(S, open(SUMMARY, "w"), indent=1)
    for k, x in S.items(): print(k, x)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarize": summarize()
    else: run(float(sys.argv[1]) if len(sys.argv) > 1 else None)
