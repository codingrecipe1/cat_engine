"""Prospective parameter transfer (Section V-F, Table 21).

P_prev: calibrated on the earlier administration; P_same: calibrated on one half of the later one (two-fold
cross-fitting). On the scored half: a) CAT(P_prev) vs full form(P_prev), b) CAT(P_prev) vs full form(P_same),
c) CAT(P_same) vs full form(P_same), d) full form(P_prev) vs full form(P_same). RMSE across parameter sets
after mean-sigma linking.
"""
import os, json, time, collections, numpy as np
from multiprocessing import Pool
import common as C
from cat_engine.irt_model import ItemBank
OUT = os.path.join(C.HERE, "results", "prospective.jsonl")


def sub_bank(bank, ids):
    ix = [bank.item_ids.index(i) for i in ids]; return ItemBank(ids, bank.a[ix], bank.b[ix])


def met(x, y):
    e = x - y; return dict(r=float(np.corrcoef(x, y)[0, 1]), rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()))


def do(arg):
    co, (y1, f1, b1), (y2, f2, b2), d = arg
    code = C.company_codes()[co]
    df1, df2 = C.load_nocache(f1), C.load_nocache(f2)
    c1 = C.domains_of(b1, set(df1.columns)).get(d, []); c2 = set(C.domains_of(b2, set(df2.columns)).get(d, []))
    pairs = C.matched_items(b1, f1, c1, b2, f2, c2)
    common = [p for p, q in pairs]
    rec = dict(fid_cal=b1[:3], fid_eval=b2[:3], company=code, year_cal=y1, year_eval=y2, domain=C.DOM_EN[d], n_common=len(common))
    if len(common) < 8: rec["skip"] = "common<8"; return rec
    cal = C.complete(df1, common); ev = C.complete(df2, [q for p, q in pairs]); ev.columns = common
    rec.update(cal_n=len(cal), eval_n=len(ev))
    if len(cal) < 100 or len(ev) < 100: rec["skip"] = "N<100"; return rec
    rev = C.flips(cal); calk, evk = cal.copy(), ev.copy()
    for c in rev: calk[c] = 6 - calk[c]; evk[c] = 6 - evk[c]
    bP, _ = C.calibrate(calk)
    h1, h2 = C.split(evk)
    folds = []
    for A_, B_ in ((h1, h2), (h2, h1)):
        bS, _ = C.calibrate(A_)
        ids = [i for i in bP.item_ids if i in bS.item_ids]
        if len(ids) < 8: continue
        P, S = sub_bank(bP, ids), sub_bank(bS, ids)
        # mean-sigma linking of P_same onto the P_prev metric
        bp, bs = P.b.ravel(), S.b.ravel(); Aln = bp.std() / bs.std(); Bln = bp.mean() - Aln * bs.mean()
        R = B_[ids].values - 1; J = len(ids)
        fP, _ = C.eap_mask(P, R, np.ones(J, bool)); fS, _ = C.eap_mask(S, R, np.ones(J, bool)); fSl = Aln * fS + Bln
        o = dict(n=len(R), J=J, A=Aln, B=Bln, fP=fP, fS=fS, fSl=fSl)
        for k in (1, 5):
            cp = C.simulate(P, R, k=k, rng=np.random.default_rng(C.seed_of(code, y1, y2, d, k, "P")))
            cs = C.simulate(S, R, k=k, rng=np.random.default_rng(C.seed_of(code, y1, y2, d, k, "S")))
            o[f"cP{k}"] = cp["theta"]; o[f"cS{k}"] = cs["theta"]; o[f"nP{k}"] = cp["n"]; o[f"nS{k}"] = cs["n"]
            o[f"sP{k}"] = cp["psd"]; o[f"sS{k}"] = cs["psd"]
        folds.append(o)
    if not folds: rec["skip"] = "items<8"; return rec
    cat = lambda key: np.concatenate([f[key] for f in folds])
    fP, fS, fSl = cat("fP"), cat("fS"), cat("fSl")
    rec.update(n_scored=int(len(fP)), n_items=int(np.mean([f["J"] for f in folds])), link_A=float(np.mean([f["A"] for f in folds])), link_B=float(np.mean([f["B"] for f in folds])))
    for k in (1, 5):
        cP, cS = cat(f"cP{k}"), cat(f"cS{k}")
        a = met(cP, fP); b = met(cP, fSl); c = met(cS, fS)
        rec[f"k{k}"] = dict(a_prev_prev=a, b_prev_same=dict(r=b["r"], rmse_linked=b["rmse"], bias_linked=b["bias"]), c_same_same=c,
                           items_prev=float(cat(f"nP{k}").mean()), items_same=float(cat(f"nS{k}").mean()),
                           short_prev=float((cat(f"sP{k}") > 0.35).mean() * 100), short_same=float((cat(f"sS{k}") > 0.35).mean() * 100),
                           saving_prev=float((1 - cat(f"nP{k}").mean() / rec["n_items"]) * 100))
    dd = met(fP, fSl); rec["d_full_prev_same"] = dict(r=dd["r"], rmse_linked=dd["rmse"], bias_linked=dd["bias"])
    return rec


if __name__ == "__main__":
    byco = collections.defaultdict(list)
    for b, f in C.files():
        co, yr = C.parse(b); byco[co].append((yr, f, b))
    jobs = []
    for co, lst in sorted(byco.items()):
        lst.sort()
        for p, q in zip(lst, lst[1:]):
            for d in C.domains_of(p[2]):
                if len(C.domains_of(p[2])[d]) >= 8 and len(C.domains_of(q[2]).get(d, [])) >= 8: jobs.append((co, p, q, d))
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            x = json.loads(l); done.add((x["company"], x["year_cal"], x["year_eval"], x["domain"]))
    codes = C.company_codes()
    todo = [j for j in jobs if (codes[j[0]], j[1][0], j[2][0], C.DOM_EN[j[3]]) not in done]
    t = time.time(); n = 0
    with Pool(4) as pool:
        for rec in pool.imap_unordered(do, todo):
            with open(OUT, "a", encoding="utf-8") as fo: fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print("jobs", len(jobs), "written", n, round(time.time() - t))
