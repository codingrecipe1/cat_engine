"""DIF across years for the prospective cases (Section V-F): the procedure of Appendix B with year as the group."""
import os, json, time, collections, numpy as np
from multiprocessing import Pool
import common as C
from dif_between_orgs import dif_one_item, classify, NEGLIGIBLE
OUT = os.path.join(C.HERE, "results", "dif_years.jsonl")


def do(arg):
    co, (y1, f1, b1), (y2, f2, b2), d = arg
    code = C.company_codes()[co]
    df1, df2 = C.load_nocache(f1), C.load_nocache(f2)
    c1 = C.domains_of(b1, set(df1.columns)).get(d, []); c2 = set(C.domains_of(b2, set(df2.columns)).get(d, []))
    pairs = C.matched_items(b1, f1, c1, b2, f2, c2)
    common = [p for p, q in pairs]
    cal = C.complete(df1, common); ev = C.complete(df2, [q for p, q in pairs]); ev.columns = common
    rev = C.flips(cal)
    for c in rev: cal[c] = 6 - cal[c]; ev[c] = 6 - ev[c]
    Y = np.vstack([cal.values, ev.values]); grp = np.r_[np.zeros(len(cal)), np.ones(len(ev))]
    flagged = set(); res = {}
    for stage in (1, 2):
        keep = [i for i in range(len(common)) if i not in flagged]; res = {}
        for i in range(len(common)):
            m = [j for j in keep if j != i]
            tot = Y[:, m].sum(1).astype(float); tot = (tot - tot.mean()) / (tot.std() + 1e-9)
            r = dif_one_item(Y[:, i] - 1, tot, grp)
            if r: res[i] = r
        if stage == 1: flagged = {i for i, v in res.items() if v[0] >= NEGLIGIBLE}
    return [dict(fid_cal=b1[:3], fid_eval=b2[:3], company=code, year_cal=y1, year_eval=y2, domain=C.DOM_EN[d], item=i, n1=len(cal), n2=len(ev),
                 dR2=float(v[0]), dR2_unif=float(v[1]), dR2_nonunif=float(v[2]), p=float(v[3]), cls=classify(v[0])) for i, v in res.items()]


if __name__ == "__main__":
    P = [json.loads(l) for l in open(os.path.join(C.HERE, "results", "prospective.jsonl"), encoding="utf-8")]
    want = {(x["company"], x["year_cal"], x["year_eval"], x["domain"]) for x in P if "k5" in x}
    byco = collections.defaultdict(list); codes = C.company_codes()
    for b, f in C.files():
        co, yr = C.parse(b); byco[co].append((yr, f, b))
    jobs = []
    for co, lst in sorted(byco.items()):
        lst.sort()
        for p, q in zip(lst, lst[1:]):
            for d in C.domains_of(p[2]):
                if (codes[co], p[0], q[0], C.DOM_EN.get(d)) in want: jobs.append((co, p, q, d))
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            x = json.loads(l); done.add((x["company"], x["year_cal"], x["year_eval"], x["domain"]))
    todo = [j for j in jobs if (codes[j[0]], j[1][0], j[2][0], C.DOM_EN[j[3]]) not in done]
    t = time.time(); n = 0
    with Pool(4) as pool:
        for recs in pool.imap_unordered(do, todo):
            with open(OUT, "a", encoding="utf-8") as fo:
                for r in recs: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    print("jobs", len(jobs), "written", n, round(time.time() - t))
