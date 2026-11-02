"""Dimensionality of every case (Appendix A, Table 22): polychoric parallel analysis, eigenvalue ratio,
one-factor residuals, Schmid-Leiman ECV and omega-h; also the observed RMSD item fit."""
import os, sys, json, time, numpy as np
from multiprocessing import Pool
import common as C, psych
OUT = os.path.join(C.HERE, "results", "psych.jsonl")


def do(arg):
    b, f, d = arg
    co, yr = C.parse(b); code = C.company_codes()[co]
    P = C.prep_case(b, f, d)
    if P is None or "skip" in P: return None
    X = P["Rtr"]; J = X.shape[1]
    R, ev, thr, nf = psych.parallel_analysis(X, reps=20, rng=np.random.default_rng(C.seed_of(b, d, "pa")))
    lam, rmsr, gt10 = psych.one_factor_resid(R)
    nsl = int(min(max(nf, 3), J // 3))
    try: ecv, wh, wt = psych.schmid_leiman(R, nsl)
    except Exception: ecv = wh = wt = None
    fit = psych.rmsd_fit(P["bank"], X)
    return dict(fid=b[:3], company=code, year=yr, domain=C.DOM_EN[d], J=J, n=len(X), nf_pa=int(nf), ev1=float(ev[0]), ev2=float(ev[1]),
                ev_ratio=float(ev[0] / ev[1]), ev2_gt1=bool(ev[1] > 1), thr2=float(thr[1]), lam_mean=float(lam.mean()), lam_min=float(lam.min()),
                resid_rmsr=rmsr, resid_gt010=gt10, sl_factors=nsl, ecv=ecv, omega_h=wh, omega_t=wt,
                rmsd_max=float(fit.max()), rmsd_med=float(np.median(fit)), rmsd_gt012=int((fit > 0.12).sum()), rmsd_gt008=int((fit > 0.08).sum()))


if __name__ == "__main__":
    jobs = C.cases()
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            x = json.loads(l); done.add((x["fid"], x["domain"]))
    codes = C.company_codes()
    key = lambda j: (j[0][:3], C.DOM_EN[j[2]])
    todo = [j for j in jobs if key(j) not in done]
    ok = set()   # the validated cases of results/main.jsonl
    for l in open(os.path.join(C.HERE, "results", "main.jsonl"), encoding="utf-8"):
        x = json.loads(l)
        if "k" in x: ok.add((x["file"][:3], x["domain"]))
    todo = [j for j in todo if key(j) in ok]
    t = time.time(); n = 0
    with Pool(4) as pool:
        for rec in pool.imap_unordered(do, todo[:int(sys.argv[1])] if len(sys.argv) > 1 else todo):
            if rec:
                with open(OUT, "a", encoding="utf-8") as fo: fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print("todo", len(todo), "done", n, round(time.time() - t))
