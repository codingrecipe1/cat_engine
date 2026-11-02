"""RMSD item fit with a parametric-bootstrap reference (Appendix B, Table 23): 10 replicates per case from the
fitted GRM; bias-corrected RMSD = sqrt(max(RMSD_obs^2 - mean RMSD_boot^2, 0)); flag above the bootstrap 95th percentile."""
import os, sys, json, time, numpy as np, pandas as pd
from multiprocessing import Pool
import common as C, psych
from cat_engine.irt_model import category_probabilities
OUT = os.path.join(C.HERE, "results", "fit_boot.jsonl"); REPS = 10


def do(arg):
    b, f, d = arg
    co, yr = C.parse(b); code = C.company_codes()[co]
    P = C.prep_case(b, f, d); bank, X = P["bank"], P["Rtr"]; N, J = X.shape
    obs = psych.rmsd_fit(bank, X)
    rng = np.random.default_rng(C.seed_of(b, d, "fitboot")); boot = np.full((REPS, J), np.nan)
    for rep in range(REPS):
        th = rng.standard_normal(N); Y = np.zeros((N, J), int)
        for j in range(J):
            pr = category_probabilities(bank.a[j], bank.b[j], th); u = rng.random(N)
            Y[:, j] = (u[:, None] > np.cumsum(pr, 1)[:, :-1]).sum(1)
        df = pd.DataFrame(Y + 1, columns=bank.item_ids)
        try: bb, _ = C.calibrate(df)
        except Exception: continue
        idx = [bank.item_ids.index(i) for i in bb.item_ids]
        r = psych.rmsd_fit(bb, Y[:, idx]); boot[rep, idx] = r
    m2 = np.nanmean(boot ** 2, 0); p95 = np.nanpercentile(boot, 95, 0)
    bc = np.sqrt(np.maximum(obs ** 2 - m2, 0))
    return dict(fid=b[:3], company=code, year=yr, domain=C.DOM_EN[d], J=J, n=N, rmsd_obs_med=float(np.median(obs)), rmsd_boot_med=float(np.nanmedian(boot)),
                rmsd_bc_med=float(np.median(bc)), bc_gt012=int((bc > 0.12).sum()), bc_gt008=int((bc > 0.08).sum()), exceed95=int((obs > p95).sum()),
                obs_gt012=int((obs > 0.12).sum()))


if __name__ == "__main__":
    ok = set()
    for l in open(os.path.join(C.HERE, "results", "main.jsonl"), encoding="utf-8"):
        x = json.loads(l)
        if "k" in x: ok.add((x["file"][:3], x["domain"]))
    key = lambda j: (j[0][:3], C.DOM_EN[j[2]])
    jobs = [j for j in C.cases() if key(j) in ok]
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            x = json.loads(l); done.add((x["fid"], x["domain"]))
    todo = [j for j in jobs if key(j) not in done]
    t = time.time(); n = 0
    with Pool(4) as pool:
        for rec in pool.imap_unordered(do, todo[:int(sys.argv[1])] if len(sys.argv) > 1 else todo):
            with open(OUT, "a", encoding="utf-8") as fo: fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print("todo", len(todo), "done", n, round(time.time() - t))
