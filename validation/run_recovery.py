"""Cost of the calibration sample size against a known trait (Section V-B-3, Table 14).
The case's parameters generate responses; calibration sets of the case's size and of 500 are re-calibrated, and
500 simulated respondents are scored by CAT with estimated and with generating parameters."""
import os, sys, json, time, numpy as np, pandas as pd
from multiprocessing import Pool
import common as C
from cat_engine.irt_model import ItemBank, category_probabilities
OUT = os.path.join(C.HERE, "results", "recovery.jsonl")


def gen(bank, th, rng):
    Y = np.zeros((len(th), bank.n_items()), int)
    for j in range(bank.n_items()):
        pr = category_probabilities(bank.a[j], bank.b[j], th); u = rng.random(len(th)); Y[:, j] = (u[:, None] > np.cumsum(pr, 1)[:, :-1]).sum(1)
    return Y


def sub(bank, ids):
    ix = [bank.item_ids.index(i) for i in ids]; return ItemBank(ids, bank.a[ix], bank.b[ix])


def do(arg):
    b, f, d = arg; co, yr = C.parse(b)
    P = C.prep_case(b, f, d); T = P["bank"]; ntr = len(P["Rtr"])
    rng = np.random.default_rng(C.seed_of(b, d, "recovery"))
    th = rng.standard_normal(500); Ye = gen(T, th, rng)
    rec = dict(fid=b[:3], company=C.company_codes()[co], year=yr, domain=C.DOM_EN[d], n_cal=ntr, J=T.n_items())
    for tag, n in (("actual", ntr), ("n500", 500)):
        Yc = gen(T, rng.standard_normal(n), rng)
        E, _ = C.calibrate(pd.DataFrame(Yc + 1, columns=T.item_ids))
        ids = E.item_ids; Tt = sub(T, ids); R = Ye[:, [T.item_ids.index(i) for i in ids]]
        ce = C.simulate(E, R, k=5, rng=np.random.default_rng(1)); ct = C.simulate(Tt, R, k=5, rng=np.random.default_rng(1))
        fe, _ = C.eap_mask(E, R, np.ones(len(ids), bool)); ft, _ = C.eap_mask(Tt, R, np.ones(len(ids), bool))
        rm = lambda x: float(np.sqrt(((x - th) ** 2).mean()))
        rec[tag] = dict(kept=len(ids), rmse_cat_est=rm(ce["theta"]), rmse_cat_true=rm(ct["theta"]), rmse_full_est=rm(fe), rmse_full_true=rm(ft),
                        r_cat_est_true=float(np.corrcoef(ce["theta"], th)[0, 1]), r_cat_full_est=float(np.corrcoef(ce["theta"], fe)[0, 1]),
                        items_est=float(ce["n"].mean()), items_true=float(ct["n"].mean()),
                        a_rmse=float(np.sqrt(((E.a - Tt.a) ** 2).mean())), b_rmse=float(np.sqrt(((E.b - Tt.b) ** 2).mean())))
    return rec


if __name__ == "__main__":
    ok = {(json.loads(l)["file"][:3], json.loads(l)["domain"]) for l in open(os.path.join(C.HERE, "results", "main.jsonl"), encoding="utf-8") if '"k"' in l}
    jobs = [j for j in C.cases() if (j[0][:3], C.DOM_EN[j[2]]) in ok]
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"): x = json.loads(l); done.add((x["fid"], x["domain"]))
    todo = [j for j in jobs if (j[0][:3], C.DOM_EN[j[2]]) not in done]
    t = time.time(); n = 0
    with Pool(4) as pool:
        for rec in pool.imap_unordered(do, todo[:int(sys.argv[1])] if len(sys.argv) > 1 else todo):
            with open(OUT, "a", encoding="utf-8") as fo: fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print("todo", len(todo), "done", n, round(time.time() - t))
