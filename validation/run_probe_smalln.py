"""Cases with 60 to 99 complete responses through the same pipeline (Table 14)."""
import os, json, numpy as np
from multiprocessing import Pool
import common as C
OUT = os.path.join(C.HERE, "results", "probe_smalln.jsonl")


def do(arg):
    b, f, d = arg; co, yr = C.parse(b)
    df = C.load(f); cols = C.domains_of(b, set(df.columns)).get(d, [])
    n = len(C.complete(df, cols))
    if not (60 <= n < 100): return None
    rec = dict(fid=b[:3], company=C.company_codes()[co], year=yr, domain=C.DOM_EN[d], n_complete=n)
    try: P = C.prep_case(b, f, d, nmin=60)
    except Exception: rec["skip"] = "calibration error"; return rec
    if "skip" in P: rec["skip"] = P["skip"]; return rec
    bank, R = P["bank"], P["Rte"]; full, _ = C.eap_mask(bank, R, np.ones(bank.n_items(), bool))
    for k in (1, 5):
        S = C.simulate(bank, R, k=k, rng=np.random.default_rng(C.seed_of(b, d, k, 0)))
        rec[f"k{k}"] = dict(r=float(np.corrcoef(S["theta"], full)[0, 1]), items=float(S["n"].mean()), saving=float((1 - S["n"].mean() / bank.n_items()) * 100))
    rec["n_items"] = bank.n_items(); return rec


if __name__ == "__main__":
    with Pool(4) as pool: res = [r for r in pool.map(do, C.cases()) if r]
    open(OUT, "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res))
    ok = [r for r in res if "k5" in r]; print("attempted", len(res), "ok", len(ok), "r k5", np.mean([r["k5"]["r"] for r in ok]), "min", min(r["k5"]["r"] for r in ok))
