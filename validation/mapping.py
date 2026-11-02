"""Domain mapping of the Likert items by text similarity to the master list (Section V-A).

python3 mapping.py build [threshold]   -> domain_map.json (threshold 0.55)
python3 mapping.py sensitivity         -> results/mapping_sensitivity.json (0.45, 0.55, 0.65)
"""
import os, re, sys, glob, json, collections, warnings
import pandas as pd
from difflib import SequenceMatcher
warnings.filterwarnings("ignore")
from paths import WORK
from common import norm_text, NFC, DUPLICATE

CUTS = (0.45, 0.55, 0.65)


def master():
    m = pd.read_csv(os.path.join(WORK, "private", "master_items.csv"))
    return [(d, norm_text(t)) for d, t in zip(m["domain"], m["text"])]


def likert_texts(f):
    """{column: item text} for the 5-point Likert columns of a file."""
    df = pd.read_excel(f, sheet_name=0)
    cols = []
    for c in df.columns:
        cs = str(c)
        if (re.match(r"^\d+\.\s", cs) or re.match(r"^Q\d+$", cs)) and "|" not in cs:
            v = pd.to_numeric(df[c], errors="coerce")
            if v.notna().mean() > 0.9:
                u = set(v.dropna().unique())
                if u and u.issubset({1, 2, 3, 4, 5}): cols.append(cs)
    if cols and cols[0].startswith("Q"):
        xl = pd.ExcelFile(f); qmap = {}
        for s in xl.sheet_names[1:]:
            d2 = pd.read_excel(f, sheet_name=s, header=None)
            if d2.shape[1] >= 3:
                qmap = {str(r[0]).strip(): str(r[2]) for _, r in d2.iterrows() if re.match(r"^Q\d+$", str(r[0]).strip()) and pd.notna(r[2])}
                break
        return {c: qmap[c] for c in cols if c in qmap}, len(cols)
    return {c: re.sub(r"^\d+\.\s*", "", c) for c in cols}, len(cols)


def best(text, M):
    nt = norm_text(text); bd, br = None, 0.0
    for d, mt in M:
        r = SequenceMatcher(None, nt, mt).ratio()
        if r > br: br, bd = r, d
    return bd, br


def score_all(budget=None):
    """Best (domain, ratio) for every Likert item of every file, cached in private/."""
    import pickle, time
    cache = os.path.join(WORK, "private", "mapping_scores.pkl")
    out = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    M = master(); t0 = time.time()
    for f in sorted(glob.glob(os.path.join(WORK, "raw_data", "*_raw_*.xlsx"))):
        b = NFC(os.path.basename(f))
        if b == DUPLICATE or b in out: continue
        if budget and time.time() - t0 > budget:
            pickle.dump(out, open(cache, "wb")); raise SystemExit(f"partial: {len(out)} files scored; run again")
        texts, n_likert = likert_texts(f)
        out[b] = dict(n_likert=n_likert, scored={c: best(t, M) for c, t in texts.items()})
    pickle.dump(out, open(cache, "wb"))
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "build"
    S = score_all(budget=float(os.environ.get("MAP_BUDGET", "0")) or None)
    if mode == "build":
        th = float(sys.argv[2]) if len(sys.argv) > 2 else 0.55
        dm = {b: {c: d for c, (d, r) in v["scored"].items() if r >= th} for b, v in S.items()}
        json.dump(dm, open(os.path.join(WORK, "domain_map.json"), "w", encoding="utf-8"), ensure_ascii=False)
    else:
        res = {}
        for cut in CUTS:
            maps = {b: {c: d for c, (d, r) in v["scored"].items() if r >= cut} for b, v in S.items()}
            cases = sorted((b, d) for b, m in maps.items() for d, n in collections.Counter(m.values()).items() if n >= 8)
            res[str(cut)] = dict(likert=sum(v["n_likert"] for v in S.values()), mapped=sum(len(m) for m in maps.values()),
                                 cases_ge8=len(cases), cases=["|".join(x) for x in cases])
        base = set(res["0.55"]["cases"])
        for cut in CUTS: res[str(cut)]["cases_differ_from_0.55"] = len(set(res[str(cut)]["cases"]) ^ base)
        for cut in CUTS: res[str(cut)].pop("cases")
        json.dump(res, open(os.path.join(WORK, "results", "mapping_sensitivity.json"), "w"), indent=1)
        print(res)
