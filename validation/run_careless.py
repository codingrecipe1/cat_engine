"""Sample description and low-variability responding (Section III-A, Tables 2-4).

Raw responses of all firm-years with >= 10 Likert columns, complete rows only. Flag: within-person SD < 0.3 or
more than 90% of responses in one category; longstring (run >= 50% of the items) as a sensitivity index.
"""
import os, re, json, numpy as np, pandas as pd
import common as C
from scipy.stats import spearmanr
import statsmodels.formula.api as smf


def likert_cols(df):
    out = []
    for c in df.columns:
        cs = str(c)
        if (re.match(r'^\d+\.\s', cs) or re.match(r'^Q\d+$', cs)) and "|" not in cs:
            v = pd.to_numeric(df[c], errors="coerce")
            if v.notna().mean() > 0.9:
                u = set(v.dropna().unique())
                if u and u.issubset({1, 2, 3, 4, 5}): out.append(c)
    return out


def longrun(row):
    best = cur = 1
    for a, b in zip(row[:-1], row[1:]):
        cur = cur + 1 if a == b else 1; best = max(best, cur)
    return best


import glob
codes = C.company_codes(); rows = []; skipped = []
for f in sorted(glob.glob(os.path.join(C.HERE, "raw_data", "*_raw_*.xlsx"))):
    b = C.NFC(os.path.basename(f))
    if b == C.DUPLICATE: continue
    co, yr = C.parse(b); df = C.load_nocache(f); cols = likert_cols(df)
    if len(cols) < 10: skipped.append(dict(fid=b[:3], year=yr, n=len(df))); continue
    full = df[cols].apply(pd.to_numeric, errors="coerce"); mat = full.dropna().values
    sd = mat.std(1, ddof=1); modal = np.array([np.bincount(r.astype(int), minlength=6).max() / len(r) for r in mat])
    ls = np.array([longrun(r) for r in mat]) / mat.shape[1]
    half = len(cols) // 2
    rows.append(dict(fid=b[:3], company=codes[co], year=yr, n_resp=len(df), n_complete=len(mat), n_items=len(cols),
                     low_sd=float((sd < 0.3).mean() * 100), modal90=float((modal > 0.9).mean() * 100),
                     flag=float(((sd < 0.3) | (modal > 0.9)).mean() * 100), ls_mean=float(ls.mean()), ls50=float((ls >= 0.5).mean() * 100),
                     miss_front=float(full.iloc[:, :half].isna().mean().mean() * 100), miss_back=float(full.iloc[:, half:].isna().mean().mean() * 100)))
T = pd.DataFrame(rows)
res = dict(skipped=skipped, in_domain_map=int(sum(r["fid"] + "" in {x[0][:3] for x in C.files()} for r in rows)), n_firmyears=len(T), n_companies=int(T.company.nunique()), n_resp=int(T.n_resp.sum()), items_range=[int(T.n_items.min()), int(T.n_items.max())],
           items_median=float(T.n_items.median()), items_mean=float(T.n_items.mean()))
res["by_year"] = {int(y): dict(firmyears=int(len(g)), respondents=int(g.n_resp.sum())) for y, g in T.groupby("year")}
w = T.n_complete
for ix in ("flag", "low_sd", "modal90", "ls50"):
    res[ix] = dict(mean=float(T[ix].mean()), weighted=float(np.average(T[ix], weights=w)))
per = lambda y: "2017-2020" if y <= 2020 else ("2021-2022" if y <= 2022 else "2023-2025")
T["period"] = T.year.map(per)
res["by_period"] = {p: dict(firmyears=int(len(g)), companies=int(g.company.nunique()), flag=float(g.flag.mean()), ls50=float(g.ls50.mean()), items=float(g.n_items.mean())) for p, g in T.groupby("period")}
s = spearmanr(T.year, T.flag); res["rho_year"] = [float(s.correlation), float(s.pvalue)]
s = spearmanr(T.n_items, T.flag); res["rho_items"] = [float(s.correlation), float(s.pvalue)]
s = spearmanr(T.year, T.ls50); res["rho_year_ls50"] = [float(s.correlation), float(s.pvalue)]
res["miss_back_gt_front_pct"] = float((T.miss_back > T.miss_front).mean() * 100); res["miss_front"] = float(T.miss_front.mean()); res["miss_back"] = float(T.miss_back.mean())
# year trend with a random intercept per company
m = smf.mixedlm("flag ~ year", T, groups=T["company"]).fit(); res["mixed_year"] = dict(coef=float(m.params["year"]), p=float(m.pvalues["year"]))
# participation rounds (companies with >= 3 administrations)
T = T.sort_values(["company", "year", "fid"]); T["round"] = T.groupby("company").cumcount() + 1
cnt = T.groupby("company").size(); rep = T[T.company.isin(cnt[cnt >= 3].index)].copy()
s = spearmanr(rep["round"], rep.flag)
rep["r_dm"] = rep["round"] - rep.groupby("company")["round"].transform("mean"); rep["f_dm"] = rep.flag - rep.groupby("company").flag.transform("mean")
s2 = spearmanr(rep.r_dm, rep.f_dm)
mm = smf.mixedlm("flag ~ round", rep, groups=rep["company"]).fit()
slopes = [float(np.polyfit(g["round"], g.flag, 1)[0]) for _, g in rep.groupby("company")]
res["rounds"] = dict(companies=int(rep.company.nunique()), firmyears=int(len(rep)), max_round=int(rep["round"].max()),
                     rho=[float(s.correlation), float(s.pvalue)], rho_within=[float(s2.correlation), float(s2.pvalue)],
                     mixed=dict(coef=float(mm.params["round"]), p=float(mm.pvalues["round"])),
                     slopes_pos=int(sum(x > 0 for x in slopes)), slopes_neg=int(sum(x < 0 for x in slopes)),
                     by_round={int(r): dict(companies=int(len(g)), flag=float(g.flag.mean())) for r, g in rep.groupby("round")})
json.dump(res, open(os.path.join(C.HERE, "results", "careless.json"), "w"), indent=1)
T.drop(columns=["company"]).to_csv(os.path.join(C.HERE, "private", "careless_by_firmyear.csv"), index=False)
print(json.dumps(res, indent=0)[:3000])
