"""Exploratory stage 4 tables: other alignment measures, room left by the scalars, and realism variants (Tables 7, 9 and A.1)."""
from common import ARCHS, KS, ROOT, SEEDS, fmt, interval, np, pd

S4 = {a: [np.load(ROOT / f"results/stage4/t4_{a}_s{s}.npz") for s in SEEDS] for a in ARCHS}
g = lambda a, key: np.stack([z[key] for z in S4[a]]).astype(float)
mean = np.nanmean
out = ROOT / "tables"; out.mkdir(exist_ok=True)

rows = []
for a, name in ARCHS.items():
    for key, label in (("auroc", "AUROC"), ("ap", "Average precision"), ("kena", "Strongest cell on a lesion"), ("top10", "Lesion share, top 10 cells")):
        v = {m: g(a, f"{key}|{m}") for m in ("FCCE-inst", "CF-T", "Probe", "Acak")}
        rows.append([name, label, mean(v["FCCE-inst"]), mean(v["CF-T"]), fmt(interval(v["CF-T"] - v["FCCE-inst"])), mean(v["Probe"]), mean(v["Acak"])])
t7 = pd.DataFrame(rows, columns=["model", "measure", "FCCE-inst", "CF-T", "difference", "probe", "random"])

rows = []
for a, name in ARCHS.items():
    for k in KS:
        b = g(a, f"auc|FCCE-inst|{k}")
        rows.append([name, k, mean(g(a, f"nA|FCCE-inst|{k}")), mean(b), fmt(interval(g(a, f"alphaBersama|{k}") - b)), mean(g(a, f"oracle_maks|{k}")), fmt(interval(g(a, f"oracle_maks|{k}") - b))])
t9 = pd.DataFrame(rows, columns=["model", "K", "active concepts", "FCCE-inst", "shared alpha difference", "best alpha found", "best alpha difference"])

NAMES = {"FCCE-inst": "FCCE-inst", "CF-S": "CF-S", "CF-T": "CF-T", "CF-T γ=0": "gamma 0", "CF-T γ=0.25": "gamma 0.25", "CF-T γ=4": "gamma 4", "CF-T γ=16": "gamma 16",
         "CF-T tanpa σ": "without sigma^2", "CF-T label prediksi": "predicted labels", "CF-T label asli": "reference labels"}
rows = []
for a, name in ARCHS.items():
    for m, label in NAMES.items():
        for d in ("MESS", "DDR"):
            dc = np.mean([g(a, f"dencov|{d}|{m}|8|{c}")[:, :2].mean(0) for c in (0, 1)], 0)
            rows.append([name, label, d, mean(g(a, f"knn|{d}|{m}|8")), mean(g(a, f"dh|{d}|{m}|8")), dc[0], dc[1], mean(g(a, f"auc|{m}|8"))])
ta = pd.DataFrame(rows, columns=["model", "counterfactual", "data", "distance", "feature change", "density", "coverage", "lesion AUROC"])

for name, t in (("table7_other_measures", t7), ("table9_scalar_room", t9), ("tableA1_realism_variants", ta)):
    t.round(3).to_csv(out / f"{name}.csv", index=False)
    print(f"\n{name}\n{t.round(3).to_string(index=False)}")
