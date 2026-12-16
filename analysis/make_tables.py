"""Recreate Tables 3 to 6, 8 and 10 and the mechanism predictions from the per-image results. Output: tables/*.csv"""
import numpy as np
import pandas as pd
from common import ARCHS, KS, ROOT, STAGE3, fmt, interval, metrics, s2, s3, t_interval

OUT = ROOT / "tables"
OUT.mkdir(exist_ok=True)
med = np.nanmedian
R = "resnet50"


def save(name, rows, cols):
    t = pd.DataFrame(rows, columns=cols)
    t.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n{name}\n{t.to_string(index=False)}")


def knn(a, d, k):
    return s2(a, f"knn|{d}|CF-T|{k}") - s2(a, f"knn|{d}|FCCE-inst|{k}")


def les(a, x, kx, y="FCCE-inst", ky=8):
    return s2(a, f"les|DDRSEG|{x}|{kx}") - s2(a, f"les|DDRSEG|{y}|{ky}")


m = metrics().query("block == 'model' and metric == 'AUROC'")
save("table3_auroc", [[d, *[f"{v.mean():.3f} ({v.min():.3f}-{v.max():.3f})" for a in ARCHS for v in [m[(m.arch == a) & (m.data == d)].value]]] for d in ("EyePACS", "APTOS", "MESS", "DDR")], ["data", *ARCHS.values()])

H = [("H1", "Messidor-2", knn(R, "MESS", 8), np.nanmean, lambda c: c[2] < 0), ("H1", "DDR", knn(R, "DDR", 8), np.nanmean, lambda c: c[2] < 0),
     ("H2", "DDR segmentation", les(R, "CF-T", 8), np.nanmean, lambda c: c[1] > -.02 and c[2] < .02), ("H3", "DDR", s2(R, "share|DDR|CF-T|8"), np.nanmean, lambda c: c[2] < .5),
     ("H4", "Messidor-2", s2(R, "rho|MESS|FCCE-proj|8"), med, lambda c: c[1] > .1), ("H4", "DDR", s2(R, "rho|DDR|FCCE-proj|8"), med, lambda c: c[1] > .1),
     ("H5", "DDR segmentation", les(R, "Probe terawasi", 0), np.nanmean, lambda c: c[1] > .05)]
rows = []
for h, d, x, stat, rule in H:
    c, t = interval(x, stat, .99), t_interval(x, stat, .99)
    rows.append([h, d, fmt(c), fmt(t), rule(c), rule(t)])
save("table4_hypotheses", rows, ["hypothesis", "data", "bootstrap 99% CI", "t 99% CI", "supported", "supported (t)"])

maps = [("FCCE-proj", "FCCE-proj", 8), ("FCCE-inst", "FCCE-inst", 8), ("CF-S", "CF-S", 8), ("CF-T", "CF-T", 8), ("Grad-CAM", "Grad-CAM", 0), ("Supervised lesion probe", "Probe terawasi", 0), ("Random concept weights", "Konsep acak", 8), ("Location prior", "Prior lokasi", 0), ("Randomized head", "Bobot acak", 0)]
save("table5_distance", [[x, *[fmt(interval(s2(a, f"knn|{d}|{x}|{0 if x == 'CVE' else 8}")), 2) for a in ARCHS for d in ("MESS", "DDR")]] for x in ("CVE", "FCCE-proj", "FCCE-inst", "CF-S", "CF-T")], ["method", *[f"{n}, {d}" for n in ARCHS.values() for d in ("Messidor-2", "DDR")]])
save("table6_lesion_alignment", [[n, *[fmt(interval(s2(a, f"les|DDRSEG|{x}|{k}"))) for a in ARCHS]] for n, x, k in maps], ["map", *ARCHS.values()])

rows = []
for a in ARCHS:
    for k in KS:
        pct = [100 * np.mean(np.nanmean(knn(a, d, k), 1)) / np.mean(np.nanmean(s2(a, f"knn|{d}|FCCE-inst|{k}"), 1)) for d in ("MESS", "DDR")]
        rows.append([ARCHS[a], k, *[f"{p:.1f}%" for p in pct], fmt(interval(les(a, "CF-T", k, ky=k))), fmt(t_interval(les(a, "CF-T", k, ky=k)))])
save("table8_realism_vs_alignment", rows, ["model", "K", "distance, Messidor-2", "distance, DDR", "lesion AUROC difference", "t interval"])

rows = []
for a in ARCHS:
    for k in KS:
        pc = s3(a, f"auc|probe konsep|{k}")
        rows.append([ARCHS[a], k, fmt(interval(s3(a, "probe|0") - pc)), fmt(interval(pc - s3(a, f"auc|FCCE-inst|{k}")))])
save("table10_information_loss", rows, ["model", "K", "basis loss", "weighting loss"])

rows = []
for a in ARCHS:
    for k in KS:
        lv = .975 if (a, k) == (R, 8) else .95
        rows.append([ARCHS[a], k, f"{lv:.1%}", fmt(interval(s3(a, f"rho|CF-T~FCCE-inst|{k}"), med, lv), 4), fmt(interval(s3(a, f"auc|α acak|{k}") - s3(a, f"auc|FCCE-inst|{k}"), level=lv), 4), fmt(interval(s3(a, f"auc|α seragam|{k}") - s3(a, f"auc|FCCE-inst|{k}"), level=lv), 4)])
save("mechanism", rows, ["model", "K", "CI level", "M1: map correlation", "M2: random alpha", "equal alpha"])

extra = [["DenseNet-121, K=8, first 3 seeds", fmt(interval(les("densenet121", "CF-T", 8)[:3]))], ["DenseNet-121, K=8, 5 seeds", fmt(interval(les("densenet121", "CF-T", 8)))]]
save("densenet_3_vs_5_seeds", extra, ["condition", "lesion AUROC difference, CF-T minus FCCE-inst"])
worst = max(z[f].max() for a in ARCHS for z in STAGE3[a] for f in z.files if f.startswith("ident"))
print(f"\nLargest numerical error of the proposition: {worst:.1e}")
