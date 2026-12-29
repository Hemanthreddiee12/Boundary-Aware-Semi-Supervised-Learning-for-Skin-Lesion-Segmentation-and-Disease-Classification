"""
Generate Corrected Lesion-Disjoint Cohort & Nested SSL Subset Tables (CSV + LaTeX)
directly from verified data/splits/*.csv (Phase 3 — Item 6).
"""

from pathlib import Path
import pandas as pd

FULL_NAMES = {
    "AKIEC": "Actinic keratosis / IEC",
    "BCC": "Basal cell carcinoma",
    "BKL": "Benign keratosis-like",
    "DF": "Dermatofibroma",
    "MEL": "Melanoma",
    "NV": "Melanocytic nevus",
    "VASC": "Vascular lesion",
}
ORDER = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]


def main():
    sd = Path("data/splits")
    out = Path("results/tables_v2")
    out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv("data/metadata/ham10000_clean_10013.csv")
    tr = pd.read_csv(sd / "train_split.csv")
    va = pd.read_csv(sd / "validation_split.csv")
    te = pd.read_csv(sd / "test_split.csv")
    l10 = pd.read_csv(sd / "labeled_split_10.csv")
    u90 = pd.read_csv(sd / "unlabeled_90.csv")

    nv_total = int((meta["class"] == "NV").sum())
    rows = []
    for c in ORDER:
        tot_c = meta[meta["class"] == c]
        rows.append({
            "disease_name": FULL_NAMES[c],
            "code": c,
            "total_images": int(len(tot_c)),
            "unique_lesions": int(tot_c["lesion_id"].nunique()),
            "train_images": int((tr["class"] == c).sum()),
            "val_images": int((va["class"] == c).sum()),
            "test_images": int((te["class"] == c).sum()),
            "labeled_10pct": int((l10["class"] == c).sum()),
            "unlabeled_90pct": int((u90["class"] == c).sum()),
            "imbalance_vs_nv": f"{nv_total / len(tot_c):.2f}:1",
        })
    rows.append({
        "disease_name": "Total", "code": "--",
        "total_images": int(len(meta)), "unique_lesions": int(meta["lesion_id"].nunique()),
        "train_images": int(len(tr)), "val_images": int(len(va)), "test_images": int(len(te)),
        "labeled_10pct": int(len(l10)), "unlabeled_90pct": int(len(u90)),
        "imbalance_vs_nv": f"{nv_total / int((meta['class']=='DF').sum()):.2f}:1",
    })
    df_main = pd.DataFrame(rows)
    df_main.to_csv(out / "table_corrected_cohort.csv", index=False)

    # LaTeX fragment
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Verified lesion-disjoint HAM10000 cohort distribution ($N=10{,}013$ clean images; $7{,}468$ unique lesions; 2 degenerate full-frame masks excluded).}",
        r"\label{tab:corrected_cohort}",
        r"\small\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lcrrrrrrrr@{}}",
        r"\toprule",
        r"Disease & Code & Images & Lesions & Train & Val & Test & Labeled 10\% & Unlabeled 90\% & Ratio vs.\ NV \\",
        r"\midrule",
    ]
    for _, r in df_main.iterrows():
        if r["disease_name"] == "Total":
            tex.append(r"\midrule")
            tex.append(f"\\textbf{{Total}} & -- & \\textbf{{{r['total_images']:,}}} & \\textbf{{{r['unique_lesions']:,}}} & \\textbf{{{r['train_images']:,}}} & \\textbf{{{r['val_images']:,}}} & \\textbf{{{r['test_images']:,}}} & \\textbf{{{r['labeled_10pct']:,}}} & \\textbf{{{r['unlabeled_90pct']:,}}} & \\textbf{{{r['imbalance_vs_nv']}}} \\\\")
        else:
            tex.append(f"{r['disease_name']} & {r['code']} & {r['total_images']:,} & {r['unique_lesions']:,} & {r['train_images']:,} & {r['val_images']:,} & {r['test_images']:,} & {r['labeled_10pct']:,} & {r['unlabeled_90pct']:,} & {r['imbalance_vs_nv']} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}%}", r"\end{table}"]
    (out / "table_corrected_cohort.tex").write_text("\n".join(tex))

    # Nested SSL subsets table (5%, 10%, 20%, 30%, 50%)
    ssl_rows = []
    for pct in (5, 10, 20, 30, 50):
        ldf = pd.read_csv(sd / f"labeled_split_{pct:02d}.csv")
        udf = pd.read_csv(sd / f"unlabeled_{100 - pct:02d}.csv")
        r = {
            "label_fraction": f"{pct}%",
            "labeled_images": int(len(ldf)),
            "labeled_lesions": int(ldf["lesion_id"].nunique()),
            "unlabeled_images": int(len(udf)),
            "unlabeled_lesions": int(udf["lesion_id"].nunique()),
        }
        for c in ORDER:
            r[c] = int((ldf["class"] == c).sum())
        ssl_rows.append(r)
    df_ssl = pd.DataFrame(ssl_rows)
    df_ssl.to_csv(out / "table_nested_ssl_distributions.csv", index=False)

    print("Saved table_corrected_cohort.csv/.tex and table_nested_ssl_distributions.csv")
    print(df_main.to_string(index=False))
    print("\n" + df_ssl.to_string(index=False))


if __name__ == "__main__":
    main()
