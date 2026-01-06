import csv
import os
from collections import defaultdict
from pathlib import Path

# -------------------------
# UPDATE THESE PATHS
# -------------------------
RUN_ON  = r"C:\Users\shiva\Projects\IndoorSegmentationProject\results\res256_v10_Trail6_crop10_cbam_se\centroids"
RUN_OFF = r"C:\Users\shiva\Projects\IndoorSegmentationProject\results\res256_v10_final_noattn\centroids"

# Validation size (from your run: 1000)
NUM_VAL_IMAGES = 1000

# Classes you track centroids for in training script
ID2NAME = {
    1: "Chair",
    2: "Bed",
    3: "Sofa",
    4: "Table",
    5: "Bookshelf",
    6: "Bag",
    9: "Person",
    11: "Cabinet",
}
TRACKED_CLASSES = list(ID2NAME.keys())

# -------------------------
def find_latest_centroid_csv(centroid_dir: str) -> Path:
    """Pick the latest centroids_epochX.csv (highest epoch number)."""
    p = Path(centroid_dir)
    files = list(p.glob("centroids_epoch*.csv"))
    if not files:
        raise FileNotFoundError(f"No centroids_epoch*.csv found in: {centroid_dir}")

    def epoch_num(fp: Path) -> int:
        s = fp.stem  # centroids_epoch10
        return int(s.replace("centroids_epoch", ""))

    files.sort(key=epoch_num)
    return files[-1]

def load_centroids(csv_path: Path):
    """
    Returns:
      per_class_image_set: class_id -> set(filenames_with_centroid)
      per_class_count:     class_id -> total number of centroids (rows)
    """
    per_class_image_set = defaultdict(set)
    per_class_count = defaultdict(int)

    with open(csv_path, "r", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, None)

        # Your file has header: Filename, ClassID, X, Y, Type
        for row in r:
            if not row:
                continue
            fname = row[0]
            cls_id = int(row[1])
            if cls_id not in TRACKED_CLASSES:
                continue
            per_class_image_set[cls_id].add(fname)
            per_class_count[cls_id] += 1

    return per_class_image_set, per_class_count

def compute_stats(per_class_image_set, per_class_count):
    """
    coverage% = (#images where class appears at least once) / NUM_VAL_IMAGES * 100
    avg_centroids_per_image = (total centroids rows for class) / NUM_VAL_IMAGES
    """
    stats = {}
    for c in TRACKED_CLASSES:
        cover = (len(per_class_image_set.get(c, set())) / NUM_VAL_IMAGES) * 100.0
        avg   = (per_class_count.get(c, 0) / NUM_VAL_IMAGES)
        stats[c] = (cover, avg)
    return stats

def write_latex_table(stats_on, stats_off, out_tex: Path):
    lines = []
    lines.append(r"\begin{table}[!htbp]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\setlength{\tabcolsep}{6pt}")
    lines.append(r"\renewcommand{\arraystretch}{1.15}")
    lines.append(r"\caption{Centroid coverage comparison (Attention ON vs OFF) on the validation set. Coverage is the percentage of validation images where at least one centroid for the class is found. Avg.\ centroids/image is computed over the full validation set.}")
    lines.append(r"\label{tab:centroid_ablation}")
    lines.append(r"\begin{tabular}{c l rr rr}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{ID} & \textbf{Class} & \multicolumn{2}{c}{\textbf{Attn ON}} & \multicolumn{2}{c}{\textbf{Attn OFF}} \\")
    lines.append(r" &  & Coverage (\%) & Avg./img & Coverage (\%) & Avg./img \\")
    lines.append(r"\midrule")

    for c in TRACKED_CLASSES:
        cov_on, avg_on = stats_on[c]
        cov_off, avg_off = stats_off[c]
        lines.append(f"{c} & {ID2NAME[c]} & {cov_on:.1f} & {avg_on:.2f} & {cov_off:.1f} & {avg_off:.2f} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    out_tex.write_text("\n".join(lines), encoding="utf-8")
    print("Saved LaTeX table:", out_tex)

def main():
    csv_on  = find_latest_centroid_csv(RUN_ON)
    csv_off = find_latest_centroid_csv(RUN_OFF)

    print("Using (Attn ON): ", csv_on)
    print("Using (Attn OFF):", csv_off)

    imgset_on,  cnt_on  = load_centroids(csv_on)
    imgset_off, cnt_off = load_centroids(csv_off)

    stats_on  = compute_stats(imgset_on,  cnt_on)
    stats_off = compute_stats(imgset_off, cnt_off)

    out_tex = Path("centroid_ablation_table.tex")
    write_latex_table(stats_on, stats_off, out_tex)

if __name__ == "__main__":
    main()
