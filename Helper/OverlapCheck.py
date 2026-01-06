# check_txt_overlap_fast.py
import os

# ✅ Put your paths here (edit these 2 lines)
TXT_A = r"C:\Users\shiva\Projects\IndoorSegmentationProject\train_split_v10_small4000_plusBagAdded_novaloverlap.txt"
TXT_B = r"C:\Users\shiva\Projects\IndoorSegmentationProject\val_split_v10_small1000.txt"

def read_list(p):
    with open(p, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    # Normalize: keep only basename, unify slashes, lowercase
    norm = [os.path.basename(x.replace("\\", "/")).lower() for x in lines]
    return lines, norm

def main():
    a_raw, a = read_list(TXT_A)
    b_raw, b = read_list(TXT_B)

    set_a = set(a)
    set_b = set(b)

    inter = sorted(set_a.intersection(set_b))

    print("TXT A:", TXT_A)
    print("TXT B:", TXT_B)
    print(f"A count = {len(set_a)} (raw lines: {len(a_raw)})")
    print(f"B count = {len(set_b)} (raw lines: {len(b_raw)})")
    print(f"Overlap count = {len(inter)}")

    if inter:
        print("\nFirst 50 overlapping filenames:")
        for x in inter[:50]:
            print("  ", x)
        # Optional: save full overlap list
        out = os.path.join(os.path.dirname(TXT_A), "overlap_list.txt")
        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(inter))
        print(f"\nSaved full overlap list to: {out}")
    else:
        print("✅ No overlap found.")

if __name__ == "__main__":
    main()
