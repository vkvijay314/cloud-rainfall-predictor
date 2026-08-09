import os

base = os.path.dirname(os.path.abspath(__file__))

for split in ["train", "val"]:
    print(f"\n=== {split.upper()} ===")
    split_dir = os.path.join(base, "dataset", split)
    total = 0
    for cls in sorted(os.listdir(split_dir)):
        cls_dir = os.path.join(split_dir, cls)
        if os.path.isdir(cls_dir):
            count = len([f for f in os.listdir(cls_dir) if os.path.isfile(os.path.join(cls_dir, f))])
            total += count
            print(f"  {cls:25s} {count:4d} images")
    print(f"  {'TOTAL':25s} {total:4d} images")
