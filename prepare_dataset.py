
import random
import shutil
from pathlib import Path

# Project directories
PROJECT = Path(__file__).parent
PCB_ROOT = PROJECT / "raw_dataset" / "DeepPCB-master" / "PCBData"
OUTPUT = PROJECT / "dataset"

random.seed(42)

def main():
    trainval_file = PCB_ROOT / "trainval.txt"

    if not trainval_file.exists():
        raise FileNotFoundError(
            f"Cannot find {trainval_file}. Check your DeepPCB folder."
        )

    # Read official training/validation image pairs
    entries = [
        line.strip().split()
        for line in trainval_file.read_text().splitlines()
        if line.strip()
    ]

    random.shuffle(entries)

    # Split by PCB pair, not by individual image
    split_index = int(len(entries) * 0.8)
    splits = {
        "train": entries[:split_index],
        "val": entries[split_index:]
    }

    # Create class folders
    for split in ["train", "val"]:
        for category in ["Defective", "Non_Defective"]:
            (OUTPUT / split / category).mkdir(
                parents=True, exist_ok=True
            )

    copied = {"train": 0, "val": 0}
    skipped = []

    for split, pairs in splits.items():
        for image_rel, annotation_rel in pairs:

            # Example image_rel:
            # group00041/00041/00041000.jpg
            image_path = PCB_ROOT / image_rel
            annotation_path = PCB_ROOT / annotation_rel

            image_stem = image_path.stem
            image_dir = image_path.parent

            # Construct the actual paired images
            test_image = image_dir / f"{image_stem}_test.jpg"
            template_image = image_dir / f"{image_stem}_temp.jpg"

            if not test_image.exists() or not template_image.exists():
                skipped.append(image_stem)
                continue

            if not annotation_path.exists():
                skipped.append(image_stem)
                continue

            # Test image = defective
            # Template image = non-defective
            defective_destination = (
                OUTPUT / split / "Defective" /
                f"{image_stem}_test.jpg"
            )

            normal_destination = (
                OUTPUT / split / "Non_Defective" /
                f"{image_stem}_temp.jpg"
            )

            shutil.copy2(test_image, defective_destination)
            shutil.copy2(template_image, normal_destination)

            copied[split] += 1

    print("\nDATASET PREPARATION COMPLETE")
    print("--------------------------------")
    print("Training pairs:", copied["train"])
    print("Validation pairs:", copied["val"])
    print("Skipped pairs:", len(skipped))

    print("\nFinal dataset location:", OUTPUT)

    for split in ["train", "val"]:
        for category in ["Defective", "Non_Defective"]:
            folder = OUTPUT / split / category
            print(f"{split}/{category}: {len(list(folder.glob('*.jpg')))} images")

    if skipped:
        print("\nSome files were skipped. Check the dataset paths.")

if __name__ == "__main__":
    main()
