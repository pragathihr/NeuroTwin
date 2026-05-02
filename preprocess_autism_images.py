"""Preprocess the Roboflow autism images dataset.

This script reads TensorFlow Object Detection CSV annotations from
"autism images/train/_annotations.csv", "autism images/valid/_annotations.csv",
and "autism images/test/_annotations.csv" and produces:

- normalized CSV summary files
- optional YOLO-format label files
- class-to-index mapping
- dataset metadata summary

Use this if you want to prepare the Roboflow export for PyTorch / YOLO training.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image


EXPECTED_COLUMNS = ["filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"]


def load_annotations(csv_path: Path):
    rows = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in EXPECTED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Annotation CSV {csv_path} is missing columns: {missing}")

        for record in reader:
            filename = record["filename"].strip()
            width = int(record["width"])
            height = int(record["height"])
            xmin = float(record["xmin"])
            ymin = float(record["ymin"])
            xmax = float(record["xmax"])
            ymax = float(record["ymax"])
            class_name = record["class"].strip()

            rows.append(
                {
                    "filename": filename,
                    "width": width,
                    "height": height,
                    "class": class_name,
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax,
                }
            )
    return rows


def normalize_annotations(rows):
    normalized = []
    for row in rows:
        width = row["width"]
        height = row["height"]
        x_center = (row["xmin"] + row["xmax"]) / 2.0
        y_center = (row["ymin"] + row["ymax"]) / 2.0
        box_width = row["xmax"] - row["xmin"]
        box_height = row["ymax"] - row["ymin"]

        normalized_row = {
            **row,
            "x_center": x_center,
            "y_center": y_center,
            "box_width": box_width,
            "box_height": box_height,
            "x_center_norm": x_center / width,
            "y_center_norm": y_center / height,
            "box_width_norm": box_width / width,
            "box_height_norm": box_height / height,
        }
        normalized.append(normalized_row)
    return normalized


def validate_image_size(image_path: Path, expected_size):
    with Image.open(image_path) as img:
        return img.size == expected_size, img.size


def build_class_map(rows):
    classes = sorted({row["class"] for row in rows})
    return {name: idx for idx, name in enumerate(classes)}


def ensure_image_files_exist(rows, image_dir: Path):
    missing_files = []
    filenames = sorted({row["filename"] for row in rows})
    for filename in filenames:
        if not (image_dir / filename).exists():
            missing_files.append(filename)
    return missing_files


def save_yolo_labels(rows, image_dir: Path, labels_dir: Path, class_map):
    labels_dir.mkdir(parents=True, exist_ok=True)
    grouped = {}
    for row in rows:
        grouped.setdefault(row["filename"], []).append(row)

    for filename, group in grouped.items():
        image_path = image_dir / filename
        if not image_path.exists():
            continue

        txt_path = labels_dir / f"{Path(filename).stem}.txt"
        lines = []
        for row in group:
            class_id = class_map[row["class"]]
            x_center = row["x_center_norm"]
            y_center = row["y_center_norm"]
            box_width = row["box_width_norm"]
            box_height = row["box_height_norm"]
            lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}")

        txt_path.write_text("\n".join(lines), encoding="utf-8")


def process_split(split_name: str, root_dir: Path, output_root: Path, output_format: str) -> dict:
    annotation_csv = root_dir / split_name / "_annotations.csv"
    image_dir = root_dir / split_name

    if not annotation_csv.exists():
        raise FileNotFoundError(f"Expected annotation file not found: {annotation_csv}")
    if not image_dir.exists():
        raise FileNotFoundError(f"Expected image folder not found: {image_dir}")

    rows = load_annotations(annotation_csv)
    rows = normalize_annotations(rows)
    class_map = build_class_map(rows)

    missing_images = ensure_image_files_exist(rows, image_dir)
    if missing_images:
        raise FileNotFoundError(
            f"Missing {len(missing_images)} images for split {split_name}: {missing_images[:10]}"
        )

    output_split = {
        "split": split_name,
        "image_dir": str(image_dir.resolve()),
        "annotation_csv": str(annotation_csv.resolve()),
        "rows": len(rows),
        "images": len({row["filename"] for row in rows}),
        "classes": class_map,
    }

    processed_dir = output_root / split_name
    processed_dir.mkdir(parents=True, exist_ok=True)

    if output_format in {"csv", "both"}:
        csv_out = output_root / f"{split_name}_annotations_normalized.csv"
        fieldnames = [
            "filename",
            "width",
            "height",
            "class",
            "xmin",
            "ymin",
            "xmax",
            "ymax",
            "x_center",
            "y_center",
            "box_width",
            "box_height",
            "x_center_norm",
            "y_center_norm",
            "box_width_norm",
            "box_height_norm",
        ]
        with csv_out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        output_split["normalized_csv"] = str(csv_out.resolve())

    if output_format in {"yolo", "both"}:
        labels_dir = output_root / "labels" / split_name
        save_yolo_labels(rows, image_dir, labels_dir, class_map)
        output_split["yolo_labels_dir"] = str(labels_dir.resolve())

    return output_split


def validate_all_images(root_dir: Path, expected_width: int, expected_height: int):
    issues = defaultdict(list)
    for split_name in ["train", "valid", "test"]:
        image_dir = root_dir / split_name
        if not image_dir.exists():
            continue
        for image_path in sorted(image_dir.glob("*.jpg")):
            ok, actual_size = validate_image_size(image_path, (expected_width, expected_height))
            if not ok:
                issues[split_name].append(
                    {
                        "image": str(image_path.relative_to(root_dir)),
                        "actual_size": f"{actual_size[0]}x{actual_size[1]}",
                    }
                )
    return issues


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess autism images Roboflow dataset")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("autism images"),
        help="Path to the autism images root folder containing train/valid/test",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("autism_images_processed"),
        help="Path where processed CSV and YOLO label files will be written",
    )
    parser.add_argument(
        "--format",
        choices=["csv", "yolo", "both"],
        default="both",
        help="Output format for preprocessed annotations",
    )
    parser.add_argument(
        "--validate-images",
        action="store_true",
        help="Validate that every image exists and matches the expected image size",
    )
    parser.add_argument(
        "--expected-width",
        type=int,
        default=640,
        help="Expected width for images in the dataset",
    )
    parser.add_argument(
        "--expected-height",
        type=int,
        default=640,
        help="Expected height for images in the dataset",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    splits = ["train", "valid", "test"]
    dataset_summary = {
        "source_root": str(args.dataset_root.resolve()),
        "output_root": str(output_root.resolve()),
        "format": args.format,
        "splits": {},
    }

    if args.validate_images:
        issues = validate_all_images(args.dataset_root, args.expected_width, args.expected_height)
        dataset_summary["validation_issues"] = issues
        if any(issues.values()):
            print("Image size validation found issues:")
            for split, bad in issues.items():
                print(f" {split}: {len(bad)} invalid images")
            print("Continuing processing after reporting issues.")

    for split_name in splits:
        try:
            split_info = process_split(split_name, args.dataset_root, output_root, args.format)
            dataset_summary["splits"][split_name] = split_info
            print(f"Processed split {split_name}: {split_info['rows']} rows, {split_info['images']} images")
        except FileNotFoundError as error:
            print(f"Skipping split {split_name}: {error}")

    summary_path = output_root / "dataset_summary.json"
    summary_path.write_text(json.dumps(dataset_summary, indent=2), encoding="utf-8")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
