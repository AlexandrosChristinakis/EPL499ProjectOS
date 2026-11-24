"""Check course-supplied Challenge A inputs without training or reading them aloud."""

import argparse
import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


EXPECTED_LABELS = {"train": {"0": 5250, "1": 5250}, "test": {"0": 1125, "1": 1125}}
EXPECTED_COLUMNS = {"id", "text", "label"}


@dataclass
class Split:
    label_counts: Counter[str]
    ids: set[str]
    text_hashes: set[bytes]


def read_split(path: Path) -> Split:
    split = Split(Counter(), set(), set())
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = reader.fieldnames or []
        if len(columns) != 3 or set(columns) != EXPECTED_COLUMNS:
            raise ValueError(f"{path.name}: expected exactly id, text and label")
        for row in reader:
            identifier, text, label = row["id"], row["text"], row["label"]
            where = f"{path.name}, line {reader.line_num}"
            if None in row or not identifier or not identifier.strip() or not text or not text.strip():
                raise ValueError(f"{where}: malformed or empty ID/text")
            if label not in {"0", "1"}:
                raise ValueError(f"{where}: label must be 0 or 1")
            if identifier in split.ids:
                raise ValueError(f"{where}: duplicate ID")
            split.ids.add(identifier)
            split.label_counts[label] += 1
            split.text_hashes.add(hashlib.sha256(text.encode("utf-8")).digest())
    return split


def check_overlap(train: Split, test: Split) -> None:
    if train.ids & test.ids:
        raise ValueError("train and validation contain overlapping IDs")
    if train.text_hashes & test.text_hashes:
        raise ValueError("train and validation contain identical text")


def audit(root: Path) -> dict[str, Split]:
    splits = {name: read_split(root / f"{name}.csv") for name in EXPECTED_LABELS}
    for name, split in splits.items():
        expected = EXPECTED_LABELS[name]
        if split.label_counts != expected:
            raise ValueError(f"{name}.csv: expected {expected}, got {dict(split.label_counts)}")
    check_overlap(splits["train"], splits["test"])
    return splits


def main() -> None:
    default = Path(__file__).resolve().parents[1] / "data" / "A"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=default)
    args = parser.parse_args()
    try:
        splits = audit(args.data_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Challenge A data check failed: {error}\n")
    for name, split in splits.items():
        print(f"{name}.csv: {len(split.ids):,} rows; label 0={split.label_counts['0']:,}, "
              f"label 1={split.label_counts['1']:,}; "
              f"{len(split.ids) - len(split.text_hashes):,} repeated text rows")
    print("No shared IDs or exact text between train and validation.")


if __name__ == "__main__":
    main()
