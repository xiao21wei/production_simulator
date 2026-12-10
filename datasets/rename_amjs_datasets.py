#!/usr/bin/env python3
"""Rename scheduling datasets to the AMJS family/sequence format.

The four benchmark families are assigned in this order:

    T1 = barnes
    T2 = brandimarte
    T3 = dauzere
    T4 = hurink

Within each family, the original sorted file order determines the three-digit
sequence number.  Every associated dataset directory keeps the same basename.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
MAPPING_PATH = ROOT / "AMJS.mapping.json"
FAMILY_CODES = {
    "barnes": "T1",
    "brandimarte": "T2",
    "dauzere": "T3",
    "hurink": "T4",
}
OLD_DATASET_RE = re.compile(
    r"^fjsp\.(?P<family>barnes|brandimarte|dauzere|hurink)\."
)
AMJS_DATASET_RE = re.compile(r"^AMJS\.T[1-4]\.\d{3}$")

STAGE_DIRS = (
    "raw",
    "add",
    "raw1",
    "add1",
    "raw2",
    "add2",
    "raw3",
    "add3",
    "delivery_cost",
    "delivery_cost1",
)
CONFIG_DIRS = tuple(
    f"{kind}/process_{process_id}"
    for kind in (
        "process_generation_configs",
        "material_configs",
        "material_consumption",
    )
    for process_id in range(1, 5)
)
DATASET_DIRS = tuple(ROOT / relative for relative in STAGE_DIRS + CONFIG_DIRS)
DATASET_MO_DIRS = (
    ROOT / "datasets_mo" / "raw" / "Barnes",
    ROOT / "datasets_mo" / "add" / "Barnes",
    ROOT / "datasets_mo" / "raw" / "Brandimarete",
    ROOT / "datasets_mo" / "add" / "Brandimarete",
)
TEXT_SUFFIXES = {".fjs", ".json", ".txt"}
REFERENCE_SUFFIXES = {".py", ".js", ".html", ".json", ".md", ".yaml", ".yml"}


def load_mapping() -> dict:
    if not MAPPING_PATH.is_file():
        raise FileNotFoundError(f"AMJS mapping not found: {MAPPING_PATH}")
    return json.loads(MAPPING_PATH.read_text(encoding="utf-8"))


def build_mapping() -> dict:
    raw_dir = ROOT / "raw"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    current_names = sorted(path.name for path in raw_dir.glob("*.fjs"))
    if current_names and all(
        AMJS_DATASET_RE.fullmatch(Path(name).stem)
        for name in current_names
    ):
        return load_mapping()

    family_sequences: dict[str, int] = {}
    instances = []
    for raw_path in sorted(raw_dir.glob("*.fjs")):
        match = OLD_DATASET_RE.match(raw_path.name)
        if match is None:
            raise ValueError(
                f"Unsupported dataset filename for AMJS migration: "
                f"{raw_path.name}"
            )
        family = match.group("family")
        sequence = family_sequences.get(family, 0) + 1
        family_sequences[family] = sequence
        stem = f"AMJS.{FAMILY_CODES[family]}.{sequence:03d}"
        instances.append(
            {
                "new_name": f"{stem}.fjs",
                "old_name": raw_path.name,
                "family": family,
                "family_code": FAMILY_CODES[family],
                "sequence": sequence,
            }
        )

    if not instances:
        raise ValueError(f"No .fjs datasets found under {raw_dir}")

    mapping = {
        "format_version": 1,
        "naming_rule": "AMJS.T{family}.{sequence:03d}.fjs",
        "directory_rule": (
            "All files associated with one instance use the same AMJS basename."
        ),
        "families": {
            code: family for family, code in FAMILY_CODES.items()
        },
        "instance_count": len(instances),
        "instances": instances,
    }
    MAPPING_PATH.write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return mapping


def _rename_file(old_path: Path, new_path: Path) -> None:
    if not old_path.exists():
        return
    if new_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing AMJS dataset: {new_path}"
        )
    old_path.rename(new_path)


def dataset_extension(directory: Path) -> str:
    return ".json" if directory.name.startswith("process_") else ".fjs"


def rename_dataset_files(mapping: dict) -> None:
    for item in mapping["instances"]:
        for directory in DATASET_DIRS:
            extension = dataset_extension(directory)
            _rename_file(
                directory / Path(item["old_name"]).with_suffix(extension).name,
                directory / Path(item["new_name"]).with_suffix(extension).name,
            )


def replacement_pairs(mapping: dict) -> list[tuple[str, str]]:
    pairs = []
    for item in mapping["instances"]:
        old_path = Path(item["old_name"])
        new_path = Path(item["new_name"])
        pairs.extend(
            (
                (old_path.name, new_path.name),
                (old_path.stem, new_path.stem),
                (old_path.with_suffix(".txt").name, new_path.with_suffix(".txt").name),
            )
        )
    return sorted(set(pairs), key=lambda pair: len(pair[0]), reverse=True)


def update_dataset_metadata(mapping: dict) -> None:
    pairs = replacement_pairs(mapping)
    metadata_paths = {
        ROOT / "manifest.json",
        ROOT / "followup_processes_manifest.json",
    }
    for path in metadata_paths:
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            updated = text
            for old, new in pairs:
                updated = updated.replace(old, new)
            if updated != text:
                path.write_text(updated, encoding="utf-8")

    for directory in DATASET_DIRS:
        for path in directory.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            text = path.read_text(encoding="utf-8")
            if "fjsp." not in text:
                continue
            updated = text
            for old, new in pairs:
                updated = updated.replace(old, new)
            if updated != text:
                path.write_text(updated, encoding="utf-8")


def update_code_references(mapping: dict) -> None:
    pairs = replacement_pairs(mapping)
    excluded = {
        *(path.relative_to(PROJECT_ROOT) for path in DATASET_DIRS),
        *(path.relative_to(PROJECT_ROOT) for path in DATASET_MO_DIRS),
        MAPPING_PATH.relative_to(PROJECT_ROOT),
    }
    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in REFERENCE_SUFFIXES:
            continue
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(PROJECT_ROOT)
        if any(
            relative.parts[:len(excluded_path.parts)] == excluded_path.parts
            for excluded_path in excluded
        ):
            continue
        text = path.read_text(encoding="utf-8")
        if "fjsp." not in text:
            continue
        updated = text
        for old, new in pairs:
            updated = updated.replace(old, new)
        if updated != text:
            path.write_text(updated, encoding="utf-8")


def validate(mapping: dict) -> None:
    expected_count = int(mapping["instance_count"])
    names_by_dir = {}
    for directory in DATASET_DIRS:
        names = sorted(path.name for path in directory.glob("*"))
        names_by_dir[directory.relative_to(ROOT)] = names
        expected_extension = dataset_extension(directory)
        expected_names = {
            Path(item["new_name"]).with_suffix(expected_extension).name
            for item in mapping["instances"]
        }
        actual_names = {
            name for name in names if Path(name).suffix == expected_extension
        }
        missing = expected_names - actual_names
        unexpected = actual_names - expected_names
        if missing or unexpected:
            raise ValueError(
                f"{directory}: missing={len(missing)} unexpected={len(unexpected)}"
            )
        if len(actual_names) != expected_count:
            raise ValueError(
                f"{directory}: expected {expected_count} files, "
                f"found {len(actual_names)}"
            )

    pairs = replacement_pairs(mapping)
    old_names = {old for old, _ in pairs}
    for directory in DATASET_DIRS:
        for path in directory.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            text = path.read_text(encoding="utf-8")
            if "fjsp." not in text:
                continue
            if any(old in text for old in old_names):
                raise ValueError(f"Old dataset reference remains in {path}")

    print(
        f"validated {expected_count} AMJS instances across "
        f"{len(DATASET_DIRS)} main dataset directories"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rename FJSP datasets to the AMJS naming convention."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the AMJS migration without modifying files.",
    )
    args = parser.parse_args()

    mapping = (
        load_mapping()
        if args.check or MAPPING_PATH.is_file()
        else build_mapping()
    )
    if not args.check:
        if not MAPPING_PATH.is_file():
            mapping = build_mapping()
        rename_dataset_files(mapping)
        update_dataset_metadata(mapping)
        update_code_references(mapping)
    validate(mapping)


if __name__ == "__main__":
    main()
