#!/usr/bin/env python3
"""Populate model-test delivery rows in datasets/delivery_cost1."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path

try:
    from . import create_ins
except ImportError:
    import create_ins


ROOT = Path(__file__).resolve().parent
RAW_ROOT = ROOT / "raw"
SOURCE_ADD_ROOT = ROOT / "datasets_mo" / "add"
TARGET_ROOT = ROOT / "delivery_cost1"
MAPPING_PATH = ROOT / "AMJS.mapping.json"
DELIVERY_HEADER = (
    "# priority ready_time due_time earliness_cost tardiness_cost"
)
SOURCE_FAMILIES = {
    "Barnes": "barnes",
    "Brandimarete": "brandimarte",
}


def load_dataset_mapping() -> dict:
    return json.loads(MAPPING_PATH.read_text(encoding="utf-8"))


def read_nonempty_lines(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def resolve_target_raw(source_path: Path) -> Path:
    family_dir = source_path.parent.name
    benchmark = SOURCE_FAMILIES.get(family_dir)
    if benchmark is None:
        raise ValueError(f"Unsupported dataset family: {family_dir}")

    mapping = load_dataset_mapping()
    stem = source_path.stem
    if family_dir == "Barnes":
        old_prefix = f"fjsp.{benchmark}.{stem}."
    else:
        match = re.fullmatch(r"BrandimarteMk(\d+)", stem)
        if match is None:
            raise ValueError(f"Unsupported Brandimarte instance: {stem}")
        old_prefix = (
            f"fjsp.{benchmark}.Mk{int(match.group(1)):02d}."
        )

    candidates = [
        RAW_ROOT / item["new_name"]
        for item in mapping["instances"]
        if item["family"] == benchmark
        and item["old_name"].startswith(old_prefix)
        and (RAW_ROOT / item["new_name"]).is_file()
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"{source_path}: expected one target raw instance for "
            f"{old_prefix}, found {len(candidates)}"
        )
    return candidates[0]


def parse_shape(raw_path: Path) -> tuple[int, int]:
    header = read_nonempty_lines(raw_path)[0].split()
    if len(header) < 2:
        raise ValueError(f"{raw_path}: invalid raw header")
    return int(header[0]), int(header[1])


def delivery_text(source_path: Path, target_raw: Path) -> str:
    num_jobs, _ = parse_shape(target_raw)
    source_raw = (
        ROOT
        / "datasets_mo"
        / "raw"
        / source_path.parent.name
        / source_path.name
    )
    source_num_jobs, source_num_machines = parse_shape(source_raw)
    if source_num_jobs != num_jobs:
        raise ValueError(
            f"{source_path}: source/target Job count mismatch for "
            f"{target_raw.name}: {source_num_jobs} != {num_jobs}"
        )

    add_lines = read_nonempty_lines(source_path)
    expected_lines = source_num_jobs * 2 + source_num_machines * 2
    if len(add_lines) != expected_lines:
        raise ValueError(
            f"{source_path}: expected {expected_lines} data rows, "
            f"found {len(add_lines)}"
        )

    return format_delivery_rows(
        add_lines[num_jobs:num_jobs * 2],
        source_path,
    )


def format_delivery_rows(rows: list[str], source_path: Path) -> str:
    parsed_rows = []
    for row_index, row in enumerate(rows, start=1):
        values = row.split()
        if len(values) != 5:
            raise ValueError(
                f"{source_path}: delivery row {row_index} must contain "
                f"5 values, found {len(values)}"
            )
        try:
            numeric_values = [float(value) for value in values]
        except ValueError as exc:
            raise ValueError(
                f"{source_path}: delivery row {row_index} is not numeric"
            ) from exc
        if any(value < 0 for value in numeric_values):
            raise ValueError(
                f"{source_path}: delivery row {row_index} has a "
                "negative value"
            )
        parsed_rows.append("\t".join(values))

    return DELIVERY_HEADER + "\n" + "\n".join(parsed_rows) + "\n"


def generated_delivery_text(raw_path: Path) -> str:
    """Generate delivery rows with the legacy create_ins.py algorithm."""
    num_jobs, _ = parse_shape(raw_path)
    with tempfile.TemporaryDirectory(
        prefix="delivery_cost1_generate_"
    ) as temp_dir:
        generated_path = Path(temp_dir) / raw_path.name
        create_ins.create_instance(
            str(raw_path),
            str(generated_path),
            42,
        )
        generated_lines = read_nonempty_lines(generated_path)
    return format_delivery_rows(
        generated_lines[num_jobs:num_jobs * 2],
        raw_path,
    )


def collect_sources() -> list[tuple[Path, Path]]:
    sources = []
    for family_dir in sorted(SOURCE_ADD_ROOT.iterdir()):
        if not family_dir.is_dir():
            continue
        for source_path in sorted(family_dir.glob("*.fjs")):
            sources.append(
                (
                    source_path,
                    RAW_ROOT / resolve_target_raw(source_path).name,
                )
            )
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Extract delivery rows from datasets_mo/add and write "
            "datasets/delivery_cost1 using the main dataset filenames."
        )
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify delivery_cost1 without writing files.",
    )
    args = parser.parse_args()

    sources = {
        target_raw.name: source_path
        for source_path, target_raw in collect_sources()
    }
    raw_paths = sorted(RAW_ROOT.glob("*.fjs"))
    if not raw_paths:
        raise SystemExit(f"No raw datasets found under {RAW_ROOT}")

    if not args.check:
        TARGET_ROOT.mkdir(parents=True, exist_ok=True)

    mismatches = []
    generated_count = 0
    for target_raw in raw_paths:
        source_path = sources.get(target_raw.name)
        if source_path is None:
            expected = generated_delivery_text(target_raw)
            generated_count += 1
        else:
            expected = delivery_text(source_path, target_raw)
        target_path = TARGET_ROOT / target_raw.name
        if args.check:
            if (
                not target_path.is_file()
                or target_path.read_text(encoding="utf-8") != expected
            ):
                mismatches.append(str(target_path))
            continue
        target_path.write_text(expected, encoding="utf-8")

    if mismatches:
        raise SystemExit(
            "delivery_cost1 check failed for:\n"
            + "\n".join(mismatches[:20])
        )
    print(
        f"checked={args.check} files={len(raw_paths)} "
        f"copied={len(sources)} generated={generated_count} "
        f"target={TARGET_ROOT}"
    )


if __name__ == "__main__":
    main()
