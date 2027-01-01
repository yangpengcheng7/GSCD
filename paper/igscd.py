"""Manuscript IGSCD. Only the explicit run action starts a benchmark fit."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
PROTOCOL = json.loads((PAPER / "paper_protocol.json").read_text(encoding="utf-8"))


def check_protocol(protocol):
    """Check the release contract before constructing a command."""
    if protocol["complete"] != "IGSCD" or protocol["initial"] != "Arc+Cosine":
        raise ValueError("Unexpected output identity")
    for name, counts in {"starmap": (339, 336, 13, 1), "cosmx": (55448, 54998, 15, 232)}.items():
        record = protocol["benchmarks"][name]
        for key, expected in zip(("input", "scored", "types", "groups"), counts):
            if record.get(key) != expected:
                raise ValueError(f"{name}: expected {key}={expected}, found {record.get(key)}")
    flags = protocol["fixed_flags"]
    if protocol.get("seeds") != [11, 22, 33, 44, 55]:
        raise ValueError("Unexpected benchmark seeds")
    for key, value in [("group-key", "sample_id"), ("marker-top-n", 50), ("smooth-alpha", 1),
                       ("temperature", 0.1), ("reference", "external"), ("scale", "visium_like"),
                       ("epochs", 400), ("max-ref-cells-per-type", 500), ("arc-s", 16), ("arc-m", 0.3)]:
        if flags.get(key) != value:
            raise ValueError(f"Expected {key}={value}")
    columns = protocol["table_columns"]
    if (columns.get("IGSCD") != "prop_GSCD.csv.gz" or
            columns.get("Arc+Cosine") != "prop_GSCD_raw.csv.gz"):
        raise ValueError("Primary and initial output filenames must match the driver")


def verify_files():
    """Verify the pinned benchmark sources and paper entry points, allowing Git text line endings."""
    manifest = (PAPER / "manifest.sha256").read_text(encoding="utf-8").splitlines()
    if len({line.split("  ", 1)[-1] for line in manifest}) != 37 or len(manifest) != 37:
        raise ValueError("The source manifest must cover 34 core files and 3 paper files")
    for line in manifest:
        digest, rel = line.split("  ", 1)
        blob = (ROOT / rel).read_bytes()
        if digest not in (hashlib.sha256(blob).hexdigest(),
                          hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest()):
            raise ValueError(f"Source checksum mismatch: {rel}")
    return len(manifest)


def check_observations(ids, labels, coordinates, truth_ids, expected):
    """Validate the prepared grid. Input columns are in the target's row order."""
    n = expected["input"]
    if len(ids) != n or len(set(ids)) != n or any(not x.strip() for x in ids):
        raise ValueError("Unexpected spot count, duplicate IDs or empty IDs")
    if len(truth_ids) != n or set(truth_ids) != set(ids):
        raise ValueError("Annotation IDs must match target IDs one to one")
    if len(labels) != n or any(not x.strip() for x in labels):
        raise ValueError("Every spot needs a sample_id")
    if len(set(labels)) != expected["groups"]:
        raise ValueError(f"Expected {expected['groups']} distinct sample_id groups")
    # The public grid builder embeds the sample + field identifier in each spot ID.
    for spot, label in zip(ids, labels):
        if not spot.startswith(label + "__visium_like__x"):
            raise ValueError("sample_id disagrees with the field encoded by the grid builder")
    if len(coordinates) != n or any(
        len(row) != 2 or not all(math.isfinite(float(v)) for v in row) for row in coordinates
    ):
        raise ValueError("Expected two finite coordinates per spot")


def validate_fields(data_root, dataset):
    """Read input metadata only. No graph construction, marker selection or fitting."""
    import anndata as ad
    from scripts.run_gscd import dataset_paths, require_inputs

    flags = PROTOCOL["fixed_flags"]
    paths = dataset_paths(data_root, dataset, flags["scale"])
    require_inputs(paths, flags["reference"])
    expected = PROTOCOL["benchmarks"][dataset]
    tissue = ad.read_h5ad(paths["target"], backed="r")
    try:
        key = flags["group-key"]
        if key not in tissue.obs or tissue.obs[key].isna().any():
            raise ValueError(f"Missing {key}. Independent tissue fields require separate graphs.")
        if "spatial" not in tissue.obsm or tissue.obsm["spatial"].shape != (tissue.n_obs, 2):
            raise ValueError("Expected a spatial coordinate pair for each target spot")
        with paths["truth"].open(encoding="utf-8-sig", newline="") as handle:
            fields = csv.reader(handle)
            next(fields, None)
            truth_ids = [row[0] for row in fields if row]
        check_observations(list(tissue.obs_names), list(tissue.obs[key].astype(str)),
                           tissue.obsm["spatial"].tolist(), truth_ids, expected)
    finally:
        tissue.file.close()


def plan(series, dataset, seed, data, output):
    """Build a command without running it. The two series have different output roots."""
    flags = PROTOCOL["fixed_flags"]
    out = output.resolve() / series
    runner = ROOT / "scripts/run_gscd.py" if series == "full" else PAPER / "table1_driver.py"
    command = [sys.executable, "-B", str(runner), "--dataset", dataset,
               "--seed", str(seed), "--data-root", str(data.resolve()), "--output-root", str(out)]
    if series == "full":
        for key, value in flags.items():
            command.extend(["--" + key, str(value)])
    destination = out / dataset / flags["scale"] / flags["reference"] / f"seed_{seed}"
    return command, destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "plan", "validate", "run"], nargs="?", default="check")
    parser.add_argument("--dataset", choices=PROTOCOL["benchmarks"], default="starmap")
    parser.add_argument("--seed", type=int, choices=PROTOCOL["seeds"], default=11)
    parser.add_argument("--series", choices=["full", "table1"], default="full")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/runs/paper")
    args = parser.parse_args(argv)
    check_protocol(PROTOCOL)
    count = verify_files()
    if args.action == "check":
        print(f"Verified {count} files and two benchmark definitions. No study data read or model run.")
        return 0

    command, destination = plan(args.series, args.dataset, args.seed, args.data_root, args.output_root)
    if args.action == "plan":
        print("Plan only. For execution use this launcher with the run action.")
        print("Driver:", shlex.join(command))
        for label in (PROTOCOL["initial"], PROTOCOL["complete"]):
            print(label, destination / PROTOCOL["table_columns"][label])
        return 0

    if os.name != "posix":
        parser.error("The benchmark adapter requires a POSIX environment.")
    if args.action == "run" and destination.exists():
        raise FileExistsError(f"Choose a fresh output directory. Found {destination}")
    sys.path.insert(0, str(ROOT))
    validate_fields(args.data_root.resolve(), args.dataset)
    if args.action == "validate":
        print("Target IDs, coordinates and sample_id groups checked. No fit started.")
        return 0

    return subprocess.call(command, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)))


if __name__ == "__main__":
    sys.exit(main())
