#!/usr/bin/env python3
"""Extract only the simultaneous-error count from the large MAIN 7z archive.

The released text files use fixed-width 750-byte records.  Reading only the
last numeric field avoids materialising roughly 41 GB of CSV data on disk.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np


ROWS_PER_DATASET = 600_000
RECORD_BYTES = 750


def read_exact(stream, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError(f"archive ended with {remaining} bytes still expected")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def decode_totals(block: bytes) -> np.ndarray:
    records = np.frombuffer(block, dtype=np.uint8).reshape(-1, RECORD_BYTES)
    field = records[:, -25:]
    leading = field[:, 0] - ord("0")
    decimal = field[:, 2] - ord("0")
    exponent = field[:, 23] - ord("0")
    totals = np.where(exponent == 1, 10 * leading + decimal, leading)
    return totals.astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", default="MAIN_DATASETS.7z")
    parser.add_argument("--output", default="analysis_results/main_totals.npz")
    args = parser.parse_args()

    archive = Path(args.archive)
    members_text = subprocess.check_output(
        ["7z", "l", "-ba", str(archive)], text=True
    )
    members = [
        line.split()[-1]
        for line in members_text.splitlines()
        if line.rstrip().endswith(".csv")
    ]
    all_totals = np.empty((len(members), ROWS_PER_DATASET), dtype=np.uint8)

    process = subprocess.Popen(
        ["7z", "x", "-so", str(archive)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    rows_per_block = 100_000
    for dataset_index, member in enumerate(members):
        for start in range(0, ROWS_PER_DATASET, rows_per_block):
            raw = read_exact(process.stdout, rows_per_block * RECORD_BYTES)
            all_totals[dataset_index, start : start + rows_per_block] = decode_totals(raw)
        print(f"{dataset_index + 1:02d}/{len(members)} {member}", flush=True)

    trailing = process.stdout.read(1)
    stderr = process.stderr.read().decode(errors="replace") if process.stderr else ""
    return_code = process.wait()
    if return_code != 0 or trailing:
        raise RuntimeError(
            f"7z failed or emitted unexpected trailing data (code={return_code}): {stderr}"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, totals=all_totals, members=np.asarray(members))
    print(f"saved {all_totals.shape} totals to {output}")


if __name__ == "__main__":
    main()
