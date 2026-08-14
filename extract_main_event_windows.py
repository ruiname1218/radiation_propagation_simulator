#!/usr/bin/env python3
"""Extract compact real-event windows from the solid MAIN 7z archive.

MAIN has 27 measured-bit columns but only 26 published coordinates.  The
result therefore preserves all 27 channels and is intended for temporal,
strength, and decay validation, not coordinate-based spatial validation.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from extract_main_totals import RECORD_BYTES, ROWS_PER_DATASET, decode_totals, read_exact


DT_MS = 0.1
MEASURED_QUBITS = 27
FIELDS_PER_RECORD = 30


def discard_exact(stream, size: int) -> None:
    remaining = size
    while remaining:
        block = stream.read(min(remaining, 8 * 1024 * 1024))
        if not block:
            raise EOFError(f"archive ended with {remaining} bytes still to discard")
        remaining -= len(block)


def decode_errors(block: bytes) -> np.ndarray:
    records = np.frombuffer(block, dtype=np.uint8).reshape(-1, RECORD_BYTES)
    fields = records.reshape(-1, FIELDS_PER_RECORD, RECORD_BYTES // FIELDS_PER_RECORD)
    measured = fields[:, 2:-1, 0] - ord("0")
    totals = decode_totals(block)
    if not np.array_equal(measured.sum(axis=1), totals):
        raise ValueError("decoded MAIN bit columns do not sum to the recorded total")
    return (1 - measured).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", default="MAIN_DATASETS.7z")
    parser.add_argument("--events", default="analysis_results/main_events.csv")
    parser.add_argument("--output", default="real_event_bank/main_strong_events.npz")
    parser.add_argument("--metadata", default="real_event_bank/main_strong_events.csv")
    parser.add_argument("--matched-height", type=float, default=4.0)
    parser.add_argument("--pre-ms", type=float, default=20.0)
    parser.add_argument("--post-ms", type=float, default=100.0)
    args = parser.parse_args()

    pre_rows = int(round(args.pre_ms / DT_MS))
    post_rows = int(round(args.post_ms / DT_MS))
    window_rows = pre_rows + post_rows
    events = pd.read_csv(args.events)
    events = events[events.matched_height >= args.matched_height].copy()
    events["onset_cycle"] = np.rint(events.time_s * 1000 / DT_MS).astype(int)
    events["window_start_cycle"] = events.onset_cycle - pre_rows
    events["window_end_cycle"] = events.onset_cycle + post_rows
    inside = (events.window_start_cycle >= 0) & (events.window_end_cycle <= ROWS_PER_DATASET)
    events = events[inside].sort_values(["dataset", "onset_cycle"]).reset_index(drop=True)

    members_archive = np.load("analysis_results/main_totals.npz", allow_pickle=False)
    members = members_archive["members"].astype(str)
    windows = np.empty((len(events), window_rows, MEASURED_QUBITS), dtype=np.uint8)

    process = subprocess.Popen(
        ["7z", "x", "-so", str(Path(args.archive))],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    for dataset_index, member in enumerate(members):
        cursor = 0
        selected = events[events.dataset == dataset_index]
        for event_index, event in selected.iterrows():
            start = int(event.window_start_cycle)
            end = int(event.window_end_cycle)
            discard_exact(process.stdout, (start - cursor) * RECORD_BYTES)
            raw = read_exact(process.stdout, (end - start) * RECORD_BYTES)
            windows[event_index] = decode_errors(raw)
            cursor = end
        discard_exact(process.stdout, (ROWS_PER_DATASET - cursor) * RECORD_BYTES)
        print(f"{dataset_index + 1:02d}/{len(members)} {member}: {len(selected)} events", flush=True)

    trailing = process.stdout.read(1)
    stderr = process.stderr.read().decode(errors="replace") if process.stderr else ""
    return_code = process.wait()
    if return_code != 0 or trailing:
        raise RuntimeError(
            f"7z failed or emitted unexpected trailing data (code={return_code}): {stderr}"
        )

    time_ms = (np.arange(window_rows) - pre_rows) * DT_MS
    baseline = windows[:, :pre_rows].mean(axis=(1, 2))
    early = windows[:, pre_rows : pre_rows + int(5 / DT_MS)].mean(axis=(1, 2))
    events.insert(0, "real_event_id", np.arange(len(events)))
    events["qubit_count"] = MEASURED_QUBITS
    events["dt_ms"] = DT_MS
    events["baseline_error_fraction"] = baseline
    events["first_5ms_error_fraction"] = early
    events["coordinate_status"] = "unknown_for_one_of_27_channels"

    output = Path(args.output)
    metadata = Path(args.metadata)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        observations=windows,
        time_ms=time_ms,
        source_dataset=events.dataset.to_numpy(),
        onset_cycle=events.onset_cycle.to_numpy(),
    )
    events.to_csv(metadata, index=False)
    audit = {
        "real_event_count": len(events),
        "source": "MAIN_DATASETS.7z",
        "selection": f"matched_height >= {args.matched_height}",
        "window_ms": [-args.pre_ms, args.post_ms],
        "sampling_interval_ms": DT_MS,
        "measured_channels": MEASURED_QUBITS,
        "independence": "200 ms detector refractory period; extracted windows are 120 ms",
        "allowed_uses": ["temporal profile", "strength", "decay"],
        "disallowed_uses": ["wavefront speed", "coordinate-based spatial profile"],
        "reason": "MAIN has 27 measured channels but only 26 published coordinates",
    }
    (output.parent / "main_event_bank_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"saved {len(events)} independent real-event windows to {output}")


if __name__ == "__main__":
    main()
