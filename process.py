"""Prepare HMix position and displacement windows from pre-split aircraft tracks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


DEFAULT_ROOT = Path("data/trajair/7days4/processed_data")
HISTORY, FUTURE = 12, 24
SAMPLE_STEP = 5
WINDOW_ROWS = (HISTORY + FUTURE) * SAMPLE_STEP


def read_scene(path):
    """Read frame, aircraft ID and local x/y/z. Ignore any auxiliary features."""
    try:
        scene = pd.read_csv(
            path,
            sep=r"\s*,\s*|\s+",
            header=None,
            usecols=range(5),
            engine="python",
        )
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=range(5))
    except (ValueError, pd.errors.ParserError) as exc:
        raise ValueError(f"Cannot parse {path}: {exc}") from exc

    if scene.isna().any().any():
        raise ValueError(f"Missing frame, aircraft ID or position in {path}")
    return scene


def load_windows(directory):
    """Keep the file's row order within each aircraft, including gaps in time."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing split directory: {directory}")

    positions, displacements = [], []
    for path in sorted(directory.glob("*.txt")):
        scene = read_scene(path)
        for aircraft, track in scene.groupby(1):
            if len(track) < WINDOW_ROWS:
                continue
            xyz = track[[2, 3, 4]].to_numpy(dtype=np.float64)
            if not np.isfinite(xyz).all():
                raise ValueError(f"Invalid position for aircraft {aircraft} in {path}")

            # Slide by one raw row, then sample offsets 0, 5, ..., 175.
            windows = sliding_window_view(xyz, WINDOW_ROWS, axis=0)
            points = windows[:, :, ::SAMPLE_STEP].transpose(0, 2, 1)
            delta = np.diff(points, axis=1)
            # Repeat the first observed step at the start of each history.
            delta = np.concatenate([delta[:, :1], delta], axis=1)
            positions.append(np.ascontiguousarray(points, dtype=np.float32))
            displacements.append(np.ascontiguousarray(delta, dtype=np.float32))

    if not positions:
        raise ValueError(
            f"No usable windows in {directory}. Expected headerless .txt files "
            f"with at least {WINDOW_ROWS} rows for one aircraft in one file."
        )
    return np.concatenate(positions), np.concatenate(displacements)


def history_stats(values):
    history = values[:, :HISTORY].reshape(-1, 3)
    mean = history.mean(axis=0)
    std = history.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def process(data_root, output_dir):
    splits = ["train", "test"]
    if (data_root / "val").is_dir():
        splits.insert(1, "val")
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in splits:
        xyz, delta = load_windows(data_root / split)
        if split == "train":
            mean_xyz, std_xyz = history_stats(xyz)
            mean_vel, std_vel = history_stats(delta)
            params = {
                "mean_xyz": mean_xyz.tolist(),
                "std_xyz": std_xyz.tolist(),
                "mean_vel": mean_vel.tolist(),
                "std_vel": std_vel.tolist(),
                "columns": ["x", "y", "z"],
            }
            with (output_dir / "scaler_params.json").open("w", encoding="utf-8") as f:
                json.dump(params, f, indent=2)
                f.write("\n")

        # The _vel suffix denotes displacement per sampled step.
        xyz = (xyz - mean_xyz) / std_xyz
        delta = (delta - mean_vel) / std_vel
        for suffix, values in [("", xyz), ("_vel", delta)]:
            np.save(output_dir / f"{split}_x{suffix}.npy", values[:, :HISTORY])
            np.save(output_dir / f"{split}_y{suffix}.npy", values[:, HISTORY:])
        print(f"{split}: {len(xyz):,} windows")
    print(f"Saved arrays and scaler parameters to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=DEFAULT_ROOT,
        help="Directory with train/, test/ and optional val/ (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Output directory (default: the data root)."
    )
    args = parser.parse_args()
    try:
        process(args.data_root, args.output_dir or args.data_root)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
