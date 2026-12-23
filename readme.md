# HMix: Temporally Coupled Diffusion for Multimodal Aircraft Trajectory Prediction

HMix generates multiple plausible 3D flight paths from an aircraft's recent ADS-B track. It uses 12 observed positions and their stepwise displacements to predict the next 24 positions, covering a nominal forecast horizon of 120 seconds.

**Code availability.** This release includes the data preprocessing script and its dependencies. We plan to release the full HMix implementation upon acceptance.

## Installation

Use Python 3.10 or later. Preprocessing runs on CPU.

```bash
git clone https://github.com/RebelliousZC/HMIX.git
cd HMIX
python -m pip install -r requirement.txt
```

## Data preparation

Download the processed trajectory files from the dataset pages below. Run the script separately for each subset so that each has its own normalization statistics.

| Dataset | Subset | Scene files |
| --- | --- | --- |
| [TrajAir](https://theairlab.org/trajair/) | KBTP, `7days1` through `7days4` | Keep the supplied `processed_data/train/` and `processed_data/test/` splits. |
| [TartanAviation](https://theairlab.org/tartanaviation/) | KAGC | Place files 1–500 in `train/`, 501–600 in `val/`, and 601–700 in `test/`. |

Pass the directory containing the split folders to `--data-root`. Each scene is a headerless `.txt` file with whitespace- or comma-separated columns beginning with `frame, aircraft_id, x, y, z`. Coordinates are local Cartesian positions in kilometers. The script ignores any additional columns.

### TrajAir example

```bash
python process.py --data-root data/trajair/7days4/processed_data
```

### TartanAviation example

```bash
python process.py --data-root data/tartan_kagc/7days_subset
```

## Preprocessing and outputs

Within each scene, the script groups rows by aircraft and preserves their order. A 180-row window advances one row at a time. Sampling every fifth row yields 12 history points and 24 future points. At 1 Hz, the history spans 55 seconds. Windows with gaps in the frame sequence are retained.

The script fits per-axis means and standard deviations on the training histories and saves them in `scaler_params.json`. It applies those statistics to all splits. Outputs default to the data root. Use `--output-dir` to choose another directory.

| File for each split | Shape | Standardized values |
| --- | --- | --- |
| `{split}_x.npy` | `(N, 12, 3)` | Observed positions |
| `{split}_x_vel.npy` | `(N, 12, 3)` | Observed displacements, with the first step repeated |
| `{split}_y.npy` | `(N, 24, 3)` | Future positions |
| `{split}_y_vel.npy` | `(N, 24, 3)` | Future displacements, starting from the last observed position |

Each array uses `float32`. Here, `N` is the window count for the split, and `_vel` denotes displacement per sampled step.
