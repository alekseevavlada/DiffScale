# DiffScale

DiffScale contains two research components for optical incremental scales:

- **Subpixel-Processing** — reading measured monochrome TIFF images, inspecting contrast and estimating relative horizontal grating displacement.
- **DiffScale-main** — experimental generation of synthetic clean/distorted scale images and conditional diffusion training/inference (separate from the measured-data analysis).

## Real TIFF readout

The recorded dataset is in `Subpixel-Processing/data/img 0112226/` (the directory name is preserved as committed). The notebook also accepts the spelling `img 01122026`.

| Recording | Frames | Width × height |
| --- | ---: | --- |
| Optical target (mira), seven standalone TIFFs | 7 | 2048 × 1088 px |
| 114 fps, 1,65 ms, 1 dB (folder label) | 700 | 2048 × 4 px |
| 85 fps, 3,258 ms, 1,5 dB | 600 | 2048 × 4 px |
| 85 fps, 3,258 ms, 3,27 dB | 580 | 2048 × 4 px |
| 85 fps, 3,258 ms, 6 dB | 580 | 2048 × 4 px |

Folder names describe nominal acquisition settings; the notebook also reports the actual exposure and gain stored in the TIFF metadata. The 4-row ROI uses 10-bit digital values stored in 16-bit TIFFs; standalone target images include both 8- and 16-bit files.

### Run the analysis

From the repository root, preferably in a clean Python 3.10+ virtual environment:

```bash
python -m pip install -r Subpixel-Processing/requirements.txt
jupyter lab Subpixel-Processing/notebooks/Subpixel.ipynb
```

Run all cells in order. The notebook contains the optical target images before/after a display contrast stretch, all 2,460 ROI profiles as kymograms, sample native four-row frames, per-recording parameters, readout trajectories, and precision diagnostics. The original TIFFs are never modified.

Generated files in `Subpixel-Processing/outputs/real_tiff/` (ignored by Git):

- `mira_parameters.csv`, `mira_contrast.png` — target image parameters/visualization;
- `series_summary.csv` — measured period, contrast, saturation, noise estimates and spatial agreement;
- `frame_readout.csv` — every ROI frame's filename, parameters, raw/corrected relative position and inter-frame step;
- `series_*_images.png`, `displacement_diagnostics.png`, `precision_comparison.png` — image and readout figures.

The [result snapshot](Subpixel-Processing/results/img_0112226/) contains the complete per-file CSV tables and representative contrast/precision figures from the checked-in recording, so the tables can be inspected without running Jupyter.

### Results for the measured dataset

All 2,467 TIFFs were processed (7 targets + 2,460 ROI frames). The following values were obtained without temporal filtering:

| Recording (nominal folder label) | Estimated period (px) | Saturated samples (%) | Split-row position 1σ (px) | Split-row step 1σ (px) | Left/right step disagreement (px), raw → corrected |
| --- | ---: | ---: | ---: | ---: | ---: |
| 114 fps, 1 dB | 512.058 | 0.064 | 0.110 | 0.0480 | 0.962 → 0.146 |
| 85 fps, 1.5 dB | 511.953 | 23.778 | 0.054 | 0.0228 | 0.862 → 0.276 |
| 85 fps, 3.27 dB | 511.839 | 35.808 | 0.075 | 0.0252 | 0.188 → 0.149 |
| 85 fps, 6 dB | 511.800 | 41.342 | 0.078 | 0.0302 | 0.186 → 0.118 |

The 114-fps series is almost unclipped and shows the largest improvement in spatial step agreement after correction. The 85-fps/1.5-dB recording has the smallest split-row step noise, but significant clipping. Corrected left/right **position** disagreement remains 1.28–1.89 px (standard deviation); consequently the subpixel step-noise results are not proof of absolute subpixel position accuracy.

![Contrast correction across all 700 frames of the 114-fps recording](Subpixel-Processing/results/img_0112226/series_01_images.png)

### Method and limitations

1. Load single-page monochrome TIFFs at their native bit depth; check frame order, missing IDs and array dimensions.
2. For moving binary-grating recordings, compensate fixed nonuniform illumination using per-row/column temporal P10/P90 levels. Do not clip the measurement array or smooth data over time.
3. Estimate the dominant spatial frequency using an averaged Hann-windowed power spectrum, with continuous peak refinement. For each frame, fit sine/cosine quadratures at that frequency. Unwrap phase and convert to relative displacement in image pixels. Positive motion is rightward. Adjacent motion must be below half a period; absolute position is ambiguous modulo the grating period.
4. Compare raw and corrected signals. Estimate equivalent four-row 1σ noise from the standard deviation of the difference between two disjoint two-row readouts, divided by two. This approximation assumes independent, equal-noise channels. Also report unscaled left/right spatial disagreement.

The measured period is approximately 512 px. Fractional-pixel readout does **not** establish physical resolution/accuracy: split-row differences can cancel common errors, clipped intensities cannot be recovered, and there is no independently supplied reference displacement or object-plane pixel calibration. The notebook does not convert pixels to nanometres unless `UM_PER_IMAGE_PIXEL` is set from a verified object-plane calibration. The standalone target images are visualized, not assigned an unsupported optical lp/mm resolution.

No fixed 80-pixel period, assumed 0.5-pixel experimental step, forced mean calibration, Kalman smoothing, or synthetic-data accuracy claims are used for the real TIFF recordings. The redundant legacy notebook has been consolidated into `Subpixel.ipynb`; its old version remains in Git history.

### Verification

```bash
python -m unittest discover -s Subpixel-Processing/tests -v
```

Tests check native TIFF readout and numeric ordering, known fractional shifts (including phase wraps and motion sign), simulated nonuniform illumination and noise, and rejection of degenerate inputs. These are algorithm tests, not experimental calibration.

## Synthetic diffusion experiments

The synthetic generator currently creates incremental-scale PNG sequences using the settings in `DiffScale-main/configs/diffusion_config.yaml`. It is independent of the real TIFF pipeline; synthetic images and trained weights are not required by the notebook.

The original modules are in `DiffScale-main/src/`. They use paths relative to the repository root (not relative to `DiffScale-main`). After installing the root requirements and a compatible PyTorch build, the intended entry points are:

```bash
# Run from the repository root; POSIX shell
export PYTHONPATH="$PWD/DiffScale-main"
mkdir -p DiffScale-main/checkpoints DiffScale-main/outputs
python -m src.data_gen
python -m src.train
python -m src.inference
```

Training requires the generated dataset; inference requires `DiffScale-main/outputs/model.pth`. The diffusion training/inference component was not validated as part of the measured-data readout.

## Structure

```
DiffScale/
├── DiffScale-main/
│   ├── configs/diffusion_config.yaml
│   ├── data/metadata.csv
│   └── src/                  # Experimental synthetic pipeline
├── Subpixel-Processing/
│   ├── data/img 0112226/      # Measured TIFF files
│   ├── notebooks/Subpixel.ipynb
│   ├── results/img_0112226/  # Measured-result snapshot
│   ├── real_tiff.py          # Reusable TIFF/contrast/phase analysis
│   ├── tests/test_real_tiff.py
│   └── requirements.txt      # Lightweight analysis dependencies
├── requirements.txt          # Synthetic pipeline dependencies
└── README.md
```
