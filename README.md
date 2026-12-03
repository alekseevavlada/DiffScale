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

Run all cells in order. The notebook is written in Russian and contains the optical target images before/after a display contrast stretch, all 2,460 ROI profiles as kymograms, sample native four-row frames, per-recording parameters, readout trajectories, and precision diagnostics. Sections 6–9 add spatial harmonic filtering, optional temporal filtering, and a known-step simulation. Sections 10–12 extract explicit I/Q quadratures, compute displacement and velocity, and test the quarter-period hypothesis. The original TIFFs and baseline analysis module are never modified.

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

### Baseline method and limitations

1. Load single-page monochrome TIFFs at their native bit depth; check frame order, missing IDs and array dimensions.
2. For moving binary-grating recordings, compensate fixed nonuniform illumination using per-row/column temporal P10/P90 levels. Do not clip the measurement array or smooth data over time.
3. Estimate the dominant spatial frequency using an averaged Hann-windowed power spectrum, with continuous peak refinement. For each frame, fit sine/cosine quadratures at that frequency. Unwrap phase and convert to relative displacement in image pixels. Positive motion is rightward. Adjacent motion must be below half a period; absolute position is ambiguous modulo the grating period.
4. Compare raw and corrected signals. Estimate equivalent four-row 1σ noise from the standard deviation of the difference between two disjoint two-row readouts, divided by two. This approximation assumes independent, equal-noise channels. Also report unscaled left/right spatial disagreement.

The measured period is approximately 512 px. Fractional-pixel readout does **not** establish physical resolution/accuracy: split-row differences can cancel common errors, clipped intensities cannot be recovered, and there is no independently supplied reference displacement or object-plane pixel calibration. The notebook uses the user-supplied sensor pixel pitch of 5.5 µm (5,500 nm) to report image-plane displacement and noise. To convert to the scale plane, divide by the independently calibrated absolute optical magnification. The standalone target images are visualized, not assigned an unsupported optical lp/mm resolution.

No fixed 80-pixel period, assumed 0.5-pixel experimental step, forced mean calibration, Kalman smoothing, or synthetic-data accuracy claims are used for the real TIFF recordings. The redundant legacy notebook has been consolidated into `Subpixel.ipynb`; its old version remains in Git history.

### Added filtering and image-plane resolution estimates

The additive module `Subpixel-Processing/filtered_readout.py` does not replace the baseline `real_tiff.py`. It fits and combines odd spatial harmonics (up to 41, wavelength ≥12 px), rejects weak/ambiguous harmonics consistently across the five spatial channels, and preserves the full temporal sampling. The phase of each harmonic is disambiguated using the fundamental; motion-direction and phase-wrap tests use known displacements.

| Recording | Fundamental step 1σ (nm) | Harmonic step 1σ (nm) | Conditional step 3σ (nm) | Harmonic position 1σ (nm) | Harmonic + SG step 1σ (nm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 114 fps, 1 dB | 264.0 | 71.2 | 213.5 | 250.8 | 36.3 |
| 85 fps, 1.5 dB | 125.5 | 59.2 | 177.6 | 209.1 | 29.8 |
| 85 fps, 3.27 dB | 138.4 | 74.4 | 223.2 | 156.5 | 30.2 |
| 85 fps, 6 dB | 166.2 | 79.1 | 237.4 | 144.1 | 29.1 |

The best multiharmonic inter-frame split-row standard deviation is 0.01077 px (59.2 nm at the 5.5 µm sensor pitch). Conditional 3σ is a noise-based guide, not a calibrated minimum detectable step. Left/right position disagreement remains 1.24–1.49 px, and the 85-fps recordings are substantially clipped.

Optional offline Savitzky–Golay smoothing (7 frames, polynomial order 3) is reported separately. Its lower split-row noise comes with changed temporal bandwidth and trajectory distortion: the RMS change of the inter-frame step relative to the unsmoothed harmonic method is 0.303–1.179 µm. The SG outcome is **not** used as a physical resolution claim.

The notebook also includes a reproducible simulation of repeated 0–0.1 px known steps with explicitly synthetic noise. It compares mean, bias, standard deviation and RMSE; this is algorithm validation, not experimental calibration. To verify physical resolution, acquire static sequences, perform repeated traceable small steps in both directions at multiple grating phases, measure detection probability and false positives, and calibrate object-plane magnification.

New [filtered results](Subpixel-Processing/results/img_0112226/filtered/):
- `filter_summary.csv`: all methods, precision in pixels and nm, conditional 3σ (unsmoothed methods only).
- `filter_quality.csv`: included/rejected harmonics, phase-quality diagnostics and temporal filter distortion.
- `filtered_frames.csv`: per-frame original phase, harmonic and temporal-filter trajectories and steps.
- `synthetic_step_test.csv`: known-step simulation results, not measured resolution.
- `filter_comparison.png`, `synthetic_step_test.png`: representative figures.

![Comparison of inter-frame noise and spatial channel disagreement](Subpixel-Processing/results/img_0112226/filtered/filter_comparison.png)

### Quadrature signals, displacement and velocity

The additive module `Subpixel-Processing/quadrature_motion.py` fits a DC component and spatial sine/cosine at the measured fundamental frequency in every ROI frame, after the existing illumination correction. The normalized I/Q pair is plotted as time series and a Lissajous diagram; its unwrapped phase is converted to signed relative horizontal image displacement. For period P and unwrapped phase φ, x = P(φ − φ₀)/(2π), with positive x corresponding to motion toward the right in the image. Velocity is the signed first difference of position divided by the time interval, placed at the interval midpoint. The first velocity is undefined. No temporal smoothing is applied to these results; the independently computed multiharmonic trajectory is also reported for comparison.

Numeric TIFF PageName (tag 285) increments are consistent with microseconds and the folder frame rates. The notebook uses them as **inferred**, not independently calibrated, time stamps if monotonically increasing and all intervals are within 5% of the nominal interval; otherwise it uses the nominal fps. Effective rates are approximately 114.026 and 85.147 frames/s.

Measured quadrature results (sensor/image plane, 5.5 µm/px):

| Recording | Phase span (°) | Period (px) | Displacement span (mm) | Net displacement (mm) | Mean absolute velocity (mm/s) | Peak absolute velocity (mm/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 114 fps, 1 dB | 345.05 | 512.058 | 2.6994 | +0.1303 | 2.330 | 9.906 |
| 85 fps, 1.5 dB | 344.38 | 511.953 | 2.6936 | −1.7985 | 2.926 | 9.754 |
| 85 fps, 3.27 dB | 344.18 | 511.839 | 2.6914 | +0.1975 | 2.872 | 9.764 |
| 85 fps, 6 dB | 344.38 | 511.800 | 2.6927 | −0.2201 | 2.232 | 9.776 |

Span (max − min), signed net displacement (last − first), and total path (sum of absolute steps) are distinct quantities. The ROI is 2048 px wide, with approximately four observed spatial periods. The measured period in the sensor plane is about 2.815–2.816 mm. A quarter of one period corresponds to 90° phase change (~128 px), whereas the observed phase span is 344–345° (~490 px), or 0.956–0.9585 periods.

**If 12.65 mm is the physical pitch of one observed bright/dark cycle on the scale**, the quarter-period displacement is 3.1625 mm, the conditional effective optical magnification is ~0.2225–0.2226, and the observed span on the scale is 12.094–12.125 mm (peak absolute speed 43.82–44.49 mm/s). Thus the measured span is not one quarter of a period. If instead 12.65 mm describes the entire physical width corresponding to the 2048-pixel ROI, the observed span would be 3.023–3.032 mm, close to one quarter of that width. Neither object-plane conversion is independently calibrated; verify the meaning of 12.65 mm, the optical/geometric magnification, motion orientation and timing units before treating object-plane values as measured absolute distances or speeds.

The [quadrature result snapshot](Subpixel-Processing/results/img_0112226/quadrature/) contains:
- `motion_summary.csv`: per-series and per-method period, phase span, net displacement, span, path, speed statistics, timebase, and conditional scale-plane conversions.
- `motion_frames.csv`: all 2,460 frames with I/Q, phase, time, displacement and signed velocity (fundamental and multiharmonic).
- `quadrature_signals.png`, `quadrature_motion.png`, `quarter_period_check.png`: I/Q and phase, motion, and quarter-period comparison figures.

![Relative displacement and velocity from ROI quadrature signals](Subpixel-Processing/results/img_0112226/quadrature/quadrature_motion.png)

### Verification

```bash
python -m unittest discover -s Subpixel-Processing/tests -v
```

Tests check native TIFF readout and numeric ordering, known fractional shifts (including phase wraps and motion sign), simulated nonuniform illumination and noise, rejection of degenerate inputs, harmonic selection, known small-step simulation Savitzky–Golay polynomial preservation, explicit I/Q motion sign and phase unwrapping, a known quarter-period displacement, velocity on nonuniform time intervals, and nominal-timebase fallback. These are algorithm tests, not experimental calibration.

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
│   ├── filtered_readout.py   # Additive spatial/temporal filtering
│   ├── quadrature_motion.py # I/Q, frame timing, displacement and velocity
│   ├── tests/                # Baseline, filtering and motion verification
│   └── requirements.txt      # Lightweight analysis dependencies
├── requirements.txt          # Synthetic pipeline dependencies
└── README.md
```
