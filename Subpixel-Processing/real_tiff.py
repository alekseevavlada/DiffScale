"""Read real monochrome TIFF series and estimate horizontal grating displacement.

All calculations use native digital numbers (DN) converted to float64, not
8-bit display images. Positive displacement means motion to the right.
"""
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar


def find_project(start=None):
    """Locate the analysis directory from root, Subpixel-Processing, or notebooks."""
    start = Path.cwd() if start is None else Path(start)
    for parent in (start.resolve(), *start.resolve().parents):
        for candidate in (parent, parent / "Subpixel-Processing"):
            if (candidate / "real_tiff.py").is_file() and (candidate / "data").is_dir():
                return candidate
    raise FileNotFoundError("Open the notebook from the DiffScale checkout.")


def find_dataset(project):
    for name in ("img 01122026", "img 0112226"):
        folder = Path(project) / "data" / name
        if folder.is_dir():
            return folder
    raise FileNotFoundError("Expected data/img 01122026 or data/img 0112226")


def tiffs(folder):
    return sorted((p for p in Path(folder).iterdir()
                   if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}),
                  key=lambda p: (int(p.stem) if p.stem.isdigit() else -1, p.name))


def read_tiff(path):
    """Preserve stored intensity values, shape and bit depth; reject unsupported TIFFs."""
    with Image.open(path) as image:
        if image.n_frames != 1:
            raise ValueError(f"{path}: expected a single-page TIFF")
        array = np.array(image)
        description = image.tag_v2.get(270, "")
    if array.ndim != 2 or array.dtype.kind != "u":
        raise ValueError(f"{path}: expected unsigned monochrome TIFF, got {array.shape}/{array.dtype}")
    try:
        metadata = ET.fromstring(description)
    except (ET.ParseError, TypeError):
        metadata = ET.Element("metadata")
    return array, metadata


def load_series(folder):
    files = tiffs(folder)
    if len(files) < 3 or not all(p.stem.isdigit() for p in files):
        raise ValueError(f"{folder}: need at least three numbered TIFF frames")
    ids = np.array([int(p.stem) for p in files])
    if not np.all(np.diff(ids) == 1):
        raise ValueError(f"{folder}: missing or duplicate frame IDs; cannot unwrap safely")
    frames, metadata = zip(*(read_tiff(p) for p in files))
    if len({(a.shape, a.dtype) for a in frames}) != 1:
        raise ValueError(f"{folder}: inconsistent frame shape or dtype")
    return files, np.stack(frames), metadata


def robust_contrast(array, axis=None):
    """Percentile Michelson-like contrast (p95-p5)/(p95+p5), not optical MTF."""
    lo, hi = np.percentile(array, [5, 95], axis=axis)
    return np.divide(hi - lo, hi + lo, out=np.zeros_like(hi), where=(hi + lo) != 0)


def display_limits(array):
    """Percentile stretch for display only; raw measurements remain unchanged."""
    lo, hi = np.percentile(array, [1, 99])
    return float(lo), float(hi if hi > lo else lo + 1)


def normalize_illumination(frames):
    """Fixed per-row/column affine correction from temporal 10/90th percentiles.

    Designed for a binary grating that visits the dark and bright
    plateaus at every location; uneven coverage can bias the result. Do not clip, apply gamma, or smooth along the time axis.
    """
    a = np.asarray(frames, dtype=float)
    lo, hi = np.percentile(a, [10, 90], axis=0)
    span = hi - lo
    if not np.all(np.isfinite(span)) or np.any(span <= 0):
        raise ValueError("No temporal intensity range at some pixels; contrast correction unavailable")
    return (a - lo) / span, span


def estimate_frequency(profiles):
    """Dominant spatial frequency, averaged over frames with a Hann window.

    Restrict to >=2 periods across the sensor and periods >=4 px, then refine
    the oversampled spectral peak continuously (no nearest-bin assumption).
    """
    s = np.asarray(profiles, dtype=float)
    if s.ndim != 2 or s.shape[1] < 16 or not np.all(np.isfinite(s)):
        raise ValueError("Expected finite (frames, width) profiles")
    n = s.shape[1]
    x = np.arange(n)
    q = (s - s.mean(axis=1, keepdims=True)) * np.hanning(n)
    if not np.any(q):
        raise ValueError("No spatial contrast")
    f = np.fft.rfftfreq(8 * n)
    power = np.mean(np.abs(np.fft.rfft(q, n=8 * n, axis=1)) ** 2, axis=0)
    candidates = np.flatnonzero((f >= 2 / n) & (f <= 0.25))
    i = candidates[np.argmax(power[candidates])]
    result = minimize_scalar(
        lambda freq: -np.mean(np.abs(q @ np.exp(-2j * np.pi * freq * x)) ** 2),
        bounds=(max(2 / n, f[i - 1]), min(0.25, f[i + 1])),
        method="bounded", options={"xatol": 1e-12},
    )
    if not result.success:
        raise ValueError("Spatial frequency refinement failed")
    return float(result.x)


def phase_readout(profiles, frequency, x=None):
    """Weighted sine/cosine fit at a shared spatial frequency.

    Returns relative positions and amplitudes. Unwrapping assumes adjacent
    frames move by less than half a grating period; absolute code is unknown.
    """
    s = np.asarray(profiles, dtype=float)
    if s.ndim != 2:
        raise ValueError("Expected (frames, width) profiles")
    x = np.arange(s.shape[1]) if x is None else np.asarray(x)
    if x.ndim != 1 or x.size != s.shape[1] or not 0 < frequency < 0.5:
        raise ValueError("Invalid profiles, coordinates or frequency")
    theta = 2 * np.pi * frequency * x
    design = np.column_stack((np.ones(x.size), np.cos(theta), np.sin(theta)))
    weights = np.hanning(x.size)
    # Fit DC and both quadratures simultaneously with a weighted least-squares fit.
    projector = np.linalg.pinv(design * np.sqrt(weights[:, None])) * np.sqrt(weights)
    coeff = s @ projector.T
    amp = np.hypot(coeff[:, 1], coeff[:, 2])
    if not np.all(np.isfinite(amp)) or np.any(amp <= np.finfo(float).eps):
        raise ValueError("Undefined phase: vanishing or nonfinite fundamental amplitude")
    phase = np.unwrap(np.arctan2(coeff[:, 2], coeff[:, 1]))
    return (phase - phase[0]) / (2 * np.pi * frequency), amp


def split_sigma(first, second):
    """Equivalent 1σ noise of the average, assuming independent equal-noise channels.

    Shared errors and systematic bias cannot be inferred from these two channels.
    """
    difference = np.asarray(first) - np.asarray(second)
    return float(np.std(difference, ddof=1) / 2)


def read_channels(frames, frequency):
    """Same readout on all rows, disjoint pairs of rows, and spatial halves."""
    a = np.asarray(frames, dtype=float)
    _, h, w = a.shape
    if h != 4 or w < 32:
        raise ValueError(f"Expected four-row ROI, got {h} x {w}")
    s = a.mean(axis=1)
    x = np.arange(w)
    pos, amp = phase_readout(s, frequency, x)
    top, _ = phase_readout(a[:, :2].mean(axis=1), frequency, x)
    bottom, _ = phase_readout(a[:, 2:].mean(axis=1), frequency, x)
    left, _ = phase_readout(s[:, :w // 2], frequency, x[:w // 2])
    right, _ = phase_readout(s[:, w // 2:], frequency, x[w // 2:])
    return {"position": pos, "amplitude": amp, "top": top, "bottom": bottom,
            "left": left, "right": right}


def summarize_channels(channels):
    step = np.diff(channels["position"])
    top, bottom = channels["top"], channels["bottom"]
    left, right = channels["left"], channels["right"]
    return {"row_position_sigma_px": split_sigma(top, bottom),
            "row_step_sigma_px": split_sigma(np.diff(top), np.diff(bottom)),
            "spatial_position_disagreement_px": float(np.std(left - right, ddof=1)),
            "spatial_step_disagreement_px": float(np.std(np.diff(left - right), ddof=1)),
            "max_abs_step_px": float(np.max(np.abs(step))),
            "travel_span_px": float(np.ptp(channels["position"])),
            "min_to_median_amplitude": float(np.min(channels["amplitude"]) /
                                             np.median(channels["amplitude"]))}


def analyze_series(frames, saturation_dn=1023):
    """Compare raw and contrast-corrected readouts; do not fit to assumed motion."""
    corrected, span = normalize_illumination(frames)
    frequency = estimate_frequency(corrected.mean(axis=1))
    raw = read_channels(frames, frequency)
    normalized = read_channels(corrected, frequency)
    metrics = summarize_channels(normalized)
    metrics.update(period_px=1 / frequency,
                   contrast_median=float(np.median(robust_contrast(frames, axis=(1, 2)))),
                   saturation_pct=float(100 * np.mean(frames >= saturation_dn)),
                   temporal_span_min_dn=float(span.min()),
                   unwrap_warning=bool(metrics["max_abs_step_px"] >= 0.4 / frequency),
                   **{"raw_" + k: v for k, v in summarize_channels(raw).items()})
    return corrected, raw, normalized, metrics


def nominal_fps(name):
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*fps", name, re.IGNORECASE)
    return float(match.group(1).replace(",", ".")) if match else float("nan")
