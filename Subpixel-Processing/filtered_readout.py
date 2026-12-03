"""Дополнительное субпиксельное считывание: пространственная и временная фильтрация.

Базовый алгоритм real_tiff.py не изменяется. Все координаты — в пикселях
изображения; преобразование в физические единицы выполняется отдельно.
"""
import numpy as np
from scipy.signal import savgol_filter

from real_tiff import read_channels


def _harmonic_coefficients(profiles, x, frequency, harmonics):
    """Совместная оконная МНК-аппроксимация постоянной и гармоник."""
    profiles = np.asarray(profiles, dtype=float)
    x = np.asarray(x, dtype=float)
    if (profiles.ndim != 2 or len(profiles) < 3 or x.ndim != 1
            or profiles.shape[1] != len(x) or not np.all(np.isfinite(profiles))
            or len(x) <= 2 * len(harmonics) + 2):
        raise ValueError("Недостаточно данных для гармонической аппроксимации")
    theta = 2 * np.pi * frequency * x[:, None] * harmonics[None, :]
    design = np.empty((len(x), 1 + 2 * len(harmonics)))
    design[:, 0] = 1
    design[:, 1::2] = np.cos(theta)
    design[:, 2::2] = np.sin(theta)
    window = np.sqrt(np.hanning(len(x)))
    weighted = design * window[:, None]
    if np.linalg.matrix_rank(weighted) != weighted.shape[1]:
        raise ValueError("Недостаточная длина профиля для выбранного набора гармоник")
    coeff = profiles @ (np.linalg.pinv(weighted) * window).T
    return coeff[:, 0], coeff[:, 1::2] + 1j * coeff[:, 2::2]


def _relative_positions(coeff, frequency, harmonics, weights):
    """Уточнение фазы высоких гармоник с разрешением неоднозначности по первой."""
    active = weights > 0
    amplitudes = abs(coeff[:, active])
    medians = np.median(amplitudes, axis=0)
    if np.any(amplitudes <= np.finfo(float).eps) or np.any(medians <= 0):
        raise ValueError("Фаза не определена: исчезла амплитуда выбранной гармоники")
    angle = np.angle(coeff[:, active] * np.conj(coeff[[0], active]))
    # Первую гармонику сохраняем всегда. На ней разворачиваем фазу по времени.
    reference = np.unwrap(angle[:, 0]) / (2 * np.pi * frequency)
    periods = 1 / (frequency * harmonics[active])
    offsets = angle / (2 * np.pi * frequency * harmonics[active])
    offsets += np.rint((reference[:, None] - offsets) / periods) * periods
    position = np.average(offsets, axis=1, weights=weights[active])
    diagnostics = {
        "alias_proximity": float(np.max(abs(offsets - reference[:, None]) / periods)),
        "min_amplitude_ratio": float(np.min(amplitudes / medians)),
        "fundamental_max_step_fraction": float(np.max(abs(np.diff(reference))) * frequency),
    }
    return position, diagnostics


def harmonic_filter_readout(frames, frequency, min_wavelength_px=12.,
                            max_harmonic=41, min_relative_amplitude=0.01,
                            min_frame_amplitude_ratio=0.2, max_alias_proximity=0.4):
    """Выделить информативные нечётные гармоники и объединить их фазы.

    Работает с уже контрастно скорректированными четырьмя строками. МНК
    выделяет гармоники вдоль x, без усреднения по времени. Одна частота и
    постоянные веса (h*A_h)^2, оценённые по усреднённому ROI, используются
    у всех пяти пространственных каналов. Минимальная длина волны и
    порог амплитуды ограничивают вклад высокочастотного шума. Гармоника
    исключается для всей серии, если хотя бы в одном пространственном
    канале её амплитуда падает ниже 20% медианы или фаза приближается
    к границе неоднозначности (0.4 периода по отношению к первой).

    Возвращает словарь каналов для summarize_channels, параметры фильтра
    и реконструированный профиль первого кадра. Фаза неоднозначна при
    перемещении >= половины основного периода за кадр; диагностические
    флаги не являются доказательством отсутствия ошибок развёртки.
    """
    a = np.asarray(frames, dtype=float)
    if a.ndim != 3 or a.shape[1] != 4 or a.shape[2] < 32:
        raise ValueError("Ожидается массив (кадры, 4 строки, столбцы)")
    if (not np.isfinite(frequency) or not 0 < frequency < 0.5
            or not np.isfinite(min_wavelength_px) or min_wavelength_px < 4
            or not isinstance(max_harmonic, (int, np.integer)) or max_harmonic < 1
            or not 0 < min_relative_amplitude < 1
            or not 0 < min_frame_amplitude_ratio < 1
            or not 0 < max_alias_proximity < 0.5):
        raise ValueError("Некорректные параметры пространственного фильтра")
    limit = min(max_harmonic, max(1, int(1 / (frequency * min_wavelength_px))))
    harmonics = np.arange(1, limit + 1, 2)
    profiles = a.mean(axis=1)
    x = np.arange(profiles.shape[1])
    mid = len(x) // 2
    dc, coeff = _harmonic_coefficients(profiles, x, frequency, harmonics)
    median_amp = np.median(abs(coeff), axis=0)
    if median_amp[0] <= np.finfo(float).eps:
        raise ValueError("Основная гармоника не обнаружена")
    candidate = median_amp / median_amp[0] >= min_relative_amplitude
    parts = (
        ("top", a[:, :2].mean(axis=1), x),
        ("bottom", a[:, 2:].mean(axis=1), x),
        ("left", profiles[:, :mid], x[:mid]),
        ("right", profiles[:, mid:], x[mid:]),
    )
    coefficients = {"position": coeff}
    for key, part, columns in parts:
        _, coefficients[key] = _harmonic_coefficients(part, columns, frequency, harmonics)
    # Единое исключение нестабильных гармоник из всех пространственных каналов.
    # Это критерии качества фазы, а не подгонка под желаемый минимум шума.
    amplitude_quality = np.ones(len(harmonics))
    alias_quality = np.zeros(len(harmonics))
    periods = 1 / (frequency * harmonics)
    for z in coefficients.values():
        amplitude = abs(z)
        med = np.median(amplitude, axis=0)
        quality = np.divide(amplitude.min(axis=0), med, out=np.zeros_like(med),
                            where=med > np.finfo(float).eps)
        amplitude_quality = np.minimum(amplitude_quality, quality)
        angle = np.angle(z * np.conj(z[[0], :]))
        ref = np.unwrap(angle[:, 0]) / (2 * np.pi * frequency)
        offsets = angle / (2 * np.pi * frequency * harmonics)
        offsets += np.rint((ref[:, None] - offsets) / periods) * periods
        alias_quality = np.maximum(alias_quality,
                                   np.max(abs(offsets - ref[:, None]) / periods, axis=0))
    selected = candidate & (amplitude_quality >= min_frame_amplitude_ratio) & (alias_quality < max_alias_proximity)
    selected[0] = True  # Не исключать опорную гармонику; предупреждать при потере качества.
    weights = np.where(selected, (harmonics * median_amp) ** 2, 0.)
    weights /= weights.sum()
    channels = {"amplitude": abs(coeff[:, 0])}
    diag_by_channel = {}
    for key, z in coefficients.items():
        channels[key], diag_by_channel[key] = _relative_positions(z, frequency, harmonics, weights)
    theta = 2 * np.pi * frequency * x[:, None] * harmonics[selected][None, :]
    profile = (dc[0] + np.cos(theta) @ coeff[0, selected].real
               + np.sin(theta) @ coeff[0, selected].imag)
    max_alias = max(d["alias_proximity"] for d in diag_by_channel.values())
    min_amp = min(d["min_amplitude_ratio"] for d in diag_by_channel.values())
    max_step = max(d["fundamental_max_step_fraction"] for d in diag_by_channel.values())
    info = {
        "harmonics": harmonics[selected],
        "weights": weights[selected],
        "relative_amplitudes": median_amp[selected] / median_amp[0],
        "max_alias_proximity": max_alias,
        "min_amplitude_ratio": min_amp,
        "unwrap_warning": bool(max_alias >= max_alias_proximity or min_amp < min_frame_amplitude_ratio or max_step >= 0.4),
        "rejected_harmonics": harmonics[~selected],
        "rejected_quality_harmonics": harmonics[candidate & ~selected],
        "first_profile_filtered": profile,
    }
    return channels, info


def temporal_filter_channels(channels, window_length=7, polyorder=3):
    """Необязательный некаузальный фильтр Савицкого — Голея для траекторий.

    Все пять каналов фильтруются одинаково; нулевое смещение первого кадра
    сохраняется. Амплитуда не фильтруется. Не использовать уменьшившийся
    разброс как доказательство физического разрешения.
    """
    if (not isinstance(window_length, (int, np.integer)) or window_length < 3
            or window_length % 2 != 1 or not 0 <= polyorder < window_length):
        raise ValueError("Нечётное окно должно быть больше порядка полинома")
    result = dict(channels)
    for key in ("position", "top", "bottom", "left", "right"):
        val = np.asarray(channels[key], dtype=float)
        if val.ndim != 1 or len(val) < window_length or not np.all(np.isfinite(val)):
            raise ValueError(f"Недостаточно корректных отсчётов: {key}")
        filtered = savgol_filter(val, window_length, polyorder, mode="interp")
        result[key] = filtered - filtered[0]
    return result


def synthetic_step_response(period_px=512., width=2048, trials=48, seed=2026,
                            steps_px=(0., 0.005, 0.01, 0.02, 0.05, 0.1),
                            noise_std=0.03, **filter_kwargs):
    """Модель повторных известных малых шагов (не метрологическая калибровка).

    Нормированный аналитический профиль бинарной решётки с размытыми краями
    плюс независимый белый шум (заданная sigma в нормированных DN). Каждая
    пара имеет известное перемещение; нет подгонки под измеренные данные.
    """
    if trials < 2 or period_px <= 4 or width < 32 or noise_std < 0:
        raise ValueError("Некорректные параметры модельного опыта")
    rng = np.random.default_rng(seed)
    steps = np.asarray(steps_px, dtype=float)
    if steps.ndim != 1 or not len(steps) or not np.all(np.isfinite(steps)):
        raise ValueError("Некорректный список модельных шагов")
    truth = np.column_stack((np.zeros(len(steps)*trials), np.repeat(steps, trials))).ravel()
    # Нецелое начальное положение специально не совмещено с сеткой пикселей.
    x = np.arange(width)
    signal = 0.5 + 0.45 * np.tanh(60 * np.cos(2*np.pi*(x[None, :] - 0.37 - truth[:, None])/period_px))
    frames = signal[:, None, :] + rng.normal(0, noise_std, (len(truth), 4, width))
    frequency = 1 / period_px
    baseline = read_channels(frames, frequency)
    filtered, _ = harmonic_filter_readout(frames, frequency, **filter_kwargs)
    rows = []
    for name, channel in (("fundamental", baseline), ("harmonic", filtered)):
        measured = channel["position"][1::2] - channel["position"][::2]
        for step, samples in zip(steps, measured.reshape(len(steps), trials)):
            rows.append({"method": name, "true_step_px": step,
                         "mean_step_px": float(samples.mean()),
                         "bias_px": float(samples.mean() - step),
                         "std_px": float(samples.std(ddof=1)),
                         "rmse_px": float(np.sqrt(np.mean((samples - step)**2))),
                         "trials": trials})
    return rows
