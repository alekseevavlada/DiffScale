"""Квадратурное считывание координаты и скорости по ROI реальной шкалы.

Пространственное МНК-выделение синусной/косинусной составляющих; исходные
модули считывания и фильтрации не меняются. Различаются плоскость матрицы
и условная шкала (только если её физический шаг действительно известен).
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Timebase:
    time_s: np.ndarray
    source: str
    page_names: tuple[str, ...]
    fps: float


def timebase_from_page_names(page_names, frame_ids, nominal_fps, tolerance=0.05):
    """Выбрать временную базу: PageName (285) как условные мкс или nominal fps.

    TIFF PageName не является стандартным полем времени. Используем его
    числовые значения как вероятный счётчик мкс только если вся серия
    монотонна и все интервалы согласуются с указанной частотой кадров.
    Иначе берём номинальные интервалы; выводим источник времени.
    """
    ids = np.asarray(frame_ids, dtype=float)
    names = tuple(str(p) if p is not None else "" for p in page_names)
    if (ids.ndim != 1 or len(ids) < 2 or len(names) != len(ids)
            or not np.all(np.isfinite(ids)) or not np.all(np.diff(ids) == 1)
            or not np.isfinite(nominal_fps) or nominal_fps <= 0
            or not 0 < tolerance < 1):
        raise ValueError("Некорректные номера кадров, частота или допуск")
    fallback = (ids - ids[0]) / nominal_fps
    try:
        ticks = np.asarray([int(s.strip()) for s in names], dtype=np.int64)
        delta = np.diff(ticks).astype(float) / 1e6
        if np.all(delta > 0) and np.all(abs(delta * nominal_fps - 1) <= tolerance):
            t = (ticks - ticks[0]).astype(float) / 1e6
            return Timebase(t, "tiff_285_inferred_us", names,
                            float((len(ids) - 1) / t[-1]))
    except (ValueError, OverflowError, TypeError):
        pass
    return Timebase(fallback, "nominal_fps", names, float(nominal_fps))


def read_frame_times(paths, frame_ids, nominal_fps):
    page_names = []
    for path in paths:
        with Image.open(path) as image:
            page_names.append(image.tag_v2.get(285))
    return timebase_from_page_names(page_names, frame_ids, nominal_fps)


def quadrature_signals(frames, frequency):
    """Сигналы I, Q, амплитуда и фаза из каждого 4-строчного ROI.

    P(x,t) ≈ DC(t)+I(t) cos(2πfx)+Q(t) sin(2πfx).
    Оконная МНК-аппроксимация не требует целого числа периодов в ROI.
    При сдвиге изображения вправо Q растёт относительно I, фазу
    arctan2(Q,I) разворачиваем и отсчитываем от первого кадра.
    """
    a = np.asarray(frames, dtype=float)
    if (a.ndim != 3 or a.shape[1] != 4 or a.shape[2] < 16 or len(a) < 2
            or not np.all(np.isfinite(a)) or not 0 < frequency < 0.5):
        raise ValueError("Ожидаются конечные 4-строчные ROI и корректная частота")
    profile = a.mean(axis=1)
    x = np.arange(a.shape[2])
    theta = 2 * np.pi * frequency * x
    X = np.column_stack((np.ones(len(x)), np.cos(theta), np.sin(theta)))
    window = np.sqrt(np.hanning(len(x)))
    coeff = profile @ (np.linalg.pinv(X * window[:, None]) * window).T
    dc, i, q = coeff.T
    amplitude = np.hypot(i, q)
    if np.any(amplitude <= np.finfo(float).eps) or not np.all(np.isfinite(amplitude)):
        raise ValueError("Нулевая/некорректная амплитуда квадратур: фаза не определена")
    wrapped = np.arctan2(q, i)
    unwrapped = np.unwrap(wrapped)
    relative_phase = unwrapped - unwrapped[0]
    return {
        "dc": dc, "i": i, "q": q, "amplitude": amplitude,
        "i_norm": i / amplitude, "q_norm": q / amplitude,
        "phase_wrapped_rad": wrapped,
        "phase_relative_rad": relative_phase,
        "phase_relative_deg": np.rad2deg(relative_phase),
        "cycles": relative_phase / (2 * np.pi),
        "position_px": relative_phase / (2 * np.pi * frequency),
        "unwrap_warning": bool(np.max(abs(np.diff(relative_phase))) >= 0.8 * np.pi
                               or amplitude.min() < 0.2 * np.median(amplitude)),
    }


def motion_from_position(position_px, time_s, frequency, pixel_size_um, scale_period_mm=None):
    """Перемещение и скорость на реальной временной сетке.

    Скорость — конечная разность соседних координат, относится к середине
    интервала. Первый шаг/скорость NaN. Полный путь отличается от размаха
    (max−min) и результирующего смещения (x[-1]−x[0]).
    scale_period_mm, если задан, — физический период именно одного штриха
    свет+тьма, наблюдаемого в изображении, а не ширина поля/цикл привода.
    """
    x = np.asarray(position_px, dtype=float)
    t = np.asarray(time_s, dtype=float)
    if (x.ndim != 1 or len(x) < 2 or x.shape != t.shape or not np.all(np.isfinite(x))
            or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0)
            or not np.isfinite(frequency) or not 0 < frequency < 0.5
            or not np.isfinite(pixel_size_um) or pixel_size_um <= 0):
        raise ValueError("Некорректная траектория, время или масштаб")
    if scale_period_mm is not None and (not np.isfinite(scale_period_mm) or scale_period_mm <= 0):
        raise ValueError("Физический период должен быть положительным")
    period_px = 1 / frequency
    image_mm_per_px = pixel_size_um / 1000
    x = x - x[0]
    steps = np.diff(x)
    dt = np.diff(t)
    velocity = steps / dt
    data = {
        "time_s": t - t[0],
        "velocity_time_s": np.r_[np.nan, (t[1:] + t[:-1]) / 2 - t[0]],
        "position_px": x,
        "step_px": np.r_[np.nan, steps],
        "velocity_px_s": np.r_[np.nan, velocity],
        "position_sensor_mm": x * image_mm_per_px,
        "step_sensor_mm": np.r_[np.nan, steps * image_mm_per_px],
        "velocity_sensor_mm_s": np.r_[np.nan, velocity * image_mm_per_px],
    }
    duration = t[-1] - t[0]
    span = float(np.ptp(x))
    path = float(np.sum(abs(steps)))
    summary = {
        "period_px": period_px,
        "sensor_period_mm": period_px * image_mm_per_px,
        "duration_s": duration,
        "net_px": x[-1], "span_px": span, "path_px": path,
        "net_periods": x[-1] / period_px, "span_periods": span / period_px,
        "span_degree": span / period_px * 360,
        "max_step_periods": float(np.max(abs(steps))) / period_px,
        "quarter_period_px": period_px / 4,
        "span_over_quarter": span / (period_px / 4),
        "net_sensor_mm": x[-1] * image_mm_per_px,
        "span_sensor_mm": span * image_mm_per_px,
        "path_sensor_mm": path * image_mm_per_px,
        "mean_signed_velocity_sensor_mm_s": x[-1] * image_mm_per_px / duration,
        "mean_abs_velocity_sensor_mm_s": path * image_mm_per_px / duration,
        "max_abs_velocity_sensor_mm_s": float(np.max(abs(velocity))) * image_mm_per_px,
    }
    if scale_period_mm is not None:
        scale_mm_per_px = scale_period_mm / period_px
        # Это условная калибровка по заданному периоду, не независимая M.
        data.update(position_scale_mm=x * scale_mm_per_px,
                    step_scale_mm=np.r_[np.nan, steps * scale_mm_per_px],
                    velocity_scale_mm_s=np.r_[np.nan, velocity * scale_mm_per_px])
        summary.update({
            "assumed_scale_period_mm": scale_period_mm,
            "implied_magnification": period_px * image_mm_per_px / scale_period_mm,
            "quarter_scale_mm": scale_period_mm / 4,
            "net_scale_mm": x[-1] * scale_mm_per_px,
            "span_scale_mm": span * scale_mm_per_px,
            "path_scale_mm": path * scale_mm_per_px,
            "mean_signed_velocity_scale_mm_s": x[-1] * scale_mm_per_px / duration,
            "mean_abs_velocity_scale_mm_s": path * scale_mm_per_px / duration,
            "max_abs_velocity_scale_mm_s": float(np.max(abs(velocity))) * scale_mm_per_px,
        })
    return data, summary
