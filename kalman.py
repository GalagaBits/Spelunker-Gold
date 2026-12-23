"""A simple Kalman filter with an RTS smoother, and sensor fusion of several series.

The model ("local level"): one true value wanders as a random walk, and every
measurement, from any series, is a scaled and shifted view of it plus noise.

    true[k]     = true[k-1] + process noise                  (variance q * seconds since the last point)
    measured[k] = offset + scale * true[k] + measurement noise   (variance r of that series)

The forward pass (the Kalman filter) estimates each point from the points before
it. The backward pass (the Rauch-Tung-Striebel smoother) then corrects every
estimate using the points after it too, so the smoothed line doesn't lag behind.

Fusion: the first series is the reference (offset 0, scale 1), so the result is
in its units. Every other series is calibrated against it (its offset, scale and
noise are fitted), then all measurements go through one filter in time order.
A series that barely tracks the reference gets a large noise, so it barely counts.

Per-point errors (optional, e.g. from the Gaussian fits) set how noisy each
point is compared with the others: a frame with twice the error gets a quarter
of the weight. The overall noise level still comes from the data, because fit
errors are only right up to a scale factor.

Missing values (NaN) are skipped: the filter predicts across them.
"""

import numpy as np


def relative_noise(errors, count):
    """Each point's noise variance relative to a typical point: error² / median(error²).

    All ones when there are no errors; a point with a missing error counts as typical.
    """
    if errors is None:
        return np.ones(count)
    variances = np.asarray(errors, dtype=float) ** 2
    variances[~(variances > 0)] = np.nan
    if np.isnan(variances).all():
        return np.ones(count)
    relative = variances / np.nanmedian(variances)
    return np.where(np.isnan(relative), 1.0, relative)


def robust_variance(values):
    """Variance from the median absolute deviation: ignores a few wild values."""
    return (1.4826 * np.median(np.abs(values - np.median(values)))) ** 2 or np.var(values)


def measurement_noise(values, errors=None):
    """Estimate r, the measurement noise variance of every point.

    For a slowly wandering signal the difference between neighbouring points is
    almost all noise, and var(difference) = 2r. The median-based spread ignores
    the odd jump. With errors, each difference is first divided by its expected
    size, so the result is the typical point's r, scaled per point by its error.
    """
    relative = relative_noise(errors, len(values))
    good = ~np.isnan(values)
    steps = np.diff(values[good]) / np.sqrt((relative[good][1:] + relative[good][:-1]) / 2)
    if steps.size < 2:
        return np.zeros(len(values))
    spread = 1.4826 * np.median(np.abs(steps - np.median(steps)))  # robust std dev
    if spread == 0:
        spread = np.std(steps)  # e.g. integer telemetry that rarely changes
    return spread**2 / 2 * relative


def filter_and_smooth(times, values, offsets, scales, noise_vars, q_per_second):
    """Kalman filter then RTS smoother over measurements sorted by time.

    Each row is one measurement with its own offset, scale and noise variance.
    Returns the smoothed mean and variance of the true value at every row.
    """
    count = len(values)
    predicted_mean, predicted_var = np.empty(count), np.empty(count)
    filtered_mean, filtered_var = np.empty(count), np.empty(count)
    first = np.flatnonzero(~np.isnan(values))[0]
    mean = (values[first] - offsets[first]) / scales[first]
    var = 1e6 * noise_vars[first] / scales[first] ** 2  # start almost knowing nothing

    # Forward pass: the Kalman filter.
    for k in range(count):
        if k > 0:
            var += q_per_second * (times[k] - times[k - 1])  # predict: the truth may have wandered
        predicted_mean[k], predicted_var[k] = mean, var
        if not np.isnan(values[k]):
            expected = offsets[k] + scales[k] * mean
            k_gain = var * scales[k] / (scales[k] ** 2 * var + noise_vars[k])  # how much to trust it
            mean += k_gain * (values[k] - expected)
            var *= 1 - k_gain * scales[k]
        filtered_mean[k], filtered_var[k] = mean, var

    # Backward pass: the RTS smoother.
    smoothed_mean, smoothed_var = filtered_mean.copy(), filtered_var.copy()
    for k in range(count - 2, -1, -1):
        weight = filtered_var[k] / predicted_var[k + 1]
        smoothed_mean[k] = filtered_mean[k] + weight * (smoothed_mean[k + 1] - predicted_mean[k + 1])
        smoothed_var[k] = filtered_var[k] + weight**2 * (smoothed_var[k + 1] - predicted_var[k + 1])
    return smoothed_mean, smoothed_var


def process_noise(r, typical_step, smoothing_seconds):
    """Turn "average over smoothing_seconds" into a process noise q per second.

    A filter that averages over N points settles at a gain of 1/N, and a steady
    gain K needs q / r = K² / (1 - K) per step.
    """
    gain = min(typical_step / max(smoothing_seconds, 1e-9), 0.99)  # 0.99: barely any smoothing
    return r * gain**2 / (1 - gain) / typical_step


def kalman_smooth(times_seconds, values, smoothing_seconds, errors=None):
    """Smooth one series. Returns the smoothed values and their 1-sigma uncertainty.

    smoothing_seconds is roughly the time span the smoother averages over.
    errors (optional) are each point's 1-sigma uncertainty, used as relative weights.
    """
    times = np.asarray(times_seconds, dtype=float)
    values = np.asarray(values, dtype=float)
    r = measurement_noise(values, errors)
    typical_r = np.median(r)
    typical_step = np.median(np.diff(times)) if len(times) > 1 else 0.0
    if typical_r == 0 or typical_step <= 0:
        return values.copy(), np.sqrt(r)
    count = len(values)
    mean, var = filter_and_smooth(times, values, np.zeros(count), np.ones(count), r,
                                  process_noise(typical_r, typical_step, smoothing_seconds))
    return mean, np.sqrt(var)


def calibrate(reference_times, reference_smoothed, reference_values, reference_noise,
              times, values, errors=None, scale=None):
    """Fit values ≈ offset + scale * reference, and estimate the series' noise.

    The offset and scale are fitted against the smoothed reference, so the
    reference's noise doesn't shrink the scale. Pass scale when it is known
    (e.g. a plate scale): then only the offset is fitted. Fitting the scale needs
    the reference to move; when it is nearly flat, a fitted scale collapses
    towards 0 and the series would be ignored.

    The noise is measured against the raw reference, frame by frame (nearest
    reference point), minus the part that is the reference's own noise
    (scale² × reference_noise). Measuring it against the smoothed reference
    instead would count real fast motion that this series sees, and the smoother
    removed, as this series' noise.

    The filter assumes each point's error is independent. A series that doesn't
    really follow the reference (e.g. a temperature) leaves a slow, wandering
    mismatch, where neighbouring errors are nearly the same, so its noise is
    scaled up by how much fewer independent points it really has:
    (1 + ρ) / (1 - ρ), with ρ the correlation between neighbouring errors.

    Returns (offset, scale, noise variance per point, correlation), or None if
    they can't be compared (too few overlapping points, or a flat reference).
    With errors, the noise is scaled per point by each point's error.
    """
    inside = (times >= reference_times[0]) & (times <= reference_times[-1]) & ~np.isnan(values)
    if inside.sum() < 10:
        return None
    smoothed = np.interp(times[inside], reference_times, reference_smoothed)
    measured = values[inside]
    if scale is not None:
        offset = np.mean(measured - scale * smoothed)
    elif np.std(smoothed) == 0 or np.std(measured) == 0:
        return None
    else:
        scale, offset = np.polyfit(smoothed, measured, 1)
    correlation = np.corrcoef(smoothed, measured)[0, 1] if np.std(smoothed) * np.std(measured) > 0 else 0.0

    # Residual against the nearest raw reference point.
    has_value = ~np.isnan(reference_values)
    raw_times, raw_values = reference_times[has_value], reference_values[has_value]
    nearest = np.clip(np.searchsorted(raw_times, times[inside]), 1, len(raw_times) - 1)
    nearest -= np.abs(raw_times[nearest - 1] - times[inside]) < np.abs(raw_times[nearest] - times[inside])
    residual = measured - (offset + scale * raw_values[nearest])
    # Median-based spread: a few garbage frames (e.g. failed fits at the end of a
    # file, off by hundreds of pixels) would otherwise swamp a plain variance.
    residual_var = robust_variance(residual)
    own_noise = residual_var - scale**2 * reference_noise
    own_noise = max(own_noise, 0.1 * residual_var)  # never trust a series more than 10x its residual

    typical = np.abs(residual - np.median(residual)) < 5 * np.sqrt(residual_var)  # leave out garbage frames
    neighbour_correlation = np.clip(np.corrcoef(residual[:-1][typical[:-1] & typical[1:]],
                                                residual[1:][typical[:-1] & typical[1:]])[0, 1], 0, 0.999)
    noise_var = own_noise * (1 + neighbour_correlation) / (1 - neighbour_correlation)
    return offset, scale, max(noise_var, 1e-30) * relative_noise(errors, len(values)), correlation


def kalman_fuse(reference, others, smoothing_seconds, known_scales=None):
    """Fuse several series into one, in the units of the reference series.

    reference: (times_seconds, values, errors or None), the series that sets the units.
    others:    list of (times_seconds, values, errors or None) measuring the same thing.
    known_scales: optional list, one per other series: its scale against the
               reference if known (only the offset is then fitted), or None to fit it.
    Returns (fused values at the reference times, their 1-sigma uncertainty,
    correlation of each other series with the reference, or None if unused).
    """
    reference_times = np.asarray(reference[0], dtype=float)
    reference_values = np.asarray(reference[1], dtype=float)
    smoothed, uncertainty = kalman_smooth(reference_times, reference_values, smoothing_seconds, reference[2])
    r = measurement_noise(reference_values, reference[2])
    typical_step = np.median(np.diff(reference_times)) if len(reference_times) > 1 else 0.0
    if np.median(r) == 0 or typical_step <= 0 or not others:
        return smoothed, uncertainty, [None] * len(others)

    # Rows for one combined filter: (time, value, offset, scale, noise, is_reference).
    count = len(reference_times)
    columns = [[reference_times, reference_values, np.zeros(count), np.ones(count), r,
                np.ones(count, dtype=bool)]]
    correlations = []
    known_scales = known_scales or [None] * len(others)
    for (times, values, errors), known_scale in zip(others, known_scales):
        times, values = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
        fit = calibrate(reference_times, smoothed, reference_values, np.median(r),
                        times, values, errors, known_scale)
        correlations.append(None if fit is None else fit[3])
        if fit is None:
            continue
        offset, scale, noise_vars, _ = fit
        count = len(times)
        columns.append([times, values, np.full(count, offset), np.full(count, scale),
                        noise_vars, np.zeros(count, dtype=bool)])

    times, values, offsets, scales, noise_vars, is_reference = (np.concatenate(c) for c in zip(*columns))
    order = np.argsort(times, kind="stable")
    mean, var = filter_and_smooth(times[order], values[order], offsets[order], scales[order],
                                  noise_vars[order], process_noise(np.median(r), typical_step, smoothing_seconds))
    keep = is_reference[order]  # report the result at the reference's own times
    return mean[keep], np.sqrt(var[keep]), correlations
