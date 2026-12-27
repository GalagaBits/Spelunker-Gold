"""Fast 2D Gaussian fits to guide star frames.

Same model as Spelunker's gauss2d_fit (rotated 2D Gaussian + constant background,
unweighted least squares), compiled with numba so that every frame can be fitted.

This is the fitter from ml/gaussfit.py, which made the fits that the model learned from.
The only difference is "nogil", which lets several files be fitted at the same time.
@njit means: translate this function into machine code. cache=True keeps the translation.
"""
import numpy as np
from numba import njit

# Parameter order, as in Spelunker.
AMP, X, Y, SX, SY, THETA, OFFSET = range(7)


@njit(cache=True, nogil=True)
def _solve(A, b, n):
    """Solve A x = b for symmetric positive definite A (Cholesky). Returns ok."""
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if not s > 0:
                    return False
                L[i, i] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    for i in range(n):
        s = b[i]
        for k in range(i):
            s -= L[i, k] * b[k]
        b[i] = s / L[i, i]
    for i in range(n - 1, -1, -1):
        s = b[i]
        for k in range(i + 1, n):
            s -= L[k, i] * b[k]
        b[i] = s / L[i, i]
    return True


@njit(cache=True, nogil=True)
def _model(p, img, good, JTJ, JTr, jac):
    """Sum of squared residuals; fills JTJ and JTr when jac is True."""
    A, x0, y0, sx, sy, th, off = p[0], p[1], p[2], p[3], p[4], p[5], p[6]
    ct, st = np.cos(th), np.sin(th)
    isx2, isy2 = 1 / (sx * sx), 1 / (sy * sy)
    if jac:
        JTJ[:] = 0
        JTr[:] = 0
    sse = 0.0
    g = np.empty(7)
    for j in range(8):
        for i in range(8):
            if not good[j, i]:
                continue
            dx, dy = i - x0, j - y0
            u, v = ct * dx - st * dy, st * dx + ct * dy
            e = np.exp(-0.5 * (u * u * isx2 + v * v * isy2))
            r = img[j, i] - (A * e + off)
            sse += r * r
            if jac:
                Ae = A * e
                g[0] = e
                g[1] = Ae * (u * ct * isx2 + v * st * isy2)
                g[2] = Ae * (-u * st * isx2 + v * ct * isy2)
                g[3] = Ae * u * u * isx2 / sx
                g[4] = Ae * v * v * isy2 / sy
                g[5] = Ae * u * v * (isx2 - isy2)
                g[6] = 1.0
                for a in range(7):
                    JTr[a] += g[a] * r
                    for b in range(a + 1):
                        JTJ[a, b] += g[a] * g[b]
    return sse


@njit(cache=True, nogil=True)
def _fit_one(img, good, p, out, max_iter=60):
    """Levenberg-Marquardt from start p (changed in place). Fills out; returns converged."""
    JTJ, JTr, M, step, trial = np.zeros((7, 7)), np.zeros(7), np.zeros((7, 7)), np.zeros(7), np.zeros(7)
    lam = 1e-3
    sse = _model(p, img, good, JTJ, JTr, True)
    ok = False
    for _ in range(max_iter):
        for a in range(7):
            step[a] = JTr[a]
            for b in range(a + 1):
                M[a, b] = JTJ[a, b]
            M[a, a] = JTJ[a, a] * (1 + lam) + 1e-30
        if not _solve(M, step, 7):
            lam *= 10
            if lam > 1e10:
                break
            continue
        for a in range(7):
            trial[a] = p[a] + step[a]
        bad = not np.isfinite(trial[0]) or abs(trial[3]) < 0.05 or abs(trial[4]) < 0.05
        new = np.inf if bad else _model(trial, img, good, JTJ, JTr, False)
        if new <= sse:
            done = (sse - new) <= 1e-7 * sse
            for a in range(7):
                p[a] = trial[a]
            sse = _model(p, img, good, JTJ, JTr, True)
            lam = max(lam * 0.1, 1e-9)
            if done:
                ok = True
                break
        else:
            lam *= 10
            if lam > 1e8:
                ok = True   # cannot improve further: at the minimum to rounding
                break
    out[:7] = p
    out[7] = np.sqrt(sse / max(good.sum() - 7, 1))
    return ok


@njit(cache=True, nogil=True)
def _start(img, good, p):
    """Spelunker's start: brightest pixel, width 1, background from the corner."""
    best, n = -np.inf, 0
    corner = np.empty(9)
    for j in range(8):
        for i in range(8):
            if good[j, i] and img[j, i] > best:
                best, p[1], p[2] = img[j, i], i, j
            if j < 3 and i >= 5 and good[j, i]:
                corner[n] = img[j, i]
                n += 1
    p[6] = np.median(corner[:n]) if n else 0.0
    p[0], p[3], p[4], p[5] = best - p[6], 1.0, 1.0, 0.0


@njit(cache=True, nogil=True)
def fit_cube(cube, good_pixels):
    """Fit every frame. Returns (n, 9): the 7 parameters, residual rms per pixel, ok flag.

    A fit is not ok if it is narrower than 0.3 px: that is a hot pixel or cosmic ray, not a star.
    Each fit starts from the previous good frame's answer; if the star isn't there any
    more it starts again from the brightest pixel. The better of the two is kept when the
    first looks wrong.
    """
    n = cube.shape[0]
    out = np.full((n, 9), np.nan)
    last, have = np.zeros(8), False
    p, q, a, b = np.zeros(7), np.zeros(7), np.zeros(9), np.zeros(9)
    good = np.empty((8, 8), np.bool_)
    img = np.empty((8, 8))
    for k in range(n):
        ng = 0
        for j in range(8):
            for i in range(8):
                img[j, i] = cube[k, j, i]
                good[j, i] = good_pixels[j, i] and np.isfinite(img[j, i])
                ng += good[j, i]
        if ng < 20:
            continue
        ok, tried = False, False
        if have:
            p[:] = last[:7]
            ok = _fit_one(img, good, p, a)
            tried = True
            weird = (not ok or a[0] <= 0 or a[0] < 0.6 * last[0] or a[0] > 1.6 * last[0]
                     or abs(a[1] - last[1]) > 0.4 or abs(a[2] - last[2]) > 0.4
                     or abs(a[3]) > 1.5 * abs(last[3]) or abs(a[4]) > 1.5 * abs(last[4])
                     or a[7] > 1.3 * last[7] or k % 50 == 0)
        if not tried or weird:
            _start(img, good, q)
            ok2 = _fit_one(img, good, q, b)
            if not tried or (ok2 and (not ok or b[7] < a[7])):
                a[:] = b
                ok = ok2
        sane = ok and a[0] > 0 and -1 < a[1] < 8 and -1 < a[2] < 8 and 0.3 < abs(a[3]) < 6 and 0.3 < abs(a[4]) < 6
        # Canonical form: positive widths, sx the one closer to the detector x axis.
        a[3], a[4] = abs(a[3]), abs(a[4])
        th = (a[5] + np.pi / 2) % np.pi - np.pi / 2
        if abs(th) > np.pi / 4:
            a[3], a[4] = a[4], a[3]
            th = th - np.pi / 2 if th > 0 else th + np.pi / 2
        a[5] = th
        out[k, :8] = a[:8]
        out[k, 8] = sane
        if sane:
            last[:] = a[:8]
            have = True
    return out


@njit(cache=True, nogil=True)
def leftovers(cube, good_pixels, fits):
    """Per frame: total counts in the box, largest pixel left over after subtracting the
    fit, and that pixel's index (8 * row + column). Finds cosmic rays and hot pixels."""
    n = cube.shape[0]
    total, largest, where = np.zeros(n), np.zeros(n), np.zeros(n, np.uint8)
    for k in range(n):
        A, x0, y0, sx, sy, th, off = fits[k, 0], fits[k, 1], fits[k, 2], fits[k, 3], fits[k, 4], fits[k, 5], fits[k, 6]
        ct, st = np.cos(th), np.sin(th)
        best = -np.inf
        for j in range(8):
            for i in range(8):
                if not good_pixels[j, i] or not np.isfinite(cube[k, j, i]):
                    continue
                total[k] += cube[k, j, i]
                u, v = ct * (i - x0) - st * (j - y0), st * (i - x0) + ct * (j - y0)
                res = cube[k, j, i] - (A * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2)) + off)
                if res > best:
                    best, where[k] = res, 8 * j + i
        largest[k] = best
    return total, largest, where
