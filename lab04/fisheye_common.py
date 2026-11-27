"""Wspólne stałe i narzędzia kalibracji fisheye (EVK4 + Fujinon)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
SENSOR_PIXEL_SIZE_MM = 0.00486
LENS_FOCAL_LENGTH_MM = 1.8
SQUARE_SIZE_METERS = 0.04

PANORAMA_WIDTH = 1280
PANORAMA_HEIGHT = 720
PANORAMA_FOV_H_DEG = 185.0
PANORAMA_FOV_V_DEG = 105.0

PATTERN_7X7 = (7, 7)
PATTERN_8X6 = (8, 6)


def nominal_k() -> np.ndarray:
    f = LENS_FOCAL_LENGTH_MM / SENSOR_PIXEL_SIZE_MM
    return np.array(
        [[f, 0.0, IMAGE_WIDTH / 2.0], [0.0, f, IMAGE_HEIGHT / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def object_points(pattern: tuple[int, int], square: float) -> np.ndarray:
    nx, ny = pattern
    total = nx * ny
    objp = np.zeros((1, total, 3), np.float32)
    objp[0, :, :2] = (
        np.mgrid[0:nx, 0:ny].T.reshape(-1, 2).astype(np.float32) * square
    )
    return objp


def order_quad(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def grid_from_outer_quad(quad: np.ndarray, pattern: tuple[int, int]) -> np.ndarray:
    """Homografia z 8x8 pól zewnętrznych -> rogi wewnętrzne pattern."""
    nx, ny = pattern
    src = np.float32([[0, 0], [nx + 1, 0], [nx + 1, ny + 1], [0, ny + 1]])
    h, _ = cv2.findHomography(src, quad)
    obj = np.array(
        [[i + 1, j + 1, 1.0] for j in range(ny) for i in range(nx)],
        dtype=np.float64,
    )
    pix = (h @ obj.T).T
    pix = pix[:, :2] / pix[:, 2:3]
    return pix.reshape(ny, nx, 2).astype(np.float32)


def gather_event_points(gray: np.ndarray, quad: np.ndarray, thresh: int = 15, margin: int = 35) -> np.ndarray:
    g = gray.copy()
    g[:72, :480] = 0
    x0 = max(0, int(np.floor(quad[:, 0].min()) - margin))
    x1 = min(g.shape[1], int(np.ceil(quad[:, 0].max()) + margin))
    y0 = max(0, int(np.floor(quad[:, 1].min()) - margin))
    y1 = min(g.shape[0], int(np.ceil(quad[:, 1].max()) + margin))
    roi = g[y0:y1, x0:x1]
    yy, xx = np.where(roi >= thresh)
    if len(xx) == 0:
        return np.zeros((0, 2), np.float32)
    return np.column_stack([xx + x0, yy + y0]).astype(np.float32)


def snap_corners(gray: np.ndarray, pts: np.ndarray, radius: int = 12) -> np.ndarray:
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    h, w = gray.shape
    out = pts.copy()
    for k in range(len(out)):
        x, y = out[k]
        x0, y0 = int(x) - radius, int(y) - radius
        x1, y1 = x0 + 2 * radius + 1, y0 + 2 * radius + 1
        if x0 < 0 or y0 < 0 or x1 >= w or y1 >= h:
            continue
        patch = mag[y0:y1, x0:x1]
        yy, xx = np.unravel_index(int(np.argmax(patch)), patch.shape)
        out[k] = (x0 + xx, y0 + yy)
    return out


def refine_grid_lines(
    gray: np.ndarray, grid: np.ndarray, band: float = 12.0, pattern: tuple[int, int] = PATTERN_7X7
) -> np.ndarray:
    """Dopasowanie wielomianów 2. stopnia na pasmach zdarzeń wzdłuż linii siatki."""
    quad = np.array(
        [grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]], dtype=np.float32
    )
    pts = gather_event_points(gray, quad)
    out = grid.copy()
    nx, ny = pattern
    if len(pts) < 100:
        return out.reshape(-1, 2)

    def fit_row(p0: np.ndarray, p6: np.ndarray, count: int) -> list[np.ndarray] | None:
        d = p6 - p0
        length = float(np.linalg.norm(d)) + 1e-6
        u = d / length
        v = pts - p0
        t = v @ u / length
        perp = np.abs(v[:, 0] * u[1] - v[:, 1] * u[0])
        mask = (t >= -0.05) & (t <= 1.05) & (perp < band)
        if mask.sum() < 25:
            return None
        t_sel = t[mask]
        p_sel = pts[mask]
        cx = np.polyfit(t_sel, p_sel[:, 0], 2)
        cy = np.polyfit(t_sel, p_sel[:, 1], 2)
        denom = max(count - 1, 1)
        return [
            np.array([np.polyval(cx, k / denom), np.polyval(cy, k / denom)], dtype=np.float32)
            for k in range(count)
        ]

    nrow = []
    for j in range(ny):
        row_pts = fit_row(grid[j, 0], grid[j, -1], nx)
        nrow.append(row_pts if row_pts else list(grid[j]))

    ncol: list[list[np.ndarray | None]] = [[] for _ in range(nx)]
    for i in range(nx):
        col_pts = fit_row(grid[0, i], grid[-1, i], ny)
        ncol[i] = col_pts

    for j in range(ny):
        for i in range(nx):
            r = nrow[j][i]
            c = ncol[i][j] if ncol[i] else None
            if c is not None:
                out[j, i] = 0.5 * r + 0.5 * c
            else:
                out[j, i] = r
    flat = out.reshape(-1, 2)
    return snap_corners(gray, flat)


def _score_contour(c: np.ndarray, edges: np.ndarray, min_area: float) -> tuple[float, np.ndarray] | None:
    area = cv2.contourArea(c)
    if area < min_area or area > 220000:
        return None
    rect = cv2.minAreaRect(c)
    (_, _), (rw, rh), _ = rect
    if min(rw, rh) < 22:
        return None
    ar = max(rw, rh) / max(min(rw, rh), 1.0)
    if ar > 1.8:
        return None
    x, y, w, h = cv2.boundingRect(c)
    roi = edges[y : y + h, x : x + w]
    if roi.size == 0:
        return None
    lines = cv2.HoughLinesP(
        roi,
        1,
        np.pi / 180,
        threshold=16,
        minLineLength=max(10, w // 10),
        maxLineGap=10,
    )
    n = 0 if lines is None else len(lines)
    score = n * 3.0 + np.log(max(area, 1.0)) - ar * 2.0
    quad = order_quad(cv2.boxPoints(rect).astype(np.float32))
    return score, quad


def grid_quality(gray: np.ndarray, grid: np.ndarray, pattern: tuple[int, int] = PATTERN_7X7) -> float:
    """Im wyżej, tym lepsze dopasowanie rogów do lokalnych maksimów gradientu."""
    g = gray.copy().astype(np.float32)
    g[:72, :480] = 0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    h, w = gray.shape
    nx, ny = pattern
    dists: list[float] = []
    for j in range(ny):
        for i in range(nx):
            x, y = grid[j, i]
            x0, y0 = int(x) - 10, int(y) - 10
            x1, y1 = x0 + 21, y0 + 21
            if x0 < 0 or y0 < 0 or x1 >= w or y1 >= h:
                return -1.0
            patch = mag[y0:y1, x0:x1]
            yy, xx = np.unravel_index(int(np.argmax(patch)), patch.shape)
            dists.append(float(np.hypot(x0 + xx - x, y0 + yy - y)))
    mean_d = float(np.mean(dists))
    return float(max(0.0, 6.0 - mean_d))


def _quad_candidates(gray: np.ndarray) -> list[np.ndarray]:
    g = gray.copy()
    g[:72, :480] = 0
    blur = cv2.GaussianBlur(g, (5, 5), 0)
    edges = cv2.Canny(blur, 25, 90)
    found: list[tuple[float, np.ndarray]] = []
    for bw in [
        cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
        (g > 55).astype(np.uint8) * 255,
        (g > 75).astype(np.uint8) * 255,
    ]:
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            scored = _score_contour(c, edges, min_area=800.0)
            if scored is None:
                continue
            score, quad = scored
            found.append((score, quad))
    found.sort(key=lambda x: x[0], reverse=True)
    quads: list[np.ndarray] = []
    for _, q in found[:25]:
        quads.append(q)
    h, w = g.shape
    win, step = 280, 140
    for y0 in range(0, max(1, h - win), step):
        for x0 in range(0, max(1, w - win), step):
            sub = g[y0 : y0 + win, x0 : x0 + win]
            sub_e = edges[y0 : y0 + win, x0 : x0 + win]
            bw = (sub > 60).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                scored = _score_contour(c, sub_e, min_area=500.0)
                if scored is None:
                    continue
                _, quad = scored
                quads.append(quad + np.array([x0, y0], dtype=np.float32))
    return quads


def pick_board_quad(gray: np.ndarray, pattern: tuple[int, int] = PATTERN_7X7) -> np.ndarray | None:
    best_quad = None
    best_q = -1e9
    seen: set[tuple[int, ...]] = set()
    for quad in _quad_candidates(gray):
        key = tuple(int(v) for v in quad.reshape(-1))
        if key in seen:
            continue
        seen.add(key)
        grid0 = grid_from_outer_quad(quad, pattern)
        pts = refine_grid_lines(gray, grid0, pattern=pattern).reshape(pattern[1], pattern[0], 2)  # (ny,nx)
        q = grid_quality(gray, pts, pattern)
        if q > best_q:
            best_q = q
            best_quad = quad
    return best_quad


def build_panoramic_lut(k: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fx, fy = k[0, 0], k[1, 1]
    cx, cy = k[0, 2], k[1, 2]
    k1, k2, k3, k4 = d.flatten()
    fov_h_rad = np.radians(PANORAMA_FOV_H_DEG)
    fov_v_rad = np.radians(PANORAMA_FOV_V_DEG)
    i, j = np.meshgrid(np.arange(PANORAMA_WIDTH), np.arange(PANORAMA_HEIGHT))
    phi = (i / PANORAMA_WIDTH - 0.5) * fov_h_rad
    y_cyl = (0.5 - j / PANORAMA_HEIGHT) * fov_v_rad
    x = np.sin(phi)
    y = y_cyl
    z = np.cos(phi)
    rho = np.sqrt(x**2 + y**2)
    rho = np.where(rho == 0, 1e-8, rho)
    theta = np.arctan2(rho, z)
    theta_d = theta * (1.0 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)
    map_x = fx * (theta_d / rho) * x + cx
    map_y = fy * (theta_d / rho) * y + cy
    return map_x.astype(np.float32), map_y.astype(np.float32)


def save_json(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
