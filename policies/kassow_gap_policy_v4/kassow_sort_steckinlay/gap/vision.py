"""RGB-only pose fits for the Kassow task: no depth, no simulator state.

What is known, as on the real cell: the camera calibration (pose and intrinsics), the carton's size, the
fixtures' geometry (tray walls, crate), and the task's start pose as a prior. What is measured: a SAM 3.1
mask of the carton. The carton's pose is the one whose projected silhouette, minus what the tray walls in
front of it hide, best overlaps that mask.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R

CARTON_HALF = np.array([0.1016, 0.012, 0.0762])  # m, the carton's half extents (x wide, y thick, z tall)
_SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


def box_corners(xform, half) -> np.ndarray:
    p, q = np.asarray(xform[:3], float), R.from_quat(xform[3:7])
    return p + q.apply(_SIGNS * np.asarray(half, float))


def project(world: np.ndarray, cam_t: np.ndarray, cam_r: R, K: np.ndarray) -> np.ndarray:
    local = cam_r.inv().apply(np.atleast_2d(world) - cam_t)
    z = np.maximum(local[:, 2], 1e-6)
    return np.c_[K[0, 0] * local[:, 0] / z + K[0, 2], K[1, 1] * local[:, 1] / z + K[1, 2]]


def _hull(pts: np.ndarray) -> list[tuple[float, float]]:
    pts = sorted(map(tuple, np.asarray(pts, float)))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def raster(polys, shape, scale=1.0) -> np.ndarray:
    h, w = shape
    img = Image.new("L", (int(w * scale), int(h * scale)), 0)
    d = ImageDraw.Draw(img)
    for poly in polys:
        if len(poly) >= 3:
            d.polygon([(x * scale, y * scale) for x, y in poly], fill=1)
    return np.asarray(img, bool)


class Camera:
    def __init__(self, pose: dict, K, shape) -> None:
        p, q = pose["position"], pose["rotation"]
        self.t = np.array([p["x"], p["y"], p["z"]], float)
        self.r = R.from_quat([q["x"], q["y"], q["z"], q["w"]])
        self.K = np.asarray(K, float).reshape(3, 3)
        self.shape = tuple(shape)

    def silhouette(self, xform, half, scale=1.0) -> np.ndarray:
        return raster([_hull(project(box_corners(xform, half), self.t, self.r, self.K))], self.shape, scale)


def compose(prior, delta) -> np.ndarray:
    """``prior`` (x, y, z, qx, qy, qz, qw) moved by ``delta`` (dx, dy, dz [m], rx, ry, rz [rad] about its own axes)."""
    p = np.asarray(prior[:3], float) + delta[:3]
    q = R.from_quat(prior[3:7]) * R.from_rotvec(delta[3:6])
    return np.r_[p, q.as_quat()]


def fit_box(views, prior, half=CARTON_HALF, occluders=(), scale=0.5, prior_sigma=(0.005, np.radians(3.0)),
            prior_weight=0.02, starts=None) -> tuple[np.ndarray, float]:
    """Fit a box pose to masks seen by calibrated cameras.

    ``views``: [(Camera, mask bool[H, W])]. ``occluders``: [(xform, half)] fixed boxes that can stand in front;
    each view ignores those nearer to its camera than the prior's centre.
    ``starts``: initial poses to descend from (default: the prior); the best fit wins.
    Returns (xform, mean IoU). Coarse-to-fine Nelder-Mead from each start.
    """
    targets = []
    for cam, mask in views:
        m = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(
            (int(cam.shape[1] * scale), int(cam.shape[0] * scale)), Image.NEAREST)) > 0
        occ = np.zeros_like(m)
        reach = np.linalg.norm(np.asarray(prior[:3]) - cam.t)
        for oxf, ohalf in occluders:
            if np.linalg.norm(np.asarray(oxf[:3]) - cam.t) < reach:
                occ |= cam.silhouette(oxf, ohalf, scale)
        targets.append((cam, m, occ))

    def cost(delta):
        xf = compose(prior, delta)
        ious = []
        for cam, m, occ in targets:
            s = cam.silhouette(xf, half, scale) & ~occ  # where a wall stands in front, neither side counts
            mm = m & ~occ
            inter, union = np.count_nonzero(s & mm), np.count_nonzero(s | mm)
            ious.append(inter / union if union else 0.0)
        # A weak pull to the prior: the images decide wherever they can, the prior where they cannot.
        reg = (np.sum(np.square(delta[:3])) / prior_sigma[0] ** 2 + np.sum(np.square(delta[3:])) / prior_sigma[1] ** 2)
        return 1.0 - float(np.mean(ious)) + prior_weight * reg / 6.0

    best = None
    for start in (starts if starts is not None else [prior]):
        x0 = np.r_[np.asarray(start[:3]) - np.asarray(prior[:3]),
                   (R.from_quat(prior[3:7]).inv() * R.from_quat(start[3:7])).as_rotvec()]
        x = _descend(cost, x0)
        if best is None or cost(x) < cost(best):
            best = x
    x = best
    xf = compose(prior, x)
    return xf, float(np.mean([np.count_nonzero((c.silhouette(xf, half, scale) & ~o) & (m & ~o)) /
                              max(1, np.count_nonzero((c.silhouette(xf, half, scale) & ~o) | (m & ~o)))
                              for c, m, o in targets]))


def _descend(cost, x):
    for step in (np.r_[[0.01] * 3, [np.radians(4)] * 3], np.r_[[0.003] * 3, [np.radians(1)] * 3]):
        simplex = np.vstack([x] + [x + np.diag(step)[i] for i in range(6)])
        x = minimize(cost, x, method="Nelder-Mead", options={"initial_simplex": simplex, "xatol": 2e-4,
                                                             "fatol": 1e-4, "maxiter": 600}).x
    return x


# --------------------------------------------------------------------------- the bay's walls
PANEL_HALF = np.array([0.136, 0.0018, 0.07])  # a wing panel (insert.xml), half extents
CROSS = np.array([0.0, 0.199, 0.006])         # the insert's root in the crate frame (insert.xml)
STRIP_Y = {0: -0.13, 1: -0.055, 2: 0.02, 3: 0.095}  # strip i along the crate's y (insert.xml)
HINGE_X = 0.009                                # a right wing's hinge, out from its strip
YAW0 = -0.04                                   # a right wing's built-in yaw [rad]


def wall_pose(crate_p, crate_r: R, strip: int, dy: float = 0.0, yaw: float = 0.0):
    """A right wing as (hinge point, rotation) in the world, moved ``dy`` along the crate's y and turned ``yaw``."""
    hinge = crate_p + crate_r.apply(CROSS + [HINGE_X, STRIP_Y[strip] + dy, 0.0])
    return hinge, crate_r * R.from_euler("z", YAW0 + yaw)


def panel_xform(hinge, rot: R) -> np.ndarray:
    return np.r_[hinge + rot.apply([PANEL_HALF[0], 0, PANEL_HALF[2]]), rot.as_quat()]


def fit_wall(cam: Camera, mask, crate_p, crate_r: R, strip: int, scale=0.5):
    """The right wing of ``strip`` from its mask: offset along the crate's y [m] and turn about the crate normal [rad]."""
    m = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (int(cam.shape[1] * scale), int(cam.shape[0] * scale)), Image.NEAREST)) > 0

    def cost(p):
        s = cam.silhouette(panel_xform(*wall_pose(crate_p, crate_r, strip, p[0], p[1])), PANEL_HALF, scale)
        inter, union = np.count_nonzero(s & m), np.count_nonzero(s | m)
        # weak anchor: +-1 cm along the crate, +-0.3 rad of turn (the wings are bent up to +-10 deg, plus the seat)
        return 1.0 - (inter / union if union else 0.0) + 0.01 * ((p[0] / 0.01) ** 2 + (p[1] / 0.3) ** 2)

    best = min((minimize(cost, x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4,
               "initial_simplex": np.array([x0, x0 + [0.004, 0], x0 + [0, 0.03]])}) for x0 in
               (np.array([0.0, t]) for t in (0.0, 0.1, -0.1, 0.2, -0.2))), key=lambda r: r.fun)
    return best.x, 1.0 - best.fun


def slot_goal(walls, crate_p, crate_r: R):
    """The carton's goal centred between the bay's two walls: twin.slot_goal's construction on measured walls.

    ``walls``: [(hinge, rot) of the lower strip's right wing, (hinge, rot) of the upper one]."""
    faces = []
    for (hinge, rot), sign in zip(walls, (1, -1)):
        normal = sign * rot.apply([0, 1, 0])
        faces.append((hinge + 0.0018 * normal, normal, rot))
    direction = crate_r.apply([0, 1, 0])
    line = crate_p + crate_r.apply([0.145, 0, 0.089])
    intercepts = [np.dot(p - line, n) / np.dot(direction, n) for p, n, _ in faces]
    orientation = R.from_quat([r.as_quat() for _, _, r in faces]).mean()
    return line + np.mean(intercepts) * direction, orientation


def _rays(cam: Camera, scale: float):
    """Per-pixel ray directions (world) at ``scale``, cached on the camera."""
    cache = cam.__dict__.setdefault("_rays", {})
    if scale not in cache:
        h, w = int(cam.shape[0] * scale), int(cam.shape[1] * scale)
        v, u = np.mgrid[0:h, 0:w]
        u, v = (u + 0.5) / scale, (v + 0.5) / scale
        local = np.stack([(u - cam.K[0, 2]) / cam.K[0, 0], (v - cam.K[1, 2]) / cam.K[1, 1], np.ones_like(u)], -1)
        cache[scale] = cam.r.apply(local.reshape(-1, 3)).reshape(h, w, 3)
    return cache[scale]


def box_depth(cam: Camera, xform, half, scale=0.5) -> np.ndarray:
    """Distance along each pixel's ray to a box (inf where the ray misses it): a slab test per pixel."""
    d = _rays(cam, scale)
    p, q = np.asarray(xform[:3], float), R.from_quat(xform[3:7])
    o = q.inv().apply(cam.t - p)
    dl = q.inv().apply(d.reshape(-1, 3))
    h = np.asarray(half, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-h - o) / dl, (h - o) / dl
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tmax >= np.maximum(tmin, 0.0))
    return np.where(hit, np.maximum(tmin, 0.0), np.inf).reshape(d.shape[:2])


def fit_tilt(views, pose_of_tilt, tilt_range, occluders=(), half=CARTON_HALF, scale=0.5, step=0.5):
    """The tilt whose resting pose (``pose_of_tilt``: the tray's rim + floor + stopper geometry) best explains the
    masks. A 1-DoF search: one view cannot pin the depth along its ray, but the way the carton rests can.
    The model's silhouette is what the camera would see of the carton: each pixel's ray is tested against the
    carton and every occluder (the tray's walls), and the nearer one wins.
    Returns (tilt_deg, pose, mean IoU)."""
    targets = []
    for cam, mask in views:
        m = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(
            (int(cam.shape[1] * scale), int(cam.shape[0] * scale)), Image.NEAREST)) > 0
        occ = np.full(m.shape, np.inf)
        for oxf, ohalf in occluders:
            occ = np.minimum(occ, box_depth(cam, oxf, ohalf, scale))
        targets.append((cam, m, occ))

    def iou(t):
        xf = pose_of_tilt(t)
        vals = []
        for cam, m, occ in targets:
            depth = box_depth(cam, xf, half, scale)
            s = np.isfinite(depth) & (depth < occ)
            u = np.count_nonzero(s | m)
            vals.append(np.count_nonzero(s & m) / u if u else 0.0)
        return float(np.mean(vals))

    grid = np.arange(tilt_range[0], tilt_range[1] + 1e-9, step)
    scores = [iou(t) for t in grid]
    t0 = grid[int(np.argmax(scores))]
    fine = np.arange(t0 - step, t0 + step + 1e-9, step / 10)
    best = max(fine, key=iou)
    return float(best), pose_of_tilt(best), iou(best)


def _edge_px(cam: Camera, crate_p, crate_r: R, strip: int, dy: float, turn: float, n: int = 2):
    """Pixels of the right wing's top edge (from near the hinge to the tip)."""
    hinge, rot = wall_pose(crate_p, crate_r, strip, dy, turn)
    a, b = hinge + rot.apply([0.02, 0, 2 * PANEL_HALF[2]]), hinge + rot.apply([2 * PANEL_HALF[0], 0, 2 * PANEL_HALF[2]])
    return project(np.array([a, b]), cam.t, cam.r, cam.K)


def measure_wall(rgb, cam: Camera, segment, crate_p, crate_r: R, strip: int,
                 points=((0.04, 0.12), (0.08, 0.12), (0.04, 0.09), (0.12, 0.12))):
    """The right wing of ``strip`` from the jev image, robust to its bend (sim_corrections #4).

    From above the wings are seen almost edge-on; what SAM returns at a point near the wing is either the wing's
    face or the bay beside it, and the wing's top edge bounds both. So: prompt near the hinge (a +-10 deg bend
    moves the wing there by only a few mm), keep the mask right of the crate's spine, take in every image column
    the mask boundary nearest to where the edge can be, and fit the edge's turn and offset to those points
    (median distance). Returns (offset, turn), the share of boundary points within 3 px, the mask, prompts tried."""
    h, w = rgb.shape[:2]
    hinge, rot = wall_pose(crate_p, crate_r, strip)
    design = _edge_px(cam, crate_p, crate_r, strip, 0.0, 0.0)
    u0, u1 = int(max(0, min(design[:, 0]))), int(min(w - 1, max(design[:, 0])))
    # every place the edge can be over the bend range: the band the boundary points must lie in
    lines = [_edge_px(cam, crate_p, crate_r, strip, dy, t) for t in (-0.25, 0.25) for dy in (-0.04, 0.04)]
    lo_v = lambda u: min(np.interp(u, *zip(*sorted(map(tuple, L)))) for L in lines) - 6
    hi_v = lambda u: max(np.interp(u, *zip(*sorted(map(tuple, L)))) for L in lines) + 6
    best, tried = None, 0
    for px_, pz in points:
        pix = project((hinge + rot.apply([px_, 0, pz]))[None], cam.t, cam.r, cam.K)[0]
        if not (0 <= pix[0] < w and 0 <= pix[1] < h):
            continue
        tried += 1
        found = segment(rgb, points=[pix])
        if not found:
            continue
        mask = found[0]["mask"]
        pts = []
        for u in range(u0 + 3, u1 - 3, 2):
            col = np.flatnonzero(mask[:, u])
            if not len(col):
                continue
            # the column's boundaries: where the mask starts and ends (top and bottom of every run)
            breaks = np.flatnonzero(np.diff(col) > 1)
            bounds = np.r_[col[np.r_[0, breaks + 1]], col[np.r_[breaks, len(col) - 1]]]
            lo, hi = lo_v(u), hi_v(u)
            inband = bounds[(bounds >= lo) & (bounds <= hi)]
            if len(inband):
                pts.append((u, float(inband[np.argmin(np.abs(inband - (lo + hi) / 2))])))
        if len(pts) < 10:
            continue
        pts = np.array(pts)

        def cost(p):
            a, b = _edge_px(cam, crate_p, crate_r, strip, p[0], p[1])
            d = b - a
            nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
            dist = np.abs((pts - a) @ nrm)
            # weak anchor: the loose inlay slides along the crate by cm (15 mm measured in the twin), the wings bend
            return float(np.median(dist)) + 0.5 * ((p[0] / 0.03) ** 2 + (p[1] / 0.3) ** 2)

        grid = [(dy, t) for t in np.arange(-0.25, 0.2501, 0.01) for dy in np.arange(-0.04, 0.0401, 0.0025)]
        x0 = min(grid, key=cost)
        p = minimize(cost, np.array(x0), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-3}).x
        a, b = _edge_px(cam, crate_p, crate_r, strip, *p)
        d = b - a
        nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        share = float(np.mean(np.abs((pts - a) @ nrm) <= 3.0))
        if best is None or share > best[1]:
            best = (p, share, mask)
        if share >= 0.8:
            break
    if best is None:
        raise RuntimeError(f"no usable mask of the strip-{strip} wall from {tried} prompts")
    return best[0], best[1], best[2], tried


def measure_wall_edge(rgb, cam: Camera, crate_p, crate_r: R, strip: int, region=None,
                      turns=np.arange(-0.25, 0.2501, 0.005), offsets=np.arange(-0.04, 0.0401, 0.001)):
    """The right wing of ``strip`` by its top edge: a thin bright cardboard-coloured line (cut edge, red over blue)
    over the dark faces. Every (offset, turn) of the wing is scored by how strongly that colour runs along its
    projected top edge; ``region`` (bool image, e.g. the crate's right half) limits where samples count.
    Returns (offset, turn), the score's contrast to the median candidate."""
    img = rgb.astype(np.float32)
    warm = img[..., 0] - img[..., 2]                       # cardboard edge: red well over blue
    from scipy.ndimage import uniform_filter
    warm = warm - uniform_filter(warm, size=15)            # a thin line, not a wide brown face
    h, w = warm.shape
    t = np.linspace(0.05, 1.0, 60)

    def score(dy, turn):
        a, b = _edge_px(cam, crate_p, crate_r, strip, dy, turn)
        pts = a[None] + (b - a)[None] * t[:, None]
        u, v = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if region is not None:
            ok &= region[np.clip(v, 0, h - 1), np.clip(u, 0, w - 1)]
        return float(np.mean(warm[v[ok], u[ok]])) if ok.sum() > 20 else -1e9

    coarse = [(dy, tn, score(dy, tn)) for tn in turns[::4] for dy in offsets[::4]]
    dy0, tn0, _ = max(coarse, key=lambda c: c[2])
    fine = [(dy, tn, score(dy, tn)) for tn in turns if abs(tn - tn0) <= 0.03 for dy in offsets if abs(dy - dy0) <= 0.006]
    dy1, tn1, s1 = max(fine, key=lambda c: c[2])
    contrast = s1 - float(np.median([c[2] for c in coarse if c[2] > -1e8]))
    return np.array([dy1, tn1]), contrast
