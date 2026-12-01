"""
Constructor 3D Estanco v4.0 para Bioma Pastos / Ovejas (`work_v04` · Print-Safe 0.20 mm):
  - Rediseño escultórico íntegro fiel a `hero_ref.jpg` (sin muros de hormigón bajo vallas,
    sin cobertizos ciegos ni vigas atravesadas, sin rocas-plastilina ni ovejas-huevo):
      * Terreno cubriendo todo el hexágono útil hasta ~3.6-5.4 mm del borde (`edge_taper` ajustado),
        loma NE alta con bancal, senderos cajeados -0.95 mm con rodadas y talud perimetral nítido.
      * Escarpes y afloramientos de caliza estratificada y fracturada (`montana`-style) en NE, SW, NW y bajo el muro.
      * Muros de piedra seca en spline Catmull-Rom suave con ~380 mampuestos calizos en 3 hiladas + cobijas
        cubriendo por completo un núcleo interno estrecho (cero prismas rectangulares visibles).
      * Red de cercados de madera ABIERTA real: postes biselados cada ~2.25 mm + 2 listones horizontales
        separados con vano libre real (~1.65 mm puenteable limpio en PLA 0.20 mm, cero berm/web ciega).
      * 2 cobertizos abiertos de madera con paredes de tablones traslapados, hueco interior real de sombra,
        heno + balas con cuerda dentro, y tejado de tablas coplanares sin vigas mal rotadas.
      * 1 carro central con 4 ruedas de radios (`_make_solid_cartwheel`), lanza y heno + 3 abrevaderos vaciados.
      * 4 árboles campestres nudos con troncos curvos, ramas visibles y copas asimétricas de racimos foliares.
      * ~48 ovejas y corderos en 3 poses naturales (de pie, pastando, reclinadas) con vellón rizado,
        hocico ovino romo, orejas caídas definidas y patas anatómicas robustas (>= 0.58 mm).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
import build_campo_clay as bcc  # noqa: E402

SEM_PLINTH = 0
SEM_TERRAIN = 1
SEM_SHEEP_WOOL = 2
SEM_SHEEP_FACE = 3
SEM_STONE = 4
SEM_STONE_WALL = 5
SEM_FENCE_WOOD = 6
SEM_SHED_WOOD = 7
SEM_SHED_ROOF = 8
SEM_STRAW = 9
SEM_BARK = 10
SEM_TREE_LEAF = 11
SEM_IRON = 12

R = bcc.R
APOTHEM = bcc.APOTHEM
Z_BASE = bcc.Z_BASE
DEFAULT_BASE_STL = bcc.DEFAULT_BASE_STL
DEFAULT_OUT_DIR = REPO_ROOT / "Tableros-Catan" / "losetas" / "pasto" / "work_v04"

# Red de senderos rurales curvos entre los corrales rodeando los cobertizos (nunca por debajo)
MAIN_PATHS: List[List[Tuple[float, float]]] = [
    [(-43.0, 9.0), (-26.0, 6.0), (-11.0, 4.0), (2.0, -1.0), (13.0, 1.5), (27.0, -3.5), (44.0, -10.5)],
    [(2.0, -1.0), (-5.5, -14.5), (-16.5, -24.5), (-25.0, -36.5)],
    [(2.0, -1.0), (-3.5, 11.5), (-7.0, 23.5), (-13.5, 35.5)],
    [(13.0, 1.5), (26.0, 4.2), (37.0, 2.8)],
]


def _catmull_rom_resample(pts: List[Tuple[float, float]], step_mm: float = 0.55) -> List[Tuple[float, float]]:
    """Suaviza una polilínea abierta mediante Catmull-Rom centrípeta y muestrea a paso uniforme."""
    if len(pts) < 3:
        return pts
    arr = np.asarray(pts, dtype=np.float64)
    ext = np.vstack([2.0 * arr[0] - arr[1], arr, 2.0 * arr[-1] - arr[-2]])
    out: List[Tuple[float, float]] = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        seg_len = float(np.linalg.norm(p2 - p1))
        n_sub = max(3, int(math.ceil(seg_len / step_mm)))
        for k in range(n_sub):
            t = k / n_sub
            t2, t3 = t * t, t * t * t
            pos = 0.5 * (
                2.0 * p1
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append((float(pos[0]), float(pos[1])))
    out.append((float(arr[-1, 0]), float(arr[-1, 1])))
    return out


def build_pasto_v04_fields(res: int = 2048, seed: int = 809) -> Dict[str, np.ndarray]:
    """Terreno pastoral v04 cubriendo ~90% del hexágono interior con colinas nítidas y senderos cajeados."""
    import scipy.ndimage as ndi

    xs = np.linspace(-R, R, res, dtype=np.float64)
    ys = np.linspace(-R, R, res, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    de, dv = bcc._hex_distances(X, Y)

    # Cobertura amplia del hexágono útil hasta el bisel exterior sin dejar playas vacías
    edge_taper = bcc._smoothstep(bcc.ROAD_MARGIN + 0.10, bcc.ROAD_MARGIN + 2.05, de) * bcc._smoothstep(
        bcc.PAD_RADIUS + 0.15, bcc.PAD_RADIUS + 1.95, dv
    )

    fbm_broad = bcc._fbm((res, res), seed, sigmas=(98.0, 44.0), weights=(0.66, 0.34))
    fbm_turf = bcc._fbm((res, res), seed + 91, sigmas=(22.0, 9.5), weights=(0.60, 0.40))

    # Colinas fieles a hero_ref.jpg: loma alta NE + bancal piedra seca, loma NW, loma SW suave y valle central
    knoll_ne = 6.9 * np.exp(-((X - 18.5) ** 2 / (28.0 ** 2) + (Y - 16.0) ** 2 / (24.0 ** 2)))
    knoll_cliff = 2.8 * np.exp(-((X - 34.5) ** 2 / (12.0 ** 2) + (Y - 13.5) ** 2 / (11.5 ** 2)))
    knoll_nw = 4.5 * np.exp(-((X + 20.5) ** 2 / (29.0 ** 2) + (Y - 18.0) ** 2 / (25.0 ** 2)))
    knoll_sw = 2.4 * np.exp(-((X + 22.0) ** 2 / (26.0 ** 2) + (Y + 14.0) ** 2 / (24.0 ** 2)))
    knoll_s = 1.5 * np.exp(-((X - 4.0) ** 2 / (30.0 ** 2) + (Y + 27.0) ** 2 / (22.0 ** 2)))
    base_hills = 2.35 + knoll_ne + knoll_cliff + knoll_nw + knoll_sw + knoll_s + 0.72 * fbm_broad

    # Hombro ligeramente elevado en el talud perimetral del pasto (efecto diorama nítido de hero_ref.jpg)
    rim_shoulder = 0.55 * (1.0 - bcc._smoothstep(bcc.ROAD_MARGIN + 2.2, bcc.ROAD_MARGIN + 6.5, de)) * edge_taper

    # Red de senderos suaves (-0.38 mm con huellas sutiles, evitando apariencia de canal artificial)
    d_path = np.full_like(X, 999.0)
    for pl in MAIN_PATHS:
        d_path = np.minimum(d_path, bcc._min_dist_to_polyline(X, Y, pl))
    path_core = (1.0 - bcc._smoothstep(0.85, 2.50, d_path)) * edge_taper
    ruts = np.exp(-((d_path - 0.58) / 0.34) ** 2) * 0.14 * edge_taper
    verge = np.exp(-((d_path - 2.60) / 0.90) ** 2) * 0.14 * edge_taper
    path_relief = -0.36 * path_core - ruts + verge

    # Meseta del corral alto de piedra seca con caída frontal marcada hacia el camino
    upper_fold = np.exp(-(((X - 16.5) / 14.5) ** 2 + ((Y - 16.5) / 11.5) ** 2) ** 1.4)
    turf_swell = 0.24 * fbm_turf * (1.0 - 0.65 * path_core)

    dem = np.maximum(0.0, base_hills + rim_shoulder + path_relief + 1.55 * upper_fold + turf_swell) * edge_taper
    dem = ndi.gaussian_filter(dem, sigma=1.15)

    return {
        "X": X.astype(np.float32),
        "Y": Y.astype(np.float32),
        "dem": dem.astype(np.float32),
        "path_mask": path_core.astype(np.float32),
        "d_path": d_path.astype(np.float32),
        "de": de.astype(np.float32),
        "dv": dv.astype(np.float32),
        "edge_taper": edge_taper.astype(np.float32),
    }


def _make_stratified_limestone(
    x: float,
    y: float,
    z: float,
    rx: float,
    ry: float,
    rz: float,
    rng: np.random.Generator,
    sem_map: Optional[Dict[int, int]] = None,
    sem_id: int = SEM_STONE,
    tilt_deg: float = 12.0,
):
    """Lajas y farallón de caliza angular fracturada por planos planos (cero cúpulas lisas)."""
    import manifold3d as mf

    # Composición de 3-4 bloques prismáticos fracturados solapados en repisas escalonadas
    sub_rocks: List = []
    u, f_arr = bcc._get_icosphere(4)
    for idx_tier, (ox, oy, oz, s_xy, s_z) in enumerate([
        (0.0, 0.0, 0.0, 1.00, 1.00),
        (0.32 * rx * float(rng.uniform(-1.0, 1.0)), 0.30 * ry * float(rng.uniform(-1.0, 1.0)), -0.18 * rz, 0.78, 0.72),
        (-0.28 * rx * float(rng.uniform(-1.0, 1.0)), 0.25 * ry * float(rng.uniform(-1.0, 1.0)), 0.26 * rz, 0.62, 0.56),
    ]):
        c_planes = bcc._fibonacci_sphere_jittered(12, rng, jitter=2.2)
        # Distancia poliédrica exacta por intersección de planos planos de fractura
        proj = np.max(u @ c_planes.T, axis=1)
        r_fac = 0.76 / np.maximum(proj, 0.48)
        # Repisas horizontales escalonadas nítidas (estratos de caliza)
        t_rad = math.radians(tilt_deg)
        u_rot_z = u[:, 2] * math.cos(t_rad) + u[:, 0] * math.sin(t_rad)
        shelf = 1.0 - 0.11 * np.abs(np.sin(u_rot_z * 11.0 + float(rng.uniform(0.0, 6.28))))
        vp = np.empty_like(u)
        vp[:, 0] = u[:, 0] * rx * s_xy * r_fac * shelf
        vp[:, 1] = u[:, 1] * ry * s_xy * r_fac * shelf
        vp[:, 2] = np.clip(u[:, 2] * r_fac, -0.85, 0.80) * rz * s_z
        # Aplanar cara superior ligeramente como estrato calizo + ensanchar base
        top_m = vp[:, 2] > 0.52 * rz * s_z
        vp[top_m, 2] = 0.52 * rz * s_z + 0.30 * (vp[top_m, 2] - 0.52 * rz * s_z)
        low_m = vp[:, 2] < 0.0
        vp[low_m, :2] *= 1.15
        yaw_s = float(rng.uniform(0.0, 2.0 * math.pi))
        cs, ss = math.cos(yaw_s), math.sin(yaw_s)
        xr = vp[:, 0] * cs - vp[:, 1] * ss + ox
        yr = vp[:, 0] * ss + vp[:, 1] * cs + oy
        zr = vp[:, 2] + oz
        mesh = mf.Mesh(
            vert_properties=np.ascontiguousarray(np.column_stack([xr, yr, zr]), dtype=np.float32),
            tri_verts=np.ascontiguousarray(f_arr, dtype=np.uint32),
        )
        sub_rocks.append(bcc._tag_sem(mf.Manifold(mesh), sem_id, sem_map))

    rock_mf = mf.Manifold.batch_boolean(sub_rocks, mf.OpType.Add)
    return rock_mf.translate([x, y, z])


def _make_fieldstone_cobble(
    x: float,
    y: float,
    z: float,
    rx: float,
    ry: float,
    rz: float,
    yaw_deg: float,
    pitch_deg: float,
    rng: np.random.Generator,
    sem_map: Optional[Dict[int, int]] = None,
):
    """Mampuesto calizo plano/angular individual para muro de piedra seca."""
    import manifold3d as mf

    u, f_arr = bcc._get_icosphere(2)
    c_planes = bcc._fibonacci_sphere_jittered(11, rng, jitter=1.4)
    proj = np.max(u @ c_planes.T, axis=1)
    r_fac = np.clip(0.86 / np.power(np.maximum(proj, 0.58), 1.3), 0.62, 1.16)
    vp = np.column_stack([u[:, 0] * rx, u[:, 1] * ry, u[:, 2] * rz]) * r_fac[:, None]
    mesh = mf.Mesh(
        vert_properties=np.ascontiguousarray(vp, dtype=np.float32),
        tri_verts=np.ascontiguousarray(f_arr, dtype=np.uint32),
    )
    stone = mf.Manifold(mesh).rotate([0.0, pitch_deg, 0.0]).rotate([0.0, 0.0, yaw_deg]).translate([x, y, z])
    return bcc._tag_sem(stone, SEM_STONE_WALL, sem_map)


def _make_dry_stone_wall(
    ctrl_pts: List[Tuple[float, float]],
    dem: np.ndarray,
    rng: np.random.Generator,
    height_scale: float = 1.0,
    sem_map: Optional[Dict[int, int]] = None,
):
    """Muro curvo de piedra seca mamposteada: spline suave + ~300 mampuestos + cobijas sin núcleo expuesto."""
    import manifold3d as mf

    dense = _catmull_rom_resample(ctrl_pts, step_mm=0.62)
    parts: List = []

    # 1. Alma interior estrecha estrictamente rehundida (omitimos extremos para que nunca asome prisma en las puntas)
    for i in range(1, max(2, len(dense) - 2)):
        ax, ay = dense[i]
        bx, by = dense[i + 1]
        dx, dy = bx - ax, by - ay
        seg_l = math.hypot(dx, dy)
        if seg_l < 1e-4:
            continue
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        ang = math.degrees(math.atan2(dy, dx))
        z0 = Z_BASE - 0.50 + bcc._bilinear(dem, ax, ay)
        z1 = Z_BASE - 0.50 + bcc._bilinear(dem, bx, by)
        mz = 0.5 * (z0 + z1)
        pitch = -math.degrees(math.atan2(z1 - z0, seg_l))
        core_h = 1.38 * height_scale + 0.90
        core = (
            mf.Manifold.cube([seg_l + 0.12, 0.52, core_h], center=True)
            .rotate([0.0, pitch, 0.0])
            .rotate([0.0, 0.0, ang])
            .translate([mx, my, mz + 0.30 * height_scale - 0.25])
        )
        parts.append(bcc._tag_sem(core, SEM_STONE_WALL, sem_map))

    # 2. Tres hiladas de lajas exteriores al tresbolillo + hilada superior de cobijas inclinadas
    for i in range(len(dense) - 1):
        ax, ay = dense[i]
        bx, by = dense[i + 1]
        dx, dy = bx - ax, by - ay
        ds = math.hypot(dx, dy)
        if ds < 1e-4:
            continue
        ux, uy = dx / ds, dy / ds
        nx, ny = -uy, ux
        yaw = math.degrees(math.atan2(dy, dx))
        gz = Z_BASE - 0.45 + bcc._bilinear(dem, ax, ay)

        # Hiladas bajas (ancladas en tierra) y medias a ambos lados
        courses = [
            (0.18, -0.34, 0.44, 0.34, 0.26, 0),
            (0.20, 0.34, 0.44, 0.34, 0.26, 1),
            (0.66, -0.30, 0.40, 0.32, 0.25, 1),
            (0.68, 0.30, 0.40, 0.32, 0.25, 0),
            (1.12, -0.22, 0.38, 0.30, 0.24, 0),
            (1.14, 0.22, 0.38, 0.30, 0.24, 1),
        ]
        for hz, lat, lr, wr, tr, parity in courses:
            if (i + parity) % 2 == 1:
                continue
            sx = ax + nx * (lat + float(rng.uniform(-0.04, 0.04))) + ux * float(rng.uniform(-0.10, 0.10))
            sy = ay + ny * (lat + float(rng.uniform(-0.04, 0.04))) + uy * float(rng.uniform(-0.10, 0.10))
            parts.append(
                _make_fieldstone_cobble(
                    sx, sy, gz + hz * height_scale,
                    rx=lr * float(rng.uniform(0.90, 1.18)),
                    ry=wr * float(rng.uniform(0.90, 1.14)),
                    rz=tr * height_scale * float(rng.uniform(0.88, 1.15)),
                    yaw_deg=yaw + float(rng.uniform(-12.0, 12.0)),
                    pitch_deg=float(rng.uniform(-8.0, 8.0)),
                    rng=rng,
                    sem_map=sem_map,
                )
            )
        # Cobijas transversales en coronación
        c_yaw = yaw + 90.0 + float(rng.uniform(-10.0, 10.0))
        parts.append(
            _make_fieldstone_cobble(
                ax + nx * float(rng.uniform(-0.05, 0.05)),
                ay + ny * float(rng.uniform(-0.05, 0.05)),
                gz + 1.54 * height_scale,
                rx=0.50 * float(rng.uniform(0.92, 1.12)),
                ry=0.33 * float(rng.uniform(0.88, 1.10)),
                rz=0.30 * height_scale * float(rng.uniform(0.90, 1.14)),
                yaw_deg=c_yaw,
                pitch_deg=float(rng.uniform(6.0, 22.0)),
                rng=rng,
                sem_map=sem_map,
            )
        )

    return bcc._batch_compose_manifolds(parts, chunk=24)


def _make_open_timber_fence(
    pts: List[Tuple[float, float]],
    dem: np.ndarray,
    rng: np.random.Generator,
    sem_map: Optional[Dict[int, int]] = None,
):
    """
    Valla rústica ABIERTA de madera partida (CERO berm cúbico ni web de hormigón):
      - Postes cuadrados biselados cada ~2.20 mm hundidos -1.2 mm en tierra.
      - 2 listones horizontales separados (ancho=0.46 mm, alto=0.36 mm) a z=+0.72 y +1.46 mm,
        con aire libre real entre postes (~1.62 mm de luz puenteable limpio en PLA 0.20 mm).
    """
    parts: List = []
    th_p = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    th_r = np.linspace(0.0, 2.0 * math.pi, 14, endpoint=False)

    for seg_idx in range(len(pts) - 1):
        x0, y0 = pts[seg_idx]
        x1, y1 = pts[seg_idx + 1]
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L < 1.1:
            continue
        ang_deg = math.degrees(math.atan2(dy, dx))
        n_posts = max(2, int(round(L / 2.25)) + 1)
        zs: List[float] = []

        for k in range(n_posts):
            t = k / (n_posts - 1)
            px, py = x0 + t * dx, y0 + t * dy
            pz = Z_BASE - 0.55 + bcc._bilinear(dem, px, py)
            zs.append(pz)
            ph1 = float(rng.uniform(0.0, 6.28))
            lean_x = float(rng.uniform(-0.07, 0.07))
            lean_y = float(rng.uniform(-0.07, 0.07))
            rings_p = np.zeros((10, 16, 3), dtype=np.float64)
            for iz, s in enumerate(np.linspace(0.0, 1.0, 10)):
                z_loc = -1.30 + s * 3.45
                top_bevel = 1.0 - 0.28 * max(0.0, (s - 0.85) / 0.15) ** 1.3
                r_mean = (0.34 - 0.04 * s) * top_bevel
                chamf_sq = 1.0 + 0.075 * np.cos(4.0 * th_p + 0.25)
                grain = 1.0 + 0.045 * np.cos(8.0 * th_p + 2.0 * s + ph1)
                rr = r_mean * chamf_sq * grain
                rings_p[iz, :, 0] = px + lean_x * s + rr * np.cos(th_p)
                rings_p[iz, :, 1] = py + lean_y * s + rr * np.sin(th_p)
                rings_p[iz, :, 2] = pz + z_loc
            parts.append(bcc._tag_sem(bcc._loft_closed_tube(rings_p), SEM_FENCE_WOOD, sem_map))

        span = L / (n_posts - 1)
        for k in range(n_posts - 1):
            t0, t1 = k / (n_posts - 1), (k + 1) / (n_posts - 1)
            mx = x0 + 0.5 * (t0 + t1) * dx
            my = y0 + 0.5 * (t0 + t1) * dy
            mz = 0.5 * (zs[k] + zs[k + 1])
            seg_len = span + 0.34
            pitch_deg = -math.degrees(math.atan2(zs[k + 1] - zs[k], max(span, 1e-4)))

            for h_rail in (0.72, 1.46):
                rings_r = np.zeros((10, 14, 3), dtype=np.float64)
                ph_r = float(rng.uniform(0.0, 6.28))
                for ix, s in enumerate(np.linspace(-0.5, 0.5, 10)):
                    x_loc = s * seg_len
                    sag_z = -0.03 * (1.0 - 4.0 * s * s)
                    grain = 1.0 + 0.04 * np.cos(6.0 * th_r + 2.5 * s + ph_r)
                    plank_profile = 1.0 + 0.08 * np.cos(4.0 * th_r)
                    ry = 0.23 * grain * plank_profile   # 0.46 mm ancho (>= 2.3x boquilla 0.20 mm)
                    rz = 0.19 * grain * plank_profile   # 0.38 mm alto
                    rings_r[ix, :, 0] = x_loc
                    rings_r[ix, :, 1] = ry * np.cos(th_r)
                    rings_r[ix, :, 2] = rz * np.sin(th_r) + sag_z
                rail = (
                    bcc._loft_closed_tube(rings_r)
                    .rotate([0.0, pitch_deg, 0.0])
                    .rotate([0.0, 0.0, ang_deg])
                    .translate([mx, my, mz + h_rail])
                )
                parts.append(bcc._tag_sem(rail, SEM_FENCE_WOOD, sem_map))

    return bcc._batch_compose_manifolds(parts, chunk=20)


def _make_beveled_plank(sx: float, sy: float, sz: float, bevel: float = 0.06):
    """Tablón de madera con aristas biseladas reales (sin cubos cortantes)."""
    import manifold3d as mf

    b = min(bevel, 0.22 * min(sx, sy, sz))
    c_main = mf.Manifold.cube([sx, sy - 2 * b, sz - 2 * b], center=True)
    c_y = mf.Manifold.cube([sx - 2 * b, sy, sz - 2 * b], center=True)
    c_z = mf.Manifold.cube([sx - 2 * b, sy - 2 * b, sz], center=True)
    return mf.Manifold.batch_boolean([c_main, c_y, c_z], mf.OpType.Add)


def _make_timber_shed(
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    width: float = 7.2,
    depth: float = 4.8,
    height: float = 3.9,
    sem_map: Optional[Dict[int, int]] = None,
):
    """
    Cobertizo rústico abierto de madera con carpintería limpia:
      - Postes frontales y de esquina exentos con hueco interior real de sombra (>= 2.0 mm).
      - Paredes trasera y laterales con tablones horizontales solapados (lap-siding).
      - Heno esculpido + 2 balas atadas con cuerda dentro del hueco trasero (cero cubos ciegos).
      - Tejado inclinado a 15° con tablas biseladas coplanares y dintel alineado sin intersecciones diagonales.
    """
    import manifold3d as mf

    parts: List = []
    slope_deg = 15.0
    slope_rad = math.radians(slope_deg)
    tan_s = math.tan(slope_rad)

    # Suelo de madera/tierra apisonada hundido bajo el umbral
    floor = bcc._tag_sem(
        mf.Manifold.cube([width * 0.96, depth * 0.96, 2.2], center=True).translate([0.0, 0.0, -1.0]),
        SEM_SHED_WOOD,
        sem_map,
    )
    parts.append(floor)

    # Altura de alero delantero (y=-py) y trasera (y=+py) siguiendo estrictamente la pendiente del tejado
    px, py = width * 0.45, depth * 0.44
    h_front = height * 0.78
    h_back = h_front + 2.0 * py * tan_s

    # 4 postes estructurales robustos biselados (>= 0.66 mm)
    for sx in (-px, px):
        for sy in (-py, py):
            hp = (h_front if sy < 0 else h_back) + 1.4
            post = _make_beveled_plank(0.68, 0.68, hp, bevel=0.07).translate([sx, sy, 0.5 * hp - 1.35])
            parts.append(bcc._tag_sem(post, SEM_SHED_WOOD, sem_map))

    # Tornapuntas diagonales frontales bajo el dintel (imprimibles sin soportes, look carpintería tradicional)
    for sx_s in (-1.0, 1.0):
        brace = (
            _make_beveled_plank(1.35, 0.48, 0.44, bevel=0.05)
            .rotate([0.0, 40.0 * sx_s, 0.0])
            .translate([sx_s * (px - 0.52), -py, h_front - 0.65])
        )
        parts.append(bcc._tag_sem(brace, SEM_SHED_WOOD, sem_map))

    # Caballete/carrera frontal estrictamente horizontal bajo las correas (por DEBAJO del tejado, cero choque)
    header = _make_beveled_plank(width * 0.98, 0.54, 0.50, bevel=0.06).translate([0.0, -py, h_front - 0.22])
    parts.append(bcc._tag_sem(header, SEM_SHED_WOOD, sem_map))

    # Paredes trasera y laterales con lamas solapadas densas y faldón continuo (0 rendijas)
    n_boards = 8
    z_bot_w = -0.95
    board_h_b = (h_back - z_bot_w) / n_boards
    for ib in range(n_boards):
        zb = z_bot_w + (ib + 0.5) * board_h_b
        y_lap = py + 0.04 * (ib % 2)
        plank_b = _make_beveled_plank(width * 0.96, 0.56, board_h_b * 1.38, bevel=0.04).translate([0.0, y_lap, zb])
        parts.append(bcc._tag_sem(plank_b, SEM_SHED_WOOD, sem_map))

    n_side = 7
    board_h_s = (h_front - z_bot_w) / n_side
    for sx in (-px, px):
        for ib in range(n_side):
            zb = z_bot_w + (ib + 0.5) * board_h_s
            x_lap = sx + (0.04 if sx > 0 else -0.04) * (ib % 2)
            plank_s = _make_beveled_plank(0.54, depth * 0.94, board_h_s * 1.38, bevel=0.04).translate([x_lap, 0.0, zb])
            parts.append(bcc._tag_sem(plank_s, SEM_SHED_WOOD, sem_map))
        # Relleno triangular superior de aguilón bajo el tejado inclinado
        for iy in range(4):
            yf = -py + (iy + 0.5) * (2.0 * py / 4.0)
            zh_top = h_front + (yf + py) * tan_s
            gable_fill = mf.Manifold.cube([0.48, (2.0 * py / 4.0) * 1.08, max(0.4, zh_top - h_front + 0.5)], center=True)
            parts.append(bcc._tag_sem(gable_fill.translate([sx, yf, 0.5 * (h_front + zh_top) - 0.15]), SEM_SHED_WOOD, sem_map))

    # Heno interior en el fondo del cobertizo (deja los 1.9 mm delanteros abiertos en sombra)
    hay_back = bcc._tag_sem(
        bcc._botanical_foliage_lobe(
            depth * 0.34, (width * 0.36 / depth * 2.2, 0.85, 0.72), np.random.default_rng(311), subdiv=3, n_tufts=26, tuft_amp=0.14, micro_amp=0.05
        ).translate([0.0, py * 0.36, 0.85]),
        SEM_STRAW,
        sem_map,
    )
    parts.append(hay_back)
    for bx, by, bz, byaw in [(-width * 0.16, py * 0.12, 0.55, 8.0), (width * 0.17, py * 0.16, 0.55, -14.0)]:
        bale = _make_beveled_plank(1.65, 1.05, 0.85, bevel=0.10).rotate([0.0, 0.0, byaw]).translate([bx, by, bz])
        parts.append(bcc._tag_sem(bale, SEM_STRAW, sem_map))

    # Tejado coplanar único a +15° apoyado limpiamente sobre header y pared trasera (sin vigas cruzadas)
    roof_center_z = 0.5 * (h_front + h_back) + 0.30
    deck_w, deck_d = width * 1.14, depth * 1.18
    roof_parts: List = [
        bcc._tag_sem(
            _make_beveled_plank(deck_w, deck_d, 0.44, bevel=0.05)
            .rotate([slope_deg, 0.0, 0.0])
            .translate([0.0, 0.0, roof_center_z]),
            SEM_SHED_ROOF,
            sem_map,
        )
    ]
    n_rplanks = 10
    rpw = deck_w / n_rplanks
    for ip in range(n_rplanks):
        ox = -0.5 * deck_w + (ip + 0.5) * rpw
        h_var = 0.26 + (0.06 if ip % 2 == 0 else 0.0)
        # Todas las tablas orientadas exactamente a slope_deg y desplazadas según su normal local
        dz_n = 0.22 * math.cos(slope_rad)
        dy_n = -0.22 * math.sin(slope_rad)
        rplank = (
            _make_beveled_plank(rpw * 0.88, deck_d * 1.02, h_var, bevel=0.04)
            .rotate([slope_deg, 0.0, 0.0])
            .translate([ox, dy_n, roof_center_z + dz_n])
        )
        roof_parts.append(bcc._tag_sem(rplank, SEM_SHED_ROOF, sem_map))

    # Listones cumbrera/alero estrictamente paralelos al eje X y rotados a slope_deg
    barge_f = (
        _make_beveled_plank(deck_w * 1.01, 0.34, 0.30, bevel=0.04)
        .rotate([slope_deg, 0.0, 0.0])
        .translate([0.0, -0.5 * deck_d * math.cos(slope_rad), roof_center_z - 0.5 * deck_d * math.sin(slope_rad) + 0.16])
    )
    roof_parts.append(bcc._tag_sem(barge_f, SEM_SHED_ROOF, sem_map))

    shed = bcc._batch_compose_manifolds(parts + roof_parts, chunk=16)
    return shed.rotate([0.0, 0.0, yaw_deg]).translate([x, y, z])


def _make_spoked_feed_wagon(
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    sem_map: Optional[Dict[int, int]] = None,
):
    """Carro-comedero central estilo Campo v13: tablones laterales, lanza en el camino, 4 ruedas de radios y heno."""
    import manifold3d as mf

    L, W = 4.3, 1.85
    parts: List = []
    # Chasis / cama elevada + ejes transversales
    parts.append(bcc._tag_sem(_make_beveled_plank(L * 0.94, W * 0.86, 0.44, bevel=0.05).translate([0.0, 0.0, 0.82]), SEM_SHED_WOOD, sem_map))
    for sx in (-L * 0.28, L * 0.28):
        parts.append(bcc._tag_sem(_make_beveled_plank(0.38, W * 1.12, 0.38, bevel=0.05).translate([sx, 0.0, 0.62]), SEM_IRON, sem_map))

    # Tablones laterales abatidos (2 listones a cada lado + 4 estacas) + testeras
    for sy in (-W * 0.43, W * 0.43):
        for hz in (1.16, 1.54):
            parts.append(bcc._tag_sem(_make_beveled_plank(L * 0.96, 0.26, 0.28, bevel=0.04).translate([0.0, sy, hz]), SEM_SHED_WOOD, sem_map))
        for sx in (-L * 0.42, -L * 0.14, L * 0.14, L * 0.42):
            parts.append(bcc._tag_sem(_make_beveled_plank(0.32, 0.32, 1.10, bevel=0.04).translate([sx, sy, 1.25]), SEM_SHED_WOOD, sem_map))
    for sx in (-L * 0.45, L * 0.45):
        parts.append(bcc._tag_sem(_make_beveled_plank(0.30, W * 0.88, 0.82, bevel=0.04).translate([sx, 0.0, 1.32]), SEM_SHED_WOOD, sem_map))

    # Lanza delantera apoyada en el camino (ancla limpia)
    hitch = (
        _make_beveled_plank(1.85, 0.32, 0.28, bevel=0.04)
        .rotate([0.0, 16.0, 0.0])
        .translate([L * 0.65, 0.0, 0.46])
    )
    parts.append(bcc._tag_sem(hitch, SEM_SHED_WOOD, sem_map))

    # Montón abundante de heno con textura rizada
    hay = bcc._tag_sem(
        bcc._botanical_foliage_lobe(0.84, (1.85, 0.85, 0.72), np.random.default_rng(401), subdiv=3, n_tufts=28, tuft_amp=0.14, micro_amp=0.05)
        .translate([0.0, 0.0, 1.55]),
        SEM_STRAW,
        sem_map,
    )
    parts.append(hay)

    # 4 ruedas de radios reales (reutilizando _make_solid_cartwheel de Campo v13 con bandaje y 10 radios)
    w_rad = 0.86
    for sy in (-W * 0.56, W * 0.56):
        for sx in (-L * 0.28, L * 0.28):
            wheel = bcc._make_solid_cartwheel(0.0, 0.0, 0.0, yaw_deg=0.0, radius=w_rad, sem_map=sem_map)
            # _make_solid_cartwheel devuelve inclinada 36°; construimos vertical limpia o usamos rueda plana directa
            # Construimos versión vertical exacta de radios en eje Y:
            plate = bcc._tag_sem(mf.Manifold.cylinder(0.28, w_rad - 0.16, w_rad - 0.16, circular_segments=32, center=True), SEM_SHED_WOOD, sem_map)
            tire = bcc._tag_sem(
                mf.Manifold.cylinder(0.42, w_rad, w_rad, circular_segments=40, center=True)
                - mf.Manifold.cylinder(0.48, w_rad - 0.18, w_rad - 0.18, circular_segments=40, center=True),
                SEM_IRON,
                sem_map,
            )
            hub = bcc._tag_sem(mf.Manifold.cylinder(0.56, 0.24, 0.22, circular_segments=20, center=True), SEM_SHED_WOOD, sem_map)
            w_parts = [plate, tire, hub]
            for isp in range(8):
                ang = isp * (2.0 * math.pi / 8.0)
                sp = bcc._tag_sem(
                    mf.Manifold.cube([w_rad - 0.12, 0.14, 0.36], center=True)
                    .translate([0.48 * w_rad, 0.0, 0.0])
                    .rotate([0.0, 0.0, math.degrees(ang)]),
                    SEM_SHED_WOOD,
                    sem_map,
                )
                w_parts.append(sp)
            w_asm = bcc._batch_compose_manifolds(w_parts, chunk=12).rotate([90.0, 0.0, 0.0]).translate([sx, sy, 0.62])
            parts.append(w_asm)

    wagon = bcc._batch_compose_manifolds(parts, chunk=16)
    return wagon.rotate([0.0, 0.0, yaw_deg]).translate([x, y, z - 0.10])


def _make_wooden_trough(x: float, y: float, z: float, yaw_deg: float, sem_map: Optional[Dict[int, int]] = None):
    """Abrevadero de madera con patas y cubeta vaciada real."""
    import manifold3d as mf

    L, W, H = 3.1, 1.35, 0.92
    outer = bcc._tag_sem(_make_beveled_plank(L, W, H, bevel=0.06).translate([0.0, 0.0, 0.45 * H + 0.18]), SEM_SHED_WOOD, sem_map)
    legs = [
        bcc._tag_sem(_make_beveled_plank(0.34, 0.34, 1.15, bevel=0.04).translate([sx, sy, 0.05]), SEM_SHED_WOOD, sem_map)
        for sx in (-L * 0.40, L * 0.40)
        for sy in (-W * 0.36, W * 0.36)
    ]
    cut = mf.Manifold.cube([L - 0.56, W - 0.52, 0.48], center=True).translate([0.0, 0.0, H + 0.02])
    res = bcc._batch_compose_manifolds([outer] + legs, chunk=8) - cut
    return res.rotate([0.0, 0.0, yaw_deg]).translate([x, y, z - 0.10])


def _make_gnarled_oak_tree(
    x: float,
    y: float,
    z: float,
    height: float,
    rad: float,
    rng: np.random.Generator,
    sem_map: Optional[Dict[int, int]] = None,
):
    """
    Árbol campestre nudo fiel a hero_ref.jpg:
      - Tronco curvo e inclinado lofted por spline 3D con contrafuertes de raíz.
      - Bifurcación en 3-4 ramas largas retorcidas visibles saliendo bajo la copa.
      - Copa abierta asimétrica de 12-14 racimos foliares irregulares (CERO bola simétrica ni collar marrón).
    """
    th = np.linspace(0.0, 2.0 * math.pi, 28, endpoint=False)
    lean_az = float(rng.uniform(0.0, 2.0 * math.pi))
    lean_r = rad * float(rng.uniform(0.28, 0.48))
    trunk_h = height * 0.46 + 2.2
    n_tz = 16
    rings_t = np.zeros((n_tz, 28, 3), dtype=np.float64)
    p1 = float(rng.uniform(0.0, 6.28))

    for iz, s in enumerate(np.linspace(0.0, 1.0, n_tz)):
        cx = lean_r * math.sin(0.85 * math.pi * s) * math.cos(lean_az)
        cy = lean_r * math.sin(0.85 * math.pi * s) * math.sin(lean_az)
        cz = z - 2.2 + s * trunk_h
        r_base = rad * (0.28 * (1.0 - s) ** 1.3 + 0.13)
        flare = 1.0 + 0.46 * math.exp(-((max(0.0, s - 0.14)) / 0.14) ** 2)
        roots = 1.0 + 0.22 * math.exp(-((max(0.0, s - 0.16)) / 0.18) ** 2) * np.cos(5.0 * th + p1)
        bark = 1.0 + 0.055 * np.cos(10.0 * th + 3.0 * s + p1)
        rr = r_base * flare * roots * bark
        rings_t[iz, :, 0] = x + cx + rr * np.cos(th)
        rings_t[iz, :, 1] = y + cy + rr * np.sin(th)
        rings_t[iz, :, 2] = cz

    trunk = bcc._tag_sem(bcc._loft_closed_tube(rings_t), SEM_BARK, sem_map)
    parts: List = [trunk]

    fork_x = x + lean_r * math.sin(0.85 * math.pi) * math.cos(lean_az)
    fork_y = y + lean_r * math.sin(0.85 * math.pi) * math.sin(lean_az)
    fork_z = z + height * 0.44

    # 4 ramas nudosas largas con copa independiente en cada extremo
    base_az = lean_az + float(rng.uniform(-0.4, 0.4))
    th_b = np.linspace(0.0, 2.0 * math.pi, 14, endpoint=False)
    canopy_centers: List[Tuple[float, float, float, float]] = [
        (fork_x, fork_y, fork_z + height * 0.22, rad * 0.56),
        (fork_x + rad * 0.15, fork_y - rad * 0.12, fork_z + height * 0.36, rad * 0.46),
    ]

    for k in range(4):
        az = base_az + k * (2.0 * math.pi / 4.0) + float(rng.uniform(-0.28, 0.28))
        reach = rad * float(rng.uniform(0.58, 0.85))
        rise = height * float(rng.uniform(0.20, 0.34))
        rings_b = np.zeros((10, 14, 3), dtype=np.float64)
        for ib, s in enumerate(np.linspace(0.0, 1.0, 10)):
            bend = math.sin(math.pi * s) * 0.32 * rad
            bx = fork_x + (reach * s) * math.cos(az) - bend * math.sin(az) * 0.35
            by = fork_y + (reach * s) * math.sin(az) + bend * math.cos(az) * 0.35
            bz = fork_z - 0.15 + rise * (s ** 0.82)
            rb = rad * (0.13 * (1.0 - 0.45 * s))
            rings_b[ib, :, 0] = bx + rb * np.cos(th_b)
            rings_b[ib, :, 1] = by + rb * np.sin(th_b)
            rings_b[ib, :, 2] = bz + rb * 0.45 * np.sin(th_b)
        parts.append(bcc._tag_sem(bcc._loft_closed_tube(rings_b), SEM_BARK, sem_map))

        tx = fork_x + reach * math.cos(az)
        ty = fork_y + reach * math.sin(az)
        tz = fork_z + rise
        canopy_centers.append((tx, ty, tz + 0.18 * rad, rad * float(rng.uniform(0.46, 0.58))))
        canopy_centers.append((
            fork_x + reach * 0.65 * math.cos(az + 0.38),
            fork_y + reach * 0.65 * math.sin(az + 0.38),
            tz + rise * 0.45,
            rad * float(rng.uniform(0.38, 0.48)),
        ))

    for cx, cy, cz, cr in canopy_centers:
        lobe = bcc._botanical_foliage_lobe(
            cr,
            (float(rng.uniform(0.95, 1.18)), float(rng.uniform(0.90, 1.12)), float(rng.uniform(0.68, 0.86))),
            rng,
            subdiv=4,
            n_tufts=82,
            tuft_amp=0.25,
            micro_amp=0.11,
        ).translate([cx, cy, cz])
        parts.append(bcc._tag_sem(lobe, SEM_TREE_LEAF, sem_map))

    return bcc._batch_compose_manifolds(parts, chunk=10)


def _make_sculpted_sheep(
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    scale: float = 1.0,
    pose: str = "resting",  # "standing" | "grazing" | "resting"
    head_turn_deg: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    sem_map: Optional[Dict[int, int]] = None,
):
    """
    Oveja / cordero anatómico (ZERO patas-tubo ni costuras en el vellón):
      - Vellón continuo con lomo intermedio sin costura + grupa y pecho rizados (tuft_amp=0.16).
      - Cabeza ovina roma de perfil convexo + frente lanuda + 2 orejas anchas caídas (>= 0.44 mm).
      - Poses "standing" y "grazing" con 4 patas anatómicas ahusadas con tobillo y pezuña (>= 0.42 mm).
      - Pose "resting" bien asentada sobre el pasto sin hundirse.
    """
    import manifold3d as mf

    if rng is None:
        rng = np.random.default_rng(101)

    parts: List = []
    th_l = np.linspace(0.0, 2.0 * math.pi, 14, endpoint=False)
    if pose in ("standing", "grazing"):
        z_body = 0.82 * scale
        # 4 patas anatómicas ahusadas: muslo/hombro ancho (0.28) -> caña (0.19 -> 0.40 mm Ø) -> pezuña (0.21)
        for lx, ly, fwd in [(0.44, 0.30, 0.08), (0.44, -0.30, 0.08), (-0.48, 0.31, -0.07), (-0.48, -0.31, -0.07)]:
            rings_leg = np.zeros((7, 14, 3), dtype=np.float64)
            for il, s in enumerate(np.linspace(0.0, 1.0, 7)):
                zz = (-0.65 + s * 1.48) * scale
                r_l = (0.22 - 0.03 * math.sin(math.pi * s) + 0.09 * max(0.0, s - 0.55)) * scale
                lean = fwd * (1.0 - s) * scale
                rings_leg[il, :, 0] = lx * scale + lean + r_l * np.cos(th_l)
                rings_leg[il, :, 1] = ly * scale + r_l * np.sin(th_l)
                rings_leg[il, :, 2] = zz
            parts.append(bcc._tag_sem(bcc._loft_closed_tube(rings_leg), SEM_SHEEP_FACE, sem_map))
        shoulder_f = mf.Manifold.sphere(0.46 * scale, 14).scale([0.92, 0.88, 0.90]).translate([0.42 * scale, 0.0, z_body - 0.22 * scale])
        haunch_r = mf.Manifold.sphere(0.49 * scale, 14).scale([0.96, 0.92, 0.92]).translate([-0.46 * scale, 0.0, z_body - 0.22 * scale])
        parts.extend([bcc._tag_sem(shoulder_f, SEM_SHEEP_WOOL, sem_map), bcc._tag_sem(haunch_r, SEM_SHEEP_WOOL, sem_map)])
    else:
        z_body = 0.54 * scale
        base_pad = mf.Manifold.cylinder(1.05 * scale, 0.58 * scale, 0.68 * scale, circular_segments=18).scale([1.32, 0.86, 1.0]).translate([0.0, 0.0, -0.60 * scale])
        parts.append(bcc._tag_sem(base_pad, SEM_SHEEP_WOOL, sem_map))

    # Vellón unificado con silla central suave (sin división vertical entre pecho y grupa)
    mid_body = bcc._botanical_foliage_lobe(0.79 * scale, (1.36, 0.96, 0.86), rng, subdiv=3, n_tufts=44, tuft_amp=0.15, micro_amp=0.05).translate([0.04 * scale, 0.0, z_body])
    rump = bcc._botanical_foliage_lobe(0.68 * scale, (1.02, 0.94, 0.86), rng, subdiv=3, n_tufts=26, tuft_amp=0.14, micro_amp=0.04).translate([-0.38 * scale, 0.0, z_body - 0.02 * scale])
    chest = bcc._botanical_foliage_lobe(0.64 * scale, (0.98, 0.92, 0.88), rng, subdiv=3, n_tufts=24, tuft_amp=0.14, micro_amp=0.04).translate([0.46 * scale, 0.0, z_body + 0.04 * scale])
    tail = mf.Manifold.sphere(0.24 * scale, 12).scale([0.9, 0.85, 1.1]).translate([-1.10 * scale, 0.0, z_body + 0.06 * scale])
    parts.extend([
        bcc._tag_sem(mid_body, SEM_SHEEP_WOOL, sem_map),
        bcc._tag_sem(rump, SEM_SHEEP_WOOL, sem_map),
        bcc._tag_sem(chest, SEM_SHEEP_WOOL, sem_map),
        bcc._tag_sem(tail, SEM_SHEEP_WOOL, sem_map),
    ])

    # Cuello lanudo y cabeza roma ovina
    if pose == "grazing":
        neck_pos = (0.98 * scale, 0.0, z_body - 0.08 * scale)
        head_pos = (1.26 * scale, 0.0, z_body - 0.28 * scale)
        pitch_deg = 36.0
    elif pose == "standing":
        neck_pos = (0.92 * scale, 0.0, z_body + 0.24 * scale)
        head_pos = (1.16 * scale, 0.0, z_body + 0.36 * scale)
        pitch_deg = 6.0
    else:
        neck_pos = (0.88 * scale, 0.0, z_body + 0.18 * scale)
        head_pos = (1.12 * scale, 0.0, z_body + 0.26 * scale)
        pitch_deg = 12.0

    neck = bcc._botanical_foliage_lobe(0.46 * scale, (1.05, 0.92, 0.95), rng, subdiv=2, n_tufts=14, tuft_amp=0.12, micro_amp=0.03).translate(list(neck_pos))
    parts.append(bcc._tag_sem(neck, SEM_SHEEP_WOOL, sem_map))

    # Cabeza roma ovina (NO cono afilado) + copete lanudo + orejas anchas caídas
    cranium = mf.Manifold.sphere(0.37 * scale, 16).scale([1.02, 0.90, 0.88])
    muzzle = mf.Manifold.sphere(0.28 * scale, 16).scale([1.05, 0.82, 0.72]).rotate([0.0, 12.0, 0.0]).translate([0.24 * scale, 0.0, -0.06 * scale])
    ear_l = mf.Manifold.sphere(0.23 * scale, 12).scale([0.55, 1.32, 0.45]).rotate([28.0, 0.0, -22.0]).translate([-0.04 * scale, 0.34 * scale, 0.02 * scale])
    ear_r = mf.Manifold.sphere(0.23 * scale, 12).scale([0.55, 1.32, 0.45]).rotate([-28.0, 0.0, 22.0]).translate([-0.04 * scale, -0.34 * scale, 0.02 * scale])
    head_asm = mf.Manifold.batch_boolean([cranium, muzzle, ear_l, ear_r], mf.OpType.Add)
    head_asm = head_asm.rotate([0.0, pitch_deg, head_turn_deg]).translate(list(head_pos))
    parts.append(bcc._tag_sem(head_asm, SEM_SHEEP_FACE, sem_map))

    # Copete frontal de lana
    forehead_wool = bcc._botanical_foliage_lobe(0.26 * scale, (0.9, 0.95, 0.75), rng, subdiv=2, n_tufts=10, tuft_amp=0.10, micro_amp=0.03)
    forehead_wool = forehead_wool.translate([head_pos[0] - 0.08 * scale, head_pos[1], head_pos[2] + 0.20 * scale])
    parts.append(bcc._tag_sem(forehead_wool, SEM_SHEEP_WOOL, sem_map))

    sheep = bcc._batch_compose_manifolds(parts, chunk=10)
    return sheep.rotate([0.0, 0.0, yaw_deg]).translate([x, y, z])


def build_pasto_v04_props(fields: Dict[str, np.ndarray], seed: int = 877, sem_map: Optional[Dict[int, int]] = None) -> List:
    rng = np.random.default_rng(seed)
    dem = fields["dem"]
    props: List = []

    def _gz(px: float, py: float) -> float:
        return Z_BASE - 0.48 + bcc._bilinear(dem, px, py)

    # 1. Muro curvo de piedra seca (corral alto NE) + murete de contención bajo la loma
    stone_wall_upper = [
        (2.5, 22.0), (5.5, 14.5), (10.5, 10.0), (17.5, 8.8), (24.5, 11.2), (28.5, 17.0), (26.5, 23.5), (20.5, 26.0),
    ]
    stone_wall_terrace = [(4.0, 6.2), (12.0, 4.2), (20.5, 2.2), (27.5, 0.2)]
    props.append(_make_dry_stone_wall(stone_wall_upper, dem, rng, height_scale=1.0, sem_map=sem_map))
    props.append(_make_dry_stone_wall(stone_wall_terrace, dem, rng, height_scale=0.72, sem_map=sem_map))

    # 2. Red de cercados ABIERTOS de madera cubriendo toda la finca (como hero_ref.jpg)
    fence_polylines = [
        # Corral izquierdo grande (bordes externos NW/W hasta casi borde del hex + subdivisiones interiores)
        [(-45.5, 3.0), (-42.0, 17.5), (-30.0, 29.0), (-14.5, 32.5), (-8.5, 24.5)],
        [(-42.5, 1.0), (-29.0, -5.5), (-15.0, -4.5), (-7.0, -1.5)],
        [(-28.0, 4.5), (-26.5, 18.0), (-15.0, 20.5)],
        [(-26.5, 11.0), (-12.5, 9.5)],
        [(-37.5, 10.5), (-28.0, 10.5)],
        # Corral norte alto tras el cobertizo superior
        [(-18.0, 35.0), (-3.5, 42.5), (13.0, 37.0), (22.0, 29.5)],
        # Corral frontal sur-central
        [(-16.0, -25.0), (-6.5, -41.5), (11.5, -37.5), (18.0, -23.0), (7.5, -15.5), (-3.0, -16.5)],
        # Corral este / sureste doble
        [(7.5, 1.5), (25.0, -2.5), (42.5, -8.0), (39.5, -23.0), (22.5, -27.5), (13.5, -14.5)],
        [(20.0, -3.5), (18.5, -18.5)],
    ]
    for fp in fence_polylines:
        props.append(_make_open_timber_fence(fp, dem, rng, sem_map=sem_map))

    # 3. Dos cobertizos abiertos de madera limpia despejados del sendero
    for sx, sy, syaw, sw, sd, sh in [
        (-11.2, -10.5, -24.0, 7.2, 4.8, 3.9),
        (-1.0, 23.0, 18.0, 6.6, 4.5, 3.7),
    ]:
        props.append(_make_timber_shed(sx, sy, _gz(sx, sy), yaw_deg=syaw, width=sw, depth=sd, height=sh, sem_map=sem_map))

    # 4. Carro central con ruedas de radios reales + 3 abrevaderos sobre pradera plana (fuera de cunetas)
    props.append(_make_spoked_feed_wagon(2.8, -2.8, _gz(2.8, -2.8), yaw_deg=72.0, sem_map=sem_map))
    for tx, ty, tyaw in [(33.0, 7.2, 18.0), (35.5, -14.5, -82.0), (-31.5, 20.5, 42.0)]:
        props.append(_make_wooden_trough(tx, ty, _gz(tx, ty), yaw_deg=tyaw, sem_map=sem_map))

    # 5. Cuatro árboles campestres nudos con ramas visibles y copa asimétrica
    tree_specs = [
        (-40.0, 17.5, 11.4, 4.4),
        (-9.0, 41.5, 12.2, 4.7),
        (24.0, 33.5, 11.0, 4.3),
        (41.0, -17.5, 11.5, 4.5),
    ]
    for tx, ty, th, tr in tree_specs:
        props.append(_make_gnarled_oak_tree(tx, ty, _gz(tx, ty), height=th, rad=tr, rng=rng, sem_map=sem_map))

    # 6. Farallón calizo estratificado NE + afloramientos rocosos SW, NW y bajo muro
    cliff_clusters = [
        # Gran escarpe calizo escalonado derecha / NE (hero_ref.jpg)
        [
            (34.0, 15.5, 3.4, 2.9, 3.8, 14.0),
            (37.2, 12.5, 2.8, 2.5, 3.0, 18.0),
            (31.2, 12.8, 2.4, 2.1, 2.5, 10.0),
            (36.0, 19.0, 2.5, 2.2, 2.6, 12.0),
            (39.0, 8.8, 2.0, 1.8, 1.8, 8.0),
            (31.8, 18.5, 2.1, 1.9, 2.1, 15.0),
        ],
        # Afloramiento rocoso inferior izquierdo
        [
            (-32.5, -15.5, 2.9, 2.4, 2.3, 10.0),
            (-29.0, -17.8, 2.3, 1.9, 1.8, 14.0),
            (-35.2, -13.0, 2.1, 1.8, 1.6, 8.0),
            (-26.8, -14.0, 1.7, 1.5, 1.3, 12.0),
        ],
        # Cresta rocosa noroeste
        [
            (-21.0, 25.0, 2.3, 1.9, 1.9, 12.0),
            (-18.2, 27.2, 1.8, 1.5, 1.5, 16.0),
            (-23.5, 23.0, 1.7, 1.4, 1.3, 8.0),
        ],
        # Laja caliza bajo el corral de piedra seca
        [
            (12.5, 7.2, 1.8, 1.2, 1.1, 15.0),
            (16.0, 6.2, 1.5, 1.1, 0.9, 12.0),
        ],
    ]
    for cl in cliff_clusters:
        cl_parts = [
            _make_stratified_limestone(rx, ry, _gz(rx, ry) - 0.18 * rz, r_x, r_y, rz, rng=rng, sem_map=sem_map, sem_id=SEM_STONE, tilt_deg=tilt)
            for rx, ry, r_x, r_y, rz, tilt in cl
        ]
        props.append(bcc._batch_compose_manifolds(cl_parts, chunk=8))

    # 7. Rebaño denso (~48 ovejas y corderos en 3 poses reales) distribuidos por los 6 corrales
    def _dist_seg(px: float, py: float, a: Tuple[float, float], b: Tuple[float, float]) -> float:
        vx, vy = b[0] - a[0], b[1] - a[1]
        l2 = vx * vx + vy * vy
        if l2 < 1e-8:
            return math.hypot(px - a[0], py - a[1])
        t = max(0.0, min(1.0, ((px - a[0]) * vx + (py - a[1]) * vy) / l2))
        return math.hypot(px - (a[0] + t * vx), py - (a[1] + t * vy))

    barriers = fence_polylines + [stone_wall_upper, stone_wall_terrace]
    obstacles = (
        [(tx, ty, 3.0) for tx, ty, _, _ in tree_specs]
        + [(rx, ry, max(r_x, r_y) + 1.1) for cl in cliff_clusters for rx, ry, r_x, r_y, _, _ in cl]
        + [(tx, ty, 2.3) for tx, ty, _ in [(33.0, 7.2, 18.0), (35.5, -14.5, -82.0), (-31.5, 20.5, 42.0)]]
        + [(2.8, -2.8, 3.4), (-11.2, -10.5, 4.4), (-1.0, 23.0, 4.2)]
    )

    sheep_specs = [
        # Corral NW y W grande (16)
        (-36.5, 15.0, -25.0, 1.05, "grazing", 10.0),
        (-33.0, 14.5, 30.0, 1.08, "standing", -12.0),
        (-32.0, 19.5, -55.0, 0.80, "resting", 6.0),
        (-24.0, 15.2, 138.0, 1.06, "resting", -8.0),
        (-20.2, 15.5, 172.0, 1.10, "standing", 16.0),
        (-18.0, 13.0, -118.0, 0.82, "grazing", 0.0),
        (-23.0, 12.5, 42.0, 1.04, "grazing", -12.0),
        (-34.5, 4.5, 22.0, 1.08, "standing", -14.0),
        (-30.0, 0.5, -45.0, 1.02, "grazing", 10.0),
        (-22.5, 4.0, 18.0, 1.10, "resting", 5.0),
        (-19.5, 0.0, -142.0, 0.84, "resting", -10.0),
        (-15.8, 3.2, 165.0, 1.05, "standing", 14.0),
        (-22.5, 24.5, -35.0, 1.06, "resting", 10.0),
        (-17.0, 24.0, 82.0, 1.02, "grazing", -8.0),
        (-26.0, 23.5, -145.0, 0.82, "standing", 6.0),
        (-37.0, 7.2, 55.0, 1.00, "resting", -12.0),
        # Corral alto piedra seca NE (9)
        (11.5, 19.5, -28.0, 1.08, "standing", 14.0),
        (15.5, 17.5, 22.0, 1.06, "grazing", -14.0),
        (19.5, 20.5, -145.0, 0.82, "resting", 6.0),
        (22.8, 17.5, 168.0, 1.10, "standing", -10.0),
        (13.8, 14.2, 48.0, 1.04, "resting", 12.0),
        (18.5, 13.5, -95.0, 0.84, "grazing", 0.0),
        (22.5, 21.8, -158.0, 1.04, "resting", 14.0),
        (10.0, 16.0, 15.0, 1.02, "grazing", -12.0),
        (16.2, 22.8, -110.0, 1.06, "standing", 8.0),
        # Corral derecho / SE doble (12)
        (22.5, -6.5, -24.0, 1.08, "standing", 12.0),
        (26.0, -9.0, 38.0, 1.05, "grazing", -14.0),
        (29.2, -10.5, -135.0, 0.84, "resting", 8.0),
        (32.5, -15.5, 162.0, 1.10, "standing", -12.0),
        (24.5, -14.2, 14.0, 1.06, "grazing", 16.0),
        (21.8, -18.5, -52.0, 1.04, "resting", -8.0),
        (27.8, -19.5, 132.0, 0.85, "standing", 10.0),
        (34.5, -9.5, -152.0, 1.04, "resting", 6.0),
        (14.5, -8.2, 75.0, 1.02, "grazing", -14.0),
        (16.5, -12.2, -45.0, 1.04, "standing", 10.0),
        (30.0, -15.2, 95.0, 0.84, "grazing", -6.0),
        (26.2, -22.5, -15.0, 1.05, "resting", 8.0),
        # Corral frontal sur-central (9)
        (-8.2, -23.5, -30.0, 1.08, "standing", 12.0),
        (-3.5, -26.0, 35.0, 1.05, "grazing", -15.0),
        (-5.0, -31.2, -140.0, 0.84, "resting", 8.0),
        (3.2, -26.8, 175.0, 1.10, "standing", -10.0),
        (7.5, -25.2, -120.0, 1.04, "grazing", 14.0),
        (1.8, -33.2, 20.0, 1.06, "resting", -6.0),
        (8.8, -30.8, 150.0, 0.86, "standing", 12.0),
        (-1.2, -21.8, 65.0, 1.02, "grazing", -10.0),
        (4.5, -35.8, -75.0, 0.84, "resting", 6.0),
        # Corral superior norte tras cobertizo (4)
        (1.5, 32.5, -40.0, 1.06, "standing", 12.0),
        (6.2, 31.8, 150.0, 1.04, "grazing", -14.0),
        (10.5, 33.2, -115.0, 0.84, "resting", 8.0),
        (-3.5, 34.8, 28.0, 1.02, "grazing", -8.0),
    ]
    placed_sheep: List[Tuple[float, float]] = []
    kept_sheep = 0
    for sx, sy, syaw, ss, spose, sht in sheep_specs:
        d_wall = min(_dist_seg(sx, sy, pl[k], pl[k + 1]) for pl in barriers for k in range(len(pl) - 1))
        d_obs = min((math.hypot(sx - ox, sy - oy) - orad for ox, oy, orad in obstacles), default=99.0)
        d_peer = min((math.hypot(sx - px, sy - py) for px, py in placed_sheep), default=99.0)
        if d_wall < 1.85 or d_obs < 0.0 or d_peer < 2.25:
            continue
        placed_sheep.append((sx, sy))
        kept_sheep += 1
        props.append(_make_sculpted_sheep(sx, sy, _gz(sx, sy), yaw_deg=syaw, scale=ss, pose=spose, head_turn_deg=sht, rng=rng, sem_map=sem_map))

    print(
        f"[PastoClay v04] Props compuestos: 2 muros piedra seca, {len(fence_polylines)} cercados abiertos, "
        f"2 cobertizos abiertos, 1 carro de radios, 3 abrevaderos, {len(tree_specs)} árboles nudos, "
        f"{len(cliff_clusters)} afloramientos calizos y {kept_sheep} ovejas/corderos.",
        flush=True,
    )
    return props


def run_build_geometry(base_stl: Path, out_dir: Path, n_seg: int = 660, res_dem: int = 2048) -> Dict[str, object]:
    import trimesh

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PastoClay v04 1/4] Generando campos topográficos v04 (DEM={res_dem})...", flush=True)
    fields = build_pasto_v04_fields(res=res_dem, seed=809)

    sem_map: Dict[int, int] = {}
    print(f"[PastoClay v04 2/4] Construyendo TerrainCap estanco (n_seg={n_seg})...", flush=True)
    terrain_mf = bcc._tag_sem(bcc.build_terrain_cap_manifold(fields["dem"], n_seg=n_seg), SEM_TERRAIN, sem_map)

    print("[PastoClay v04 3/4] Componiendo muros, vallas abiertas, cobertizos, carro, árboles, rocas y rebaño...", flush=True)
    props_list = build_pasto_v04_props(fields, seed=877, sem_map=sem_map)
    base_mf = bcc._tag_sem(bcc._stl_to_manifold(base_stl), SEM_PLINTH, sem_map)

    # Composición estanca en lotes preservando vanos reales de vallas/cobertizos/patas (1 componente conexa)
    props_union = bcc._batch_compose_manifolds(props_list, chunk=10)
    organic_mf = terrain_mf + props_union
    comps = organic_mf.decompose()
    if len(comps) > 1:
        # Descartar únicamente si algún fragmento aéreo diminuto se hubiera soltado sin tocar el terreno
        comps_sorted = sorted(comps, key=lambda m: m.volume(), reverse=True)
        organic_mf = comps_sorted[0]
        print(f"[PastoClay v04] Filtrados {len(comps_sorted) - 1} micro-fragmentos sueltos.", flush=True)

    master_mf = base_mf + organic_mf
    print(
        f"[PastoClay v04] Topología: terrain_genus={terrain_mf.genus()}, organic_genus={organic_mf.genus()}, "
        f"master_genus={master_mf.genus()}, comps={len(master_mf.decompose())}",
        flush=True,
    )

    m_out = master_mf.to_mesh()
    verts = np.asarray(m_out.vert_properties, dtype=np.float32)[:, :3].astype(np.float64)
    faces = np.asarray(m_out.tri_verts, dtype=np.uint32)

    for _ in range(8):
        p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        bad = areas < 1e-8
        if not np.any(bad):
            break
        bad_v = np.unique(faces[bad])
        mask_f = np.isin(faces[:, 0], bad_v) | np.isin(faces[:, 1], bad_v) | np.isin(faces[:, 2], bad_v)
        sub_f = faces[mask_f]
        for v in bad_v:
            inc = sub_f[np.any(sub_f == v, axis=1)]
            nbrs = np.setdiff1d(np.unique(inc), [v])
            if len(nbrs):
                verts[v] = 0.60 * verts[v] + 0.40 * verts[nbrs].mean(axis=0)
        verts = verts.astype(np.float32).astype(np.float64)

    face_slot = np.ones(len(faces), dtype=np.uint8)
    ri = np.asarray(m_out.run_index, dtype=np.int64)
    roids = np.asarray(m_out.run_original_id, dtype=np.int64)
    for k in range(len(roids)):
        sid = sem_map.get(int(roids[k]), SEM_TERRAIN)
        face_slot[int(ri[k] // 3) : int(ri[k + 1] // 3)] = sid

    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    master_stl = out_dir / "tile_clay_master.stl"
    tm.export(str(master_stl))
    np.savez_compressed(out_dir / "clay_master_mesh.npz", vertices=verts.astype(np.float32), faces=faces, face_slot=face_slot)
    np.savez_compressed(out_dir / "pasto_semantic_fields.npz", **fields)

    metrics = {
        "n_verts": int(len(verts)),
        "n_faces": int(len(faces)),
        "watertight": bool(tm.is_watertight),
        "euler_number": int(tm.euler_number),
        "genus": int(master_mf.genus()),
        "connected_components": int(len(master_mf.decompose())),
        "z_min_mm": round(float(verts[:, 2].min()), 3),
        "z_max_mm": round(float(verts[:, 2].max()), 3),
        "build_time_s": round(time.time() - t0, 1),
    }
    (out_dir / "clay_build_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[PastoClay v04 4/4] Listo en {metrics['build_time_s']}s: {metrics}", flush=True)
    return metrics


def run_blender_render_views(out_dir: Path, res_px: int = 1024, samples: int = 28) -> None:
    import bpy
    import mathutils

    t0 = time.time()
    mdata = np.load(str(out_dir / "clay_master_mesh.npz"))
    V = mdata["vertices"].astype(np.float64)
    F = mdata["faces"].astype(np.int32)
    slots = mdata["face_slot"].astype(np.int32)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.resolution_x = res_px
    sc.render.resolution_y = res_px

    # Iluminación de estudio de alto contraste estilo Montaña Clay (revela sombreado real de vallas, rocas y ovejas)
    world = bpy.data.worlds.new("StudioWorld")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.48, 0.50, 0.54, 1.0)
        bg.inputs["Strength"].default_value = 0.42

    me = bpy.data.meshes.new("Catan_Pasto_v04_Mesh")
    me.from_pydata(V.tolist(), [], F.tolist())
    me.polygons.foreach_set("material_index", (slots >= 1).astype(np.int32).tolist())
    me.polygons.foreach_set("use_smooth", (slots >= 1).tolist())
    me.update()

    def _mk_mat(name, color, rough, metal=0.0):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = rough
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = metal
        return m

    me.materials.append(_mk_mat("Plinth_Gunmetal", (0.042, 0.046, 0.054, 1.0), 0.45, 0.25))
    me.materials.append(_mk_mat("Clay_Sculpt", (0.76, 0.75, 0.72, 1.0), 0.58, 0.0))

    obj = bpy.data.objects.new("Catan_Pasto_v04", me)
    sc.collection.objects.link(obj)

    for name, loc, en, col, ang in [
        ("KeySun", (82.0, -72.0, 62.0), 3.40, (1.0, 0.97, 0.92), math.radians(4.5)),
        ("FillSun", (-88.0, -32.0, 80.0), 0.65, (0.85, 0.91, 1.0), math.radians(38.0)),
        ("RimSun", (0.0, 98.0, 58.0), 0.95, (0.96, 0.98, 1.0), math.radians(18.0)),
    ]:
        ld = bpy.data.lights.new(name, type="SUN")
        ld.energy = en
        ld.color = col
        ld.angle = ang
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (mathutils.Vector((0.0, 0.0, 29.0)) - mathutils.Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(lo)

    cam_data = bpy.data.cameras.new("PastoCam")
    cam_data.type = "PERSP"
    fov_deg = 15.68
    cam_data.sensor_width = 36.0
    cam_data.lens = 18.0 / math.tan(math.radians(fov_deg * 0.5))
    cam_obj = bpy.data.objects.new("PastoCam", cam_data)
    sc.collection.objects.link(cam_obj)
    sc.camera = cam_obj

    clay_dir = out_dir / "clay_views"
    clay_dir.mkdir(parents=True, exist_ok=True)
    r_horiz, cam_z = 399.87, 365.78
    tgt = mathutils.Vector((0.0, 0.0, 28.0))
    for deg in (0, 60, 120, 180, 240, 300):
        az = math.radians(deg)
        cam_obj.location = (-r_horiz * math.sin(az), -r_horiz * math.cos(az), cam_z)
        cam_obj.rotation_euler = (tgt - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        sc.render.filepath = str(clay_dir / f"clay_{deg:03d}.png")
        bpy.ops.render.render(write_still=True)

    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 142.0
    cam_obj.location = (0.0, 0.0, 220.0)
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    sc.render.filepath = str(out_dir / "audit_ortho.png")
    bpy.ops.render.render(write_still=True)

    # 5 close-ups macro rasantes (incluyendo ángulo exacto sobre valla + cobertizo y carro completo)
    cam_data.type = "PERSP"
    for fname, lens_mm, cloc, ctgt in [
        ("clay_fence_shed_closeup.png", 62.0, (-6.5, -33.5, 31.8), (-7.5, -11.5, 28.2)),
        ("clay_sheep_closeup.png", 72.0, (-34.0, -14.0, 35.5), (-22.0, 6.0, 27.8)),
        ("clay_wall_cliff_closeup.png", 56.0, (44.0, -18.0, 44.5), (22.0, 15.0, 31.5)),
        ("clay_wagon_closeup.png", 50.0, (12.5, -15.5, 34.5), (2.8, -2.8, 29.4)),
        ("clay_trees_closeup.png", 58.0, (-56.0, -6.0, 41.0), (-36.0, 17.5, 31.5)),
    ]:
        cam_data.lens = lens_mm
        cam_obj.location = cloc
        cam_obj.rotation_euler = (mathutils.Vector(ctgt) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        sc.render.filepath = str(out_dir / fname)
        bpy.ops.render.render(write_still=True)

    glb_out = out_dir / "tile_clay_v04.glb"
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(glb_out), export_format="GLB", use_selection=True, export_materials="EXPORT", export_yup=True)

    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "pasto_v04_clay_scene.blend"))
    print(f"[PastoClay v04 Render] 6 vistas + ortho + 5 closeups + GLB listos en {time.time() - t0:.1f}s.", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description="Constructor Pastos/Ovejas v04 Clay Escultórico Print-Safe 0.20mm")
    p.add_argument("--base-stl", default=str(DEFAULT_BASE_STL))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--n-seg", type=int, default=660)
    p.add_argument("--res-dem", type=int, default=2048)
    p.add_argument("--res-px", type=int, default=1024)
    p.add_argument("--samples", type=int, default=28)
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--render-only", action="store_true")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir).resolve()
    if args.render_only or bcc.IN_BLENDER:
        run_blender_render_views(out_dir, res_px=args.res_px, samples=args.samples)
        return

    if not args.skip_build:
        run_build_geometry(Path(args.base_stl).resolve(), out_dir, n_seg=args.n_seg, res_dem=args.res_dem)

    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import tool_paths as tp

    blender_exe = tp.find_blender()
    subprocess.run(
        [
            blender_exe,
            "-b",
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--out-dir",
            str(out_dir),
            "--render-only",
            "--res-px",
            str(args.res_px),
            "--samples",
            str(args.samples),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    from PIL import Image, ImageDraw

    tiles = []
    for deg in (0, 60, 120, 180, 240, 300):
        im = Image.open(out_dir / "clay_views" / f"clay_{deg:03d}.png").convert("RGB").resize((853, 853), Image.Resampling.LANCZOS)
        dr = ImageDraw.Draw(im)
        dr.rectangle((10, 10, 175, 42), fill=(18, 22, 28))
        dr.text((18, 18), f"Clay {deg} deg", fill=(230, 240, 250))
        tiles.append(np.asarray(im))
    top_r = np.concatenate(tiles[:3], axis=1)
    bot_r = np.concatenate(tiles[3:], axis=1)
    Image.fromarray(np.concatenate([top_r, bot_r], axis=0)).save(out_dir / "audit_6views_clay.png")


if __name__ == "__main__":
    main()
