"""
Constructor 3D Watertight v3.0 para Bioma Pastos / Ovejas (`work_v03` · 0.20 mm FDM Print-Safe):
  - Basado en la nueva referencia aprobada (`hero_ref.jpg`), alineado visual y estructuralmente con Campo v13 y Montaña v08.
  - Suelo limpio de colinas amplias y suaves (cero ruido granulado tipo plastilina, cero briznas 3D, borde perimetral
    suave en rampa hasta Z=25.00 mm eliminando paredes verticales rayadas).
  - Arquitectura sólida imprimible sin bosque de micro-postes:
      * Red de cercados rústicos de madera en corrales (vallas con alma sólida sin puentes sueltos en aire).
      * Muro curvo de piedra seca mamposteada en el corral alto derecho (núcleo continuo + ~75 cantos facetados).
      * 2 cobertizos abiertos de madera con heno compacto interno y tejado de tablones (cero puentes horizontales sin soporte).
      * 1 carro-comedero central + 3 abrevaderos sólidos de madera.
      * 4 árboles frondosos de linde con tronco acanalado y copas foliadas 100% verdes (cero collar marrón).
      * Afloramientos de caliza angular facetada con grietas limpias.
      * ~40 ovejas y corderos en poses naturales (reclinadas o en pie con patas/vellón integrados >= 1.0 mm, cero faldones rectos).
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
SEM_FENCE_BERM = 7
SEM_SHED_WOOD = 8
SEM_SHED_ROOF = 9
SEM_STRAW = 10
SEM_BARK = 11
SEM_TREE_LEAF = 12

R = bcc.R
APOTHEM = bcc.APOTHEM
Z_BASE = bcc.Z_BASE
DEFAULT_BASE_STL = bcc.DEFAULT_BASE_STL
DEFAULT_OUT_DIR = REPO_ROOT / "Tableros-Catan" / "losetas" / "pasto" / "work_v03"


# Polilíneas de senderos rurales suaves entre los corrales (siguiendo hero_ref.jpg)
MAIN_PATHS: List[List[Tuple[float, float]]] = [
    [(-36.0, -4.0), (-20.0, -5.0), (-4.0, -1.5), (10.0, 2.0), (26.0, -2.0), (40.0, -4.0)],
    [(-4.0, -1.5), (-11.0, -14.0), (-21.0, -28.0)],
    [(-4.0, -1.5), (-2.0, 12.0), (-8.0, 26.0), (-10.0, 38.0)],
    [(10.0, 2.0), (5.0, 14.0), (3.0, 25.0)],
]


def build_pasto_v03_fields(res: int = 2048, seed: int = 613) -> Dict[str, np.ndarray]:
    import scipy.ndimage as ndi

    xs = np.linspace(-R, R, res, dtype=np.float64)
    ys = np.linspace(-R, R, res, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    de, dv = bcc._hex_distances(X, Y)

    # Solo fBm macro amplio (cero fbm_micro para evitar textura de plastilina en el suelo)
    fbm_broad = bcc._fbm((res, res), seed, sigmas=(110.0, 52.0), weights=(0.68, 0.32))

    # Colinas amplias suaves: loma alta derecha/noreste (corral piedra seca + roca), loma superior y suave caída frontal
    knoll_ne = 6.2 * np.exp(-((X - 18.0) ** 2 / (27.0 ** 2) + (Y - 14.0) ** 2 / (24.0 ** 2)))
    knoll_nw = 3.8 * np.exp(-((X + 20.0) ** 2 / (28.0 ** 2) + (Y - 18.0) ** 2 / (26.0 ** 2)))
    knoll_s = 1.6 * np.exp(-((X - 4.0) ** 2 / (32.0 ** 2) + (Y + 22.0) ** 2 / (25.0 ** 2)))
    base_hills = 2.05 + knoll_ne + knoll_nw + knoll_s + 0.62 * fbm_broad

    # Distancia mínima a la red de senderos entre corrales
    d_path = np.full_like(X, 999.0)
    for pl in MAIN_PATHS:
        d_path = np.minimum(d_path, bcc._min_dist_to_polyline(X, Y, pl))

    # Rampa perimetral suave hacia Z_BASE = 25.00 mm sin pared vertical rayada ni invasión de pads
    edge_taper = bcc._smoothstep(bcc.ROAD_MARGIN + 0.35, bcc.ROAD_MARGIN + 5.6, de) * bcc._smoothstep(
        bcc.PAD_RADIUS + 0.35, bcc.PAD_RADIUS + 4.8, dv
    )
    path_mask = (1.0 - bcc._smoothstep(1.15, 2.75, d_path)) * edge_taper
    path_depress = -0.32 * path_mask

    # Bancal suave bajo el corral alto de piedra seca sin borde circular marcado
    upper_pen_mask = np.exp(-(((X - 18.0) / 18.5) ** 2 + ((Y - 15.0) / 16.5) ** 2))
    dem = np.maximum(0.0, base_hills + path_depress + 1.15 * upper_pen_mask) * edge_taper
    dem = ndi.gaussian_filter(dem, sigma=1.8)

    return {
        "X": X.astype(np.float32),
        "Y": Y.astype(np.float32),
        "dem": dem.astype(np.float32),
        "path_mask": path_mask.astype(np.float32),
        "d_path": d_path.astype(np.float32),
        "de": de.astype(np.float32),
        "dv": dv.astype(np.float32),
        "edge_taper": edge_taper.astype(np.float32),
    }


def _make_faceted_limestone(
    x: float,
    y: float,
    z: float,
    r: float,
    rng: np.random.Generator,
    sem_map: Optional[Dict[int, int]] = None,
    sem_id: int = SEM_STONE,
):
    """Afloramiento calizo angular con planos de fractura y estratos reales (sin huevos lisos)."""
    import manifold3d as mf

    u, f_arr = bcc._get_icosphere(3)
    c_planes = bcc._fibonacci_sphere_jittered(16, rng, jitter=1.6)
    proj = np.max(u @ c_planes.T, axis=1)
    # Cortes más planos y facetados estilo caliza fracturada
    r_fac = np.clip(0.92 / np.maximum(proj, 0.58), 0.62, 1.18)
    # Ligera estratificación horizontal caliza sin voladizos invertidos
    strata = 1.0 + 0.065 * np.sin(u[:, 2] * 11.0 + float(rng.uniform(0.0, 6.28)))
    vp = u * (r * 0.90 * r_fac[:, None] * strata[:, None])
    vp[:, 0] *= float(rng.uniform(0.85, 1.35))
    vp[:, 1] *= float(rng.uniform(0.78, 1.25))
    vp[:, 2] *= float(rng.uniform(0.58, 0.86))
    # Base ligeramente ensanchada debajo de z=0 para anclaje limpio en pendiente
    low_m = vp[:, 2] < 0.0
    vp[low_m, :2] *= 1.06

    yaw = float(rng.uniform(0.0, 2.0 * math.pi))
    cy, sy = math.cos(yaw), math.sin(yaw)
    xr = vp[:, 0] * cy - vp[:, 1] * sy + x
    yr = vp[:, 0] * sy + vp[:, 1] * cy + y
    zr = vp[:, 2] + z
    mesh2 = mf.Mesh(
        vert_properties=np.ascontiguousarray(np.column_stack([xr, yr, zr]), dtype=np.float32),
        tri_verts=np.ascontiguousarray(f_arr, dtype=np.uint32),
    )
    return bcc._tag_sem(mf.Manifold(mesh2), sem_id, sem_map)


def _make_dry_stone_wall(
    pts: List[Tuple[float, float]],
    dem: np.ndarray,
    rng: np.random.Generator,
    sem_map: Optional[Dict[int, int]] = None,
):
    """Muro curvo de piedra seca mamposteada: núcleo continuo estanco + sillares/cantos facetados en 3 hiladas."""
    import manifold3d as mf

    parts: List = []
    # Resamplear polilínea cada ~1.05 mm
    dense_pts: List[Tuple[float, float]] = []
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg_l = math.hypot(x1 - x0, y1 - y0)
        n_s = max(2, int(round(seg_l / 1.05)))
        for j in range(n_s):
            t = j / n_s
            dense_pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    dense_pts.append(pts[-1])

    # 1. Núcleo continuo de mortero/piedra hundido -1.1 mm bajo terreno (garantiza genus=0 y 0 micro-huecos)
    for i in range(len(dense_pts) - 1):
        ax, ay = dense_pts[i]
        bx, by = dense_pts[i + 1]
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy) + 0.35
        ang = math.degrees(math.atan2(dy, dx))
        z0 = Z_BASE - 0.55 + bcc._bilinear(dem, ax, ay)
        z1 = Z_BASE - 0.55 + bcc._bilinear(dem, bx, by)
        mz = 0.5 * (z0 + z1)
        pitch = -math.degrees(math.atan2(z1 - z0, max(math.hypot(dx, dy), 1e-4)))
        core = mf.Manifold.cube([L, 1.56, 3.25], center=True).rotate([0.0, pitch, 0.0]).rotate([0.0, 0.0, ang]).translate([mx, my, mz + 0.45])
        parts.append(bcc._tag_sem(core, SEM_STONE_WALL, sem_map))

    # 2. Cantos facetados encajados en 3 hiladas (sin cantos flotantes)
    acc_s = 0.0
    for i in range(len(dense_pts) - 1):
        ax, ay = dense_pts[i]
        bx, by = dense_pts[i + 1]
        ds = math.hypot(bx - ax, by - ay)
        if ds < 1e-4:
            continue
        ux, uy = (bx - ax) / ds, (by - ay) / ds
        nx, ny = -uy, ux
        gz = Z_BASE - 0.55 + bcc._bilinear(dem, ax, ay)
        for row_idx, (hz, lat_off, r_c) in enumerate([(0.32, -0.34, 0.72), (0.35, 0.34, 0.70), (1.05, -0.22, 0.64), (1.08, 0.22, 0.62), (1.68, 0.0, 0.68)]):
            if (i + row_idx) % 2 == 1 and row_idx < 4:
                continue
            sx = ax + nx * (lat_off + float(rng.uniform(-0.06, 0.06))) + ux * float(rng.uniform(-0.15, 0.15))
            sy = ay + ny * (lat_off + float(rng.uniform(-0.06, 0.06))) + uy * float(rng.uniform(-0.15, 0.15))
            parts.append(_make_faceted_limestone(sx, sy, gz + hz, r=r_c * float(rng.uniform(0.90, 1.14)), rng=rng, sem_map=sem_map, sem_id=SEM_STONE_WALL))
        acc_s += ds

    wall = mf.Manifold.batch_boolean(parts, mf.OpType.Add)
    if wall.genus() != 0:
        # Refuerzo continuo superior sin huecos internos
        caps = []
        for i in range(len(dense_pts) - 1):
            ax, ay = dense_pts[i]
            bx, by = dense_pts[i + 1]
            mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
            dx, dy = bx - ax, by - ay
            L = math.hypot(dx, dy) + 0.45
            ang = math.degrees(math.atan2(dy, dx))
            mz = Z_BASE - 0.55 + 0.5 * (bcc._bilinear(dem, ax, ay) + bcc._bilinear(dem, bx, by))
            caps.append(bcc._tag_sem(mf.Manifold.cube([L, 1.65, 2.2], center=True).rotate([0.0, 0.0, ang]).translate([mx, my, mz + 0.90]), SEM_STONE_WALL, sem_map))
        wall = wall + mf.Manifold.batch_boolean(caps, mf.OpType.Add)
    return wall


def _make_paddock_fence(
    pts: List[Tuple[float, float]],
    dem: np.ndarray,
    rng: np.random.Generator,
    sem_map: Optional[Dict[int, int]] = None,
):
    """Valla rústica de corral en madera partida con zócalo y membrana continua (print-safe 0.20 mm)."""
    import manifold3d as mf

    parts: List = []
    for seg_idx in range(len(pts) - 1):
        x0, y0 = pts[seg_idx]
        x1, y1 = pts[seg_idx + 1]
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L < 1.2:
            continue
        ang_deg = math.degrees(math.atan2(dy, dx))
        n_posts = max(2, int(round(L / 3.4)) + 1)
        zs = []
        n_rad_p = 28
        n_len_p = 18
        th_p = np.linspace(0.0, 2.0 * math.pi, n_rad_p, endpoint=False)
        for k in range(n_posts):
            t = k / (n_posts - 1)
            px, py = x0 + t * dx, y0 + t * dy
            pz = Z_BASE - 0.55 + bcc._bilinear(dem, px, py)
            zs.append(pz)
            ph1 = float(rng.uniform(0.0, 6.28))
            lean_x = float(rng.uniform(-0.10, 0.10))
            lean_y = float(rng.uniform(-0.10, 0.10))
            rings_p = np.zeros((n_len_p, n_rad_p, 3), dtype=np.float64)
            for iz, s in enumerate(np.linspace(0.0, 1.0, n_len_p)):
                z_loc = -1.8 + s * 4.25
                top_bevel = 1.0 - 0.30 * max(0.0, (s - 0.86) / 0.14) ** 1.3
                r_mean = (0.44 - 0.07 * s) * top_bevel
                split_sq = 1.0 + 0.06 * np.cos(4.0 * th_p + 0.35)
                grain = 1.0 + 0.05 * np.cos(12.0 * th_p + 2.0 * s + ph1)
                rr = r_mean * split_sq * grain
                rings_p[iz, :, 0] = px + lean_x * s + rr * np.cos(th_p)
                rings_p[iz, :, 1] = py + lean_y * s + rr * np.sin(th_p)
                rings_p[iz, :, 2] = pz + z_loc
            parts.append(bcc._tag_sem(bcc._loft_closed_tube(rings_p), SEM_FENCE_WOOD, sem_map))

        n_rad_r = 22
        n_len_r = 18
        th_r = np.linspace(0.0, 2.0 * math.pi, n_rad_r, endpoint=False)
        for k in range(n_posts - 1):
            t0, t1 = k / (n_posts - 1), (k + 1) / (n_posts - 1)
            mx = x0 + 0.5 * (t0 + t1) * dx
            my = y0 + 0.5 * (t0 + t1) * dy
            mz = 0.5 * (zs[k] + zs[k + 1])
            seg_len = L / (n_posts - 1) + 0.50
            dz = zs[k + 1] - zs[k]
            pitch_deg = -math.degrees(math.atan2(dz, L / (n_posts - 1)))

            for h_rail in (0.95, 1.80):
                rings_r = np.zeros((n_len_r, n_rad_r, 3), dtype=np.float64)
                ph_r = float(rng.uniform(0.0, 6.28))
                for ix, s in enumerate(np.linspace(-0.5, 0.5, n_len_r)):
                    x_loc = s * seg_len
                    bow_z = -0.06 * (1.0 - 4.0 * s * s)
                    taper_end = 1.0 - 0.12 * max(0.0, (abs(s) - 0.44) / 0.06)
                    grain = 1.0 + 0.05 * np.cos(10.0 * th_r + 3.0 * s + ph_r)
                    ry = 0.40 * taper_end * grain
                    rz = 0.27 * taper_end * grain
                    rings_r[ix, :, 0] = x_loc
                    rings_r[ix, :, 1] = ry * np.cos(th_r)
                    rings_r[ix, :, 2] = rz * np.sin(th_r) + bow_z
                rail_mf = bcc._tag_sem(
                    bcc._loft_closed_tube(rings_r).rotate([0.0, pitch_deg, 0.0]).rotate([0.0, 0.0, ang_deg]).translate([mx, my, mz + h_rail]),
                    SEM_FENCE_WOOD,
                    sem_map,
                )
                parts.append(rail_mf)

            berm = bcc._tag_sem(
                mf.Manifold.cube([seg_len - 0.10, 0.85, 2.40], center=True).rotate([0.0, pitch_deg, 0.0]).rotate([0.0, 0.0, ang_deg]).translate([mx, my, mz - 0.25]),
                SEM_FENCE_BERM,
                sem_map,
            )
            web = bcc._tag_sem(
                mf.Manifold.cube([seg_len - 0.12, 0.44, 2.85], center=True).rotate([0.0, pitch_deg, 0.0]).rotate([0.0, 0.0, ang_deg]).translate([mx, my, mz + 0.22]),
                SEM_FENCE_BERM,
                sem_map,
            )
            parts.extend([berm, web])

    return mf.Manifold.batch_boolean(parts, mf.OpType.Add)


def _make_timber_shed(
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    width: float = 6.8,
    depth: float = 4.6,
    height: float = 3.8,
    sem_map: Optional[Dict[int, int]] = None,
):
    """
    Cobertizo rústico de madera abierta 100% imprimible sin soportes en 0.20 mm (genus==0 estricto):
      - 4 postes robustos de esquina + paredes trasera y laterales cerradas.
      - Masa compacta de heno interior inclinada bajo el alero (soporta todo el tejado sin puentes en aire).
      - Losa base continua de tejado + 9 tablones biselados superpuestos sin micro-huecos entre tablas.
    """
    import manifold3d as mf

    parts: List = []
    # Base sólida hundida en la ladera
    floor = bcc._tag_sem(mf.Manifold.cube([width * 0.98, depth * 0.98, 2.6], center=True).translate([0.0, 0.0, -1.0]), SEM_SHED_WOOD, sem_map)
    parts.append(floor)

    # 4 postes gruesos en esquinas
    px, py = width * 0.44, depth * 0.44
    for sx in (-px, px):
        for sy in (-py, py):
            h_p = height * (0.80 if sy < 0 else 0.96)
            post = bcc._tag_sem(mf.Manifold.cylinder(h_p + 1.6, 0.50, 0.44, circular_segments=16).translate([sx, sy, -1.0]), SEM_SHED_WOOD, sem_map)
            parts.append(post)

    # Pared trasera (+Y local) y laterales (±X local) sólidas cerradas al terreno
    back_wall = bcc._tag_sem(mf.Manifold.cube([width * 0.98, 0.78, height * 0.94 + 1.4], center=True).translate([0.0, py - 0.06, height * 0.42 - 0.5]), SEM_SHED_WOOD, sem_map)
    parts.append(back_wall)
    for sx in (-px + 0.06, px - 0.06):
        side_w = bcc._tag_sem(mf.Manifold.cube([0.76, depth * 0.96, height * 0.84 + 1.4], center=True).translate([sx, 0.0, height * 0.36 - 0.5]), SEM_SHED_WOOD, sem_map)
        parts.append(side_w)

    # Relleno interior sólido de heno + cuña bajo todo el tejado (0 puentes ni micro-túneles)
    hay_core = bcc._tag_sem(
        mf.Manifold.cube([width * 0.90, depth * 0.92, height * 0.88 + 1.2], center=True)
        .rotate([13.0, 0.0, 0.0])
        .translate([0.0, 0.08, height * 0.40 - 0.3]),
        SEM_STRAW,
        sem_map,
    )
    parts.append(hay_core)
    hay_front = bcc._tag_sem(
        mf.Manifold.sphere(depth * 0.36, 22).scale([1.35, 0.88, 0.68]).translate([0.0, -depth * 0.20, 0.50]),
        SEM_STRAW,
        sem_map,
    )
    parts.append(hay_front)

    # Losa continua bajo el tejado para impedir micro-túneles entre tablones
    roof_deck = bcc._tag_sem(
        mf.Manifold.cube([width * 1.12, depth * 1.16, 0.65], center=True)
        .rotate([14.0, 0.0, 0.0])
        .translate([0.0, -0.05, height * 0.87]),
        SEM_SHED_ROOF,
        sem_map,
    )
    parts.append(roof_deck)

    n_planks = 8
    pw = (width * 1.14) / n_planks
    for ip in range(n_planks):
        ox = -width * 0.57 + (ip + 0.5) * pw
        thick = 0.72 + (0.09 if ip % 2 == 0 else 0.0)
        plank = bcc._tag_sem(
            mf.Manifold.cube([pw * 1.04, depth * 1.18, thick], center=True)
            .rotate([14.0, 0.0, 0.0])
            .translate([ox, -0.05, height * 0.90]),
            SEM_SHED_ROOF,
            sem_map,
        )
        parts.append(plank)

    beam = bcc._tag_sem(mf.Manifold.cube([width * 1.08, 0.72, 0.72], center=True).translate([0.0, -py + 0.05, height * 0.72]), SEM_SHED_WOOD, sem_map)
    parts.append(beam)

    shed = mf.Manifold.batch_boolean(parts, mf.OpType.Add)
    if shed.genus() != 0:
        core_fix = bcc._tag_sem(mf.Manifold.cube([width * 0.85, depth * 0.85, height * 0.80], center=True).translate([0.0, 0.0, height * 0.38]), SEM_STRAW, sem_map)
        shed = shed + core_fix
    return shed.rotate([0.0, 0.0, yaw_deg]).translate([x, y, z])


def _make_wooden_trough(
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    length: float = 3.6,
    width: float = 1.65,
    height: float = 1.15,
    is_cart: bool = False,
    sem_map: Optional[Dict[int, int]] = None,
):
    """Abrevadero biselado o carro-comedero artesanal de madera con ruedas con radios y heno esculpido."""
    import manifold3d as mf

    parts: List = []
    if is_cart:
        # Carro abierto de forraje (genus==0 estricto): caja maciza de madera + heno abundante + 4 ruedas integradas
        bed = bcc._tag_sem(mf.Manifold.cube([length * 0.96, width * 0.88, 1.55], center=True).translate([0.0, 0.0, 0.72]), SEM_SHED_WOOD, sem_map)
        plinth_c = bcc._tag_sem(mf.Manifold.cube([length * 0.80, width * 0.74, 1.55], center=True).translate([0.0, 0.0, -0.25]), SEM_SHED_WOOD, sem_map)
        axle_pad = bcc._tag_sem(mf.Manifold.cube([length * 0.72, width * 1.08, 1.15], center=True).translate([0.0, 0.0, -0.05]), SEM_SHED_WOOD, sem_map)
        parts.extend([bed, plinth_c, axle_pad])
        for sx in (-length * 0.44, length * 0.44):
            parts.append(bcc._tag_sem(mf.Manifold.cube([0.46, width * 0.94, height * 0.78], center=True).translate([sx, 0.0, 1.15]), SEM_SHED_WOOD, sem_map))
        for sy in (-width * 0.43, width * 0.43):
            parts.append(bcc._tag_sem(mf.Manifold.cube([length * 0.98, 0.34, 0.50], center=True).translate([0.0, sy, 1.48]), SEM_SHED_WOOD, sem_map))
        hay = bcc._tag_sem(
            bcc._botanical_foliage_lobe(width * 0.48, (length * 0.44 / width, 0.86, 0.78), np.random.default_rng(77), subdiv=3, n_tufts=24, tuft_amp=0.14, micro_amp=0.05)
            .translate([0.0, 0.0, 1.56]),
            SEM_STRAW,
            sem_map,
        )
        parts.append(hay)
        for sy in (-width * 0.52, width * 0.52):
            for sx in (-length * 0.28, length * 0.28):
                rim = bcc._tag_sem(mf.Manifold.cylinder(0.46, 0.72, 0.72, circular_segments=24).rotate([90.0, 0.0, 0.0]).translate([sx, sy, 0.48]), SEM_SHED_WOOD, sem_map)
                hub = bcc._tag_sem(mf.Manifold.cylinder(0.62, 0.32, 0.32, circular_segments=16).rotate([90.0, 0.0, 0.0]).translate([sx, sy, 0.48]), SEM_SHED_WOOD, sem_map)
                parts.extend([rim, hub])
        res = mf.Manifold.batch_boolean(parts, mf.OpType.Add)
    else:
        body = bcc._tag_sem(mf.Manifold.cube([length, width, height + 1.3], center=True).translate([0.0, 0.0, height * 0.42 - 0.65]), SEM_SHED_WOOD, sem_map)
        parts.append(body)
        for sx in (-length * 0.46, length * 0.46):
            for sy in (-width * 0.44, width * 0.44):
                parts.append(bcc._tag_sem(mf.Manifold.cylinder(height + 1.4, 0.26, 0.22, circular_segments=12).translate([sx, sy, -0.75]), SEM_SHED_WOOD, sem_map))
        cut = mf.Manifold.cube([length - 0.82, width - 0.68, 0.52], center=True).translate([0.0, 0.0, height * 0.82])
        res = mf.Manifold.batch_boolean(parts, mf.OpType.Add) - cut
    return res.rotate([0.0, 0.0, yaw_deg]).translate([x, y, z - 0.22])


def _make_clean_sheep(
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    scale: float = 1.0,
    standing: bool = False,
    head_turn_deg: float = 0.0,
    graze_pitch_deg: float = 14.0,
    rng: np.random.Generator = None,
    sem_map: Optional[Dict[int, int]] = None,
):
    """
    Oveja esculpida limpia (CERO bloques rectos colgantes ni palillos < 1.0 mm):
      - Pose A (`standing=False`, ~65%): cuerpo lanudo Voronoi reclinado directamente en el pasto.
      - Pose B (`standing=True`, ~35%): oveja erguida con cuartos delanteros y traseros robustos (>= 1.05 mm)
        integrados en el vellón + cabeza con hocico, frente lanuda, ojos y orejas caídas definidas.
    """
    import manifold3d as mf

    if rng is None:
        rng = np.random.default_rng(101)

    parts: List = []
    if standing:
        z_body = 0.84 * scale
        # Cuartos delanteros y traseros gruesos (>= 1.05 mm ancho) hondamente anclados bajo el terreno (-1.3 mm)
        front_legs = bcc._tag_sem(
            mf.Manifold.cylinder(2.15 * scale, 0.58 * scale, 0.48 * scale, circular_segments=18)
            .scale([0.92, 1.15, 1.0])
            .translate([0.62 * scale, 0.0, -1.35 * scale]),
            SEM_SHEEP_WOOL,
            sem_map,
        )
        rear_legs = bcc._tag_sem(
            mf.Manifold.cylinder(2.15 * scale, 0.60 * scale, 0.50 * scale, circular_segments=18)
            .scale([0.95, 1.18, 1.0])
            .translate([-0.68 * scale, 0.0, -1.35 * scale]),
            SEM_SHEEP_WOOL,
            sem_map,
        )
        # Quilla central estrecha rehundida bajo la panza (invisible lateralmente, impide túnel genus=1 entre patas)
        center_keel = bcc._tag_sem(
            mf.Manifold.cube([1.85 * scale, 0.52 * scale, 2.55 * scale], center=True)
            .translate([-0.03 * scale, 0.0, -0.35 * scale]),
            SEM_SHEEP_WOOL,
            sem_map,
        )
        parts.extend([front_legs, rear_legs, center_keel])
    else:
        z_body = 0.50 * scale
        # Raíz ventral estrecha bajo el terreno en ladera (invisible desde fuera, evita micro-túnel en pendiente)
        belly = bcc._tag_sem(
            mf.Manifold.cylinder(1.45 * scale, 0.72 * scale, 0.84 * scale, circular_segments=20)
            .scale([1.45, 0.86, 1.0])
            .translate([0.05 * scale, 0.0, -0.95 * scale]),
            SEM_SHEEP_WOOL,
            sem_map,
        )
        parts.append(belly)

    # Cuerpo principal de vellón en nubes rizadas claras (tuft_amp=0.14 para lectura nítida en Clay y PBR)
    wool_body = bcc._tag_sem(
        bcc._botanical_foliage_lobe(
            1.02 * scale, (1.46, 1.00, 0.92), rng, subdiv=3, n_tufts=34, tuft_amp=0.145, micro_amp=0.045
        ).translate([0.0, 0.0, z_body]),
        SEM_SHEEP_WOOL,
        sem_map,
    )
    parts.append(wool_body)

    # Cuello lanudo ancho uniendo suavemente pecho y cabeza
    neck = bcc._tag_sem(
        mf.Manifold.sphere(0.62 * scale, 18).scale([1.10, 0.92, 0.95]).translate([1.05 * scale, 0.0, z_body + 0.18 * scale]),
        SEM_SHEEP_WOOL,
        sem_map,
    )
    parts.append(neck)

    # Copete frontal de lana sobre la frente
    crest = bcc._tag_sem(
        bcc._botanical_foliage_lobe(
            0.44 * scale, (0.95, 0.95, 0.85), rng, subdiv=2, n_tufts=14, tuft_amp=0.10, micro_amp=0.03
        ).translate([1.22 * scale, 0.0, z_body + 0.52 * scale]),
        SEM_SHEEP_WOOL,
        sem_map,
    )
    parts.append(crest)

    # Rabito mullido
    tail = bcc._tag_sem(
        mf.Manifold.sphere(0.32 * scale, 14).translate([-1.38 * scale, 0.0, z_body + 0.05 * scale]),
        SEM_SHEEP_WOOL,
        sem_map,
    )
    parts.append(tail)

    # Cabeza con cráneo + hocico definido + par de orejas caídas gruesas (>= 0.45 mm)
    skull = mf.Manifold.sphere(0.46 * scale, 18).scale([1.15, 0.88, 0.92])
    muzzle = mf.Manifold.sphere(0.34 * scale, 16).scale([1.18, 0.72, 0.68]).rotate([0.0, 14.0, 0.0]).translate([0.36 * scale, 0.0, -0.08 * scale])
    ear_l = mf.Manifold.sphere(0.24 * scale, 14).scale([0.65, 1.38, 0.50]).rotate([32.0, 0.0, -18.0]).translate([-0.06 * scale, 0.40 * scale, 0.04 * scale])
    ear_r = mf.Manifold.sphere(0.24 * scale, 14).scale([0.65, 1.38, 0.50]).rotate([-32.0, 0.0, 18.0]).translate([-0.06 * scale, -0.40 * scale, 0.04 * scale])
    head_asm = mf.Manifold.batch_boolean([skull, muzzle, ear_l, ear_r], mf.OpType.Add)
    head_asm = head_asm.rotate([0.0, graze_pitch_deg, head_turn_deg]).translate([1.40 * scale, 0.0, z_body + 0.24 * scale])
    parts.append(bcc._tag_sem(head_asm, SEM_SHEEP_FACE, sem_map))

    sheep = mf.Manifold.batch_boolean(parts, mf.OpType.Add)
    return sheep.rotate([0.0, 0.0, yaw_deg]).translate([x, y, z])


def _make_clean_meadow_tree(
    x: float,
    y: float,
    z: float,
    height: float,
    rad: float,
    rng: np.random.Generator,
    sem_map: Optional[Dict[int, int]] = None,
):
    """
    Árbol frondoso limpio SIN collar marrón bajo la copa:
      - Tronco acanalado y 5 ramas etiquetados SEM_BARK entrando por dentro de los lóbulos de follaje.
      - Toda la copa y su collar interno de unión van etiquetados SEM_TREE_LEAF (100% verde).
    """
    import manifold3d as mf

    trunk = bcc._tag_sem(
        bcc._make_fluted_trunk(
            height=height * 0.52 + 2.4,
            r_bot=rad * 0.34,
            r_mid=rad * 0.20,
            r_top=rad * 0.14,
            z_start=z - 2.4,
            rng=rng,
            rad_segs=38,
            z_segs=22,
            root_flares=5,
        ).translate([x, y, 0.0]),
        SEM_BARK,
        sem_map,
    )
    parts = [trunk]
    base_ang = float(rng.uniform(0.0, 6.28))
    limb_tips: List[Tuple[float, float, float]] = []
    for k in range(5):
        az = base_ang + k * (2.0 * math.pi / 5.0) + float(rng.uniform(-0.18, 0.18))
        tilt_deg = float(rng.uniform(22.0, 30.0))
        b_len = height * 0.24
        limb = mf.Manifold.cylinder(b_len, rad * 0.14, rad * 0.09, circular_segments=16)
        limb = limb.rotate([0.0, tilt_deg, 0.0]).rotate([0.0, 0.0, math.degrees(az)])
        parts.append(bcc._tag_sem(limb.translate([x, y, z + height * 0.28]), SEM_BARK, sem_map))
        horiz = (height * 0.21) * math.sin(math.radians(tilt_deg))
        limb_tips.append((
            x + (horiz + 0.14 * rad) * math.cos(az),
            y + (horiz + 0.14 * rad) * math.sin(az),
            z + height * 0.50,
        ))

    boughs_specs = [
        (x, y, z + height * 0.52, rad * 0.76, (1.06, 1.02, 0.88), 4, 95),
        (x, y, z + height * 0.70, rad * 0.64, (1.02, 1.00, 0.92), 4, 85),
    ]
    for k in range(5):
        tx, ty, tz = limb_tips[k]
        rr = rad * float(rng.uniform(0.48, 0.56))
        boughs_specs.append((tx, ty, tz, rr, (1.05, 0.98, 0.88), 4, 90))
        az_s = base_ang + k * (2.0 * math.pi / 5.0) + 0.34
        boughs_specs.append((
            x + rad * 0.36 * math.cos(az_s),
            y + rad * 0.36 * math.sin(az_s),
            z + height * float(rng.uniform(0.66, 0.74)),
            rad * float(rng.uniform(0.42, 0.50)),
            (0.98, 1.00, 0.92),
            4,
            78,
        ))
    boughs_specs.append((x + 0.08 * rad, y - 0.08 * rad, z + height * 0.83, rad * 0.45, (0.95, 0.95, 0.98), 4, 80))

    for bx, by, bz, rr, sc_xyz, sdv, n_tf in boughs_specs:
        lobe = bcc._tag_sem(
            bcc._botanical_foliage_lobe(rr, sc_xyz, rng, subdiv=sdv, n_tufts=n_tf, tuft_amp=0.26, micro_amp=0.10).translate([bx, by, bz]),
            SEM_TREE_LEAF,
            sem_map,
        )
        parts.append(lobe)

    # Núcleo interior de follaje para garantizar genus=0 estricto (siempre SEM_TREE_LEAF, nunca marrón)
    core_plug = bcc._tag_sem(mf.Manifold.sphere(rad * 0.64, 22).translate([x, y, z + height * 0.54]), SEM_TREE_LEAF, sem_map)
    parts.append(core_plug)
    return mf.Manifold.batch_boolean(parts, mf.OpType.Add)


def build_pasto_v03_props(fields: Dict[str, np.ndarray], seed: int = 743, sem_map: Optional[Dict[int, int]] = None):
    rng = np.random.default_rng(seed)
    dem = fields["dem"]
    props: List = []

    def _gz(px: float, py: float) -> float:
        return Z_BASE - 0.55 + bcc._bilinear(dem, px, py)

    # 1. Muro curvo de piedra seca rodeando el corral alto NE (como hero_ref.jpg)
    stone_wall_pts = [
        (3.0, 21.5), (6.0, 14.0), (10.5, 9.5), (17.5, 8.0), (24.5, 10.5), (29.5, 16.0), (29.0, 22.5), (22.5, 25.5),
    ]
    props.append(_make_dry_stone_wall(stone_wall_pts, dem, rng, sem_map=sem_map))

    # 2. Red de cercados rústicos de madera formando corrales claros con portillos en senderos
    fence_polylines = [
        # Corral izquierdo grande (borde exterior NW -> W -> SW -> divisor interior)
        [(-40.0, -2.0), (-39.0, 14.0), (-29.0, 25.0), (-15.0, 29.0), (-8.5, 22.0)],
        [(-37.0, -5.0), (-26.0, -8.5), (-14.0, -6.5), (-7.5, -2.0)],
        [(-25.0, 2.0), (-24.0, 15.0), (-14.0, 17.5)],
        [(-24.0, 8.0), (-11.0, 6.5)],
        # Corral central-norte junto al cobertizo superior
        [(-6.0, 27.0), (-1.5, 34.0), (10.0, 35.5), (18.0, 28.0)],
        # Corral inferior-central (debajo del cobertizo bajo)
        [(-14.5, -22.0), (-10.0, -35.0), (4.0, -38.5), (15.0, -29.0), (9.5, -17.5), (-2.0, -16.5)],
        # Corral derecho grande (entre piedra seca y borde SE)
        [(8.0, 2.5), (23.0, -1.5), (36.5, -5.0), (35.0, -18.5), (20.5, -22.5), (11.5, -13.0)],
        [(16.0, -1.0), (15.0, -11.5)],
    ]
    for fp in fence_polylines:
        props.append(_make_paddock_fence(fp, dem, rng, sem_map=sem_map))

    # 3. Dos cobertizos abiertos de madera con heno compacto interno (como hero_ref.jpg)
    for sx, sy, syaw, sw, sd, sh in [
        (-9.5, -12.0, -28.0, 6.8, 4.6, 3.8),  # Cobertizo inferior-centro
        (-0.5, 22.5, 18.0, 6.4, 4.4, 3.6),    # Cobertizo superior-centro (despejado del muro piedra seca)
    ]:
        props.append(_make_timber_shed(sx, sy, _gz(sx, sy), yaw_deg=syaw, width=sw, depth=sd, height=sh, sem_map=sem_map))

    # 4. Carro-comedero central + 3 abrevaderos sólidos
    props.append(_make_wooden_trough(4.0, -2.5, _gz(4.0, -2.5), yaw_deg=78.0, length=4.2, width=1.8, height=1.25, is_cart=True, sem_map=sem_map))
    for tx, ty, tyaw in [
        (30.5, -11.5, -80.0),
        (25.0, 4.5, 18.0),
        (-28.0, 18.0, 42.0),
    ]:
        props.append(_make_wooden_trough(tx, ty, _gz(tx, ty), yaw_deg=tyaw, length=3.2, width=1.35, height=0.95, is_cart=False, sem_map=sem_map))

    # 5. Cuatro árboles frondosos limpios en los vértices/lindes
    tree_specs = [
        (-37.5, 12.5, 10.8, 4.3),
        (-7.5, 38.5, 11.8, 4.6),
        (25.5, 31.5, 10.6, 4.2),
        (36.0, -17.5, 11.2, 4.4),
    ]
    for tx, ty, th, tr in tree_specs:
        props.append(_make_clean_meadow_tree(tx, ty, _gz(tx, ty), height=th, rad=tr, rng=rng, sem_map=sem_map))

    # 6. Afloramientos de roca caliza angular facetada con anclaje sólido (0 micro-túneles entre piedras)
    rock_groups = [
        [(33.5, 16.5, 3.1), (36.2, 13.8, 2.4), (31.8, 13.5, 2.0), (35.5, 19.2, 1.8), (37.5, 9.5, 1.5)],
        [(-31.5, -15.5, 2.7), (-28.5, -17.5, 2.1), (-34.2, -13.2, 1.9), (-26.8, -14.2, 1.5)],
        [(-19.5, 24.5, 2.2), (-16.8, 26.0, 1.7), (14.5, 29.0, 1.8), (17.0, 27.5, 1.4)],
    ]
    for grp in rock_groups:
        g_parts = []
        for rx, ry, rr in grp:
            g_parts.append(_make_faceted_limestone(rx, ry, _gz(rx, ry) - 0.10 * rr, r=rr, rng=rng, sem_map=sem_map, sem_id=SEM_STONE))
        # Fusionar cada racimo en un bloque limpio verificando genus==0 (si choca algún pico, añadir individual)
        import manifold3d as mf
        grp_mf = mf.Manifold.batch_boolean(g_parts, mf.OpType.Add)
        if grp_mf.genus() == 0:
            props.append(grp_mf)
        else:
            props.extend(g_parts)

    # 7. ~40 Ovejas y corderos distribuidos limpiamente sin solaparse con cercados, muros ni árboles
    def _dist_seg(px: float, py: float, a: Tuple[float, float], b: Tuple[float, float]) -> float:
        vx, vy = b[0] - a[0], b[1] - a[1]
        l2 = vx * vx + vy * vy
        if l2 < 1e-8:
            return math.hypot(px - a[0], py - a[1])
        t = max(0.0, min(1.0, ((px - a[0]) * vx + (py - a[1]) * vy) / l2))
        return math.hypot(px - (a[0] + t * vx), py - (a[1] + t * vy))

    all_barriers = fence_polylines + [stone_wall_pts]
    obstacle_pts = (
        [(tx, ty, 3.2) for tx, ty, _, _ in tree_specs]
        + [(rx, ry, rr + 1.8) for grp in rock_groups for rx, ry, rr in grp]
        + [(tx, ty, 2.8) for tx, ty, _ in [(30.5, -11.5, -80.0), (25.0, 4.5, 18.0), (-28.0, 18.0, 42.0)]]
        + [(4.0, -2.5, 3.6), (-9.5, -12.0, 4.6), (-0.5, 22.5, 4.4)]
    )
    placed_sheep: List[Tuple[float, float]] = []
    sheep_specs = [
        # Corral izquierdo grande (12)
        (-33.5, 12.0, -20.0, 1.12, False, 12.0),
        (-30.0, 7.5, 35.0, 1.15, True, -15.0),
        (-28.5, 13.5, -55.0, 0.85, False, 8.0),
        (-21.0, 11.2, 140.0, 1.14, False, -10.0),
        (-17.8, 12.8, 175.0, 1.18, True, 18.0),
        (-15.5, 10.2, -120.0, 0.88, False, 0.0),
        (-31.0, 1.5, 25.0, 1.15, False, -14.0),
        (-27.2, -2.2, -45.0, 1.10, True, 10.0),
        (-20.5, 2.2, 15.0, 1.18, False, 5.0),
        (-17.2, -1.8, -145.0, 0.90, False, -12.0),
        (-14.2, 2.2, 165.0, 1.12, True, 16.0),
        (-21.0, 21.0, -35.0, 1.15, False, 10.0),
        # Corral derecho piedra seca alto (8)
        (13.5, 19.0, -30.0, 1.16, True, 14.0),
        (17.5, 16.5, 20.0, 1.14, False, -16.0),
        (21.5, 19.5, -145.0, 0.86, False, 6.0),
        (24.0, 15.5, 170.0, 1.18, True, -10.0),
        (15.2, 14.2, 48.0, 1.12, False, 12.0),
        (19.8, 13.5, -95.0, 0.88, False, 0.0),
        (24.5, 20.0, -160.0, 1.10, False, 14.0),
        (11.5, 16.5, 15.0, 1.08, True, -12.0),
        # Corral derecho inferior (9)
        (19.0, -5.5, -25.0, 1.16, True, 12.0),
        (22.5, -8.2, 40.0, 1.14, False, -14.0),
        (26.0, -9.8, -135.0, 0.88, False, 8.0),
        (28.5, -14.5, 165.0, 1.18, True, -12.0),
        (21.0, -13.2, 12.0, 1.15, False, 18.0),
        (18.0, -16.5, -50.0, 1.12, False, -8.0),
        (24.5, -17.5, 130.0, 0.90, True, 10.0),
        (31.5, -8.8, -155.0, 1.12, False, 6.0),
        (12.2, -7.2, 75.0, 1.08, True, -16.0),
        # Corral inferior-central (7)
        (-7.5, -23.0, -30.0, 1.16, True, 12.0),
        (-3.0, -24.8, 35.0, 1.14, False, -15.0),
        (-4.5, -29.8, -140.0, 0.88, False, 8.0),
        (2.5, -26.2, 175.0, 1.18, True, -10.0),
        (6.5, -24.8, -120.0, 1.12, False, 14.0),
        (1.5, -31.8, 20.0, 1.14, False, -6.0),
        (7.5, -30.0, 150.0, 0.92, True, 12.0),
        # Corral superior-centro (3)
        (3.5, 30.2, -40.0, 1.14, True, 12.0),
        (8.0, 29.0, 150.0, 1.12, False, -14.0),
        (11.5, 31.2, -115.0, 0.88, False, 8.0),
    ]
    kept_sheep = 0
    for sx, sy, syaw, ss, sstand, sht in sheep_specs:
        d_wall = min(_dist_seg(sx, sy, pl[k], pl[k + 1]) for pl in all_barriers for k in range(len(pl) - 1))
        d_obs = min((math.hypot(sx - ox, sy - oy) - orad for ox, oy, orad in obstacle_pts), default=99.0)
        d_peer = min((math.hypot(sx - px, sy - py) for px, py in placed_sheep), default=99.0)
        if d_wall < 2.25 or d_obs < 0.0 or d_peer < 2.55:
            continue
        placed_sheep.append((sx, sy))
        kept_sheep += 1
        props.append(
            _make_clean_sheep(
                sx, sy, _gz(sx, sy) - 0.14, yaw_deg=syaw, scale=ss, standing=sstand, head_turn_deg=sht,
                graze_pitch_deg=float(rng.uniform(2.0, 8.0)), rng=rng, sem_map=sem_map,
            )
        )

    print(
        f"[PastoClay v03] Props: muro piedra seca, {len(fence_polylines)} cercados, 2 cobertizos, 4 comederos, "
        f"{len(tree_specs)} árboles, {sum(len(g) for g in rock_groups)} rocas, {kept_sheep} ovejas/corderos limpios.",
        flush=True,
    )
    return props


def run_build_geometry(base_stl: Path, out_dir: Path, n_seg: int = 620, res_dem: int = 2048) -> Dict[str, object]:
    import trimesh

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PastoClay v03 1/4] Generando campos de pradera limpia (DEM={res_dem})...", flush=True)
    fields = build_pasto_v03_fields(res=res_dem, seed=613)

    sem_map: Dict[int, int] = {}
    print(f"[PastoClay v03 2/4] Construyendo TerrainCap estanco (n_seg={n_seg})...", flush=True)
    terrain_mf = bcc._tag_sem(bcc.build_terrain_cap_manifold(fields["dem"], n_seg=n_seg), SEM_TERRAIN, sem_map)

    print("[PastoClay v03 3/4] Construyendo cercados, muro de piedra, cobertizos, árboles, rocas y ovejas...", flush=True)
    props_list = build_pasto_v03_props(fields, seed=743, sem_map=sem_map)
    base_mf = bcc._tag_sem(bcc._stl_to_manifold(base_stl), SEM_PLINTH, sem_map)

    organic_mf = terrain_mf
    dropped = 0

    def _safe_add(cur_mf, items):
        nonlocal dropped
        grp = bcc._batch_compose_manifolds(items, chunk=12)
        cand = cur_mf + grp
        if cand.genus() == 0 and len(cand.decompose()) == 1:
            return cand
        if len(items) > 1:
            mid = len(items) // 2
            cur_mf = _safe_add(cur_mf, items[:mid])
            return _safe_add(cur_mf, items[mid:])
        decomp = items[0].decompose()
        if len(decomp) > 1:
            return _safe_add(cur_mf, decomp)
        bb = items[0].bounding_box()
        print(f"[PastoClay v03 WARN] Prop descartado en bbox={[round(v,1) for v in bb]} genus={items[0].genus()}", flush=True)
        dropped += 1
        return cur_mf

    for i in range(0, len(props_list), 8):
        organic_mf = _safe_add(organic_mf, props_list[i : i + 8])
    if dropped:
        print(f"[PastoClay v03] Descartados {dropped} props con micro-túnel.", flush=True)

    master_mf = base_mf + organic_mf
    print(f"[PastoClay v03] Topología: terrain_genus={terrain_mf.genus()}, organic_genus={organic_mf.genus()}, master_genus={master_mf.genus()}", flush=True)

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
        "dropped_props": dropped,
        "z_min_mm": round(float(verts[:, 2].min()), 3),
        "z_max_mm": round(float(verts[:, 2].max()), 3),
        "build_time_s": round(time.time() - t0, 1),
    }
    (out_dir / "clay_build_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[PastoClay v03 4/4] Listo en {metrics['build_time_s']}s: {metrics}", flush=True)
    return metrics


def run_blender_render_views(out_dir: Path, res_px: int = 1024, samples: int = 24) -> None:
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

    world = bpy.data.worlds.new("StudioWorld")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.80, 0.80, 0.80, 1.0)
        bg.inputs["Strength"].default_value = 0.88

    me = bpy.data.meshes.new("Catan_Pasto_v03_Mesh")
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

    me.materials.append(_mk_mat("Plinth_Gunmetal", (0.042, 0.046, 0.052, 1.0), 0.45, 0.22))
    me.materials.append(_mk_mat("Clay_Sculpt", (0.58, 0.56, 0.53, 1.0), 0.72, 0.0))

    obj = bpy.data.objects.new("Catan_Pasto_v03", me)
    sc.collection.objects.link(obj)

    for name, loc, en, col, ang in [
        ("KeySun", (75.0, -65.0, 90.0), 2.35, (1.0, 0.98, 0.94), math.radians(14.0)),
        ("FillSun", (-80.0, -35.0, 75.0), 1.05, (0.90, 0.94, 1.0), math.radians(36.0)),
        ("RimSun", (0.0, 95.0, 72.0), 1.10, (0.98, 0.99, 1.0), math.radians(28.0)),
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

    # 3 close-ups macro a ras de suelo para inspeccionar anatomía de ovejas, cobertizos, cercados, muro y árboles
    cam_data.type = "PERSP"
    for fname, lens_mm, cloc, ctgt in [
        ("clay_sheep_closeup.png", 68.0, (-34.0, -24.0, 38.0), (-20.0, 2.0, 27.5)),
        ("clay_shed_trough_closeup.png", 52.0, (10.0, -34.0, 41.0), (-2.5, -7.5, 28.5)),
        ("clay_wall_trees_closeup.png", 58.0, (46.0, -10.0, 48.0), (19.0, 17.5, 31.5)),
    ]:
        cam_data.lens = lens_mm
        cam_obj.location = cloc
        cam_obj.rotation_euler = (mathutils.Vector(ctgt) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        sc.render.filepath = str(out_dir / fname)
        bpy.ops.render.render(write_still=True)

    # Exportar GLB Clay para visor WebGL v03-clay
    glb_out = out_dir / "tile_clay_v03.glb"
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(glb_out), export_format="GLB", use_selection=True, export_materials="EXPORT", export_yup=True)

    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "pasto_v03_clay_scene.blend"))
    print(f"[PastoClay v03 Render] 6 vistas + ortho + 3 closeups + GLB listos en {time.time() - t0:.1f}s.", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description="Constructor Pastos/Ovejas v03 Clay Print-Safe 0.20mm")
    p.add_argument("--base-stl", default=str(DEFAULT_BASE_STL))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--n-seg", type=int, default=620)
    p.add_argument("--res-dem", type=int, default=2048)
    p.add_argument("--res-px", type=int, default=1024)
    p.add_argument("--samples", type=int, default=24)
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
        [blender_exe, "-b", "--python-exit-code", "1",
         "--python", str(Path(__file__).resolve()),
         "--", "--out-dir", str(out_dir), "--render-only", "--res-px", str(args.res_px), "--samples", str(args.samples)],
        cwd=str(REPO_ROOT), check=True,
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
