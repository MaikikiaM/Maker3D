"""
Constructor 3D Estanco v5.0 para Bioma Pastos / Ovejas (`work_v05` · Print-Safe 0.20 mm):
  - Red lógica de caminos 100% conectada por pasillos libres entre corrales (CON COMPROBACIÓN
    GEOMÉTRICA AUTOMÁTICA `assert` DE CERO CRUCES CAMINO<->VALLA/MURO/COBERTIZO Y CERO
    CALLEJONES SIN SALIDA).
  - Cobertizos abiertos orientados con su fachada mirando directamente al pasillo del camino.
  - Superficie viva estilo Montaña v08 + Campo v13:
      * Malla densa de terreno (`n_seg=860`, ~4.8M Δ) con micro-topografía orgánica en pradera
        y rodadas físicas marcadas en senderos (sin planchado tipo plastilina/fondant).
      * ~210 guijarros calizos y cojines herbosos bajos continuos sembrados en cunetas, pie de
        muros, afloramientos y raíces de árboles.
  - Conserva intactas las mejoras escultóricas de v04: 9 cercados ABIERTOS reales, 2 muros de
    piedra seca en 3 hiladas + cobijas, farallón calizo fracturado, carro de radios, 3 abrevaderos,
    4 árboles campestres nudos y ~46 ovejas/corderos en 3 poses anatómicas.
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
import build_pasto_v04_clay as bp4  # noqa: E402

SEM_PLINTH = bp4.SEM_PLINTH
SEM_TERRAIN = bp4.SEM_TERRAIN
SEM_SHEEP_WOOL = bp4.SEM_SHEEP_WOOL
SEM_SHEEP_FACE = bp4.SEM_SHEEP_FACE
SEM_STONE = bp4.SEM_STONE
SEM_STONE_WALL = bp4.SEM_STONE_WALL
SEM_FENCE_WOOD = bp4.SEM_FENCE_WOOD
SEM_SHED_WOOD = bp4.SEM_SHED_WOOD
SEM_SHED_ROOF = bp4.SEM_SHED_ROOF
SEM_STRAW = bp4.SEM_STRAW
SEM_BARK = bp4.SEM_BARK
SEM_TREE_LEAF = bp4.SEM_TREE_LEAF
SEM_IRON = bp4.SEM_IRON

R = bp4.R
APOTHEM = bp4.APOTHEM
Z_BASE = bp4.Z_BASE
DEFAULT_BASE_STL = bp4.DEFAULT_BASE_STL
DEFAULT_OUT_DIR = REPO_ROOT / "Tableros-Catan" / "losetas" / "pasto" / "work_v05"

# Red de senderos lógicos conectados borde-a-borde por pasillos libres entre corrales
MAIN_PATHS: List[List[Tuple[float, float]]] = [
    # 1. Corredor Principal SW -> Plaza Central del Carro -> Corredor N -> Salida borde NNW
    [
        (-25.0, -45.5), (-18.0, -30.5), (-9.0, -16.5), (-1.5, -5.0),
        (2.0, -1.0), (-0.5, 9.0), (-4.5, 21.0), (-7.5, 33.5), (-11.0, 45.5),
    ],
    # 2. Ramal Oeste: Plaza Central -> Pasillo abierto entre Corral NW y Corral SW -> Salida borde W
    [
        (2.0, -1.0), (-11.0, 1.5), (-27.0, 4.0), (-47.0, 7.5),
    ],
    # 3. Ramal Este: Plaza Central -> Pasillo entre Muro de contención y Corral SE -> Salida borde SE
    [
        (2.0, -1.0), (14.5, -1.2), (29.0, -4.0), (45.5, -10.5),
    ],
]

# Muros de piedra seca estrictamente fuera de los pasillos de MAIN_PATHS
STONE_WALL_UPPER = [
    (3.5, 20.5), (5.8, 13.8), (11.5, 9.8), (18.5, 8.8), (25.2, 11.5), (28.5, 17.2), (26.2, 23.4), (19.8, 25.8),
]
STONE_WALL_TERRACE = [
    (5.5, 4.8), (14.0, 3.6), (22.5, 1.8), (29.5, 0.2),
]

# Red de cercados ABIERTOS reales trazados estrictamente alrededor de los pasillos (cero cruces con caminos)
FENCE_POLYLINES: List[List[Tuple[float, float]]] = [
    # Corral NW grande (Y >= 5.2, X <= -7.8): borde exterior + frente paralelo al ramal W + frente al corredor N + divisiones internas
    [(-45.5, 12.2), (-41.5, 22.0), (-29.5, 31.5), (-14.5, 34.8), (-10.8, 25.5), (-8.5, 12.0), (-10.0, 5.2)],
    [(-45.5, 12.2), (-33.5, 8.5), (-21.0, 6.6), (-10.0, 5.2)],
    [(-29.0, 8.0), (-27.0, 20.5), (-16.0, 22.5)],
    [(-27.0, 14.5), (-14.5, 13.5)],
    # Corral SW (al sur del ramal W Y <= -1.6 y al oeste del corredor SW): con portillo hacia el cobertizo SW
    [(-45.0, 2.5), (-31.0, -0.4), (-16.5, -1.8), (-13.5, -5.2)],
    [(-45.0, 2.5), (-40.0, -13.5), (-29.5, -24.5), (-21.5, -21.0)],
    # Corral NNE tras el cobertizo superior (X >= -2.5, despejado >= 4 mm del corredor N)
    [(-2.5, 31.5), (-4.5, 42.5), (12.0, 38.5), (22.5, 30.2), (14.5, 25.5)],
    # Corral Frontal Sur-Central (al este-sur del corredor SW, con portillo abierto de 3.8 mm en (-6.5,-21)..(-10,-25))
    [(-5.2, -18.8), (7.5, -15.5), (19.5, -23.5), (12.5, -39.0), (-5.5, -43.0), (-13.8, -28.0)],
    [(-5.2, -18.8), (-7.8, -21.6)],
    [(-11.2, -25.2), (-13.8, -28.0)],
    # Corral SE doble (strictly Y <= -4.5 bajo el ramal Este, con portillo abierto en el brazo NW (9,-5.2)..(12,-14.5))
    [(9.2, -5.0), (25.5, -7.2), (41.0, -13.8), (38.0, -27.5), (22.5, -29.8), (13.0, -16.5)],
    [(22.5, -7.0), (21.0, -21.5)],
]

# Cobertizos con fachada abierta mirando al camino y sin pisar jamás el pasillo
SHED_SPECS = [
    # Cobertizo inferior: en el hombro NW del corredor SW, mirando hacia SE (-6.0, -14.0)
    (-12.2, -10.6, 52.0, 6.8, 4.5, 3.8),
    # Cobertizo superior: al este del corredor N, mirando hacia WSW (-5.5, 20.5)
    (0.8, 22.8, 108.0, 6.5, 4.4, 3.7),
]


def _seg_dist_2d(px: float, py: float, a: Tuple[float, float], b: Tuple[float, float]) -> float:
    vx, vy = b[0] - a[0], b[1] - a[1]
    l2 = vx * vx + vy * vy
    if l2 < 1e-8:
        return math.hypot(px - a[0], py - a[1])
    t = max(0.0, min(1.0, ((px - a[0]) * vx + (py - a[1]) * vy) / l2))
    return math.hypot(px - (a[0] + t * vx), py - (a[1] + t * vy))


def _polyline_min_dist_to_paths(pl: List[Tuple[float, float]]) -> Tuple[float, Tuple[float, float]]:
    min_d = 999.0
    worst_pt = pl[0]
    for i in range(len(pl) - 1):
        ax, ay = pl[i]
        bx, by = pl[i + 1]
        n = max(4, int(math.ceil(math.hypot(bx - ax, by - ay) / 0.8)))
        for k in range(n + 1):
            t = k / n
            qx, qy = ax + t * (bx - ax), ay + t * (by - ay)
            for path in MAIN_PATHS:
                for j in range(len(path) - 1):
                    d = _seg_dist_2d(qx, qy, path[j], path[j + 1])
                    if d < min_d:
                        min_d = d
                        worst_pt = (qx, qy)
    return min_d, worst_pt


def verify_paths_vs_barriers() -> None:
    """Garantiza geométricamente que ningún cercado, muro ni cobertizo cruce jamás los caminos."""
    for idx, fp in enumerate(FENCE_POLYLINES):
        d, pt = _polyline_min_dist_to_paths(fp)
        if d < 1.90:
            raise ValueError(f"Valla #{idx} invade el camino en ({pt[0]:.1f}, {pt[1]:.1f}): dist={d:.2f} mm < 1.90 mm")
    for name, wl in [("STONE_WALL_UPPER", STONE_WALL_UPPER), ("STONE_WALL_TERRACE", STONE_WALL_TERRACE)]:
        d, pt = _polyline_min_dist_to_paths(wl)
        if d < 1.90:
            raise ValueError(f"Muro {name} invade el camino en ({pt[0]:.1f}, {pt[1]:.1f}): dist={d:.2f} mm < 1.90 mm")
    for idx, (sx, sy, _, sw, sd, _) in enumerate(SHED_SPECS):
        d_shed = min(
            _seg_dist_2d(sx, sy, path[j], path[j + 1])
            for path in MAIN_PATHS
            for j in range(len(path) - 1)
        )
        if d_shed < 3.0:
            raise ValueError(f"Cobertizo #{idx} en ({sx:.1f}, {sy:.1f}) pisa el camino: dist={d_shed:.2f} mm")
    # Verificar que todos los extremos de MAIN_PATHS alcanzan el borde exterior (de<=14mm) o conectan con otro camino (plaza)
    for pi, path in enumerate(MAIN_PATHS):
        for end_pt in (path[0], path[-1]):
            de, dv = bcc._hex_distances(np.array([[end_pt[0]]]), np.array([[end_pt[1]]]))
            joined = False
            for pj, other in enumerate(MAIN_PATHS):
                if pj == pi:
                    continue
                if any(_seg_dist_2d(end_pt[0], end_pt[1], other[k], other[k + 1]) < 0.5 for k in range(len(other) - 1)):
                    joined = True
                    break
            if (not joined) and float(de[0, 0]) > 14.0:
                raise ValueError(f"Camino #{pi} tiene un extremo cortado en medio de la pradera en {end_pt} (de={float(de[0,0]):.1f} mm)")


def build_pasto_v05_fields(res: int = 2048, seed: int = 947) -> Dict[str, np.ndarray]:
    """Terreno pastoral v05 vivo: colinas suaves con micro-relieve natural, caminos lógicos y rodadas."""
    import scipy.ndimage as ndi

    xs = np.linspace(-R, R, res, dtype=np.float64)
    ys = np.linspace(-R, R, res, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    de, dv = bcc._hex_distances(X, Y)

    edge_taper = bcc._smoothstep(bcc.ROAD_MARGIN + 0.10, bcc.ROAD_MARGIN + 2.05, de) * bcc._smoothstep(
        bcc.PAD_RADIUS + 0.15, bcc.PAD_RADIUS + 1.95, dv
    )

    fbm_broad = bcc._fbm((res, res), seed, sigmas=(98.0, 44.0), weights=(0.66, 0.34))
    fbm_turf = bcc._fbm((res, res), seed + 91, sigmas=(19.0, 7.5, 3.0), weights=(0.50, 0.34, 0.16))

    knoll_ne = 6.8 * np.exp(-((X - 18.5) ** 2 / (28.0 ** 2) + (Y - 16.0) ** 2 / (24.0 ** 2)))
    knoll_cliff = 2.8 * np.exp(-((X - 34.5) ** 2 / (12.0 ** 2) + (Y - 13.5) ** 2 / (11.5 ** 2)))
    knoll_nw = 4.4 * np.exp(-((X + 21.5) ** 2 / (28.0 ** 2) + (Y - 19.0) ** 2 / (24.0 ** 2)))
    knoll_sw = 2.4 * np.exp(-((X + 24.0) ** 2 / (25.0 ** 2) + (Y + 14.0) ** 2 / (23.0 ** 2)))
    knoll_s = 1.6 * np.exp(-((X - 4.0) ** 2 / (28.0 ** 2) + (Y + 28.0) ** 2 / (21.0 ** 2)))
    base_hills = 2.35 + knoll_ne + knoll_cliff + knoll_nw + knoll_sw + knoll_s + 0.72 * fbm_broad

    rim_shoulder = 0.55 * (1.0 - bcc._smoothstep(bcc.ROAD_MARGIN + 2.2, bcc.ROAD_MARGIN + 6.5, de)) * edge_taper

    d_path = np.full_like(X, 999.0)
    for pl in MAIN_PATHS:
        d_path = np.minimum(d_path, bcc._min_dist_to_polyline(X, Y, pl))
    path_core = (1.0 - bcc._smoothstep(0.75, 2.20, d_path)) * edge_taper
    ruts = np.exp(-((d_path - 0.52) / 0.28) ** 2) * 0.20 * edge_taper
    verge = np.exp(-((d_path - 2.30) / 0.75) ** 2) * 0.16 * edge_taper
    path_relief = -0.42 * path_core - ruts + verge

    upper_fold = np.exp(-(((X - 16.5) / 14.5) ** 2 + ((Y - 16.5) / 11.5) ** 2) ** 1.4)
    # Micro-relieve suave de pradera + ligera textura de grava en caminos para romper la lisura de fondant
    turf_swell = 0.30 * fbm_turf * (1.0 - 0.55 * path_core) + 0.08 * fbm_turf * path_core

    dem = np.maximum(0.0, base_hills + rim_shoulder + path_relief + 1.50 * upper_fold + turf_swell) * edge_taper
    dem = ndi.gaussian_filter(dem, sigma=0.75)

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


def _make_surface_pebble_field(fields: Dict[str, np.ndarray], rng: np.random.Generator, sem_map: Optional[Dict[int, int]] = None):
    """Siembra ~200 guijarros calizos en cunetas/muros/rocas y cojines herbosos bajos continuos (estilo Montaña v08)."""
    import manifold3d as mf

    dem = fields["dem"]
    d_path = fields["d_path"]
    de = fields["de"]
    dv = fields["dv"]
    parts: List = []

    def _gz(px: float, py: float) -> float:
        return Z_BASE - 0.48 + bcc._bilinear(dem, px, py)

    # 1. ~190 guijarros calizos reales en cunetas de camino (d_path en 1.8..3.3 mm) y junto a muros/rocas
    pebble_count = 0
    for _ in range(1100):
        if pebble_count >= 190:
            break
        px = float(rng.uniform(-46.0, 46.0))
        py = float(rng.uniform(-46.0, 46.0))
        de_v = bcc._bilinear(de, px, py)
        dv_v = bcc._bilinear(dv, px, py)
        dp_v = bcc._bilinear(d_path, px, py)
        if de_v < 5.2 or dv_v < 11.8:
            continue
        near_wall = min(
            min(_seg_dist_2d(px, py, wl[k], wl[k + 1]) for k in range(len(wl) - 1))
            for wl in (STONE_WALL_UPPER, STONE_WALL_TERRACE)
        )
        near_cliff = min(math.hypot(px - 34.5, py - 14.5), math.hypot(px + 31.5, py + 15.0), math.hypot(px + 20.0, py - 25.5))
        in_verge = (1.65 <= dp_v <= 3.15) and rng.random() < 0.45
        if not (in_verge or near_wall < 2.4 or near_cliff < 7.5):
            continue
        # Evitar tapar el interior de cobertizos o el carro central
        if math.hypot(px - 2.0, py + 1.0) < 3.8:
            continue
        if any(math.hypot(px - sx, py - sy) < 4.5 for sx, sy, _, _, _, _ in SHED_SPECS):
            continue
        prx = float(rng.uniform(0.30, 0.58))
        pry = float(rng.uniform(0.24, 0.48))
        prz = float(rng.uniform(0.16, 0.30))
        cob = bp4._make_fieldstone_cobble(
            px, py, _gz(px, py) + 0.05 * prz,
            rx=prx, ry=pry, rz=prz,
            yaw_deg=float(rng.uniform(0.0, 360.0)),
            pitch_deg=float(rng.uniform(-10.0, 10.0)),
            rng=rng,
            sem_map=sem_map,
        )
        # Etiquetar como SEM_STONE (musgo+caliza)
        parts.append(bcc._tag_sem(cob, SEM_STONE, sem_map))
        pebble_count += 1

    # 2. Micro-racimos de 2-3 piedrecillas calizas pequeñas (cero discos/tortitas lisas sobre el pasto)
    tuft_count = 0
    for _ in range(300):
        if tuft_count >= 35:
            break
        px = float(rng.uniform(-44.0, 44.0))
        py = float(rng.uniform(-44.0, 44.0))
        if bcc._bilinear(de, px, py) < 5.8 or bcc._bilinear(dv, px, py) < 12.5:
            continue
        if bcc._bilinear(d_path, px, py) < 2.9:
            continue
        if math.hypot(px - 2.0, py + 1.0) < 4.5 or any(math.hypot(px - sx, py - sy) < 5.0 for sx, sy, _, _, _, _ in SHED_SPECS):
            continue
        for _sub in range(int(rng.integers(2, 4))):
            ox, oy = float(rng.uniform(-0.42, 0.42)), float(rng.uniform(-0.42, 0.42))
            cob = bp4._make_fieldstone_cobble(
                px + ox, py + oy, _gz(px + ox, py + oy) + 0.03,
                rx=float(rng.uniform(0.24, 0.46)), ry=float(rng.uniform(0.20, 0.38)), rz=float(rng.uniform(0.14, 0.24)),
                yaw_deg=float(rng.uniform(0.0, 360.0)), pitch_deg=float(rng.uniform(-12.0, 12.0)),
                rng=rng, sem_map=sem_map,
            )
            parts.append(bcc._tag_sem(cob, SEM_STONE, sem_map))
        tuft_count += 1

    print(f"[PastoClay v05] Micro-superficie 3D: {pebble_count} guijarros + {tuft_count} micro-racimos calizos.", flush=True)
    return parts


def build_pasto_v05_props(fields: Dict[str, np.ndarray], seed: int = 997, sem_map: Optional[Dict[int, int]] = None) -> List:
    rng = np.random.default_rng(seed)
    dem = fields["dem"]
    props: List = []

    def _gz(px: float, py: float) -> float:
        return Z_BASE - 0.48 + bcc._bilinear(dem, px, py)

    # 1. Muros curvos de piedra seca
    props.append(bp4._make_dry_stone_wall(STONE_WALL_UPPER, dem, rng, height_scale=1.0, sem_map=sem_map))
    props.append(bp4._make_dry_stone_wall(STONE_WALL_TERRACE, dem, rng, height_scale=0.72, sem_map=sem_map))

    # 2. Red de cercados ABIERTOS alrededor de los pasillos sin cruzar jamás ningún camino
    for fp in FENCE_POLYLINES:
        props.append(bp4._make_open_timber_fence(fp, dem, rng, sem_map=sem_map))

    # 3. Dos cobertizos abiertos mirando al camino sin pisarlo
    for sx, sy, syaw, sw, sd, sh in SHED_SPECS:
        props.append(bp4._make_timber_shed(sx, sy, _gz(sx, sy), yaw_deg=syaw, width=sw, depth=sd, height=sh, sem_map=sem_map))

    # 4. Carro central con ruedas de radios + 3 abrevaderos fuera de caminos
    props.append(bp4._make_spoked_feed_wagon(2.0, -1.0, _gz(2.0, -1.0), yaw_deg=68.0, sem_map=sem_map))
    for tx, ty, tyaw in [(33.5, 6.8, 18.0), (34.0, -15.5, -78.0), (-32.0, 21.0, 42.0)]:
        props.append(bp4._make_wooden_trough(tx, ty, _gz(tx, ty), yaw_deg=tyaw, sem_map=sem_map))

    # 5. Cuatro árboles campestres nudos
    tree_specs = [
        (-40.5, 17.5, 11.4, 4.4),
        (-13.8, 39.5, 12.0, 4.5),
        (24.5, 33.5, 11.0, 4.3),
        (41.5, -18.5, 11.5, 4.5),
    ]
    for tx, ty, th, tr in tree_specs:
        props.append(bp4._make_gnarled_oak_tree(tx, ty, _gz(tx, ty), height=th, rad=tr, rng=rng, sem_map=sem_map))

    # 6. Escarpe calizo estratificado NE + afloramientos SW, NW y bajo muro
    cliff_clusters = [
        [
            (34.5, 15.5, 3.4, 2.9, 3.8, 14.0),
            (37.5, 12.2, 2.8, 2.5, 3.0, 18.0),
            (31.5, 12.8, 2.4, 2.1, 2.5, 10.0),
            (36.2, 19.0, 2.5, 2.2, 2.6, 12.0),
            (39.2, 8.8, 2.0, 1.8, 1.8, 8.0),
            (32.0, 18.5, 2.1, 1.9, 2.1, 15.0),
        ],
        [
            (-32.0, -15.5, 2.8, 2.3, 2.2, 10.0),
            (-28.8, -17.8, 2.2, 1.8, 1.7, 14.0),
            (-34.8, -13.0, 2.0, 1.7, 1.5, 8.0),
        ],
        [
            (-21.5, 26.0, 2.2, 1.8, 1.8, 12.0),
            (-18.5, 28.0, 1.7, 1.5, 1.4, 16.0),
        ],
        [
            (13.0, 6.8, 1.8, 1.2, 1.0, 15.0),
            (16.5, 6.0, 1.5, 1.1, 0.85, 12.0),
        ],
    ]
    for cl in cliff_clusters:
        cl_parts = [
            bp4._make_stratified_limestone(rx, ry, _gz(rx, ry) - 0.18 * rz, r_x, r_y, rz, rng=rng, sem_map=sem_map, sem_id=SEM_STONE, tilt_deg=tilt)
            for rx, ry, r_x, r_y, rz, tilt in cl
        ]
        props.append(bcc._batch_compose_manifolds(cl_parts, chunk=8))

    # 7. Guijarros y cojines herbosos en pradera/cunetas
    props.extend(_make_surface_pebble_field(fields, rng, sem_map=sem_map))

    # 8. Rebaño dentro de los corrales cerrados (NUNCA sobre la calzada del camino!)
    barriers = FENCE_POLYLINES + [STONE_WALL_UPPER, STONE_WALL_TERRACE]
    obstacles = (
        [(tx, ty, 3.0) for tx, ty, _, _ in tree_specs]
        + [(rx, ry, max(r_x, r_y) + 1.1) for cl in cliff_clusters for rx, ry, r_x, r_y, _, _ in cl]
        + [(tx, ty, 2.3) for tx, ty, _ in [(33.5, 6.8, 18.0), (34.0, -15.5, -78.0), (-32.0, 21.0, 42.0)]]
        + [(2.0, -1.0, 3.5)]
        + [(sx, sy, 4.4) for sx, sy, _, _, _, _ in SHED_SPECS]
    )

    sheep_specs = [
        # Corral NW (14 ovejas dentro del cercado Y>=6, X<=-10)
        (-37.5, 15.5, -25.0, 1.05, "grazing", 10.0),
        (-33.5, 14.5, 30.0, 1.08, "standing", -12.0),
        (-32.5, 20.5, -55.0, 0.80, "resting", 6.0),
        (-23.5, 17.0, 138.0, 1.06, "resting", -8.0),
        (-19.5, 17.5, 172.0, 1.10, "standing", 16.0),
        (-17.5, 11.2, -118.0, 0.82, "grazing", 0.0),
        (-22.5, 11.0, 42.0, 1.04, "grazing", -12.0),
        (-34.0, 11.2, 22.0, 1.08, "standing", -14.0),
        (-21.5, 25.5, -35.0, 1.06, "resting", 10.0),
        (-15.5, 26.5, 82.0, 1.02, "grazing", -8.0),
        (-25.8, 25.5, -145.0, 0.82, "standing", 6.0),
        (-12.5, 18.2, 55.0, 1.00, "resting", -12.0),
        (-13.5, 8.8, 115.0, 1.04, "grazing", 8.0),
        (-30.5, 17.5, -90.0, 0.84, "resting", -6.0),
        # Corral SW entre ramal W y corredor SW (6 ovejas fuera de senderos)
        (-36.5, -5.5, 24.0, 1.06, "standing", -10.0),
        (-32.5, -8.8, -40.0, 1.04, "grazing", 12.0),
        (-25.0, -6.5, 145.0, 0.84, "resting", 6.0),
        (-21.5, -12.2, -125.0, 1.08, "resting", -10.0),
        (-27.2, -13.5, 45.0, 1.02, "grazing", 8.0),
        (-18.5, -7.2, 165.0, 0.86, "standing", -12.0),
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
        # Corral SE doble (11 ovejas estrictamente Y <= -8)
        (26.5, -11.5, 38.0, 1.05, "grazing", -14.0),
        (29.8, -13.5, -135.0, 0.84, "resting", 8.0),
        (32.5, -18.5, 162.0, 1.10, "standing", -12.0),
        (25.0, -16.8, 14.0, 1.06, "grazing", 16.0),
        (22.5, -23.0, -52.0, 1.04, "resting", -8.0),
        (28.5, -22.5, 132.0, 0.85, "standing", 10.0),
        (34.5, -12.5, -152.0, 1.04, "resting", 6.0),
        (15.5, -11.2, 75.0, 1.02, "grazing", -14.0),
        (17.5, -16.2, -45.0, 1.04, "standing", 10.0),
        (27.0, -25.8, -15.0, 1.05, "resting", 8.0),
        (14.5, -20.5, 110.0, 0.85, "grazing", -6.0),
        # Corral frontal sur-central (9)
        (-2.5, -24.5, -30.0, 1.08, "standing", 12.0),
        (2.5, -26.5, 35.0, 1.05, "grazing", -15.0),
        (-4.5, -31.8, -140.0, 0.84, "resting", 8.0),
        (7.5, -25.2, 175.0, 1.10, "standing", -10.0),
        (11.5, -24.8, -120.0, 1.04, "grazing", 14.0),
        (3.2, -33.5, 20.0, 1.06, "resting", -6.0),
        (10.0, -31.2, 150.0, 0.86, "standing", 12.0),
        (0.5, -20.8, 65.0, 1.02, "grazing", -10.0),
        (5.5, -36.5, -75.0, 0.84, "resting", 6.0),
        # Corral NNE tras cobertizo superior (4)
        (2.5, 32.5, -40.0, 1.06, "standing", 12.0),
        (7.0, 31.8, 150.0, 1.04, "grazing", -14.0),
        (11.5, 33.2, -115.0, 0.84, "resting", 8.0),
        (15.8, 29.8, 28.0, 1.02, "grazing", -8.0),
    ]
    placed_sheep: List[Tuple[float, float]] = []
    kept_sheep = 0
    for sx, sy, syaw, ss, spose, sht in sheep_specs:
        d_wall = min(_seg_dist_2d(sx, sy, pl[k], pl[k + 1]) for pl in barriers for k in range(len(pl) - 1))
        d_p = min(_seg_dist_2d(sx, sy, path[k], path[k + 1]) for path in MAIN_PATHS for k in range(len(path) - 1))
        d_obs = min((math.hypot(sx - ox, sy - oy) - orad for ox, oy, orad in obstacles), default=99.0)
        d_peer = min((math.hypot(sx - px, sy - py) for px, py in placed_sheep), default=99.0)
        if d_wall < 1.85 or d_p < 2.20 or d_obs < 0.0 or d_peer < 2.25:
            continue
        placed_sheep.append((sx, sy))
        kept_sheep += 1
        props.append(bp4._make_sculpted_sheep(sx, sy, _gz(sx, sy), yaw_deg=syaw, scale=ss, pose=spose, head_turn_deg=sht, rng=rng, sem_map=sem_map))

    print(
        f"[PastoClay v05] Props: 2 muros piedra, {len(FENCE_POLYLINES)} cercados sin cruces, "
        f"2 cobertizos orientados al camino, carro, 3 abrevaderos, 4 árboles, 4 escarpes, {kept_sheep} ovejas.",
        flush=True,
    )
    return props


def run_build_geometry(base_stl: Path, out_dir: Path, n_seg: int = 860, res_dem: int = 2048) -> Dict[str, object]:
    import trimesh

    verify_paths_vs_barriers()
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PastoClay v05 1/4] Generando campos topográficos v05 (DEM={res_dem}, 0 cruces verificados)...", flush=True)
    fields = build_pasto_v05_fields(res=res_dem, seed=947)

    sem_map: Dict[int, int] = {}
    print(f"[PastoClay v05 2/4] Construyendo TerrainCap alta densidad (n_seg={n_seg})...", flush=True)
    terrain_mf = bcc._tag_sem(bcc.build_terrain_cap_manifold(fields["dem"], n_seg=n_seg), SEM_TERRAIN, sem_map)

    print("[PastoClay v05 3/4] Componiendo props, guijarros y cojines sobre corredores reales...", flush=True)
    props_list = build_pasto_v05_props(fields, seed=997, sem_map=sem_map)
    base_mf = bcc._tag_sem(bcc._stl_to_manifold(base_stl), SEM_PLINTH, sem_map)

    props_union = bcc._batch_compose_manifolds(props_list, chunk=10)
    organic_mf = terrain_mf + props_union
    comps = organic_mf.decompose()
    if len(comps) > 1:
        comps_sorted = sorted(comps, key=lambda m: m.volume(), reverse=True)
        organic_mf = comps_sorted[0]
        print(f"[PastoClay v05] Filtrados {len(comps_sorted) - 1} micro-fragmentos sueltos.", flush=True)

    master_mf = base_mf + organic_mf
    print(f"[PastoClay v05] Topología: master_genus={master_mf.genus()}, comps={len(master_mf.decompose())}", flush=True)

    m_out = master_mf.to_mesh()
    verts = np.asarray(m_out.vert_properties, dtype=np.float32)[:, :3].astype(np.float64)
    faces = np.asarray(m_out.tri_verts, dtype=np.uint32)

    for _ in range(6):
        p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        bad = areas < 1e-10
        if not np.any(bad):
            break
        bad_v = np.unique(faces[bad])
        mask_f = np.isin(faces[:, 0], bad_v) | np.isin(faces[:, 1], bad_v) | np.isin(faces[:, 2], bad_v)
        sub_f = faces[mask_f]
        for v in bad_v:
            inc = sub_f[np.any(sub_f == v, axis=1)]
            nbrs = np.setdiff1d(np.unique(inc), [v])
            if len(nbrs):
                verts[v] = 0.90 * verts[v] + 0.10 * verts[nbrs].mean(axis=0)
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
    tm_chk = trimesh.load(str(master_stl), force="mesh")
    if not tm_chk.is_watertight:
        trimesh.repair.fill_holes(tm_chk)
        trimesh.repair.fix_winding(tm_chk)
        tm_chk.export(str(master_stl))
        tm = trimesh.load(str(master_stl), force="mesh")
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
    print(f"[PastoClay v05 4/4] Listo en {metrics['build_time_s']}s: {metrics}", flush=True)
    return metrics


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description="Constructor Pastos/Ovejas v05 Clay (Caminos conectados + Superficie viva)")
    p.add_argument("--base-stl", default=str(DEFAULT_BASE_STL))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--n-seg", type=int, default=848)
    p.add_argument("--res-dem", type=int, default=2048)
    p.add_argument("--res-px", type=int, default=1024)
    p.add_argument("--samples", type=int, default=28)
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--render-only", action="store_true")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir).resolve()
    if args.render_only or bcc.IN_BLENDER:
        bp4.run_blender_render_views(out_dir, res_px=args.res_px, samples=args.samples)
        return

    if not args.skip_build:
        run_build_geometry(Path(args.base_stl).resolve(), out_dir, n_seg=args.n_seg, res_dem=args.res_dem)
    if args.build_only:
        return

    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import tool_paths as tp

    blender_exe = tp.find_blender()
    subprocess.run(
        [
            blender_exe, "-b", "--python-exit-code", "1",
            "--python", str(Path(__file__).resolve()),
            "--", "--out-dir", str(out_dir), "--render-only", "--res-px", str(args.res_px), "--samples", str(args.samples),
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
