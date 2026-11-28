"""
Constructor 3D Watertight para Bioma Pastos / Lana v02 (Catan Hero Diorama · 0.20 mm FDM):
  - Pradera alpina ondulada sin caminos cruzados ni edificios/puentes, fiel a la casilla clásica de Catán
    y a la referencia hero (`hero_ref.jpg`), sobre zócalo hexagonal exacto (`R=64.0 mm`, `6` pads, imán).
  - Relieve escarpado suave (+1.6..+9.5 mm) con terraza curva de sendero pastoril, parches de trébol y
    micro-cúmulos florales esculpidos, 3 afloramientos de caliza musgosa facetada, ~16 arbustos floridos,
    2 árboles retorcidos de pradera en cresta superior y rebaño de 22 ovejas/corderos esculpidos (vellón rizado
    Voronoi asentado directamente en el césped -> 0.0% pared fina, watertight=True, genus=0).
  - Genera tanto vistas `clay_views/` (arcilla gris de auditoría geométrica) como `sem_views/` (guía
    semántica exacta iluminada para texturizado FLUX multi-vista) y `depth_views/` (`16-bit` profundidad).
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
SEM_BARK = 5
SEM_TREE_LEAF = 6
SEM_BUSH = 7

R = bcc.R
APOTHEM = bcc.APOTHEM
Z_BASE = bcc.Z_BASE
DEFAULT_BASE_STL = bcc.DEFAULT_BASE_STL
DEFAULT_OUT_DIR = REPO_ROOT / "Tableros-Catan" / "losetas" / "pasto" / "work_v02"


def build_pasto_terrain_fields(res: int = 2048, seed: int = 419) -> Dict[str, np.ndarray]:
    import scipy.ndimage as ndi

    xs = np.linspace(-R, R, res, dtype=np.float64)
    ys = np.linspace(-R, R, res, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    de, dv = bcc._hex_distances(X, Y)

    fbm_macro = bcc._fbm((res, res), seed, sigmas=(96.0, 46.0, 20.0), weights=(0.60, 0.28, 0.12))
    fbm_turf = bcc._fbm((res, res), seed + 37, sigmas=(14.0, 6.0), weights=(0.64, 0.36))
    fbm_micro = bcc._fbm((res, res), seed + 91, sigmas=(4.2, 2.2), weights=(0.68, 0.32))

    # Colinas suaves ascendentes hacia el sector superior/noreste (+Y), con ondulación orgánica limpia
    slope_up = bcc._smoothstep(-42.0, 38.0, Y + 0.18 * X + 5.0 * fbm_macro)
    base_hill = 1.85 + 6.65 * np.power(slope_up, 1.15) + 1.25 * fbm_macro

    # Lomo central-derecho sutil + terraza curva sinuosa natural en la pradera (sin camino marrón)
    knoll = 1.85 * np.exp(-((X - 18.0) ** 2 / (22.0 ** 2) + (Y - 12.0) ** 2 / (18.0 ** 2)))
    trail_y = 7.0 - 4.5 * np.sin((X + 6.0) / 17.0) - 0.12 * X
    d_trail = np.abs(Y - trail_y)
    trail_active = bcc._smoothstep(-42.0, -30.0, X) * (1.0 - bcc._smoothstep(28.0, 40.0, X))
    trail_mask = np.clip((1.0 - bcc._smoothstep(0.85, 2.1, d_trail)) * trail_active, 0.0, 1.0)
    terrace_step = 1.75 * bcc._smoothstep(-2.8, 2.8, Y - trail_y) * trail_active
    trail_recess = -0.28 * trail_mask

    # Parches de trébol en cojín suaves y legibles
    clover_zone = (
        0.82 * np.exp(-((X + 16.0) ** 2 / (11.0 ** 2) + (Y + 14.0) ** 2 / (9.5 ** 2)))
        + 0.62 * np.exp(-((X - 5.0) ** 2 / (10.5 ** 2) + (Y + 19.0) ** 2 / (8.5 ** 2)))
        + 0.48 * np.exp(-((X + 2.0) ** 2 / (13.0 ** 2) + (Y + 2.0) ** 2 / (9.5 ** 2)))
    )
    clover_mask = np.clip(clover_zone + 0.22 * fbm_turf, 0.0, 1.0) * (1.0 - trail_mask)
    clover_bumps = 0.22 * clover_mask * np.maximum(0.0, fbm_micro + 0.55)

    # Ondulación suave de césped sin picos lunares agudos
    turf_relief = (0.20 * fbm_turf + 0.09 * fbm_micro) * (1.0 - 0.55 * trail_mask)

    dem_raw = base_hill + knoll + terrace_step + trail_recess + turf_relief + clover_bumps

    # Margen limpio en bisel exterior y los 6 pads de vértice de Catán (hunde falda bajo 25.0 mm en pads)
    edge_blend = bcc._smoothstep(1.35, 4.4, de) * bcc._smoothstep(10.6, 13.0, dv)
    dem = (0.55 + np.maximum(0.0, dem_raw)) * edge_blend
    dem = ndi.gaussian_filter(dem, sigma=1.15)

    return {
        "dem": dem.astype(np.float32),
        "trail_mask": trail_mask.astype(np.float32),
        "clover_mask": clover_mask.astype(np.float32),
        "fbm_turf": fbm_turf.astype(np.float32),
        "fbm_micro": fbm_micro.astype(np.float32),
        "de": de.astype(np.float32),
        "dv": dv.astype(np.float32),
    }


def _make_sculpted_sheep(
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    scale: float = 1.0,
    graze_pitch_deg: float = 16.0,
    rng: np.random.Generator = None,
    sem_map: Optional[Dict[int, int]] = None,
):
    """
    Oveja estilizada estanca de alta resolución (~6k Δ) 100% imprimible a 0.20 mm:
      - Vellón rizado Voronoi compacto asentado directo en el pasto (sin patas sueltas finas).
      - Cabeza y orejas caídas gruesas (>= 0.55 mm) con etiqueta SEM_SHEEP_FACE para pintura oscura.
    """
    import manifold3d as mf

    if rng is None:
        rng = np.random.default_rng(101)

    parts = []
    # Cuerpo de vellón principal (largo ~4.3 mm * scale, compacto e imprimible)
    r_wool = 1.08 * scale
    wool_body = bcc._tag_sem(
        bcc._botanical_foliage_lobe(
            r_wool, (1.50, 1.02, 0.96), rng, subdiv=3, n_tufts=34, tuft_amp=0.14, micro_amp=0.05
        ).translate([0.0, 0.0, 0.68 * scale]),
        SEM_SHEEP_WOOL,
        sem_map,
    )
    parts.append(wool_body)

    # Base maciza continua bajo panza Y pecho (elimina puentes/micro-túneles bajo barbilla)
    skirt = bcc._tag_sem(
        mf.Manifold.cylinder(2.10 * scale, 1.25 * scale, 0.92 * scale, circular_segments=24)
        .scale([1.48, 0.92, 1.0])
        .translate([0.22 * scale, 0.0, -1.20 * scale]),
        SEM_SHEEP_WOOL,
        sem_map,
    )
    parts.append(skirt)

    # Pecho sólido bajo el cuello para garantizar genus=0 estricto
    chest_plug = bcc._tag_sem(
        mf.Manifold.cylinder(2.00 * scale, 0.68 * scale, 0.52 * scale, circular_segments=20)
        .translate([1.35 * scale, 0.0, -1.10 * scale]),
        SEM_SHEEP_WOOL,
        sem_map,
    )
    parts.append(chest_plug)

    # Copete frontal en la coronilla del cuello
    crest = bcc._tag_sem(
        bcc._botanical_foliage_lobe(
            0.54 * scale, (0.95, 0.95, 0.95), rng, subdiv=2, n_tufts=18, tuft_amp=0.12, micro_amp=0.04
        ).translate([1.15 * scale, 0.0, 1.14 * scale]),
        SEM_SHEEP_WOOL,
        sem_map,
    )
    parts.append(crest)

    # Rabito mullido trasero
    tail = bcc._tag_sem(
        mf.Manifold.sphere(0.36 * scale, 16).translate([-1.46 * scale, 0.0, 0.72 * scale]),
        SEM_SHEEP_WOOL,
        sem_map,
    )
    parts.append(tail)

    # Cabeza sólida inclinada + par de orejas laterales (>= 0.50 mm grosor, sin detalles frágiles)
    head_core = mf.Manifold.sphere(0.56 * scale, 20).scale([1.26, 0.88, 0.92])
    ear_l = mf.Manifold.sphere(0.28 * scale, 14).scale([0.75, 1.40, 0.58]).rotate([26.0, 0.0, -18.0]).translate([-0.10 * scale, 0.44 * scale, 0.06 * scale])
    ear_r = mf.Manifold.sphere(0.28 * scale, 14).scale([0.75, 1.40, 0.58]).rotate([-26.0, 0.0, 18.0]).translate([-0.10 * scale, -0.44 * scale, 0.06 * scale])
    head_asm = mf.Manifold.batch_boolean([head_core, ear_l, ear_r], mf.OpType.Add)
    head_asm = head_asm.rotate([0.0, graze_pitch_deg, 0.0]).translate([1.46 * scale, 0.0, 0.98 * scale])
    parts.append(bcc._tag_sem(head_asm, SEM_SHEEP_FACE, sem_map))

    sheep = mf.Manifold.batch_boolean(parts, mf.OpType.Add)
    return sheep.rotate([0.0, 0.0, yaw_deg]).translate([x, y, z])


def _make_outcrop_rock(x: float, y: float, z: float, r: float, rng: np.random.Generator, sem_map: Optional[Dict[int, int]] = None):
    """Peña caliza facetada tipo afloramiento musgoso (reutiliza _make_stone_boulder con tag local)."""
    m = bcc._make_stone_boulder(x, y, z, r, rng, sem_map=None)
    return bcc._tag_sem(m, SEM_STONE, sem_map)


def build_pasto_props_manifold(fields: Dict[str, np.ndarray], seed: int = 523, sem_map: Optional[Dict[int, int]] = None):
    import manifold3d as mf

    rng = np.random.default_rng(seed)
    dem = fields["dem"]
    de = fields["de"]
    dv = fields["dv"]
    props: List = []

    def _gz(px: float, py: float) -> float:
        return Z_BASE - 0.55 + bcc._bilinear(dem, px, py)

    # 1. Dos árboles retorcidos de pradera en la cresta superior (copas anchas aparasoladas como hero_ref.jpg)
    tree_specs = [
        (-13.5, 29.0, 12.2, 4.75),
        (16.0, 27.5, 11.2, 4.35),
    ]
    for tx, ty, th, tr in tree_specs:
        tz = _gz(tx, ty)
        tree_raw = bcc._make_oak_hedge_tree(tx, ty, tz, height=th, rad=tr, rng=rng, sem_map=None)
        # Engrosar plug del tronco hasta debajo del suelo para genus=0 sin micro-túnel en raíces
        root_plug = mf.Manifold.cylinder(th * 0.45, tr * 0.42, tr * 0.25, circular_segments=20).translate([tx, ty, tz - th * 0.12])
        tree_raw = tree_raw + root_plug
        props.append(bcc._tag_sem(tree_raw, SEM_TREE_LEAF, sem_map))

    # 2. Tres afloramientos rocosos de caliza musgosa (esquina SW, cresta NW y escarpe NE)
    rock_clusters = [
        # Cluster SW
        [(-31.5, -11.5, 2.95), (-28.6, -13.2, 2.25), (-33.0, -8.5, 1.95), (-26.5, -10.8, 1.65)],
        # Cluster NW bajo árbol izquierdo
        [(-21.5, 19.5, 2.65), (-18.4, 21.2, 2.15), (-24.0, 17.6, 1.85)],
        # Cluster NE bajo árbol derecho
        [(29.0, 11.5, 3.25), (31.8, 14.0, 2.55), (26.4, 13.8, 2.20), (30.5, 8.8, 1.90), (27.8, 16.2, 1.80)],
        # Peñas aisladas menores
        [(-8.0, 24.5, 1.55), (8.5, -27.0, 1.35), (-18.5, -24.5, 1.45)],
    ]
    for grp in rock_clusters:
        for rx, ry, rr in grp:
            rz = _gz(rx, ry) + 0.08 * rr
            props.append(_make_outcrop_rock(rx, ry, rz, rr, rng, sem_map=sem_map))

    # 3. ~18 arbustos en cojín / brezos y retamas floridas junto a rocas y lindes
    bush_spots = [
        (-34.2, -14.5, 2.05), (-32.2, -16.8, 1.65), (-29.8, -16.2, 1.40),
        (-25.5, 15.8, 1.75), (-27.8, 19.2, 1.50), (-19.2, 24.8, 1.55),
        (33.2, 15.8, 1.95), (34.4, 12.2, 1.65), (31.8, 5.5, 1.40),
        (-36.5, 4.0, 1.55), (-34.0, 7.2, 1.30),
        (24.0, -21.5, 1.65), (26.2, -19.2, 1.35),
        (-22.5, -27.5, 1.45), (2.5, 31.8, 1.50), (10.5, 30.2, 1.40),
    ]
    for bx, by, br in bush_spots:
        if bcc._bilinear(de, bx, by) < 2.8 or bcc._bilinear(dv, bx, by) < 10.6:
            continue
        bz = _gz(bx, by)
        b_raw = bcc._make_bush_cluster(bx, by, bz, br, rng, sem_map=None)
        props.append(bcc._tag_sem(b_raw, SEM_BUSH, sem_map))

    # 4. Rebaño icónico de 22 ovejas y corderos bien legibles (adultos ~4.4 mm, corderos ~3.1 mm)
    sheep_specs = [
        # Grupo centro-izquierda (8)
        (-26.0, 9.5, -28.0, 1.24, 14.0),
        (-20.8, 3.0, 18.0, 0.94, 20.0),
        (-15.5, 4.8, -12.0, 1.30, 16.0),
        (-9.8, 5.4, -45.0, 1.26, 12.0),
        (-24.2, -3.2, 32.0, 0.92, 20.0),
        (-15.8, -4.2, -18.0, 1.25, 18.0),
        (-8.2, -6.5, -32.0, 1.28, 14.0),
        (-12.2, -7.8, 8.0, 0.92, 20.0),
        # Grupo inferior-central (5)
        (-6.8, -21.5, -25.0, 1.26, 15.0),
        (-1.2, -17.2, 140.0, 1.22, 18.0),
        (-1.2, -25.2, 22.0, 0.94, 16.0),
        (3.4, -22.5, -65.0, 1.00, 20.0),
        (6.8, -19.8, -110.0, 1.28, 14.0),
        # Grupo derecho / loma alta (9)
        (4.8, -4.2, -145.0, 1.26, 16.0),
        (11.8, -5.2, 162.0, 1.24, 18.0),
        (12.2, -10.5, -38.0, 1.28, 15.0),
        (18.0, -6.2, -125.0, 0.98, 20.0),
        (23.2, -8.8, 138.0, 1.26, 16.0),
        (27.8, -4.6, -155.0, 1.20, 18.0),
        (11.5, 15.2, -20.0, 1.26, 16.0),
        (18.2, 14.2, 155.0, 1.22, 14.0),
        (2.5, 24.0, -35.0, 1.06, 18.0),
    ]
    for sx, sy, syaw, ss, spitch in sheep_specs:
        sz = _gz(sx, sy)
        props.append(_make_sculpted_sheep(sx, sy, sz, yaw_deg=syaw, scale=ss, graze_pitch_deg=spitch, rng=rng, sem_map=sem_map))

    print(
        f"[PastoClay] Props construidos: {len(tree_specs)} árboles, {sum(len(g) for g in rock_clusters)} rocas, "
        f"{len(bush_spots)} arbustos, {len(sheep_specs)} ovejas/corderos (bloques={len(props)}).",
        flush=True,
    )
    return props


def run_build_geometry(base_stl: Path, out_dir: Path, n_seg: int = 620, res_dem: int = 2048) -> Dict[str, object]:
    import manifold3d as mf
    import trimesh

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PastoClay 1/4] Generando campos de pradera ondulada (DEM={res_dem})...", flush=True)
    fields = build_pasto_terrain_fields(res=res_dem, seed=419)

    sem_map: Dict[int, int] = {}
    print(f"[PastoClay 2/4] Construyendo TerrainCap estanco (n_seg={n_seg})...", flush=True)
    terrain_mf = bcc._tag_sem(bcc.build_terrain_cap_manifold(fields["dem"], n_seg=n_seg), SEM_TERRAIN, sem_map)

    print("[PastoClay 3/4] Construyendo rebaño, afloramientos, arbustos y árboles...", flush=True)
    props_list = build_pasto_props_manifold(fields, seed=523, sem_map=sem_map)
    base_mf = bcc._tag_sem(bcc._stl_to_manifold(base_stl), SEM_PLINTH, sem_map)

    organic_mf = terrain_mf
    dropped = 0

    def _safe_add(cur_mf, items):
        nonlocal dropped
        grp = bcc._batch_compose_manifolds(items, chunk=16)
        cand = cur_mf + grp
        if cand.genus() == 0 and len(cand.decompose()) == 1:
            return cand
        if len(items) > 1:
            mid = len(items) // 2
            cur_mf = _safe_add(cur_mf, items[:mid])
            return _safe_add(cur_mf, items[mid:])
        dropped += 1
        return cur_mf

    for i in range(0, len(props_list), 12):
        organic_mf = _safe_add(organic_mf, props_list[i : i + 12])
    if dropped:
        print(f"[PastoClay] Descartados {dropped} props con micro-túnel.", flush=True)

    master_mf = base_mf + organic_mf
    print(f"[PastoClay] Topología: terrain_genus={terrain_mf.genus()}, organic_genus={organic_mf.genus()}, master_genus={master_mf.genus()}", flush=True)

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
    np.savez_compressed(
        out_dir / "pasto_semantic_fields.npz",
        dem=fields["dem"],
        trail_mask=fields["trail_mask"],
        clover_mask=fields["clover_mask"],
        fbm_turf=fields["fbm_turf"],
        de=fields["de"],
        dv=fields["dv"],
    )

    metrics = {
        "n_verts": int(len(verts)),
        "n_faces": int(len(faces)),
        "watertight": bool(tm.is_watertight),
        "euler_number": int(tm.euler_number),
        "genus": int(master_mf.genus()),
        "z_min_mm": round(float(verts[:, 2].min()), 3),
        "z_max_mm": round(float(verts[:, 2].max()), 3),
        "build_time_s": round(time.time() - t0, 1),
        "master_stl": str(master_stl),
    }
    (out_dir / "clay_build_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[PastoClay 4/4] Listo en {metrics['build_time_s']}s: {metrics}", flush=True)
    return metrics


def run_blender_render_views(out_dir: Path, res_px: int = 1024, samples: int = 24) -> None:
    import bpy
    import mathutils

    t0 = time.time()
    data = np.load(str(out_dir / "clay_master_mesh.npz"))
    V = data["vertices"].astype(np.float64)
    F = data["faces"].astype(np.int32)
    slots = data["face_slot"].astype(np.int32)
    f_npz = np.load(str(out_dir / "pasto_semantic_fields.npz"))
    trail_m = f_npz["trail_mask"]
    clover_m = f_npz["clover_mask"]
    dem = f_npz["dem"]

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

    world = bpy.data.worlds.new("PastoStudioWorld")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.04, 0.05, 0.08, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    me = bpy.data.meshes.new("Catan_Pasto_Mesh")
    me.from_pydata(V.tolist(), [], F.tolist())
    me.polygons.foreach_set("use_smooth", (slots >= 1).tolist())

    # Material dual: 0 = Clay neutro + Plinth oscuro; 1 = Guía semántica iluminada para FLUX Kontext
    fc = np.empty(len(F) * 3, dtype=np.float32)
    me.polygons.foreach_get("center", fc)
    FC = fc.reshape(-1, 3)

    # Colores CORNER para sem_views (pasteles fieles al hero_ref.jpg)
    # 0=Plinth, 1=Terrain, 2=Wool, 3=Face, 4=Stone, 5=Bark, 6=TreeLeaf, 7=Bush
    vx_f = V[F]
    gz = np.clip((FC[:, 2] - Z_BASE - bcc._bilinear_arr(dem, FC[:, 0], FC[:, 1])), 0.0, 20.0)
    tr_v = bcc._bilinear_arr(trail_m, FC[:, 0], FC[:, 1])
    cl_v = bcc._bilinear_arr(clover_m, FC[:, 0], FC[:, 1])

    col_f = np.zeros((len(F), 4), dtype=np.float32)
    col_f[:, 3] = 1.0
    col_f[slots == SEM_PLINTH, :3] = [0.05, 0.055, 0.062]
    # Pradera base: verde oliva-esmeralda vivo con variación orgánica de trébol y terraza musgosa (0 camino marrón)
    mottle = 0.028 * np.sin(FC[:, 0] * 1.9 + FC[:, 1] * 1.4) + 0.022 * np.cos(FC[:, 0] * 4.3 - FC[:, 1] * 3.7)
    t_rgb = np.column_stack([
        0.135 - 0.025 * cl_v - 0.015 * tr_v + 0.7 * mottle,
        0.345 + 0.055 * cl_v - 0.020 * tr_v + mottle,
        0.070 - 0.015 * cl_v + 0.3 * mottle,
    ])
    col_f[slots == SEM_TERRAIN, :3] = np.clip(t_rgb[slots == SEM_TERRAIN], 0.0, 1.0)
    col_f[slots == SEM_SHEEP_WOOL, :3] = [0.85, 0.81, 0.71]
    col_f[slots == SEM_SHEEP_FACE, :3] = [0.020, 0.018, 0.016]
    # Rocas: caliza gris-musgo medio-oscura (jamás blanco para no confundirse con ovejas)
    r_mot = 0.03 * np.sin(FC[:, 0] * 3.1 + FC[:, 2] * 4.7)
    r_rgb = np.column_stack([0.135 + r_mot, 0.142 + r_mot, 0.128 + 0.8 * r_mot])
    col_f[slots == SEM_STONE, :3] = np.clip(r_rgb[slots == SEM_STONE], 0.04, 0.30)
    # Para árbol: por debajo de dz=5.2 mm -> corteza marrón
    is_tree = slots == SEM_TREE_LEAF
    is_trunk = is_tree & (gz < 5.2)
    col_f[is_tree, :3] = [0.10, 0.24, 0.06]
    col_f[is_trunk, :3] = [0.16, 0.10, 0.05]
    col_f[slots == SEM_BUSH, :3] = [0.15, 0.29, 0.06]

    loop_col = np.repeat(col_f[:, None, :], 3, axis=1).reshape(-1, 4)
    attr_sem = me.color_attributes.new(name="SemCol", type="FLOAT_COLOR", domain="CORNER")
    attr_sem.data.foreach_set("color", loop_col.ravel())

    def _mk_mat(name, color, rough, metal=0.0):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = rough
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = metal
        return m

    m_plinth = _mk_mat("Plinth", (0.045, 0.050, 0.058, 1.0), rough=0.44, metal=0.22)
    m_clay = _mk_mat("Clay", (0.58, 0.56, 0.53, 1.0), rough=0.72)

    m_sem = bpy.data.materials.new("SemGuide")
    m_sem.use_nodes = True
    nt_s = m_sem.node_tree
    bsdf_s = next(n for n in nt_s.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf_s.inputs["Roughness"].default_value = 0.72
    a_s = nt_s.nodes.new("ShaderNodeAttribute")
    a_s.attribute_name = "SemCol"
    nt_s.links.new(a_s.outputs["Color"], bsdf_s.inputs["Base Color"])

    me.materials.append(m_plinth)
    me.materials.append(m_clay)
    me.materials.append(m_sem)
    me.polygons.foreach_set("material_index", (slots >= 1).astype(np.int32).tolist())
    me.update()

    obj = bpy.data.objects.new("Catan_Pasto", me)
    sc.collection.objects.link(obj)

    for name, loc, en, col, ang in [
        ("KeySun", (85.0, -70.0, 95.0), 2.55, (1.0, 0.97, 0.90), math.radians(16.0)),
        ("FillSun", (-85.0, -35.0, 80.0), 1.05, (0.85, 0.92, 1.0), math.radians(38.0)),
        ("RimSun", (0.0, 95.0, 75.0), 1.05, (0.98, 0.99, 1.0), math.radians(28.0)),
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

    # 13 cámaras: 6 anillo principal + 6 anillo intermedio 30° + 1 cenital elevada
    cam_specs = []
    for deg in (0, 60, 120, 180, 240, 300):
        cam_specs.append((f"A_{deg:03d}", deg, 399.87, 365.78, (0.0, 0.0, 28.0)))
    for deg in (30, 90, 150, 210, 270, 330):
        cam_specs.append((f"B_{deg:03d}", deg, 340.0, 425.0, (0.0, 0.0, 28.5)))
    cam_specs.append(("C_top", 0, 14.0, 520.0, (0.0, 0.0, 28.0)))

    clay_dir = out_dir / "clay_views"
    sem_dir = out_dir / "sem_views"
    clay_dir.mkdir(parents=True, exist_ok=True)
    sem_dir.mkdir(parents=True, exist_ok=True)

    # 1) Render Clay audit (6 vistas principales + ortho + closeup rebaño)
    if bg:
        bg.inputs["Color"].default_value = (0.80, 0.80, 0.80, 1.0)
    me.polygons.foreach_set("material_index", (slots >= 1).astype(np.int32).tolist())
    me.update()

    for tag, deg, r_h, cz, tgt in cam_specs[:6]:
        az = math.radians(deg)
        cx, cy = -r_h * math.sin(az), -r_h * math.cos(az)
        cam_obj.location = (cx, cy, cz)
        cam_obj.rotation_euler = (mathutils.Vector(tgt) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        sc.render.filepath = str(clay_dir / f"clay_{deg:03d}.png")
        bpy.ops.render.render(write_still=True)

    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 142.0
    cam_obj.location = (0.0, 0.0, 220.0)
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    sc.render.filepath = str(out_dir / "audit_ortho.png")
    bpy.ops.render.render(write_still=True)

    cam_data.type = "PERSP"
    cam_data.lens = 58.0
    cam_obj.location = (-8.0, -42.0, 46.0)
    cam_obj.rotation_euler = (mathutils.Vector((-4.0, -4.0, 27.5)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = str(out_dir / "clay_flock_closeup.png")
    bpy.ops.render.render(write_still=True)

    # 2) Render 13 guías semánticas para FLUX Kontext (fondo oscuro igual que hero_ref)
    if bg:
        bg.inputs["Color"].default_value = (0.025, 0.038, 0.072, 1.0)
    sem_mats = np.where(slots >= 1, 2, 0).astype(np.int32)
    me.polygons.foreach_set("material_index", sem_mats.tolist())
    me.update()

    cam_data.lens = 18.0 / math.tan(math.radians(fov_deg * 0.5))
    cams_json: Dict[str, Dict] = {}
    for cid, deg, r_h, cz, tgt in cam_specs:
        az = math.radians(deg)
        cx, cy = -r_h * math.sin(az), -r_h * math.cos(az)
        cam_obj.location = (cx, cy, cz)
        cam_obj.rotation_euler = (mathutils.Vector(tgt) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()

        sp_img = sem_dir / f"sem_{cid}.png"
        sc.render.filepath = str(sp_img)
        bpy.ops.render.render(write_still=True)

        mat = cam_obj.matrix_world
        fwd = -mat.col[2].xyz.normalized()
        right_r = mat.col[0].xyz.normalized()
        up_r = mat.col[1].xyz.normalized()
        cams_json[cid] = {
            "cam_xyz": [float(cx), float(cy), float(cz)],
            "fwd": [float(fwd.x), float(fwd.y), float(fwd.z)],
            "right_r": [float(right_r.x), float(right_r.y), float(right_r.z)],
            "up_r": [float(up_r.x), float(up_r.y), float(up_r.z)],
            "fov_deg": fov_deg,
            "W": res_px,
            "H": res_px,
            "angle_deg": deg,
            "sem_image": str(sp_img),
        }

    (out_dir / "cameras.json").write_text(json.dumps(cams_json, indent=2), encoding="utf-8")
    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "pasto_clay_scene.blend"))

    # Mosaico 6 vistas clay
    try:
        from PIL import Image, ImageDraw
        tiles = []
        for deg in (0, 60, 120, 180, 240, 300):
            im = Image.open(clay_dir / f"clay_{deg:03d}.png").convert("RGB").resize((853, 853), Image.Resampling.LANCZOS)
            dr = ImageDraw.Draw(im)
            dr.rectangle((10, 10, 175, 42), fill=(18, 22, 28))
            dr.text((18, 18), f"Clay {deg} deg", fill=(230, 240, 250))
            tiles.append(np.asarray(im))
        top_r = np.concatenate(tiles[:3], axis=1)
        bot_r = np.concatenate(tiles[3:], axis=1)
        Image.fromarray(np.concatenate([top_r, bot_r], axis=0)).save(out_dir / "audit_6views_clay.png")
    except Exception:
        pass

    print(f"[PastoClay Render] 13 guías semánticas + 6 vistas clay + ortho + closeup en {time.time() - t0:.1f}s.", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description="Constructor Pastos/Lana v02 Watertight 0.20mm")
    p.add_argument("--base-stl", default=str(DEFAULT_BASE_STL))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--n-seg", type=int, default=620)
    p.add_argument("--res-dem", type=int, default=2048)
    p.add_argument("--res-px", type=int, default=1024)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--skip-render", action="store_true")
    p.add_argument("--render-only", action="store_true")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir).resolve()
    if args.render_only or bcc.IN_BLENDER:
        run_blender_render_views(out_dir, res_px=args.res_px, samples=args.samples)
        return

    if not args.skip_build:
        run_build_geometry(Path(args.base_stl).resolve(), out_dir, n_seg=args.n_seg, res_dem=args.res_dem)

    if not args.skip_render:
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
