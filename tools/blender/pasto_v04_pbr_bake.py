"""
Horneado Multi-Atlas PBR 3x4K Bloqueado al Clay (`pasto_v04`) en Colab NVIDIA L4 OPTIX:
  - Preserva al 100% la geometría estanca v04 de `build_pasto_v04_clay.py` (`2,913,796 Δ`, `watertight=True`).
  - Separa el modelo en 3 atlas 4K + Zócalo Gunmetal 1K:
      1) `Catan_Pasto_Terrain`    (pradera, colinas y senderos · UV planar [-55.6..+55.6] mm + `terrain_albedo_4k.png` bloqueado al DEM)
      2) `Catan_Pasto_Structures` (muros piedra seca, farallones calizos, 9 vallas abiertas, 2 cobertizos, carro, abrevaderos y 4 árboles · Smart89+CONCAVE 4K)
      3) `Catan_Pasto_Flock`      (47 ovejas y corderos en 3 poses · Smart89+CONCAVE 4K exclusivo)
      4) `Catan_Pasto_Plinth`     (zócalo B-Rep Gunmetal 1K)
  - Stages: `prep-local` (CPU) -> `gpu-bake-only` (Colab L4 OPTIX) -> `finalize-local` (CPU).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = REPO_ROOT / "Tableros-Catan" / "losetas" / "pasto" / "work_v04"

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

R = 64.0
Z_BASE = 25.0


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _upsample(arr: np.ndarray, res: int) -> np.ndarray:
    import cv2
    return cv2.resize(arr.astype(np.float32), (res, res), interpolation=cv2.INTER_CUBIC)


def _multi_noise(res: int, seed: int, sigmas=(76.0, 26.0, 9.0, 2.6), weights=(0.38, 0.30, 0.20, 0.12)) -> np.ndarray:
    import cv2
    rng = np.random.default_rng(seed)
    acc = np.zeros((res, res), dtype=np.float32)
    for s, w in zip(sigmas, weights):
        coarse = max(16, int(round(res / max(s * 0.5, 1.0))))
        n_low = rng.normal(0.0, 1.0, size=(coarse, coarse)).astype(np.float32)
        n_hi = cv2.resize(n_low, (res, res), interpolation=cv2.INTER_CUBIC)
        if s <= 4.0:
            n_fine = rng.normal(0.0, 1.0, size=(res, res)).astype(np.float32)
            k = max(3, int(round(s * 3)) | 1)
            n_hi = 0.55 * n_hi + 0.45 * cv2.GaussianBlur(n_fine, (k, k), s * 0.55)
        n_hi = (n_hi - float(n_hi.mean())) / max(float(n_hi.std()), 1e-5)
        acc += w * n_hi
    return acc


def generate_pasto_locked_4k(work_dir: Path, res: int = 4096, seed: int = 919) -> None:
    """Sintetiza terrain_albedo_4k.png y terrain_bump_4k.png bloqueados al micro-mm con pasto_semantic_fields.npz."""
    import cv2

    t0 = time.time()
    npz_path = work_dir / "pasto_semantic_fields.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Falta {npz_path}")

    f = np.load(str(npz_path))
    dem = _upsample(f["dem"], res)
    pm = np.clip(_upsample(f["path_mask"], res), 0.0, 1.0)
    d_path = _upsample(f["d_path"], res)
    de = _upsample(f["de"], res)
    dv = _upsample(f["dv"], res)

    n_macro = _multi_noise(res, seed=seed, sigmas=(240.0, 95.0, 34.0), weights=(0.54, 0.32, 0.14))
    n_grain = _multi_noise(res, seed=seed + 17, sigmas=(10.0, 3.6, 1.3), weights=(0.35, 0.38, 0.27))
    n_crisp = _multi_noise(res, seed=seed + 53, sigmas=(3.2, 1.4, 0.65), weights=(0.34, 0.38, 0.28))
    rng = np.random.default_rng(seed + 101)
    n_speck = rng.normal(0.0, 1.0, size=(res, res)).astype(np.float32)

    xs = np.linspace(-R, R, res, dtype=np.float32)
    ys = np.linspace(-R, R, res, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    # Gradiente real de pendiente de lomas y senderos
    gx = cv2.Sobel(dem, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dem, cv2.CV_32F, 0, 1, ksize=3)
    slope = np.clip(np.hypot(gx, gy) * 3.4, 0.0, 1.0)

    # Paleta fiel a hero_ref.jpg: verde pradera cálido en vaguadas -> oliva dorado luminoso en colinas
    grass_deep = np.array([0.33, 0.43, 0.16], dtype=np.float32)
    grass_mid = np.array([0.52, 0.60, 0.25], dtype=np.float32)
    grass_sun = np.array([0.71, 0.75, 0.38], dtype=np.float32)
    clover_tint = np.array([0.40, 0.52, 0.20], dtype=np.float32)

    dem_n = np.clip((dem - 1.8) / 7.2, 0.0, 1.0)
    sun_t = np.clip(0.62 * dem_n + 0.18 * n_macro + 0.07 * n_grain + 0.04 * n_crisp + 0.16, 0.0, 1.0)
    meadow_rgb = np.where(
        (sun_t < 0.50)[..., None],
        grass_deep[None, None, :] + (grass_mid - grass_deep)[None, None, :] * (sun_t / 0.50)[..., None],
        grass_mid[None, None, :] + (grass_sun - grass_mid)[None, None, :] * ((sun_t - 0.50) / 0.50)[..., None],
    )
    # Transición pictórica amplia de humedad/trébol sin motas tipo camuflaje
    clover_m = _smoothstep(0.45, 1.15, n_macro + 0.18 * n_grain) * (1.0 - 0.60 * dem_n)
    meadow_rgb = meadow_rgb * (1.0 - 0.22 * clover_m)[..., None] + clover_tint[None, None, :] * (0.22 * clover_m)[..., None]
    meadow_rgb *= (0.96 + 0.045 * n_crisp + 0.025 * n_speck)[..., None]

    # Plazoletas terrosas orgánicas ante el carro central y portillos de los cobertizos (como hero_ref.jpg)
    d_plaza = np.hypot(X - 2.0, Y + 1.5)
    d_shed_f = np.hypot(X + 9.0, Y + 12.5)
    d_shed_n = np.hypot(X - 1.5, Y - 20.5)
    trample_edge = np.clip(
        np.maximum.reduce([
            (1.0 - _smoothstep(1.6, 4.4, d_path)) * (0.35 + 0.45 * np.clip(n_macro + 0.5, 0.0, 1.0)),
            1.0 - _smoothstep(2.5, 6.2, d_plaza + 1.1 * n_macro),
            0.85 * (1.0 - _smoothstep(1.8, 4.8, d_shed_f + 0.9 * n_macro)),
            0.75 * (1.0 - _smoothstep(1.8, 4.5, d_shed_n + 0.9 * n_macro)),
        ]),
        0.0,
        1.0,
    )
    trample_col = np.array([0.55, 0.52, 0.31], dtype=np.float32)
    meadow_rgb = meadow_rgb * (1.0 - 0.46 * trample_edge)[..., None] + trample_col[None, None, :] * (0.46 * trample_edge)[..., None]

    # Senderos rurales orgánicos irregulares que se difuminan suavemente hacia los extremos
    d_center = np.hypot(X, Y)
    end_fade = 1.0 - _smoothstep(32.0, 46.0, d_center)
    w_jitter = d_path + 0.42 * n_macro + 0.24 * n_grain
    path_soft = np.clip((1.0 - _smoothstep(0.65, 2.55, w_jitter)) * (0.35 + 0.65 * end_fade), 0.0, 1.0)
    loam_warm = np.array([0.66, 0.56, 0.41], dtype=np.float32)
    loam_dark = np.array([0.48, 0.39, 0.27], dtype=np.float32)
    rut_band = np.exp(-((d_path - 0.58) / 0.42) ** 2) * path_soft
    road_t = np.clip(0.28 + 0.38 * rut_band + 0.14 * n_crisp + 0.08 * n_speck, 0.0, 1.0)
    road_rgb = loam_warm[None, None, :] * (1.0 - road_t)[..., None] + loam_dark[None, None, :] * road_t[..., None]
    road_rgb *= (0.94 + 0.08 * n_speck)[..., None]

    ter_rgb = meadow_rgb * (1.0 - path_soft)[..., None] + road_rgb * path_soft[..., None]

    # Talud perimetral suavizado en el borde sin halo oscuro ancho
    outer_rim = 1.0 - _smoothstep(3.62, 4.55, de) * _smoothstep(10.18, 11.15, dv)
    rim_earth = np.array([0.28, 0.30, 0.21], dtype=np.float32)
    ter_rgb = ter_rgb * (1.0 - 0.68 * outer_rim)[..., None] + rim_earth[None, None, :] * (0.68 * outer_rim)[..., None]
    ter_rgb = ter_rgb * (1.0 - 0.11 * slope)[..., None]

    u8 = np.clip(np.round(ter_rgb * 255.0), 0, 255).astype(np.uint8)
    # Invertir eje Y para UV planar (v=0 abajo Y=-R, v=1 arriba Y=+R -> en imagen fila 0 es Y=+R)
    u8_flip = np.flipud(u8)
    alb_p = work_dir / "terrain_albedo_4k.png"
    cv2.imwrite(str(alb_p), cv2.cvtColor(u8_flip, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_PNG_COMPRESSION), 5])

    bump_f = np.clip(0.50 + 0.20 * n_grain + 0.18 * n_crisp + 0.08 * n_speck - 0.14 * rut_band, 0.05, 0.95)
    bump_u8 = np.flipud(np.clip(np.round(bump_f * 255.0), 0, 255).astype(np.uint8))
    bmp_p = work_dir / "terrain_bump_4k.png"
    cv2.imwrite(str(bmp_p), bump_u8, [int(cv2.IMWRITE_PNG_COMPRESSION), 5])
    print(f"[Pasto4K] Generados {alb_p.name} + {bmp_p.name} ({res}x{res}) en {time.time() - t0:.1f}s.", flush=True)


def _compute_corner_attrs(V: np.ndarray, F: np.ndarray, face_slot: np.ndarray, fields: Dict[str, np.ndarray]):
    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import campo_pbr_bake as cpb

    prom_v = cpb._compute_vertex_prominence(V, F)
    noise_v = cpb._hash_noise_3d(V)

    f_v0, f_v1, f_v2 = F[:, 0], F[:, 1], F[:, 2]
    V_fc = ((V[f_v0] + V[f_v1] + V[f_v2]) / 3.0).astype(np.float64)
    prom_f = ((prom_v[f_v0] + prom_v[f_v1] + prom_v[f_v2]) / 3.0).astype(np.float32)
    noise_f = ((noise_v[f_v0] + noise_v[f_v1] + noise_v[f_v2]) / 3.0).astype(np.float32)

    n_f = len(F)
    f_srgb = np.zeros((n_f, 3), dtype=np.float32)
    f_rough = np.full(n_f, 0.78, dtype=np.float32)
    f_metal = np.zeros(n_f, dtype=np.float32)
    f_bump = np.full(n_f, 0.75, dtype=np.float32)
    f_tex_w = np.zeros(n_f, dtype=np.float32)
    # DetailMask RGBA: R=Follaje/Lana, G=Madera/Corteza, B=Paja, A=Piedra/Hierro
    f_det = np.zeros((n_f, 4), dtype=np.float32)

    # 1. Terreno (`SEM_TERRAIN`): sigue terrain_albedo_4k.png
    m_ter = face_slot == SEM_TERRAIN
    if np.any(m_ter):
        f_srgb[m_ter] = [0.42, 0.50, 0.20]
        f_rough[m_ter] = 0.86
        f_bump[m_ter] = 0.52
        f_tex_w[m_ter] = 1.0

    # 2. Vellón de oveja (`SEM_SHEEP_WOOL`): crema marfil cálido + rizos Voronoi
    m = face_slot == SEM_SHEEP_WOOL
    if np.any(m):
        t = np.clip(0.52 + 0.42 * prom_f[m] + 0.16 * (noise_f[m] - 0.5), 0.0, 1.0)
        c_deep = np.array([0.65, 0.60, 0.51], dtype=np.float32)
        c_crest = np.array([0.92, 0.89, 0.80], dtype=np.float32)
        f_srgb[m] = c_deep[None, :] * (1.0 - t)[:, None] + c_crest[None, :] * t[:, None]
        f_rough[m] = 0.88
        f_bump[m] = 0.86
        f_det[m, 0] = 0.85

    # 3. Caras, orejas y patas de oveja (`SEM_SHEEP_FACE`): carbón-pardo cálido legible en 3D
    m = face_slot == SEM_SHEEP_FACE
    if np.any(m):
        t = np.clip(0.50 + 0.38 * prom_f[m] + 0.14 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.13, 0.11, 0.10], dtype=np.float32) * (1.0 - t)[:, None] + np.array([0.27, 0.23, 0.20], dtype=np.float32) * t[:, None]
        f_rough[m] = 0.62
        f_bump[m] = 0.45

    # 4. Farallones y rocas calizas (`SEM_STONE`): caliza gris-crema pálida con musgo en grietas
    m = face_slot == SEM_STONE
    if np.any(m):
        t = np.clip(0.52 + 0.36 * prom_f[m] + 0.22 * (noise_f[m] - 0.5), 0.0, 1.0)
        moss_w = np.clip((-prom_f[m] - 0.10) * 1.4, 0.0, 0.55)
        st_col = np.array([0.38, 0.38, 0.35], dtype=np.float32) * (1.0 - t)[:, None] + np.array([0.78, 0.77, 0.72], dtype=np.float32) * t[:, None]
        moss_col = np.array([0.30, 0.40, 0.17], dtype=np.float32)
        f_srgb[m] = st_col * (1.0 - moss_w)[:, None] + moss_col[None, :] * moss_w[:, None]
        f_rough[m] = 0.84
        f_bump[m] = 0.94
        f_det[m, 3] = 1.0

    # 5. Muros de piedra seca (`SEM_STONE_WALL`): mampuesto calizo cálido con juntas terrosas
    m = face_slot == SEM_STONE_WALL
    if np.any(m):
        t = np.clip(0.52 + 0.40 * prom_f[m] + 0.20 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.37, 0.36, 0.32], dtype=np.float32) * (1.0 - t)[:, None] + np.array([0.75, 0.72, 0.66], dtype=np.float32) * t[:, None]
        f_rough[m] = 0.86
        f_bump[m] = 0.92
        f_det[m, 3] = 0.95

    # 6. Cercados de madera rústica (`SEM_FENCE_WOOD`): roble gris-plateado curtido de hero_ref.jpg
    m = face_slot == SEM_FENCE_WOOD
    if np.any(m):
        t = np.clip(0.50 + 0.40 * prom_f[m] + 0.18 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.31, 0.27, 0.22], dtype=np.float32) * (1.0 - t)[:, None] + np.array([0.59, 0.53, 0.44], dtype=np.float32) * t[:, None]
        f_rough[m] = 0.84
        f_bump[m] = 0.88
        f_det[m, 1] = 1.0

    # 7. Madera de cobertizos, carro y abrevaderos (`SEM_SHED_WOOD`)
    m = face_slot == SEM_SHED_WOOD
    if np.any(m):
        t = np.clip(0.50 + 0.38 * prom_f[m] + 0.18 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.29, 0.23, 0.17], dtype=np.float32) * (1.0 - t)[:, None] + np.array([0.56, 0.47, 0.36], dtype=np.float32) * t[:, None]
        f_rough[m] = 0.80
        f_bump[m] = 0.86
        f_det[m, 1] = 1.0

    # 8. Tejado de cobertizos (`SEM_SHED_ROOF`): tablas de madera pardo-dorada envejecida
    m = face_slot == SEM_SHED_ROOF
    if np.any(m):
        t = np.clip(0.52 + 0.42 * prom_f[m] + 0.16 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.36, 0.29, 0.20], dtype=np.float32) * (1.0 - t)[:, None] + np.array([0.64, 0.54, 0.40], dtype=np.float32) * t[:, None]
        f_rough[m] = 0.82
        f_bump[m] = 0.90
        f_det[m, 1] = 1.0

    # 9. Heno y balas de paja (`SEM_STRAW`)
    m = face_slot == SEM_STRAW
    if np.any(m):
        t = np.clip(0.52 + 0.42 * prom_f[m] + 0.16 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.56, 0.41, 0.15], dtype=np.float32) * (1.0 - t)[:, None] + np.array([0.90, 0.75, 0.35], dtype=np.float32) * t[:, None]
        f_rough[m] = 0.82
        f_bump[m] = 0.90
        f_det[m, 2] = 1.0

    # 10. Troncos y ramas de árboles (`SEM_BARK`)
    m = face_slot == SEM_BARK
    if np.any(m):
        t = np.clip(0.50 + 0.44 * prom_f[m] + 0.18 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.19, 0.14, 0.09], dtype=np.float32) * (1.0 - t)[:, None] + np.array([0.43, 0.34, 0.24], dtype=np.float32) * t[:, None]
        f_rough[m] = 0.88
        f_bump[m] = 0.94
        f_det[m, 1] = 0.90

    # 11. Copa de árboles (`SEM_TREE_LEAF`): verde oliva-bosque rico de hero_ref.jpg
    m = face_slot == SEM_TREE_LEAF
    if np.any(m):
        t = np.clip(0.52 + 0.42 * prom_f[m] + 0.18 * (noise_f[m] - 0.5), 0.0, 1.0)
        c_d = np.array([0.14, 0.24, 0.06], dtype=np.float32)
        c_m = np.array([0.29, 0.44, 0.13], dtype=np.float32)
        c_l = np.array([0.48, 0.62, 0.21], dtype=np.float32)
        f_srgb[m] = np.where((t < 0.5)[:, None], c_d + (c_m - c_d) * (2.0 * t)[:, None], c_m + (c_l - c_m) * (2.0 * t - 1.0)[:, None])
        f_rough[m] = 0.80
        f_bump[m] = 0.88
        f_det[m, 0] = 1.0

    # 12. Hierro forjado (`SEM_IRON`): bandajes de rueda y ejes
    m = face_slot == SEM_IRON
    if np.any(m):
        t = np.clip(0.50 + 0.38 * prom_f[m] + 0.16 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.14, 0.15, 0.17], dtype=np.float32) * (1.0 - t)[:, None] + np.array([0.33, 0.32, 0.31], dtype=np.float32) * t[:, None]
        f_rough[m] = 0.44
        f_metal[m] = 0.72
        f_bump[m] = 0.65
        f_det[m, 3] = 0.60

    lin_f = _srgb_to_linear(np.clip(f_srgb, 0.015, 0.96))
    col_f = np.column_stack([lin_f, np.ones(n_f, dtype=np.float32)])
    spec_f = np.column_stack([f_rough, f_metal, f_bump, f_tex_w])

    return (
        np.repeat(col_f[:, None, :], 3, axis=1).reshape(-1, 4),
        np.repeat(spec_f[:, None, :], 3, axis=1).reshape(-1, 4),
        np.repeat(f_det[:, None, :], 3, axis=1).reshape(-1, 4),
    )


def _build_pasto_bake_material(mat_name: str, work_dir: Path, is_terrain: bool):
    import bpy

    m = bpy.data.materials.new(mat_name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    a_col = nt.nodes.new("ShaderNodeAttribute")
    a_col.attribute_name = "Col"
    a_spec = nt.nodes.new("ShaderNodeAttribute")
    a_spec.attribute_name = "MatSpec"
    sep_s = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(a_spec.outputs["Color"], sep_s.inputs["Color"])

    a_det = nt.nodes.new("ShaderNodeAttribute")
    a_det.attribute_name = "DetailMask"
    sep_d = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(a_det.outputs["Color"], sep_d.inputs["Color"])

    t_coord = nt.nodes.new("ShaderNodeTexCoord")
    t_bump_img = None

    if is_terrain and (work_dir / "terrain_albedo_4k.png").exists():
        sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(t_coord.outputs["Object"], sep_xyz.inputs["Vector"])
        map_x = nt.nodes.new("ShaderNodeMapRange")
        map_x.inputs["From Min"].default_value = -R
        map_x.inputs["From Max"].default_value = R
        map_x.inputs["To Min"].default_value = 0.0
        map_x.inputs["To Max"].default_value = 1.0
        nt.links.new(sep_xyz.outputs["X"], map_x.inputs["Value"])

        map_y = nt.nodes.new("ShaderNodeMapRange")
        map_y.inputs["From Min"].default_value = -R
        map_y.inputs["From Max"].default_value = R
        map_y.inputs["To Min"].default_value = 0.0
        map_y.inputs["To Max"].default_value = 1.0
        nt.links.new(sep_xyz.outputs["Y"], map_y.inputs["Value"])

        comb_uv = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(map_x.outputs["Result"], comb_uv.inputs["X"])
        nt.links.new(map_y.outputs["Result"], comb_uv.inputs["Y"])

        t_alb = nt.nodes.new("ShaderNodeTexImage")
        t_alb.extension = "EXTEND"
        im_alb = bpy.data.images.load(str(work_dir / "terrain_albedo_4k.png"), check_existing=False)
        im_alb.colorspace_settings.name = "sRGB"
        t_alb.image = im_alb
        nt.links.new(comb_uv.outputs["Vector"], t_alb.inputs["Vector"])

        if (work_dir / "terrain_bump_4k.png").exists():
            t_bump_img = nt.nodes.new("ShaderNodeTexImage")
            t_bump_img.extension = "EXTEND"
            im_bmp = bpy.data.images.load(str(work_dir / "terrain_bump_4k.png"), check_existing=False)
            im_bmp.colorspace_settings.name = "Non-Color"
            t_bump_img.image = im_bmp
            nt.links.new(comb_uv.outputs["Vector"], t_bump_img.inputs["Vector"])

        mix_ter = nt.nodes.new("ShaderNodeMix")
        mix_ter.data_type = "RGBA"
        nt.links.new(a_spec.outputs["Alpha"], mix_ter.inputs["Factor"])
        nt.links.new(a_col.outputs["Color"], mix_ter.inputs[6])
        nt.links.new(t_alb.outputs["Color"], mix_ter.inputs[7])
        base_color_socket = mix_ter.outputs[2]
    else:
        base_color_socket = a_col.outputs["Color"]

    # AO raytraced real inter-objetos en Cycles (vallas/ovejas/muros/cobertizos <-> terreno)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 14
    ao.only_local = False
    ao.inputs["Distance"].default_value = 3.6
    ao_r = nt.nodes.new("ShaderNodeMapRange")
    ao_r.inputs["From Min"].default_value = 0.14
    ao_r.inputs["From Max"].default_value = 1.0
    ao_r.inputs["To Min"].default_value = 0.62 if is_terrain else 0.48
    ao_r.inputs["To Max"].default_value = 1.05
    nt.links.new(ao.outputs["AO"], ao_r.inputs["Value"])

    # R: Follaje & Lana (Voronoi orgánico + Noise)
    vor_fw = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_fw.inputs["Scale"].default_value = 13.5
    vor_fw.inputs["Randomness"].default_value = 0.86
    nt.links.new(t_coord.outputs["Object"], vor_fw.inputs["Vector"])

    # G: Madera / Corteza (Wave Z estirado + Noise fino)
    map_wood = nt.nodes.new("ShaderNodeMapping")
    map_wood.inputs["Scale"].default_value = (2.2, 2.2, 0.55)
    nt.links.new(t_coord.outputs["Object"], map_wood.inputs["Vector"])
    wave_wood = nt.nodes.new("ShaderNodeTexWave")
    wave_wood.wave_type = "BANDS"
    wave_wood.bands_direction = "Z"
    wave_wood.inputs["Scale"].default_value = 6.0
    wave_wood.inputs["Distortion"].default_value = 4.8
    wave_wood.inputs["Detail"].default_value = 6.0
    nt.links.new(map_wood.outputs["Vector"], wave_wood.inputs["Vector"])

    # B: Paja / Heno (Wave fino + Voronoi)
    wave_straw = nt.nodes.new("ShaderNodeTexWave")
    wave_straw.wave_type = "BANDS"
    wave_straw.bands_direction = "Z"
    wave_straw.inputs["Scale"].default_value = 14.0
    wave_straw.inputs["Distortion"].default_value = 2.8
    nt.links.new(map_wood.outputs["Vector"], wave_straw.inputs["Vector"])

    # A: Piedra caliza & Hierro (Voronoi fractura + Noise mineral)
    vor_st = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_st.inputs["Scale"].default_value = 11.0
    vor_st.inputs["Randomness"].default_value = 0.88
    nt.links.new(t_coord.outputs["Object"], vor_st.inputs["Vector"])

    n_base = nt.nodes.new("ShaderNodeTexNoise")
    n_base.inputs["Scale"].default_value = 9.5
    n_base.inputs["Detail"].default_value = 8.0
    n_base.inputs["Roughness"].default_value = 0.65
    nt.links.new(t_coord.outputs["Object"], n_base.inputs["Vector"])

    def _ws(ms, ts):
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        nt.links.new(ms, mul.inputs[0])
        nt.links.new(ts, mul.inputs[1])
        return mul.outputs["Value"]

    def _add(sa, sb):
        ad = nt.nodes.new("ShaderNodeMath")
        ad.operation = "ADD"
        nt.links.new(sa, ad.inputs[0])
        nt.links.new(sb, ad.inputs[1])
        return ad.outputs["Value"]

    w_sum = _add(_add(sep_d.outputs["Red"], sep_d.outputs["Green"]), _add(sep_d.outputs["Blue"], a_det.outputs["Alpha"]))
    w_clamp = nt.nodes.new("ShaderNodeClamp")
    nt.links.new(w_sum, w_clamp.inputs["Value"])

    det_sum = _add(
        _add(_ws(sep_d.outputs["Red"], vor_fw.outputs["Distance"]), _ws(sep_d.outputs["Green"], wave_wood.outputs["Factor"])),
        _add(_ws(sep_d.outputs["Blue"], wave_straw.outputs["Factor"]), _ws(a_det.outputs["Alpha"], vor_st.outputs["Distance"])),
    )
    det_max = nt.nodes.new("ShaderNodeMath")
    det_max.operation = "MAXIMUM"
    nt.links.new(w_clamp.outputs["Result"], det_max.inputs[0])
    det_max.inputs[1].default_value = 0.001
    det_norm = nt.nodes.new("ShaderNodeMath")
    det_norm.operation = "DIVIDE"
    nt.links.new(det_sum, det_norm.inputs[0])
    nt.links.new(det_max.outputs["Value"], det_norm.inputs[1])

    n_map_t = nt.nodes.new("ShaderNodeMapRange")
    n_map_t.inputs["From Min"].default_value = 0.22
    n_map_t.inputs["From Max"].default_value = 0.78
    n_map_t.inputs["To Min"].default_value = 0.94
    n_map_t.inputs["To Max"].default_value = 1.06
    nt.links.new(n_base.outputs["Fac"], n_map_t.inputs["Value"])

    n_map_d = nt.nodes.new("ShaderNodeMapRange")
    n_map_d.inputs["From Min"].default_value = 0.16
    n_map_d.inputs["From Max"].default_value = 0.84
    n_map_d.inputs["To Min"].default_value = 0.74
    n_map_d.inputs["To Max"].default_value = 1.22
    nt.links.new(det_norm.outputs["Value"], n_map_d.inputs["Value"])

    n_gain = nt.nodes.new("ShaderNodeMix")
    n_gain.data_type = "FLOAT"
    nt.links.new(w_clamp.outputs["Result"], n_gain.inputs["Factor"])
    nt.links.new(n_map_t.outputs["Result"], n_gain.inputs[2])
    nt.links.new(n_map_d.outputs["Result"], n_gain.inputs[3])

    mul_ao = nt.nodes.new("ShaderNodeMix")
    mul_ao.data_type = "RGBA"
    mul_ao.blend_type = "MULTIPLY"
    mul_ao.inputs["Factor"].default_value = 1.0
    nt.links.new(base_color_socket, mul_ao.inputs[6])
    nt.links.new(ao_r.outputs["Result"], mul_ao.inputs[7])

    mul_n = nt.nodes.new("ShaderNodeMix")
    mul_n.data_type = "RGBA"
    mul_n.blend_type = "MULTIPLY"
    mul_n.inputs["Factor"].default_value = 1.0
    nt.links.new(mul_ao.outputs[2], mul_n.inputs[6])
    nt.links.new(n_gain.outputs[0], mul_n.inputs[7])

    rough_var = nt.nodes.new("ShaderNodeMapRange")
    rough_var.inputs["From Min"].default_value = 0.15
    rough_var.inputs["From Max"].default_value = 0.85
    rough_var.inputs["To Min"].default_value = -0.09
    rough_var.inputs["To Max"].default_value = 0.09
    nt.links.new(det_norm.outputs["Value"], rough_var.inputs["Value"])
    rough_clamp = nt.nodes.new("ShaderNodeClamp")
    rough_clamp.inputs["Min"].default_value = 0.12
    rough_clamp.inputs["Max"].default_value = 0.96
    nt.links.new(_add(sep_s.outputs["Red"], _ws(w_clamp.outputs["Result"], rough_var.outputs["Result"])), rough_clamp.inputs["Value"])

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.name = "BakeEmit"
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(mul_n.outputs[2], emit.inputs["Color"])

    comb_orm = nt.nodes.new("ShaderNodeCombineColor")
    comb_orm.name = "CombineORM"
    nt.links.new(ao.outputs["AO"], comb_orm.inputs["Red"])
    nt.links.new(rough_clamp.outputs["Result"], comb_orm.inputs["Green"])
    nt.links.new(sep_s.outputs["Green"], comb_orm.inputs["Blue"])

    det_h_mix = nt.nodes.new("ShaderNodeMix")
    det_h_mix.data_type = "FLOAT"
    nt.links.new(w_clamp.outputs["Result"], det_h_mix.inputs["Factor"])
    nt.links.new(n_base.outputs["Fac"], det_h_mix.inputs[2])
    nt.links.new(det_norm.outputs["Value"], det_h_mix.inputs[3])

    bump_w = nt.nodes.new("ShaderNodeMath")
    bump_w.operation = "MULTIPLY"
    nt.links.new(sep_s.outputs["Blue"], bump_w.inputs[0])
    bump_w.inputs[1].default_value = 0.28 if is_terrain else 0.34

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.15 if is_terrain else 0.17
    nt.links.new(bump_w.outputs["Value"], bump.inputs["Strength"])
    if t_bump_img is not None:
        bump_mix = nt.nodes.new("ShaderNodeMix")
        bump_mix.data_type = "FLOAT"
        nt.links.new(a_spec.outputs["Alpha"], bump_mix.inputs["Factor"])
        nt.links.new(det_h_mix.outputs[0], bump_mix.inputs[2])
        nt.links.new(t_bump_img.outputs["Color"], bump_mix.inputs[3])
        nt.links.new(bump_mix.outputs[0], bump.inputs["Height"])
    else:
        nt.links.new(det_h_mix.outputs[0], bump.inputs["Height"])

    nt.links.new(mul_n.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(rough_clamp.outputs["Result"], bsdf.inputs["Roughness"])
    if "Metallic" in bsdf.inputs:
        nt.links.new(sep_s.outputs["Green"], bsdf.inputs["Metallic"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def run_prep_local(work_dir: Path) -> None:
    import bpy

    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import catan_hero360_bake as cb

    t0 = time.time()
    if not ((work_dir / "terrain_albedo_4k.png").exists() and (work_dir / "terrain_bump_4k.png").exists()):
        generate_pasto_locked_4k(work_dir, res=4096)

    mdata = np.load(str(work_dir / "clay_master_mesh.npz"))
    V = mdata["vertices"].astype(np.float64)
    F = mdata["faces"].astype(np.int32)
    face_slot = mdata["face_slot"].astype(np.int32)

    f_npz = np.load(str(work_dir / "pasto_semantic_fields.npz"))
    fields = {k: f_npz[k] for k in f_npz.files}

    loop_col, loop_spec, loop_det = _compute_corner_attrs(V, F, face_slot, fields)
    col_f = loop_col.reshape(len(F), 3, 4)
    spec_f = loop_spec.reshape(len(F), 3, 4)
    det_f = loop_det.reshape(len(F), 3, 4)
    print(f"[PastoPBR PrepLocal] CORNER attrs listos en {time.time() - t0:.1f}s (tris={len(F):,}).", flush=True)

    plinth_p = cb.build_plinth_texture(work_dir, res=1024)

    def _extract_submesh(mask_f: np.ndarray):
        sub_f = F[mask_f]
        u_v, inv = np.unique(sub_f.ravel(), return_inverse=True)
        return V[u_v], inv.reshape(-1, 3)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"

    # Objeto 0: Catan_Pasto_Plinth
    pl_mask = face_slot == SEM_PLINTH
    V_pl, F_pl = _extract_submesh(pl_mask)
    me_pl = bpy.data.meshes.new("Catan_Pasto_Plinth_Mesh")
    me_pl.from_pydata(V_pl.tolist(), [], F_pl.tolist())
    uv_pl = me_pl.uv_layers.new(name="UVMap")
    uv_pl.active = True
    uv_pl.active_render = True
    lvi_pl = np.empty(len(me_pl.loops), dtype=np.int32)
    me_pl.loops.foreach_get("vertex_index", lvi_pl)
    vpl_pts = V_pl[lvi_pl]
    uv_pl_arr = np.column_stack([
        np.clip((vpl_pts[:, 0] + R) / (2.0 * R), 0.0, 1.0),
        np.clip((vpl_pts[:, 1] + R) / (2.0 * R), 0.0, 1.0),
    ]).astype(np.float32)
    uv_pl.data.foreach_set("uv", uv_pl_arr.ravel())
    me_pl.update()

    m_pl = bpy.data.materials.new("Plinth_Gunmetal")
    m_pl.use_nodes = True
    nt_p = m_pl.node_tree
    bsdf_p = next(n for n in nt_p.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf_p.inputs["Roughness"].default_value = 0.44
    if "Metallic" in bsdf_p.inputs:
        bsdf_p.inputs["Metallic"].default_value = 0.22
    t_pl = nt_p.nodes.new("ShaderNodeTexImage")
    im_pl = bpy.data.images.load(str(plinth_p), check_existing=False)
    im_pl.colorspace_settings.name = "sRGB"
    im_pl.pack()
    t_pl.image = im_pl
    nt_p.links.new(t_pl.outputs["Color"], bsdf_p.inputs["Base Color"])
    me_pl.materials.append(m_pl)
    sc.collection.objects.link(bpy.data.objects.new("Catan_Pasto_Plinth", me_pl))

    def _create_atlas_obj(obj_name: str, mask_f: np.ndarray, mat_name: str, is_terrain: bool, uv_mode: str):
        V_sub, F_sub = _extract_submesh(mask_f)
        me = bpy.data.meshes.new(f"{obj_name}_Mesh")
        me.from_pydata(V_sub.tolist(), [], F_sub.tolist())
        me.polygons.foreach_set("use_smooth", [True] * len(F_sub))

        me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="CORNER").data.foreach_set("color", col_f[mask_f].reshape(-1, 4).ravel())
        me.color_attributes.new(name="MatSpec", type="FLOAT_COLOR", domain="CORNER").data.foreach_set("color", spec_f[mask_f].reshape(-1, 4).ravel())
        me.color_attributes.new(name="DetailMask", type="FLOAT_COLOR", domain="CORNER").data.foreach_set("color", det_f[mask_f].reshape(-1, 4).ravel())

        uv_lay = me.uv_layers.new(name="UVMap")
        uv_lay.active = True
        uv_lay.active_render = True
        if uv_mode == "planar":
            lvi = np.empty(len(me.loops), dtype=np.int32)
            me.loops.foreach_get("vertex_index", lvi)
            pts = V_sub[lvi]
            uv_arr = np.column_stack([
                np.clip((pts[:, 0] + 55.6) / 111.2, 0.002, 0.998),
                np.clip((pts[:, 1] + 55.6) / 111.2, 0.002, 0.998),
            ]).astype(np.float32)
            uv_lay.data.foreach_set("uv", uv_arr.ravel())
        me.update()

        obj = bpy.data.objects.new(obj_name, me)
        sc.collection.objects.link(obj)
        me.materials.append(_build_pasto_bake_material(mat_name, work_dir, is_terrain=is_terrain))

        if uv_mode == "smart":
            t_uv = time.time()
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.mesh.select_mode(type="FACE")
            bpy.ops.uv.smart_project(angle_limit=math.radians(89.0), island_margin=0.0, area_weight=1.0, correct_aspect=True, scale_to_bounds=False)
            bpy.ops.uv.select_all(action="SELECT")
            bpy.ops.uv.pack_islands(shape_method="CONCAVE", margin_method="FRACTION", margin=0.0004, rotate=True)
            bpy.ops.object.mode_set(mode="OBJECT")
            print(f"[PastoPBR PrepLocal] {obj_name} ({len(F_sub):,} Δ) Smart89+ConcavePack en {time.time() - t_uv:.1f}s.", flush=True)
        else:
            print(f"[PastoPBR PrepLocal] {obj_name} ({len(F_sub):,} Δ) Planar XY UV listo.", flush=True)
        return obj

    _create_atlas_obj("Catan_Pasto_Terrain", face_slot == SEM_TERRAIN, "Bake_Terrain", is_terrain=True, uv_mode="planar")
    _create_atlas_obj("Catan_Pasto_Structures", face_slot >= SEM_STONE, "Bake_Structures", is_terrain=False, uv_mode="smart")
    _create_atlas_obj("Catan_Pasto_Flock", (face_slot == SEM_SHEEP_WOOL) | (face_slot == SEM_SHEEP_FACE), "Bake_Flock", is_terrain=False, uv_mode="smart")

    blend_out = work_dir / "pasto_v04_gpu_bake.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out), compress=True)
    print(f"[PastoPBR PrepLocal Done] {blend_out} ({blend_out.stat().st_size / (1024*1024):.1f} MB) en {time.time() - t0:.1f}s.", flush=True)


def run_gpu_bake_only(work_dir: Path, device_pref: str = "gpu", alb_res: int = 4096, orm_res: int = 2048) -> None:
    import bpy
    import mathutils

    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import campo_pbr_bake as cpb
    import macro_bake_helpers as mbh

    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=str(work_dir / "pasto_v04_gpu_bake.blend"))
    mbh.relink_blend_images([work_dir])

    sc = bpy.context.scene
    dev_used = mbh.configure_cycles_device(sc, device_pref=device_pref)
    if device_pref == "gpu" and not dev_used.startswith("GPU"):
        raise RuntimeError(f"Se exigió GPU OPTIX/CUDA pero se detectó {dev_used}")

    eff_alb = min(int(alb_res), 4096)
    eff_orm = min(int(orm_res), 2048)

    plinth_obj = bpy.data.objects.get("Catan_Pasto_Plinth")
    if plinth_obj is not None:
        plinth_obj.hide_render = True

    atlas_specs = [
        ("Catan_Pasto_Terrain", "terrain", "Catan_Pasto_Terrain_PBR", 0.90, True),
        ("Catan_Pasto_Structures", "structures", "Catan_Pasto_Structures_PBR", 0.90, False),
        ("Catan_Pasto_Flock", "flock", "Catan_Pasto_Flock_PBR", 0.85, False),
    ]
    for obj_name, prefix, _, _, free_t in atlas_specs:
        obj = bpy.data.objects[obj_name]
        cpb._bake_single_object(
            sc,
            obj,
            eff_alb,
            eff_orm,
            work_dir / f"baked_{prefix}_albedo.png",
            work_dir / f"baked_{prefix}_orm.png",
            work_dir / f"baked_{prefix}_normal.png",
            free_terrain_imgs=free_t,
        )

    if plinth_obj is not None:
        plinth_obj.hide_render = False
    for obj_name, prefix, mat_name, nrm_s, _ in atlas_specs:
        cpb._setup_atlas_pbr_material(bpy.data.objects[obj_name], work_dir, f"baked_{prefix}_", mat_name, pack_images=False, nrm_strength=nrm_s)

    gc.collect()
    cpb._build_lighting_and_cameras(sc, res_px=1024)
    sc.cycles.samples = 32
    sc.cycles.use_denoising = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.resolution_x = 1024
    sc.render.resolution_y = 1024

    cam_data = bpy.data.cameras.new("PBRCam")
    cam_data.type = "PERSP"
    fov_deg = 15.68
    cam_data.sensor_width = 36.0
    cam_data.lens = 18.0 / math.tan(math.radians(fov_deg * 0.5))
    cam_obj = bpy.data.objects.new("PBRCam", cam_data)
    sc.collection.objects.link(cam_obj)
    sc.camera = cam_obj

    pbr_dir = work_dir / "pbr_views"
    pbr_dir.mkdir(parents=True, exist_ok=True)
    r_horiz, cam_z = 399.87, 365.78
    target = mathutils.Vector((0.0, 0.0, 28.0))
    for deg in (0, 60, 120, 180, 240, 300):
        az = math.radians(deg)
        cam_obj.location = (-r_horiz * math.sin(az), -r_horiz * math.cos(az), cam_z)
        cam_obj.rotation_euler = (target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        sc.render.filepath = str(pbr_dir / f"pbr_{deg:03d}.png")
        bpy.ops.render.render(write_still=True)

    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 142.0
    cam_obj.location = (0.0, 0.0, 220.0)
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    sc.render.filepath = str(work_dir / "audit_ortho_pbr.png")
    bpy.ops.render.render(write_still=True)

    cam_data.type = "PERSP"
    for fname, lens_mm, cloc, ctgt in [
        ("pbr_fence_shed_closeup.png", 62.0, (-6.5, -33.5, 31.8), (-7.5, -11.5, 28.2)),
        ("pbr_sheep_closeup.png", 72.0, (-34.0, -14.0, 35.5), (-22.0, 6.0, 27.8)),
        ("pbr_wall_cliff_closeup.png", 56.0, (44.0, -18.0, 44.5), (22.0, 15.0, 31.5)),
        ("pbr_wagon_closeup.png", 50.0, (12.5, -15.5, 34.5), (2.8, -2.8, 29.4)),
        ("pbr_trees_closeup.png", 58.0, (-56.0, -6.0, 41.0), (-36.0, 17.5, 31.5)),
    ]:
        cam_data.lens = lens_mm
        cam_obj.location = cloc
        cam_obj.rotation_euler = (mathutils.Vector(ctgt) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        sc.render.filepath = str(work_dir / fname)
        bpy.ops.render.render(write_still=True)

    print(f"[PastoPBR GpuBakeOnly Done] 3x{eff_alb}px + 12 renders PBR en {time.time() - t0:.1f}s.", flush=True)


def run_finalize_local(work_dir: Path, glb_name: str = "tile_pbr_v04.glb") -> None:
    import bpy

    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import campo_pbr_bake as cpb

    t0 = time.time()

    bpy.ops.wm.open_mainfile(filepath=str(work_dir / "pasto_v04_gpu_bake.blend"))
    bpy.ops.object.select_all(action="DESELECT")

    atlas_specs = [
        ("Catan_Pasto_Terrain", "terrain", "Catan_Pasto_Terrain_PBR", 0.90),
        ("Catan_Pasto_Structures", "structures", "Catan_Pasto_Structures_PBR", 0.90),
        ("Catan_Pasto_Flock", "flock", "Catan_Pasto_Flock_PBR", 0.85),
    ]
    total_rgb = set()
    for obj_name, prefix, mat_name, nrm_s in atlas_specs:
        o = bpy.data.objects[obj_name]
        for attr in list(o.data.color_attributes):
            o.data.color_attributes.remove(attr)
        cpb._setup_atlas_pbr_material(o, work_dir, f"baked_{prefix}_", mat_name, pack_images=True, nrm_strength=nrm_s)
        o.select_set(True)
        alb_im = bpy.data.images.get(f"baked_{prefix}_albedo.png")
        if alb_im is not None:
            px = np.empty(len(alb_im.pixels), dtype=np.float32)
            alb_im.pixels.foreach_get(px)
            u8 = np.clip(np.round(px.reshape(-1, 4)[::16, :3] * 255.0), 0, 255).astype(np.uint32)
            packed = (u8[:, 0] << 16) | (u8[:, 1] << 8) | u8[:, 2]
            total_rgb.update(np.unique(packed).tolist())

    pl_obj = bpy.data.objects.get("Catan_Pasto_Plinth")
    if pl_obj is not None:
        pl_obj.select_set(True)

    glb_out = work_dir / glb_name
    bpy.ops.export_scene.gltf(filepath=str(glb_out), export_format="GLB", use_selection=True, export_materials="EXPORT", export_yup=True)
    summary = {
        "glb_path": str(glb_out),
        "glb_mb": round(glb_out.stat().st_size / (1024 * 1024), 2),
        "sampled_unique_rgb": len(total_rgb),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (work_dir / "pbr_finalize_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[PastoPBR FinalizeLocal Done] {summary}", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description="Horneado Multi-Atlas PBR 3x4K Pasto v04")
    p.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    p.add_argument("--stage", choices=["gen-4k", "prep-local", "gpu-bake-only", "finalize-local"], required=True)
    p.add_argument("--device", default="gpu")
    p.add_argument("--alb-res", type=int, default=4096)
    p.add_argument("--orm-res", type=int, default=2048)
    p.add_argument("--glb-name", default="tile_pbr_v04.glb")
    args = p.parse_args(argv)

    wd = Path(args.work_dir).resolve()
    if args.stage == "gen-4k":
        generate_pasto_locked_4k(wd, res=4096)
    elif args.stage == "prep-local":
        run_prep_local(wd)
    elif args.stage == "gpu-bake-only":
        run_gpu_bake_only(wd, device_pref=args.device, alb_res=args.alb_res, orm_res=args.orm_res)
    else:
        run_finalize_local(wd, glb_name=args.glb_name)


if __name__ == "__main__":
    main()
