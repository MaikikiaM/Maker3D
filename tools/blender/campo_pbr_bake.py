"""
Horneado PBR 8K semántico y renders de auditoría para Bioma Campo v05 (Colab L4 Zero-Idle):
  - `--stage prep-local`: calcula prominencia local y color pictórico por esquina de triángulo (CORNER)
    sobre los 15 IDs semánticos (`face_slot 0..14`), aisla UVs `Plinth_Gunmetal` vs `Organic_Campo_8K`
    (`Smart UV Project` en PC local a 0 créditos) y guarda `campo_gpu_bake.blend`.
  - `--stage gpu-bake-only`: ejecuta Cycles OPTIX GPU en Colab L4 horneando `baked_albedo.png` (8K con
    Cycles AO), `baked_normal.png` (8K tangente micro-relieve) y `baked_orm.png` (4K AO/Rough/Metal),
    más 6 vistas PBR + ortográfico + close-ups macro de árboles y props.
  - `--stage finalize-local`: empaqueta las texturas horneadas en `tile_pbr_v05.glb` y compone el
    mosaico `audit_6views_pbr.png` en local (0 créditos Colab).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = REPO_ROOT / "Tableros-Catan" / "losetas" / "campo" / "work"

R = 64.0
Z_BASE = 25.0

# IDs semánticos producidos por build_campo_clay.py
SEM_PLINTH = 0
SEM_TERRAIN = 1
SEM_OAK_LEAF = 2
SEM_BARK = 3
SEM_CYPRESS_LEAF = 4
SEM_BUSH = 5
SEM_STONE = 6
SEM_FENCE_WOOD = 7
SEM_FENCE_BERM = 8
SEM_STRAW = 9
SEM_ROPE = 10
SEM_WHEAT_CROWN = 11
SEM_CART_WOOD = 12
SEM_IRON = 13
SEM_WHEEL_BACK = 14
SEM_STANDING_WHEAT = 15


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bilinear_arr(arr: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    fx = np.clip((x + R) / (2.0 * R), 0.0, 1.0) * (w - 1)
    fy = np.clip((y + R) / (2.0 * R), 0.0, 1.0) * (h - 1)
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    tx, ty = fx - x0, fy - y0
    return (
        arr[y0, x0] * (1.0 - tx) * (1.0 - ty)
        + arr[y0, x1] * tx * (1.0 - ty)
        + arr[y1, x0] * (1.0 - tx) * ty
        + arr[y1, x1] * tx * ty
    )


def _nearest_arr(arr: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    ix = np.clip(np.rint(np.clip((x + R) / (2.0 * R), 0.0, 1.0) * (w - 1)).astype(np.int32), 0, w - 1)
    iy = np.clip(np.rint(np.clip((y + R) / (2.0 * R), 0.0, 1.0) * (h - 1)).astype(np.int32), 0, h - 1)
    return arr[iy, ix]


def _compute_vertex_prominence(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Calcula prominencia local (puntas Voronoi/crestas positivas vs grietas negativas) en <1s."""
    n_v = len(V)
    e0 = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    e1 = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    deg = np.bincount(e0, minlength=n_v).astype(np.float32)
    deg = np.maximum(deg, 1.0)

    # Media vecina en 2 pasadas para capturar crestas y hendiduras finas (0.06-0.25 mm)
    pos_avg = V.astype(np.float32).copy()
    for _ in range(3):
        acc = np.zeros_like(pos_avg)
        np.add.at(acc, e0, pos_avg[e1])
        pos_avg = acc / deg[:, None]

    # Normal aproximada de vértice desde vecinos/caras
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0).astype(np.float32)
    vn = np.zeros((n_v, 3), dtype=np.float32)
    np.add.at(vn, F[:, 0], fn)
    np.add.at(vn, F[:, 1], fn)
    np.add.at(vn, F[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

    delta = V.astype(np.float32) - pos_avg
    prom = np.sum(delta * vn, axis=1)
    return np.clip(prom / 0.055, -1.0, 1.0)


def _hash_noise_3d(V: np.ndarray) -> np.ndarray:
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    n1 = np.sin(x * 1.37 + np.cos(y * 1.13)) * np.cos(z * 1.71 + np.sin(x * 0.89))
    n2 = np.sin(x * 4.31 - y * 3.77 + z * 2.93)
    return np.clip(0.5 + 0.30 * n1 + 0.20 * n2, 0.0, 1.0)


def compute_semantic_corner_attributes(
    V: np.ndarray,
    F: np.ndarray,
    face_slot: np.ndarray,
    fields: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Devuelve (loop_col_linear_rgba [3*F,4], loop_matspec [3*F,4]) sin sangrado entre materiales."""
    prom_v = _compute_vertex_prominence(V, F)
    noise_v = _hash_noise_3d(V)

    n_f = len(F)
    f_v0, f_v1, f_v2 = F[:, 0], F[:, 1], F[:, 2]
    # Evaluar ruido/prominencia por esquina de triángulo (reutiliza cálculo de vértice con slot por cara exacto)
    # Nota: construimos arrays por cara para terreno vs props para velocidad y 0 sangrado en fronteras
    V_fc = ((V[f_v0] + V[f_v1] + V[f_v2]) / 3.0).astype(np.float64)
    prom_f = ((prom_v[f_v0] + prom_v[f_v1] + prom_v[f_v2]) / 3.0).astype(np.float32)
    noise_f = ((noise_v[f_v0] + noise_v[f_v1] + noise_v[f_v2]) / 3.0).astype(np.float32)

    # Colores base en sRGB [0..1] inspirados directamente en paint_000.png
    f_srgb = np.zeros((n_f, 3), dtype=np.float32)
    f_rough = np.full(n_f, 0.72, dtype=np.float32)
    f_metal = np.zeros(n_f, dtype=np.float32)
    f_bump = np.full(n_f, 0.65, dtype=np.float32)
    f_nb_mix = np.zeros(n_f, dtype=np.float32)

    # ------------------------------------------------------------------
    # 1. Terreno (`SEM_TERRAIN`): evaluación SUAVE POR VÉRTICE (cero parches triangulares planos al hacer zoom)
    # ------------------------------------------------------------------
    m_ter = face_slot == SEM_TERRAIN
    ter_loop_lin: Optional[np.ndarray] = None
    if np.any(m_ter):
        ter_faces = F[m_ter]
        u_vi = np.unique(ter_faces)
        tx = V[u_vi, 0]
        ty = V[u_vi, 1]
        tz = V[u_vi, 2]

        wm = _bilinear_arr(fields["wheat_mask"], tx, ty)
        ws = _bilinear_arr(fields["wheat_sculpt"], tx, ty)
        rm = _bilinear_arr(fields["road_mask"], tx, ty)
        ruts = _bilinear_arr(fields["ruts"], tx, ty)
        stm = _bilinear_arr(fields["staging_mask"], tx, ty)
        fcl = _bilinear_arr(fields["fence_clear"], tx, ty)
        fbm = _bilinear_arr(fields["fbm_fine"], tx, ty)
        pid = _nearest_arr(fields["parcel_id"], tx, ty)
        de = _bilinear_arr(fields["de"], tx, ty)
        dv = _bilinear_arr(fields["dv"], tx, ty)
        d_road = _bilinear_arr(fields["d_road"], tx, ty)

        # Paletas sutilmente diferenciadas entre las 4 parcelas (de dorado miel a trigo tostado de paint_000.png)
        tip_pal = np.array([
            [0.82, 0.60, 0.25],  # fallback
            [0.86, 0.63, 0.27],  # parcela 1 NW
            [0.78, 0.54, 0.21],  # parcela 2 SW
            [0.88, 0.66, 0.30],  # parcela 3 NE
            [0.83, 0.59, 0.24],  # parcela 4 SE
        ], dtype=np.float32)[np.clip(pid, 0, 4)]

        mid_pal = np.array([
            [0.64, 0.43, 0.16],
            [0.68, 0.46, 0.18],
            [0.58, 0.37, 0.13],
            [0.70, 0.49, 0.20],
            [0.65, 0.43, 0.16],
        ], dtype=np.float32)[np.clip(pid, 0, 4)]

        furrow_earth = np.array([0.39, 0.25, 0.12], dtype=np.float32)

        # Factor de altura de espiga normalizado al rango real del cultivo (compatible v05 / fine / ploughed)
        ws_field = fields["wheat_sculpt"]
        wm_field = fields["wheat_mask"]
        sm_field = fields["standing_mask"] if "standing_mask" in fields else np.zeros_like(wm_field)
        ploughed_sel = (wm_field > 0.85) & (sm_field < 0.05)
        pure_ws = ws_field[ploughed_sel] if np.any(ploughed_sel) else ws_field[wm_field > 0.85]
        if len(pure_ws) > 100:
            ws_lo = float(np.percentile(pure_ws, 4.0))
            ws_hi = float(np.percentile(pure_ws, 97.0))
        else:
            ws_lo, ws_hi = 0.35, 1.35
        stalk_t = np.clip((ws - ws_lo) / max(ws_hi - ws_lo, 0.15) * 0.94 + 0.22 * prom_v[u_vi], 0.0, 1.0)
        wind_mod = 0.92 + 0.14 * np.clip(fbm, -1.0, 1.0) + 0.08 * (noise_v[u_vi] - 0.5)

        wheat_rgb = (
            furrow_earth[None, :] * (1.0 - _smoothstep(0.0, 0.32, stalk_t))[:, None]
            + mid_pal * (_smoothstep(0.0, 0.32, stalk_t) * (1.0 - _smoothstep(0.45, 0.95, stalk_t)))[:, None]
            + tip_pal * _smoothstep(0.45, 0.95, stalk_t)[:, None]
        ) * wind_mod[:, None]

        # Camino rural compacto + roderas más oscuras + hierba verde oliva en márgenes y vallas
        loam_light = np.array([0.56, 0.45, 0.31], dtype=np.float32)
        loam_rut = np.array([0.35, 0.26, 0.17], dtype=np.float32)
        grass_olive = np.array([0.32, 0.41, 0.17], dtype=np.float32)
        grass_sun = np.array([0.44, 0.52, 0.22], dtype=np.float32)
        slate_rim = np.array([0.28, 0.27, 0.24], dtype=np.float32)

        rut_w = np.clip(ruts * 5.2 + 0.35 * np.exp(-((d_road - 0.42) / 0.26) ** 2) * rm, 0.0, 1.0)
        road_rgb = (loam_light[None, :] * (1.0 - rut_w[:, None]) + loam_rut[None, :] * rut_w[:, None]) * (0.94 + 0.12 * noise_v[u_vi][:, None])

        # Claro agrícola: tierra apisonada con briznas doradas sueltas
        clearing_rgb = loam_light * 0.90 + np.array([0.12, 0.09, 0.03], dtype=np.float32) * (0.5 + 0.5 * noise_v[u_vi])[:, None]

        # Hierba en bordes de caminos, junto a vallas y faldón perimetral
        verge_mask = np.clip((1.0 - wm) * (1.0 - np.clip(rm * 1.4, 0.0, 1.0)) * (1.0 - np.clip(stm * 1.5, 0.0, 1.0)), 0.0, 1.0)
        grass_t = np.clip(0.5 + 0.35 * fbm + 0.25 * (noise_v[u_vi] - 0.5), 0.0, 1.0)
        verge_rgb = grass_olive[None, :] * (1.0 - grass_t[:, None]) + grass_sun[None, :] * grass_t[:, None]

        # Transición limpia al borde de carril/pad hacia pizarra terrosa en Z ~ 25.0 mm
        outer_mask = 1.0 - _smoothstep(3.8, 5.2, de) * _smoothstep(10.3, 11.7, dv)
        fence_verge = (1.0 - fcl) * (1.0 - np.clip(rm * 1.5, 0.0, 1.0))

        ter_rgb = verge_rgb.copy()
        ter_rgb = ter_rgb * (1.0 - np.clip(rm * 1.3, 0.0, 1.0))[:, None] + road_rgb * np.clip(rm * 1.3, 0.0, 1.0)[:, None]
        ter_rgb = ter_rgb * (1.0 - stm)[:, None] + clearing_rgb * stm[:, None]
        ter_rgb = ter_rgb * (1.0 - wm)[:, None] + wheat_rgb * wm[:, None]
        ter_rgb = ter_rgb * (1.0 - 0.55 * fence_verge)[:, None] + verge_rgb * (0.55 * fence_verge)[:, None]
        ter_rgb = ter_rgb * (1.0 - 0.72 * outer_mask)[:, None] + slate_rim[None, :] * (0.72 * outer_mask)[:, None]
        ter_rgb = np.where((tz[:, None] < Z_BASE + 0.15) & (outer_mask[:, None] > 0.6), slate_rim[None, :], ter_rgb)

        v_lin_ter = np.zeros((len(V), 3), dtype=np.float32)
        v_lin_ter[u_vi] = _srgb_to_linear(np.clip(ter_rgb, 0.02, 0.96))
        ter_loop_lin = v_lin_ter[ter_faces.ravel()]

        f_rough[m_ter] = 0.86 - 0.14 * _bilinear_arr(fields["wheat_mask"], V_fc[m_ter, 0], V_fc[m_ter, 1])
        f_bump[m_ter] = 0.55 + 0.35 * _bilinear_arr(fields["wheat_mask"], V_fc[m_ter, 0], V_fc[m_ter, 1])
        # Con mapa 4K bloqueado al clay (`terrain_albedo_4k.png`), 100% del terreno sigue exactamente el mapa sin huecos;
        # la proyección aérea Nano Banana (`nb_ortho_2k`) se deja solo si no existe `terrain_albedo_4k`.
        f_nb_mix[m_ter] = 1.0

    # ------------------------------------------------------------------
    # 2. Roble / Encina (`SEM_OAK_LEAF`): racimos Voronoi iluminados vs grietas musgo
    # ------------------------------------------------------------------
    m = face_slot == SEM_OAK_LEAF
    if np.any(m):
        t = np.clip(0.52 + 0.42 * prom_f[m] + 0.18 * (noise_f[m] - 0.5), 0.0, 1.0)
        c_dark = np.array([0.13, 0.23, 0.06], dtype=np.float32)
        c_mid = np.array([0.27, 0.42, 0.12], dtype=np.float32)
        c_sun = np.array([0.45, 0.59, 0.19], dtype=np.float32)
        f_srgb[m] = np.where((t < 0.5)[:, None], c_dark + (c_mid - c_dark) * (2.0 * t)[:, None], c_mid + (c_sun - c_mid) * (2.0 * t - 1.0)[:, None])
        f_rough[m] = 0.80
        f_bump[m] = 0.85
        f_nb_mix[m] = 0.0

    # 3. Troncos y ramas (`SEM_BARK`)
    m = face_slot == SEM_BARK
    if np.any(m):
        t = np.clip(0.50 + 0.45 * prom_f[m] + 0.16 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.17, 0.11, 0.07]) * (1.0 - t)[:, None] + np.array([0.40, 0.28, 0.18]) * t[:, None]
        f_rough[m] = 0.88
        f_bump[m] = 0.95

    # 4. Cipreses mediterráneos (`SEM_CYPRESS_LEAF`)
    m = face_slot == SEM_CYPRESS_LEAF
    if np.any(m):
        t = np.clip(0.50 + 0.42 * prom_f[m] + 0.18 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.08, 0.16, 0.06]) * (1.0 - t)[:, None] + np.array([0.25, 0.40, 0.16]) * t[:, None]
        f_rough[m] = 0.82
        f_bump[m] = 0.90
        f_nb_mix[m] = 0.0

    # 5. Arbustos de linde (`SEM_BUSH`)
    m = face_slot == SEM_BUSH
    if np.any(m):
        t = np.clip(0.52 + 0.42 * prom_f[m] + 0.16 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.16, 0.27, 0.08]) * (1.0 - t)[:, None] + np.array([0.42, 0.56, 0.19]) * t[:, None]
        f_rough[m] = 0.82
        f_bump[m] = 0.80
        f_nb_mix[m] = 0.0

    # 6. Piedras calizas (`SEM_STONE`)
    m = face_slot == SEM_STONE
    if np.any(m):
        t = np.clip(0.50 + 0.35 * prom_f[m] + 0.24 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.36, 0.34, 0.30]) * (1.0 - t)[:, None] + np.array([0.66, 0.62, 0.55]) * t[:, None]
        f_rough[m] = 0.86
        f_bump[m] = 0.85

    # 7. Madera partida de vallas (`SEM_FENCE_WOOD`)
    m = face_slot == SEM_FENCE_WOOD
    if np.any(m):
        t = np.clip(0.50 + 0.40 * prom_f[m] + 0.18 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.24, 0.16, 0.10]) * (1.0 - t)[:, None] + np.array([0.50, 0.37, 0.24]) * t[:, None]
        f_rough[m] = 0.84
        f_bump[m] = 0.90

    # 8. Talud/sombra bajo vallas (`SEM_FENCE_BERM`)
    m = face_slot == SEM_FENCE_BERM
    if np.any(m):
        z_rel = V_fc[m, 2] - Z_BASE
        low_earth = np.clip(1.0 - (z_rel - 2.2) / 1.5, 0.0, 1.0)
        c_shadow = np.array([0.11, 0.09, 0.07], dtype=np.float32)
        c_berm = np.array([0.29, 0.34, 0.15], dtype=np.float32)
        f_srgb[m] = c_shadow[None, :] * (1.0 - low_earth[:, None]) + c_berm[None, :] * low_earth[:, None]
        f_rough[m] = 0.92
        f_bump[m] = 0.40

    # 9. Paja enrollada de balas y cuerpos de gavillas (`SEM_STRAW`)
    m = face_slot == SEM_STRAW
    if np.any(m):
        t = np.clip(0.52 + 0.42 * prom_f[m] + 0.16 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.60, 0.43, 0.15]) * (1.0 - t)[:, None] + np.array([0.93, 0.77, 0.37]) * t[:, None]
        f_rough[m] = 0.80
        f_bump[m] = 0.90
        f_nb_mix[m] = 0.0

    # 10. Cuerda trenzada de cáñamo (`SEM_ROPE`)
    m = face_slot == SEM_ROPE
    if np.any(m):
        t = np.clip(0.50 + 0.42 * prom_f[m], 0.0, 1.0)
        f_srgb[m] = np.array([0.26, 0.17, 0.08]) * (1.0 - t)[:, None] + np.array([0.52, 0.38, 0.20]) * t[:, None]
        f_rough[m] = 0.88
        f_bump[m] = 0.85

    # 11. Espigas superiores de gavillas (`SEM_WHEAT_CROWN`)
    m = face_slot == SEM_WHEAT_CROWN
    if np.any(m):
        t = np.clip(0.52 + 0.42 * prom_f[m] + 0.14 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.58, 0.39, 0.11]) * (1.0 - t)[:, None] + np.array([0.94, 0.73, 0.28]) * t[:, None]
        f_rough[m] = 0.78
        f_bump[m] = 0.85

    # 12. Madera de carro y arado (`SEM_CART_WOOD`)
    m = face_slot == SEM_CART_WOOD
    if np.any(m):
        t = np.clip(0.50 + 0.38 * prom_f[m] + 0.16 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.24, 0.14, 0.07]) * (1.0 - t)[:, None] + np.array([0.48, 0.32, 0.18]) * t[:, None]
        f_rough[m] = 0.74
        f_bump[m] = 0.75

    # 13. Hierro forjado (bandaje de rueda, 16 remaches, eje y reja de arado `SEM_IRON`)
    m = face_slot == SEM_IRON
    if np.any(m):
        t = np.clip(0.50 + 0.40 * prom_f[m] + 0.16 * (noise_f[m] - 0.5), 0.0, 1.0)
        f_srgb[m] = np.array([0.12, 0.13, 0.15]) * (1.0 - t)[:, None] + np.array([0.30, 0.29, 0.28]) * t[:, None]
        f_rough[m] = 0.44
        f_metal[m] = 0.72
        f_bump[m] = 0.65

    # 14. Fondo rehundido oscuro de rueda (`SEM_WHEEL_BACK`)
    m = face_slot == SEM_WHEEL_BACK
    if np.any(m):
        f_srgb[m] = np.array([0.16, 0.13, 0.10], dtype=np.float32)
        f_rough[m] = 0.90
        f_bump[m] = 0.35

    # 15. Espigas y matas de trigo alto en pie (`SEM_STANDING_WHEAT`): base paja cálida->espiga dorada
    m = face_slot == SEM_STANDING_WHEAT
    if np.any(m):
        soil_v = Z_BASE + _bilinear_arr(fields["soil_z"], V_fc[m, 0], V_fc[m, 1])
        h_rel = np.clip((V_fc[m, 2] - soil_v - 0.65) / 3.05, 0.0, 1.0)
        stalk_var = 0.93 + 0.13 * np.clip(_bilinear_arr(fields["fbm_fine"], V_fc[m, 0], V_fc[m, 1]), -1.0, 1.0)
        t_tip = np.clip(0.74 * h_rel + 0.26 * prom_f[m] + 0.09 * (noise_f[m] - 0.5), 0.0, 1.0)
        c_low = np.array([0.58, 0.40, 0.14], dtype=np.float32)
        c_mid = np.array([0.84, 0.64, 0.24], dtype=np.float32)
        c_hi = np.array([0.97, 0.85, 0.46], dtype=np.float32)
        rgb_sw = np.where(
            (t_tip < 0.48)[:, None],
            c_low + (c_mid - c_low) * (t_tip / 0.48)[:, None],
            c_mid + (c_hi - c_mid) * ((t_tip - 0.48) / 0.52)[:, None],
        )
        f_srgb[m] = np.clip(rgb_sw * stalk_var[:, None], 0.03, 0.98)
        f_rough[m] = 0.78
        f_bump[m] = 0.88
        f_nb_mix[m] = 0.0

    # Suavizado por vértice dentro de cada slot semántico (props 2..15 sin caras triangulares planas ni sangrado entre slots)
    f_lin = _srgb_to_linear(f_srgb)
    loop_col = np.ones((n_f * 3, 4), dtype=np.float32)
    loop_col[:, :3] = np.repeat(f_lin, 3, axis=0)
    if ter_loop_lin is not None:
        loop_col.reshape(n_f, 3, 4)[m_ter, :, :3] = ter_loop_lin.reshape(-1, 3, 3)

    # Para slots orgánicos 2..15 promediamos color lineal por (vértice, slot) eliminando facetas de color sin sangrar fronteras
    v_slot_sum = np.zeros((len(V), 3), dtype=np.float32)
    v_slot_cnt = np.zeros(len(V), dtype=np.float32)
    for sid in range(2, 16):
        ms = face_slot == sid
        if not np.any(ms):
            continue
        fs = F[ms]
        fc_lin = f_lin[ms]
        v_slot_sum.fill(0.0)
        v_slot_cnt.fill(0.0)
        for c_i in range(3):
            np.add.at(v_slot_sum, fs[:, c_i], fc_lin)
            np.add.at(v_slot_cnt, fs[:, c_i], 1.0)
        v_avg = v_slot_sum / np.maximum(v_slot_cnt[:, None], 1.0)
        loop_col.reshape(n_f, 3, 4)[ms, :, :3] = v_avg[fs]

    loop_spec = np.ones((n_f * 3, 4), dtype=np.float32)
    loop_spec[:, 0] = np.repeat(f_rough, 3)
    loop_spec[:, 1] = np.repeat(f_metal, 3)
    loop_spec[:, 2] = np.repeat(f_bump, 3)
    loop_spec[:, 3] = np.repeat(f_nb_mix, 3)

    # Máscara ortogonal de micro-detalle procedural por texel (R=Follaje, G=Madera/Corteza, B=Paja/Espiga, A=Piedra/Hierro)
    f_det = np.zeros((n_f, 4), dtype=np.float32)
    f_det[np.isin(face_slot, (SEM_OAK_LEAF, SEM_CYPRESS_LEAF, SEM_BUSH)), 0] = 1.0
    f_det[np.isin(face_slot, (SEM_BARK, SEM_FENCE_WOOD, SEM_CART_WOOD)), 1] = 1.0
    f_det[np.isin(face_slot, (SEM_STRAW, SEM_ROPE, SEM_WHEAT_CROWN, SEM_STANDING_WHEAT)), 2] = 1.0
    f_det[np.isin(face_slot, (SEM_STONE, SEM_FENCE_BERM, SEM_IRON, SEM_WHEEL_BACK)), 3] = 1.0
    loop_detail = np.repeat(f_det, 3, axis=0)
    return loop_col, loop_spec, loop_detail


def _build_lighting_and_cameras(sc, res_px: int = 1024):
    import bpy
    import mathutils

    world = bpy.data.worlds.get("StudioPBRWorld") or bpy.data.worlds.new("StudioPBRWorld")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.76, 0.78, 0.80, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    for lo in [o for o in sc.collection.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(lo, do_unlink=True)

    sun_specs = [
        ("KeySun", (75.0, -65.0, 92.0), 2.55, (1.0, 0.97, 0.91), math.radians(12.0)),
        ("FillSun", (-85.0, -35.0, 78.0), 0.92, (0.86, 0.92, 1.0), math.radians(36.0)),
        ("RimSun", (0.0, 95.0, 70.0), 1.05, (0.98, 0.99, 1.0), math.radians(24.0)),
    ]
    for name, loc, en, col, ang in sun_specs:
        ld = bpy.data.lights.new(name, type="SUN")
        ld.energy = en
        ld.color = col
        ld.angle = ang
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (mathutils.Vector((0.0, 0.0, 29.0)) - mathutils.Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(lo)


def _setup_atlas_pbr_material(
    obj,
    out_dir: Path,
    prefix: str,
    mat_name: str,
    pack_images: bool = False,
    nrm_strength: float = 0.90,
) -> None:
    import bpy

    alb_p = out_dir / f"{prefix}albedo.png"
    nrm_p = out_dir / f"{prefix}normal.png"
    orm_p = out_dir / f"{prefix}orm.png"

    obj.data.materials.clear()
    m_org = bpy.data.materials.new(mat_name)
    m_org.use_nodes = True
    nt = m_org.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    im_alb = bpy.data.images.load(str(alb_p), check_existing=False)
    im_alb.colorspace_settings.name = "sRGB"
    if pack_images:
        im_alb.pack()
    t_alb.image = im_alb
    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

    t_orm = nt.nodes.new("ShaderNodeTexImage")
    im_orm = bpy.data.images.load(str(orm_p), check_existing=False)
    im_orm.colorspace_settings.name = "Non-Color"
    if pack_images:
        im_orm.pack()
    t_orm.image = im_orm
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(t_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    if "Metallic" in bsdf.inputs:
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    im_nrm = bpy.data.images.load(str(nrm_p), check_existing=False)
    im_nrm.colorspace_settings.name = "Non-Color"
    if pack_images:
        im_nrm.pack()
    t_nrm.image = im_nrm
    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.inputs["Strength"].default_value = nrm_strength
    nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    obj.data.materials.append(m_org)
    obj.data.polygons.foreach_set("material_index", [0] * len(obj.data.polygons))
    obj.data.update()


def _setup_final_materials(obj, out_dir: Path, pack_images: bool = False):
    import bpy

    has_plinth_slot = any(m and m.name == "Plinth_Gunmetal" for m in obj.data.materials)
    if not has_plinth_slot:
        _setup_atlas_pbr_material(obj, out_dir, "baked_", "Campo_PBR_8K", pack_images=pack_images, nrm_strength=0.85)
        return

    alb_p = out_dir / "baked_albedo.png"
    nrm_p = out_dir / "baked_normal.png"
    orm_p = out_dir / "baked_orm.png"

    poly_mat = np.empty(len(obj.data.polygons), dtype=np.int32)
    obj.data.polygons.foreach_get("material_index", poly_mat)
    obj.data.materials.clear()

    if has_plinth_slot:
        plinth_p = out_dir / "plinth_albedo_1k.png"
        if not plinth_p.exists():
            sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
            import catan_hero360_bake as cb
            plinth_p = cb.build_plinth_texture(out_dir, res=1024)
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
        if pack_images:
            im_pl.pack()
        t_pl.image = im_pl
        nt_p.links.new(t_pl.outputs["Color"], bsdf_p.inputs["Base Color"])
        obj.data.materials.append(m_pl)

    # Campo_PBR_8K (Albedo 8K + Normal 8K + ORM 4K)
    m_org = bpy.data.materials.new("Campo_PBR_8K")
    m_org.use_nodes = True
    nt = m_org.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    im_alb = bpy.data.images.load(str(alb_p), check_existing=False)
    im_alb.colorspace_settings.name = "sRGB"
    if pack_images:
        im_alb.pack()
    t_alb.image = im_alb
    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

    t_orm = nt.nodes.new("ShaderNodeTexImage")
    im_orm = bpy.data.images.load(str(orm_p), check_existing=False)
    im_orm.colorspace_settings.name = "Non-Color"
    if pack_images:
        im_orm.pack()
    t_orm.image = im_orm
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(t_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    if "Metallic" in bsdf.inputs:
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    im_nrm = bpy.data.images.load(str(nrm_p), check_existing=False)
    im_nrm.colorspace_settings.name = "Non-Color"
    if pack_images:
        im_nrm.pack()
    t_nrm.image = im_nrm
    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.inputs["Strength"].default_value = 0.85
    nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    obj.data.materials.append(m_org)
    obj.data.polygons.foreach_set("material_index", poly_mat.tolist())
    obj.data.update()


def _assemble_pbr_mosaic(out_dir: Path) -> None:
    from PIL import Image, ImageDraw
    views_dir = out_dir / "pbr_views"
    tiles = []
    for deg in (0, 60, 120, 180, 240, 300):
        im = Image.open(views_dir / f"pbr_{deg:03d}.png").convert("RGB").resize((640, 640), Image.Resampling.LANCZOS)
        dr = ImageDraw.Draw(im)
        dr.rectangle([10, 10, 130, 38], fill=(24, 28, 34))
        dr.text((18, 16), f"PBR {deg} deg", fill=(240, 244, 250))
        tiles.append(np.asarray(im))
    top_row = np.concatenate(tiles[:3], axis=1)
    bot_row = np.concatenate(tiles[3:], axis=1)
    Image.fromarray(np.concatenate([top_row, bot_row], axis=0)).save(out_dir / "audit_6views_pbr.png")


def _build_bake_material(mat_name: str, work_dir: Path, is_terrain: bool = True):
    import bpy

    m_org = bpy.data.materials.new(mat_name)
    m_org.use_nodes = True
    nt = m_org.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    a_col = nt.nodes.new("ShaderNodeAttribute")
    a_col.attribute_name = "Col"
    a_spec = nt.nodes.new("ShaderNodeAttribute")
    a_spec.attribute_name = "MatSpec"
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(a_spec.outputs["Color"], sep.inputs["Color"])

    a_det = nt.nodes.new("ShaderNodeAttribute")
    a_det.attribute_name = "DetailMask"
    sep_det = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(a_det.outputs["Color"], sep_det.inputs["Color"])

    locked_alb_path = work_dir / "terrain_albedo_4k.png"
    locked_bmp_path = work_dir / "terrain_bump_4k.png"
    nb_ortho_path = work_dir / "nb_ortho_2k.png"
    has_locked = is_terrain and locked_alb_path.exists()
    has_nb = is_terrain and (not has_locked) and nb_ortho_path.exists()
    t_coord = nt.nodes.new("ShaderNodeTexCoord")

    t_bump_img = None
    if has_locked or has_nb:
        tex_path = locked_alb_path if has_locked else nb_ortho_path
        extent_mm = 64.0 if has_locked else 71.0
        print(f"[PBR PrepLocal] ({mat_name}) Textura planar exacta ({tex_path.name}, +/-{extent_mm} mm)...", flush=True)
        sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(t_coord.outputs["Object"], sep_xyz.inputs["Vector"])

        map_x = nt.nodes.new("ShaderNodeMapRange")
        map_x.inputs["From Min"].default_value = -extent_mm
        map_x.inputs["From Max"].default_value = extent_mm
        map_x.inputs["To Min"].default_value = 0.0
        map_x.inputs["To Max"].default_value = 1.0
        nt.links.new(sep_xyz.outputs["X"], map_x.inputs["Value"])

        map_y = nt.nodes.new("ShaderNodeMapRange")
        map_y.inputs["From Min"].default_value = -extent_mm
        map_y.inputs["From Max"].default_value = extent_mm
        map_y.inputs["To Min"].default_value = 0.0
        map_y.inputs["To Max"].default_value = 1.0
        nt.links.new(sep_xyz.outputs["Y"], map_y.inputs["Value"])

        comb_uv = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(map_x.outputs["Result"], comb_uv.inputs["X"])
        nt.links.new(map_y.outputs["Result"], comb_uv.inputs["Y"])

        t_nb = nt.nodes.new("ShaderNodeTexImage")
        t_nb.extension = "EXTEND"
        im_nb = bpy.data.images.load(str(tex_path), check_existing=False)
        im_nb.colorspace_settings.name = "sRGB"
        t_nb.image = im_nb
        nt.links.new(comb_uv.outputs["Vector"], t_nb.inputs["Vector"])

        if has_locked and locked_bmp_path.exists():
            t_bump_img = nt.nodes.new("ShaderNodeTexImage")
            t_bump_img.extension = "EXTEND"
            im_bmp = bpy.data.images.load(str(locked_bmp_path), check_existing=False)
            im_bmp.colorspace_settings.name = "Non-Color"
            t_bump_img.image = im_bmp
            nt.links.new(comb_uv.outputs["Vector"], t_bump_img.inputs["Vector"])

        mix_nb = nt.nodes.new("ShaderNodeMix")
        mix_nb.data_type = "RGBA"
        mix_nb.blend_type = "MIX"
        nt.links.new(a_spec.outputs["Alpha"], mix_nb.inputs["Factor"])
        nt.links.new(a_col.outputs["Color"], mix_nb.inputs[6])
        nt.links.new(t_nb.outputs["Color"], mix_nb.inputs[7])
        base_color_socket = mix_nb.outputs[2]
    else:
        base_color_socket = a_col.outputs["Color"]

    # AO raytraced real en Cycles (inter-objetos activado)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 14
    ao.only_local = False
    ao.inputs["Distance"].default_value = 4.2

    ao_ramp = nt.nodes.new("ShaderNodeMapRange")
    ao_ramp.inputs["From Min"].default_value = 0.14
    ao_ramp.inputs["From Max"].default_value = 1.0
    ao_ramp.inputs["To Min"].default_value = 0.68 if has_locked else (0.58 if has_nb else 0.46)
    ao_ramp.inputs["To Max"].default_value = 1.05
    nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Value"])

    # --- Micro-detalle procedural 3D de alta frecuencia por clase semántica (DetailMask RGBA) ---
    # 1. R: Follaje (Voronoi células de hojas + Noise nítido)
    vor_fol = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_fol.inputs["Scale"].default_value = 9.5
    vor_fol.inputs["Randomness"].default_value = 0.85
    nt.links.new(t_coord.outputs["Object"], vor_fol.inputs["Vector"])

    n_fol = nt.nodes.new("ShaderNodeTexNoise")
    n_fol.inputs["Scale"].default_value = 6.5
    n_fol.inputs["Detail"].default_value = 8.0
    n_fol.inputs["Roughness"].default_value = 0.65
    nt.links.new(t_coord.outputs["Object"], n_fol.inputs["Vector"])

    mix_fol = nt.nodes.new("ShaderNodeMix")
    mix_fol.data_type = "FLOAT"
    mix_fol.inputs["Factor"].default_value = 0.45
    nt.links.new(vor_fol.outputs["Distance"], mix_fol.inputs[2])
    nt.links.new(n_fol.outputs["Fac"], mix_fol.inputs[3])

    # 2. G: Madera / Corteza anisotrópica (Wave Z estirado + Noise fino)
    map_wood = nt.nodes.new("ShaderNodeMapping")
    map_wood.inputs["Scale"].default_value = (2.4, 2.4, 0.55)
    nt.links.new(t_coord.outputs["Object"], map_wood.inputs["Vector"])

    wave_wood = nt.nodes.new("ShaderNodeTexWave")
    wave_wood.wave_type = "BANDS"
    wave_wood.bands_direction = "Z"
    wave_wood.inputs["Scale"].default_value = 5.5
    wave_wood.inputs["Distortion"].default_value = 5.2
    wave_wood.inputs["Detail"].default_value = 6.0
    nt.links.new(map_wood.outputs["Vector"], wave_wood.inputs["Vector"])

    n_wood = nt.nodes.new("ShaderNodeTexNoise")
    n_wood.inputs["Scale"].default_value = 12.0
    n_wood.inputs["Detail"].default_value = 8.0
    n_wood.inputs["Roughness"].default_value = 0.68
    nt.links.new(map_wood.outputs["Vector"], n_wood.inputs["Vector"])

    mix_wood = nt.nodes.new("ShaderNodeMix")
    mix_wood.data_type = "FLOAT"
    mix_wood.inputs["Factor"].default_value = 0.38
    nt.links.new(wave_wood.outputs["Factor"], mix_wood.inputs[2])
    nt.links.new(n_wood.outputs["Fac"], mix_wood.inputs[3])

    # 3. B: Paja / Espigas de trigo (Wave fino en Z + Voronoi granos)
    map_straw = nt.nodes.new("ShaderNodeMapping")
    map_straw.inputs["Scale"].default_value = (1.9, 1.9, 0.65)
    nt.links.new(t_coord.outputs["Object"], map_straw.inputs["Vector"])

    wave_straw = nt.nodes.new("ShaderNodeTexWave")
    wave_straw.wave_type = "BANDS"
    wave_straw.bands_direction = "Z"
    wave_straw.inputs["Scale"].default_value = 13.5
    wave_straw.inputs["Distortion"].default_value = 2.6
    wave_straw.inputs["Detail"].default_value = 4.5
    nt.links.new(map_straw.outputs["Vector"], wave_straw.inputs["Vector"])

    vor_straw = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_straw.inputs["Scale"].default_value = 16.0
    vor_straw.inputs["Randomness"].default_value = 0.78
    nt.links.new(map_straw.outputs["Vector"], vor_straw.inputs["Vector"])

    mix_straw = nt.nodes.new("ShaderNodeMix")
    mix_straw.data_type = "FLOAT"
    mix_straw.inputs["Factor"].default_value = 0.40
    nt.links.new(wave_straw.outputs["Factor"], mix_straw.inputs[2])
    nt.links.new(vor_straw.outputs["Distance"], mix_straw.inputs[3])

    # 4. A: Roca / Hierro forjado (Voronoi mineral + Noise alta frecuencia)
    vor_stone = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_stone.inputs["Scale"].default_value = 10.5
    vor_stone.inputs["Randomness"].default_value = 0.90
    nt.links.new(t_coord.outputs["Object"], vor_stone.inputs["Vector"])

    n_stone = nt.nodes.new("ShaderNodeTexNoise")
    n_stone.inputs["Scale"].default_value = 16.0
    n_stone.inputs["Detail"].default_value = 10.0
    n_stone.inputs["Roughness"].default_value = 0.72
    nt.links.new(t_coord.outputs["Object"], n_stone.inputs["Vector"])

    mix_stone = nt.nodes.new("ShaderNodeMix")
    mix_stone.data_type = "FLOAT"
    mix_stone.inputs["Factor"].default_value = 0.48
    nt.links.new(vor_stone.outputs["Distance"], mix_stone.inputs[2])
    nt.links.new(n_stone.outputs["Fac"], mix_stone.inputs[3])

    # Base suave para terreno (no ensucia el 4K planar)
    noise_base = nt.nodes.new("ShaderNodeTexNoise")
    noise_base.inputs["Scale"].default_value = 9.0
    noise_base.inputs["Detail"].default_value = 8.0
    noise_base.inputs["Roughness"].default_value = 0.65
    nt.links.new(t_coord.outputs["Object"], noise_base.inputs["Vector"])

    # Combinar peso ponderado de DetailMask R, G, B, A
    def _weighted_scalar(mask_sock, tex_sock):
        m = nt.nodes.new("ShaderNodeMath")
        m.operation = "MULTIPLY"
        nt.links.new(mask_sock, m.inputs[0])
        nt.links.new(tex_sock, m.inputs[1])
        return m.outputs["Value"]

    def _add_scalars(s_a, s_b):
        a = nt.nodes.new("ShaderNodeMath")
        a.operation = "ADD"
        nt.links.new(s_a, a.inputs[0])
        nt.links.new(s_b, a.inputs[1])
        return a.outputs["Value"]

    w_sum = _add_scalars(
        _add_scalars(sep_det.outputs["Red"], sep_det.outputs["Green"]),
        _add_scalars(sep_det.outputs["Blue"], a_det.outputs["Alpha"]),
    )
    w_clamp = nt.nodes.new("ShaderNodeClamp")
    nt.links.new(w_sum, w_clamp.inputs["Value"])

    det_val_sum = _add_scalars(
        _add_scalars(
            _weighted_scalar(sep_det.outputs["Red"], mix_fol.outputs[0]),
            _weighted_scalar(sep_det.outputs["Green"], mix_wood.outputs[0]),
        ),
        _add_scalars(
            _weighted_scalar(sep_det.outputs["Blue"], mix_straw.outputs[0]),
            _weighted_scalar(a_det.outputs["Alpha"], mix_stone.outputs[0]),
        ),
    )

    det_norm = nt.nodes.new("ShaderNodeMath")
    det_norm.operation = "DIVIDE"
    nt.links.new(det_val_sum, det_norm.inputs[0])
    det_max = nt.nodes.new("ShaderNodeMath")
    det_max.operation = "MAXIMUM"
    nt.links.new(w_clamp.outputs["Result"], det_max.inputs[0])
    det_max.inputs[1].default_value = 0.001
    nt.links.new(det_max.outputs["Value"], det_norm.inputs[1])

    # Factor albedo: terreno [0.94..1.06] vs props/trigo [0.68..1.26]
    n_map_terr = nt.nodes.new("ShaderNodeMapRange")
    n_map_terr.inputs["From Min"].default_value = 0.22
    n_map_terr.inputs["From Max"].default_value = 0.78
    n_map_terr.inputs["To Min"].default_value = 0.94 if (has_locked or has_nb) else 0.88
    n_map_terr.inputs["To Max"].default_value = 1.06 if (has_locked or has_nb) else 1.12
    nt.links.new(noise_base.outputs["Fac"], n_map_terr.inputs["Value"])

    n_map_det = nt.nodes.new("ShaderNodeMapRange")
    n_map_det.inputs["From Min"].default_value = 0.16
    n_map_det.inputs["From Max"].default_value = 0.84
    n_map_det.inputs["To Min"].default_value = 0.68
    n_map_det.inputs["To Max"].default_value = 1.26
    nt.links.new(det_norm.outputs["Value"], n_map_det.inputs["Value"])

    n_gain_mix = nt.nodes.new("ShaderNodeMix")
    n_gain_mix.data_type = "FLOAT"
    nt.links.new(w_clamp.outputs["Result"], n_gain_mix.inputs["Factor"])
    nt.links.new(n_map_terr.outputs["Result"], n_gain_mix.inputs[2])
    nt.links.new(n_map_det.outputs["Result"], n_gain_mix.inputs[3])

    mul_ao = nt.nodes.new("ShaderNodeMix")
    mul_ao.data_type = "RGBA"
    mul_ao.blend_type = "MULTIPLY"
    mul_ao.inputs["Factor"].default_value = 1.0
    nt.links.new(base_color_socket, mul_ao.inputs[6])
    nt.links.new(ao_ramp.outputs["Result"], mul_ao.inputs[7])

    mul_n = nt.nodes.new("ShaderNodeMix")
    mul_n.data_type = "RGBA"
    mul_n.blend_type = "MULTIPLY"
    mul_n.inputs["Factor"].default_value = 1.0
    nt.links.new(mul_ao.outputs[2], mul_n.inputs[6])
    nt.links.new(n_gain_mix.outputs[0], mul_n.inputs[7])

    # Modulación de Roughness para romper brillos planos en madera/follaje/paja
    rough_var = nt.nodes.new("ShaderNodeMapRange")
    rough_var.inputs["From Min"].default_value = 0.15
    rough_var.inputs["From Max"].default_value = 0.85
    rough_var.inputs["To Min"].default_value = -0.10
    rough_var.inputs["To Max"].default_value = 0.10
    nt.links.new(det_norm.outputs["Value"], rough_var.inputs["Value"])

    rough_w = _weighted_scalar(w_clamp.outputs["Result"], rough_var.outputs["Result"])
    rough_sum = _add_scalars(sep.outputs["Red"], rough_w)
    rough_clamp = nt.nodes.new("ShaderNodeClamp")
    rough_clamp.inputs["Min"].default_value = 0.08
    rough_clamp.inputs["Max"].default_value = 0.98
    nt.links.new(rough_sum, rough_clamp.inputs["Value"])

    # Nodo Emission auxiliar etiquetado para conmutación directa durante el bake GPU
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.name = "BakeEmit"
    emit.inputs["Strength"].default_value = 1.0

    nt.links.new(mul_n.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(mul_n.outputs[2], emit.inputs["Color"])
    nt.links.new(rough_clamp.outputs["Result"], bsdf.inputs["Roughness"])
    if "Metallic" in bsdf.inputs:
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Metallic"])

    # Micro-bump combinado: relieve 4K terreno + ruido base + detalle procedural 3D clase
    det_h_mix = nt.nodes.new("ShaderNodeMix")
    det_h_mix.data_type = "FLOAT"
    nt.links.new(w_clamp.outputs["Result"], det_h_mix.inputs["Factor"])
    nt.links.new(noise_base.outputs["Fac"], det_h_mix.inputs[2])
    nt.links.new(det_norm.outputs["Value"], det_h_mix.inputs[3])

    bump_w = nt.nodes.new("ShaderNodeMath")
    bump_w.operation = "MULTIPLY"
    nt.links.new(sep.outputs["Blue"], bump_w.inputs[0])
    bump_w.inputs[1].default_value = 0.30 if has_locked else (0.36 if not is_terrain else 0.28)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.18 if (not is_terrain or has_locked) else 0.15
    nt.links.new(bump_w.outputs["Value"], bump.inputs["Strength"])
    if t_bump_img is not None:
        bump_mix = nt.nodes.new("ShaderNodeMix")
        bump_mix.data_type = "FLOAT"
        nt.links.new(a_spec.outputs["Alpha"], bump_mix.inputs["Factor"])
        nt.links.new(det_h_mix.outputs[0], bump_mix.inputs[2])
        nt.links.new(t_bump_img.outputs["Color"], bump_mix.inputs[3])
        nt.links.new(bump_mix.outputs[0], bump.inputs["Height"])
    elif has_nb:
        rgb2bw = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(t_nb.outputs["Color"], rgb2bw.inputs["Color"])
        bump_mix = nt.nodes.new("ShaderNodeMix")
        bump_mix.data_type = "FLOAT"
        bump_mix.inputs["Factor"].default_value = 0.45
        nt.links.new(det_h_mix.outputs[0], bump_mix.inputs[2])
        nt.links.new(rgb2bw.outputs["Val"], bump_mix.inputs[3])
        nt.links.new(bump_mix.outputs[0], bump.inputs["Height"])
    else:
        nt.links.new(det_h_mix.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Nodo ORM (R=AO, G=Roughness, B=Metallic) preparado para horneado limpio
    comb_orm = nt.nodes.new("ShaderNodeCombineColor")
    comb_orm.name = "CombineORM"
    nt.links.new(ao.outputs["AO"], comb_orm.inputs["Red"])
    nt.links.new(rough_clamp.outputs["Result"], comb_orm.inputs["Green"])
    nt.links.new(sep.outputs["Green"], comb_orm.inputs["Blue"])

    return m_org


def run_prep_local(work_dir: Path, multi_atlas: bool = False) -> None:
    import bpy

    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import catan_hero360_bake as cb

    t0 = time.time()
    print(f"[PBR 1/3 PrepLocal] Cargando malla semántica y campos (multi_atlas={multi_atlas})...", flush=True)
    mdata = np.load(str(work_dir / "clay_master_mesh.npz"))
    V = mdata["vertices"].astype(np.float64)
    F = mdata["faces"].astype(np.int32)
    face_slot = mdata["face_slot"].astype(np.int32)

    f_npz = np.load(str(work_dir / "campo_semantic_fields.npz"))
    fields = {k: f_npz[k] for k in f_npz.files}

    loop_col, loop_spec, loop_det = compute_semantic_corner_attributes(V, F, face_slot, fields)
    col_f = loop_col.reshape(len(F), 3, 4)
    spec_f = loop_spec.reshape(len(F), 3, 4)
    det_f = loop_det.reshape(len(F), 3, 4)
    print(f"[PBR PrepLocal] Atributos CORNER calculados en {time.time() - t0:.1f}s (tris={len(F):,}).", flush=True)

    plinth_p = cb.build_plinth_texture(work_dir, res=1024)

    def _extract_submesh(mask_f: np.ndarray):
        sub_f = F[mask_f]
        u_v, inv = np.unique(sub_f.ravel(), return_inverse=True)
        return V[u_v], inv.reshape(-1, 3)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"

    # Objeto 0: Catan_Campo_Plinth (malla ligera ~9.6k Δ con UV XY plana)
    pl_mask = face_slot == 0
    V_pl, F_pl = _extract_submesh(pl_mask)
    me_pl = bpy.data.meshes.new("Catan_Campo_Plinth_Mesh")
    me_pl.from_pydata(V_pl.tolist(), [], F_pl.tolist())
    uv_pl_lay = me_pl.uv_layers.new(name="UVMap")
    uv_pl_lay.active = True
    uv_pl_lay.active_render = True
    n_lpl = len(me_pl.loops)
    lvi_pl = np.empty(n_lpl, dtype=np.int32)
    me_pl.loops.foreach_get("vertex_index", lvi_pl)
    vpl_pts = V_pl[lvi_pl]
    uv_pl_arr = np.column_stack([
        np.clip((vpl_pts[:, 0] + R) / (2.0 * R), 0.0, 1.0),
        np.clip((vpl_pts[:, 1] + R) / (2.0 * R), 0.0, 1.0),
    ]).astype(np.float32)
    uv_pl_lay.data.foreach_set("uv", uv_pl_arr.ravel())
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

    pl_obj = bpy.data.objects.new("Catan_Campo_Plinth", me_pl)
    sc.collection.objects.link(pl_obj)

    def _create_organic_object(obj_name: str, mask_f: np.ndarray, mat_name: str, is_terrain: bool, uv_mode: str):
        V_sub, F_sub = _extract_submesh(mask_f)
        me = bpy.data.meshes.new(f"{obj_name}_Mesh")
        me.from_pydata(V_sub.tolist(), [], F_sub.tolist())
        me.polygons.foreach_set("use_smooth", [True] * len(F_sub))

        a_c = me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="CORNER")
        a_c.data.foreach_set("color", col_f[mask_f].reshape(-1, 4).ravel())
        a_s = me.color_attributes.new(name="MatSpec", type="FLOAT_COLOR", domain="CORNER")
        a_s.data.foreach_set("color", spec_f[mask_f].reshape(-1, 4).ravel())
        a_d = me.color_attributes.new(name="DetailMask", type="FLOAT_COLOR", domain="CORNER")
        a_d.data.foreach_set("color", det_f[mask_f].reshape(-1, 4).ravel())

        uv_lay = me.uv_layers.new(name="UVMap")
        uv_lay.active = True
        uv_lay.active_render = True
        if uv_mode == "planar":
            n_l = len(me.loops)
            lvi = np.empty(n_l, dtype=np.int32)
            me.loops.foreach_get("vertex_index", lvi)
            pts = V_sub[lvi]
            uv_arr = np.column_stack([
                np.clip((pts[:, 0] + 53.6) / 107.2, 0.002, 0.998),
                np.clip((pts[:, 1] + 53.6) / 107.2, 0.002, 0.998),
            ]).astype(np.float32)
            uv_lay.data.foreach_set("uv", uv_arr.ravel())
        me.update()

        obj = bpy.data.objects.new(obj_name, me)
        sc.collection.objects.link(obj)
        mat = _build_bake_material(mat_name, work_dir, is_terrain=is_terrain)
        me.materials.append(mat)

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
            print(f"[PBR PrepLocal] {obj_name} ({len(F_sub):,} Δ) Smart89+ConcavePack en {time.time() - t_uv:.1f}s.", flush=True)
        else:
            print(f"[PBR PrepLocal] {obj_name} ({len(F_sub):,} Δ) Planar XY UV listo.", flush=True)
        return obj

    if multi_atlas:
        _create_organic_object("Catan_Campo_Terrain", face_slot == 1, "Bake_Terrain", is_terrain=True, uv_mode="planar")
        _create_organic_object("Catan_Campo_Props", face_slot >= 3, "Bake_Props", is_terrain=False, uv_mode="smart")
        _create_organic_object("Catan_Campo_Wheat", face_slot == 2, "Bake_Wheat", is_terrain=False, uv_mode="smart")
    else:
        _create_organic_object("Catan_Campo", face_slot >= 1, "Organic_Campo_Bake", is_terrain=True, uv_mode="smart")

    blend_out = work_dir / "campo_gpu_bake.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out), compress=True)
    print(f"[PBR PrepLocal Done] {blend_out} ({blend_out.stat().st_size / (1024*1024):.1f} MB) en {time.time() - t0:.1f}s.", flush=True)


def _bake_single_object(sc, obj, alb_res: int, orm_res: int, alb_path: Path, orm_path: Path, nrm_path: Path, free_terrain_imgs: bool = False) -> None:
    import gc
    import bpy

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    m_org = obj.data.materials[0]
    nt = m_org.node_tree
    out_node = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    emit = nt.nodes["BakeEmit"]
    comb_orm = nt.nodes["CombineORM"]
    mul_n = emit.inputs["Color"].links[0].from_socket

    tb = nt.nodes.new("ShaderNodeTexImage")
    nt.nodes.active = tb
    sc.render.bake.margin = 3
    sc.render.bake.use_clear = True

    def _bake_img(name: str, res: int, colorspace: str, bake_type: str, samples: int, out_path: Path):
        t_b = time.time()
        im = bpy.data.images.new(name, width=res, height=res, alpha=False)
        im.colorspace_settings.name = colorspace
        tb.image = im
        sc.cycles.samples = samples
        sc.cycles.use_denoising = False
        if bake_type == "NORMAL":
            bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT")
        else:
            bpy.ops.object.bake(type=bake_type)
        im.filepath_raw = str(out_path)
        im.file_format = "PNG"
        im.save()
        bpy.data.images.remove(im)
        gc.collect()
        print(f"  [GpuBake] {out_path.name} ({res}x{res}, {bake_type}) en {time.time() - t_b:.1f}s", flush=True)

    # 1. Albedo
    nt.links.new(mul_n, emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out_node.inputs["Surface"])
    _bake_img(f"BakedAlbedo_{obj.name}", alb_res, "sRGB", "EMIT", 6, alb_path)

    # 2. ORM
    nt.links.new(comb_orm.outputs["Color"], emit.inputs["Color"])
    _bake_img(f"BakedORM_{obj.name}", min(orm_res, alb_res), "Non-Color", "EMIT", 6, orm_path)

    # Liberar atributo Col + albedo 4K antes de Normal para bajar el pico de RAM
    col_attr = obj.data.color_attributes.get("Col")
    if col_attr is not None:
        obj.data.color_attributes.remove(col_attr)
    if free_terrain_imgs:
        for im_old in list(bpy.data.images):
            if "terrain_albedo" in im_old.name or "nb_ortho" in im_old.name:
                bpy.data.images.remove(im_old)
    gc.collect()

    # 3. Normal tangente
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    _bake_img(f"BakedNormal_{obj.name}", alb_res, "Non-Color", "NORMAL", 2, nrm_path)

    for attr in list(obj.data.color_attributes):
        obj.data.color_attributes.remove(attr)
    if free_terrain_imgs:
        for im_old in list(bpy.data.images):
            if "terrain_" in im_old.name or "nb_ortho" in im_old.name:
                bpy.data.images.remove(im_old)
    gc.collect()


def run_gpu_bake_only(work_dir: Path, device_pref: str = "gpu", alb_res: int = 8192, orm_res: int = 4096) -> None:
    import gc
    import bpy
    import mathutils

    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import macro_bake_helpers as mbh

    t0 = time.time()
    blend_in = work_dir / "campo_gpu_bake.blend"
    bpy.ops.wm.open_mainfile(filepath=str(blend_in))
    mbh.relink_blend_images([work_dir])

    sc = bpy.context.scene
    dev_used = mbh.configure_cycles_device(sc, device_pref=device_pref)
    if device_pref == "gpu" and not dev_used.startswith("GPU"):
        raise RuntimeError(f"Se exigió GPU OPTIX/CUDA pero se detectó {dev_used}")

    is_multi = "Catan_Campo_Terrain" in bpy.data.objects
    eff_alb_res = min(int(alb_res), 4096) if is_multi else int(alb_res)
    eff_orm_res = min(int(orm_res), 2048) if is_multi else int(orm_res)

    try:
        mem_info = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
        for ln in mem_info.splitlines():
            if ln.startswith("MemTotal:"):
                kb = int(ln.split()[1])
                ram_gb = kb / (1024.0 * 1024.0)
                if ram_gb < 18.0 and eff_alb_res > 4096:
                    print(f"  [GpuBake] Host RAM={ram_gb:.1f} GB (<18 GB): adaptando alb_res {eff_alb_res}->4096.", flush=True)
                    eff_alb_res = 4096
                break
    except Exception:
        pass

    plinth_obj = bpy.data.objects.get("Catan_Campo_Plinth")
    if plinth_obj is not None:
        plinth_obj.hide_render = True

    if is_multi:
        atlas_specs = [
            ("Catan_Campo_Terrain", "terrain", "Catan_Campo_Terrain_PBR", 0.92, True),
            ("Catan_Campo_Props", "props", "Catan_Campo_Props_PBR", 0.90, False),
            ("Catan_Campo_Wheat", "wheat", "Catan_Campo_Wheat_PBR", 0.85, False),
        ]
        for obj_name, prefix, _, _, free_t in atlas_specs:
            obj = bpy.data.objects[obj_name]
            _bake_single_object(
                sc, obj, eff_alb_res, eff_orm_res,
                work_dir / f"baked_{prefix}_albedo.png",
                work_dir / f"baked_{prefix}_orm.png",
                work_dir / f"baked_{prefix}_normal.png",
                free_terrain_imgs=free_t,
            )
        if plinth_obj is not None:
            plinth_obj.hide_render = False
        for obj_name, prefix, mat_name, nrm_s, _ in atlas_specs:
            _setup_atlas_pbr_material(bpy.data.objects[obj_name], work_dir, f"baked_{prefix}_", mat_name, pack_images=False, nrm_strength=nrm_s)
    else:
        obj = bpy.data.objects["Catan_Campo"]
        _bake_single_object(
            sc, obj, eff_alb_res, eff_orm_res,
            work_dir / "baked_albedo.png",
            work_dir / "baked_orm.png",
            work_dir / "baked_normal.png",
            free_terrain_imgs=True,
        )
        if plinth_obj is not None:
            plinth_obj.hide_render = False
        _setup_final_materials(obj, work_dir, pack_images=False)

    gc.collect()
    _build_lighting_and_cameras(sc, res_px=1024)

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
    r_horiz = 399.87
    cam_z = 365.78
    target = mathutils.Vector((0.0, 0.0, 27.5))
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
    cam_data.lens = 65.0
    cam_obj.location = (22.0, -20.0, 56.0)
    cam_obj.rotation_euler = (mathutils.Vector((3.5, 16.5, 34.0)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = str(work_dir / "pbr_trees_closeup.png")
    bpy.ops.render.render(write_still=True)

    cam_data.lens = 48.0
    cam_obj.location = (0.0, -37.0, 44.0)
    cam_obj.rotation_euler = (mathutils.Vector((5.5, -15.5, 27.2)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = str(work_dir / "pbr_props_closeup.png")
    bpy.ops.render.render(write_still=True)

    print(f"[GpuBakeOnly Done] Maps ({eff_alb_res}px/{eff_orm_res}px, multi={is_multi}) + 9 PBR Renders en {time.time() - t0:.1f}s.", flush=True)


def run_finalize_local(work_dir: Path, glb_name: str = "tile_pbr_v05.glb") -> None:
    import bpy

    t0 = time.time()
    try:
        _assemble_pbr_mosaic(work_dir)
    except ImportError:
        pass

    bpy.ops.wm.open_mainfile(filepath=str(work_dir / "campo_gpu_bake.blend"))
    bpy.ops.object.select_all(action="DESELECT")

    if "Catan_Campo_Terrain" in bpy.data.objects:
        for obj_name, prefix, mat_name, nrm_s in [
            ("Catan_Campo_Terrain", "terrain", "Catan_Campo_Terrain_PBR", 0.92),
            ("Catan_Campo_Props", "props", "Catan_Campo_Props_PBR", 0.90),
            ("Catan_Campo_Wheat", "wheat", "Catan_Campo_Wheat_PBR", 0.85),
        ]:
            o = bpy.data.objects[obj_name]
            for attr in list(o.data.color_attributes):
                o.data.color_attributes.remove(attr)
            _setup_atlas_pbr_material(o, work_dir, f"baked_{prefix}_", mat_name, pack_images=True, nrm_strength=nrm_s)
            o.select_set(True)
    else:
        obj = bpy.data.objects["Catan_Campo"]
        for attr in list(obj.data.color_attributes):
            obj.data.color_attributes.remove(attr)
        _setup_final_materials(obj, work_dir, pack_images=True)
        obj.select_set(True)

    pl_obj = bpy.data.objects.get("Catan_Campo_Plinth")
    if pl_obj is not None:
        pl_obj.select_set(True)

    glb_out = work_dir / glb_name
    bpy.ops.export_scene.gltf(
        filepath=str(glb_out),
        export_format="GLB",
        use_selection=True,
        export_materials="EXPORT",
        export_yup=True,
    )
    print(f"[PBR FinalizeLocal Done] {glb_out} ({glb_out.stat().st_size / (1024*1024):.2f} MB) en {time.time() - t0:.1f}s.", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description="Horneado PBR Campo Multi-Atlas (Zero-Idle GPU)")
    p.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    p.add_argument("--stage", choices=["prep-local", "gpu-bake-only", "finalize-local"], required=True)
    p.add_argument("--device", default="gpu")
    p.add_argument("--alb-res", type=int, default=8192)
    p.add_argument("--orm-res", type=int, default=4096)
    p.add_argument("--glb-name", default="tile_pbr_v05.glb")
    p.add_argument("--multi-atlas", action="store_true")
    args = p.parse_args(argv)

    work_dir = Path(args.work_dir).resolve()
    if args.stage == "prep-local":
        run_prep_local(work_dir, multi_atlas=args.multi_atlas)
    elif args.stage == "gpu-bake-only":
        run_gpu_bake_only(work_dir, device_pref=args.device, alb_res=args.alb_res, orm_res=args.orm_res)
    else:
        run_finalize_local(work_dir, glb_name=args.glb_name)


if __name__ == "__main__":
    main()
