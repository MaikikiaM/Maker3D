"""
Horneado Multi-Atlas PBR Pesado v05 (`Pastos / Ovejas` · Calidad Estudio 8K / 24-96 samples OPTIX):
  - Conserva al 100% la geometría `v05` de `build_pasto_v05_clay.py` (caminos lógicos 0 cruces +
    guijarros + cojines bajos).
  - Resuelve los 2 defectos visuales de v04:
      1) Micro-grano y Normal Map real fuerte (`terrain_bump_8k.png` 64 px/mm + `Distance=0.34`,
         `Strength=0.68`, cero manchas de aerógrafo ni suelo plano azul).
      2) Madera orgánica fibrosa sin rayas horizontales tipo cebra (`Noise` fino multi-escala).
  - Stages: `gen-8k` (PC local) -> `prep-local` (CPU) -> `gpu-bake-only` (Colab A100/L4 OPTIX
    `8K/4K`, 24-sample AO, 16-sample Bake, 12 renders `2048px` a 96 samples) -> `finalize-local`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = REPO_ROOT / "Tableros-Catan" / "losetas" / "pasto" / "work_v05"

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


def _multi_noise(res: int, seed: int, sigmas=(48.0, 16.0, 5.5, 1.8), weights=(0.24, 0.28, 0.28, 0.20)) -> np.ndarray:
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
            n_hi = 0.50 * n_hi + 0.50 * cv2.GaussianBlur(n_fine, (k, k), s * 0.55)
        n_hi = (n_hi - float(n_hi.mean())) / max(float(n_hi.std()), 1e-5)
        acc += w * n_hi
    return acc


def generate_pasto_v05_locked_maps(work_dir: Path, res: int = 4096, seed: int = 1103) -> None:
    """Genera terrain_albedo_8k/4k.png + terrain_bump_8k/4k.png con grano mineral crujiente (0 manchas blandas)."""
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

    # Ruido granular de alta frecuencia (32-64 px/mm) en vez de manchas blandas de aerógrafo
    scale_f = res / 4096.0
    n_broad = _multi_noise(res, seed=seed, sigmas=(320.0 * scale_f, 120.0 * scale_f), weights=(0.65, 0.35))
    n_turf = _multi_noise(res, seed=seed + 17, sigmas=(14.0 * scale_f, 5.2 * scale_f, 1.9 * scale_f), weights=(0.30, 0.40, 0.30))
    n_crisp = _multi_noise(res, seed=seed + 53, sigmas=(4.2 * scale_f, 1.6 * scale_f, 0.75 * scale_f), weights=(0.30, 0.40, 0.30))
    rng = np.random.default_rng(seed + 101)
    n_speck = rng.normal(0.0, 1.0, size=(res, res)).astype(np.float32)

    xs = np.linspace(-R, R, res, dtype=np.float32)
    ys = np.linspace(-R, R, res, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    gx = cv2.Sobel(dem, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dem, cv2.CV_32F, 0, 1, ksize=3)
    slope = np.clip(np.hypot(gx, gy) * (3.2 / scale_f), 0.0, 1.0)

    # Paleta orgánica natural rica (sin manchas de espuma): guiada por cota, pendiente y grano fino
    grass_deep = np.array([0.28, 0.39, 0.14], dtype=np.float32)
    grass_mid = np.array([0.48, 0.56, 0.22], dtype=np.float32)
    grass_sun = np.array([0.69, 0.72, 0.34], dtype=np.float32)
    dry_straw_speck = np.array([0.62, 0.56, 0.27], dtype=np.float32)

    dem_n = np.clip((dem - 1.8) / 7.2, 0.0, 1.0)
    sun_t = np.clip(0.68 * dem_n + 0.12 * n_broad + 0.08 * n_turf + 0.16, 0.0, 1.0)
    meadow_rgb = np.where(
        (sun_t < 0.50)[..., None],
        grass_deep[None, None, :] + (grass_mid - grass_deep)[None, None, :] * (sun_t / 0.50)[..., None],
        grass_mid[None, None, :] + (grass_sun - grass_mid)[None, None, :] * ((sun_t - 0.50) / 0.50)[..., None],
    )
    # Micro-variación crujiente de fibra/musgo/brizna seca sin pintar círculos borrosos
    speck_dry = _smoothstep(0.55, 1.45, n_crisp + 0.55 * n_speck)
    meadow_rgb = meadow_rgb * (1.0 - 0.22 * speck_dry)[..., None] + dry_straw_speck[None, None, :] * (0.22 * speck_dry)[..., None]
    meadow_rgb *= np.clip(0.95 + 0.095 * n_turf + 0.065 * n_crisp + 0.04 * n_speck, 0.72, 1.24)[..., None]

    # Plazoleta del carro central y puertas de los cobertizos en tierra pisoteada granular
    d_plaza = np.hypot(X - 2.0, Y + 1.0)
    d_shed_sw = np.hypot(X + 9.2, Y + 13.0)
    d_shed_ne = np.hypot(X + 3.5, Y - 21.5)
    trample_edge = np.clip(
        np.maximum.reduce([
            (1.0 - _smoothstep(1.35, 3.35, d_path + 0.22 * n_turf)),
            1.0 - _smoothstep(2.4, 5.2, d_plaza + 0.55 * n_turf),
            0.85 * (1.0 - _smoothstep(1.8, 4.2, d_shed_sw + 0.45 * n_turf)),
            0.85 * (1.0 - _smoothstep(1.8, 4.2, d_shed_ne + 0.45 * n_turf)),
        ]),
        0.0,
        1.0,
    )
    trample_col = np.array([0.51, 0.47, 0.27], dtype=np.float32) * np.clip(0.92 + 0.12 * n_crisp, 0.75, 1.2)[..., None]
    meadow_rgb = meadow_rgb * (1.0 - 0.50 * trample_edge)[..., None] + trample_col * (0.50 * trample_edge)[..., None]

    # Caminos conectados de tierra compactada con grava fina y rodadas dobles marcadas (estilo Campo v13)
    w_jitter = d_path + 0.18 * n_turf + 0.08 * n_crisp
    path_soft = np.clip(1.0 - _smoothstep(0.60, 2.05, w_jitter), 0.0, 1.0)
    loam_warm = np.array([0.63, 0.52, 0.37], dtype=np.float32)
    loam_dark = np.array([0.39, 0.30, 0.19], dtype=np.float32)
    gravel_col = np.array([0.71, 0.66, 0.55], dtype=np.float32)

    rut_band = np.exp(-((d_path - 0.52) / 0.28) ** 2) * path_soft
    road_t = np.clip(0.28 + 0.52 * rut_band + 0.18 * n_crisp + 0.10 * n_speck, 0.0, 1.0)
    road_rgb = loam_warm[None, None, :] * (1.0 - road_t)[..., None] + loam_dark[None, None, :] * road_t[..., None]
    gravel_mask = _smoothstep(0.95, 1.85, n_speck + 0.45 * n_crisp) * path_soft
    road_rgb = road_rgb * (1.0 - 0.45 * gravel_mask)[..., None] + gravel_col[None, None, :] * (0.45 * gravel_mask)[..., None]
    road_rgb *= np.clip(0.92 + 0.12 * n_crisp + 0.06 * n_speck, 0.75, 1.25)[..., None]

    ter_rgb = meadow_rgb * (1.0 - path_soft)[..., None] + road_rgb * path_soft[..., None]

    # Borde perimetral limpio en talud hacia Z=25.0 mm
    outer_rim = 1.0 - _smoothstep(3.62, 4.45, de) * _smoothstep(10.18, 11.05, dv)
    rim_earth = np.array([0.24, 0.25, 0.19], dtype=np.float32)
    ter_rgb = ter_rgb * (1.0 - 0.72 * outer_rim)[..., None] + rim_earth[None, None, :] * (0.72 * outer_rim)[..., None]
    ter_rgb = ter_rgb * (1.0 - 0.15 * slope)[..., None]

    u8 = np.clip(np.round(ter_rgb * 255.0), 0, 255).astype(np.uint8)
    alb_p = work_dir / "terrain_albedo_hq.png"
    cv2.imwrite(str(alb_p), cv2.cvtColor(np.flipud(u8), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_PNG_COMPRESSION), 4])

    # Bump contrastado real (grano de pradera + gravilla en caminos + hendiduras de rodadas)
    bump_f = np.clip(
        0.50 + 0.22 * n_turf + 0.22 * n_crisp + 0.12 * n_speck + 0.16 * gravel_mask - 0.24 * rut_band,
        0.02,
        0.98,
    )
    bump_u8 = np.flipud(np.clip(np.round(bump_f * 255.0), 0, 255).astype(np.uint8))
    bmp_p = work_dir / "terrain_bump_hq.png"
    cv2.imwrite(str(bmp_p), bump_u8, [int(cv2.IMWRITE_PNG_COMPRESSION), 4])
    print(f"[PastoV05 Map] Generados {alb_p.name} + {bmp_p.name} ({res}x{res}) en {time.time() - t0:.1f}s.", flush=True)


def _compute_corner_attrs(V: np.ndarray, F: np.ndarray, face_slot: np.ndarray, fields: Dict[str, np.ndarray]):
    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import pasto_v04_pbr_bake as pb4

    # Reutilizamos el cálculo semántico de v04 con ligeras mejoras de bump y contraste en suelo
    col_l, spec_l, det_l = pb4._compute_corner_attrs(V, F, face_slot, fields)
    spec_f = spec_l.reshape(len(F), 3, 4)
    m_ter = face_slot == SEM_TERRAIN
    if np.any(m_ter):
        spec_f[m_ter, :, 0] = 0.88  # Roughness mate natural
        spec_f[m_ter, :, 2] = 0.92  # BumpWeight fuerte para Normal Map real crujiente
    return col_l, spec_f.reshape(-1, 4), det_l


def _build_v05_bake_material(mat_name: str, work_dir: Path, is_terrain: bool):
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

    alb_file = work_dir / "terrain_albedo_hq.png"
    bmp_file = work_dir / "terrain_bump_hq.png"
    if is_terrain and alb_file.exists():
        sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(t_coord.outputs["Object"], sep_xyz.inputs["Vector"])
        map_x = nt.nodes.new("ShaderNodeMapRange")
        map_x.inputs["From Min"].default_value = -R
        map_x.inputs["From Max"].default_value = R
        nt.links.new(sep_xyz.outputs["X"], map_x.inputs["Value"])

        map_y = nt.nodes.new("ShaderNodeMapRange")
        map_y.inputs["From Min"].default_value = -R
        map_y.inputs["From Max"].default_value = R
        nt.links.new(sep_xyz.outputs["Y"], map_y.inputs["Value"])

        comb_uv = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(map_x.outputs["Result"], comb_uv.inputs["X"])
        nt.links.new(map_y.outputs["Result"], comb_uv.inputs["Y"])

        t_alb = nt.nodes.new("ShaderNodeTexImage")
        t_alb.extension = "EXTEND"
        im_alb = bpy.data.images.load(str(alb_file), check_existing=False)
        im_alb.colorspace_settings.name = "sRGB"
        t_alb.image = im_alb
        nt.links.new(comb_uv.outputs["Vector"], t_alb.inputs["Vector"])

        if bmp_file.exists():
            t_bump_img = nt.nodes.new("ShaderNodeTexImage")
            t_bump_img.extension = "EXTEND"
            im_bmp = bpy.data.images.load(str(bmp_file), check_existing=False)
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

    # AO raytraced de alta calidad en Colab OPTIX (24 muestras) para contacto nítido
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 24
    ao.only_local = False
    ao.inputs["Distance"].default_value = 4.2
    ao_r = nt.nodes.new("ShaderNodeMapRange")
    ao_r.inputs["From Min"].default_value = 0.12
    ao_r.inputs["From Max"].default_value = 1.0
    ao_r.inputs["To Min"].default_value = 0.56 if is_terrain else 0.44
    ao_r.inputs["To Max"].default_value = 1.05
    nt.links.new(ao.outputs["AO"], ao_r.inputs["Value"])

    # R: Follaje & Lana (Voronoi orgánico)
    vor_fw = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_fw.inputs["Scale"].default_value = 14.5
    vor_fw.inputs["Randomness"].default_value = 0.88
    nt.links.new(t_coord.outputs["Object"], vor_fw.inputs["Vector"])

    # G: Madera orgánica fibrosa SIN rayas horizontales de cebra (Noise anisotrópico fino en 3 ejes)
    map_wood = nt.nodes.new("ShaderNodeMapping")
    map_wood.inputs["Scale"].default_value = (14.0, 14.0, 3.2)
    nt.links.new(t_coord.outputs["Object"], map_wood.inputs["Vector"])
    noise_wood = nt.nodes.new("ShaderNodeTexNoise")
    noise_wood.inputs["Scale"].default_value = 2.6
    noise_wood.inputs["Detail"].default_value = 12.0
    noise_wood.inputs["Roughness"].default_value = 0.72
    noise_wood.inputs["Distortion"].default_value = 1.25
    nt.links.new(map_wood.outputs["Vector"], noise_wood.inputs["Vector"])

    # B: Paja / Heno (Wave + Noise)
    map_straw = nt.nodes.new("ShaderNodeMapping")
    map_straw.inputs["Scale"].default_value = (2.2, 2.2, 0.75)
    nt.links.new(t_coord.outputs["Object"], map_straw.inputs["Vector"])
    wave_straw = nt.nodes.new("ShaderNodeTexWave")
    wave_straw.wave_type = "BANDS"
    wave_straw.bands_direction = "Z"
    wave_straw.inputs["Scale"].default_value = 15.0
    wave_straw.inputs["Distortion"].default_value = 3.2
    nt.links.new(map_straw.outputs["Vector"], wave_straw.inputs["Vector"])

    # A: Piedra caliza & Hierro (Voronoi fractura)
    vor_st = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_st.inputs["Scale"].default_value = 11.5
    vor_st.inputs["Randomness"].default_value = 0.90
    nt.links.new(t_coord.outputs["Object"], vor_st.inputs["Vector"])

    # Micro-grano 3D fino de terreno (alta frecuencia para Normal Map crujiente)
    n_base = nt.nodes.new("ShaderNodeTexNoise")
    n_base.inputs["Scale"].default_value = 28.0
    n_base.inputs["Detail"].default_value = 12.0
    n_base.inputs["Roughness"].default_value = 0.76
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
        _add(_ws(sep_d.outputs["Red"], vor_fw.outputs["Distance"]), _ws(sep_d.outputs["Green"], noise_wood.outputs["Fac"])),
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
    n_map_t.inputs["To Min"].default_value = 0.92
    n_map_t.inputs["To Max"].default_value = 1.08
    nt.links.new(n_base.outputs["Fac"], n_map_t.inputs["Value"])

    n_map_d = nt.nodes.new("ShaderNodeMapRange")
    n_map_d.inputs["From Min"].default_value = 0.16
    n_map_d.inputs["From Max"].default_value = 0.84
    n_map_d.inputs["To Min"].default_value = 0.74
    n_map_d.inputs["To Max"].default_value = 1.24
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

    # Bump fuerte para Normal Map real crujiente (especialmente en terreno, donde v04 quedó casi plano)
    bump_w = nt.nodes.new("ShaderNodeMath")
    bump_w.operation = "MULTIPLY"
    nt.links.new(sep_s.outputs["Blue"], bump_w.inputs[0])
    bump_w.inputs[1].default_value = 0.72 if is_terrain else 0.44

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.34 if is_terrain else 0.22
    nt.links.new(bump_w.outputs["Value"], bump.inputs["Strength"])
    if t_bump_img is not None:
        bump_mix = nt.nodes.new("ShaderNodeMix")
        bump_mix.data_type = "FLOAT"
        nt.links.new(a_spec.outputs["Alpha"], bump_mix.inputs["Factor"])
        nt.links.new(det_h_mix.outputs[0], bump_mix.inputs[2])
        # Mezclar altura 2D 8K/4K + micro-ruido 3D fino
        bump_hi = nt.nodes.new("ShaderNodeMix")
        bump_hi.data_type = "FLOAT"
        bump_hi.inputs["Factor"].default_value = 0.35
        nt.links.new(t_bump_img.outputs["Color"], bump_hi.inputs[2])
        nt.links.new(n_base.outputs["Fac"], bump_hi.inputs[3])
        nt.links.new(bump_hi.outputs[0], bump_mix.inputs[3])
        nt.links.new(bump_mix.outputs[0], bump.inputs["Height"])
    else:
        nt.links.new(det_h_mix.outputs[0], bump.inputs["Height"])

    nt.links.new(mul_n.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(rough_clamp.outputs["Result"], bsdf.inputs["Roughness"])
    if "Metallic" in bsdf.inputs:
        nt.links.new(sep_s.outputs["Green"], bsdf.inputs["Metallic"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def run_prep_local(work_dir: Path, terrain_res: int = 8192) -> None:
    import bpy

    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import catan_hero360_bake as cb

    t0 = time.time()
    if not ((work_dir / "terrain_albedo_hq.png").exists() and (work_dir / "terrain_bump_hq.png").exists()):
        generate_pasto_v05_locked_maps(work_dir, res=terrain_res)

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
    print(f"[PastoV05 PrepLocal] CORNER attrs listos en {time.time() - t0:.1f}s (tris={len(F):,}).", flush=True)

    plinth_p = cb.build_plinth_texture(work_dir, res=1024)

    def _extract_submesh(mask_f: np.ndarray):
        sub_f = F[mask_f]
        u_v, inv = np.unique(sub_f.ravel(), return_inverse=True)
        return V[u_v], inv.reshape(-1, 3)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"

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
        me.materials.append(_build_v05_bake_material(mat_name, work_dir, is_terrain=is_terrain))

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
            print(f"[PastoV05 PrepLocal] {obj_name} ({len(F_sub):,} Δ) Smart89+ConcavePack en {time.time() - t_uv:.1f}s.", flush=True)
        else:
            print(f"[PastoV05 PrepLocal] {obj_name} ({len(F_sub):,} Δ) Planar XY UV listo.", flush=True)
        return obj

    _create_atlas_obj("Catan_Pasto_Terrain", face_slot == SEM_TERRAIN, "Bake_Terrain", is_terrain=True, uv_mode="planar")
    _create_atlas_obj("Catan_Pasto_Structures", face_slot >= SEM_STONE, "Bake_Structures", is_terrain=False, uv_mode="smart")
    _create_atlas_obj("Catan_Pasto_Flock", (face_slot == SEM_SHEEP_WOOL) | (face_slot == SEM_SHEEP_FACE), "Bake_Flock", is_terrain=False, uv_mode="smart")

    blend_out = work_dir / "pasto_v05_gpu_bake.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out), compress=True)
    print(f"[PastoV05 PrepLocal Done] {blend_out} ({blend_out.stat().st_size / (1024*1024):.1f} MB) en {time.time() - t0:.1f}s.", flush=True)


def _bake_single_heavy(sc, obj, alb_res: int, orm_res: int, alb_path: Path, orm_path: Path, nrm_path: Path, bake_samples: int, nrm_samples: int, free_terrain_imgs: bool = False) -> None:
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
    sc.render.bake.margin = 4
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
        print(f"  [HeavyBake] {out_path.name} ({res}x{res}, {bake_type}, {samples}s) en {time.time() - t_b:.1f}s", flush=True)

    nt.links.new(mul_n, emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out_node.inputs["Surface"])
    _bake_img(f"BakedAlbedo_{obj.name}", alb_res, "sRGB", "EMIT", bake_samples, alb_path)

    nt.links.new(comb_orm.outputs["Color"], emit.inputs["Color"])
    _bake_img(f"BakedORM_{obj.name}", min(orm_res, alb_res), "Non-Color", "EMIT", bake_samples, orm_path)

    col_attr = obj.data.color_attributes.get("Col")
    if col_attr is not None:
        obj.data.color_attributes.remove(col_attr)
    if free_terrain_imgs:
        for im_old in list(bpy.data.images):
            if "terrain_albedo" in im_old.name:
                bpy.data.images.remove(im_old)
    gc.collect()

    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    _bake_img(f"BakedNormal_{obj.name}", alb_res, "Non-Color", "NORMAL", nrm_samples, nrm_path)

    for attr in list(obj.data.color_attributes):
        obj.data.color_attributes.remove(attr)
    if free_terrain_imgs:
        for im_old in list(bpy.data.images):
            if "terrain_" in im_old.name:
                bpy.data.images.remove(im_old)
    gc.collect()


def run_gpu_bake_only(
    work_dir: Path,
    device_pref: str = "gpu",
    alb_res: int = 8192,
    orm_res: int = 4096,
    bake_samples: int = 16,
    nrm_samples: int = 8,
    render_res: int = 2048,
    render_samples: int = 96,
) -> None:
    import bpy
    import mathutils

    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import campo_pbr_bake as cpb
    import macro_bake_helpers as mbh

    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=str(work_dir / "pasto_v05_gpu_bake.blend"))
    mbh.relink_blend_images([work_dir])

    sc = bpy.context.scene
    dev_used = mbh.configure_cycles_device(sc, device_pref=device_pref)
    if device_pref == "gpu" and not dev_used.startswith("GPU"):
        raise RuntimeError(f"Se exigió GPU OPTIX/CUDA/HIP pero se detectó {dev_used}")

    # Autoadaptación segura si el runtime tiene poca RAM (<18 GB)
    eff_alb = int(alb_res)
    eff_orm = int(orm_res)
    try:
        mem_info = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
        for ln in mem_info.splitlines():
            if ln.startswith("MemTotal:"):
                ram_gb = int(ln.split()[1]) / (1024.0 * 1024.0)
                if ram_gb < 22.0 and eff_alb > 4096:
                    print(f"  [HeavyBake] RAM={ram_gb:.1f} GB (<22 GB): adaptando {eff_alb}px -> 4096px para evitar OOM.", flush=True)
                    eff_alb = 4096
                    eff_orm = min(eff_orm, 2048)
                break
    except Exception:
        pass

    plinth_obj = bpy.data.objects.get("Catan_Pasto_Plinth")
    if plinth_obj is not None:
        plinth_obj.hide_render = True

    atlas_specs = [
        ("Catan_Pasto_Terrain", "terrain", "Catan_Pasto_Terrain_PBR", 0.96, eff_alb, eff_orm, True),
        ("Catan_Pasto_Structures", "structures", "Catan_Pasto_Structures_PBR", 0.92, eff_alb, eff_orm, False),
        ("Catan_Pasto_Flock", "flock", "Catan_Pasto_Flock_PBR", 0.88, min(eff_alb, 4096), min(eff_orm, 2048), False),
    ]
    for obj_name, prefix, _, _, a_res, o_res, free_t in atlas_specs:
        obj = bpy.data.objects[obj_name]
        _bake_single_heavy(
            sc, obj, a_res, o_res,
            work_dir / f"baked_{prefix}_albedo.png",
            work_dir / f"baked_{prefix}_orm.png",
            work_dir / f"baked_{prefix}_normal.png",
            bake_samples=bake_samples,
            nrm_samples=nrm_samples,
            free_terrain_imgs=free_t,
        )

    if plinth_obj is not None:
        plinth_obj.hide_render = False
    for obj_name, prefix, mat_name, nrm_s, _, _, _ in atlas_specs:
        cpb._setup_atlas_pbr_material(bpy.data.objects[obj_name], work_dir, f"baked_{prefix}_", mat_name, pack_images=False, nrm_strength=nrm_s)

    gc.collect()
    cpb._build_lighting_and_cameras(sc, res_px=render_res)
    sc.cycles.samples = int(render_samples)
    sc.cycles.use_denoising = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.resolution_x = int(render_res)
    sc.render.resolution_y = int(render_res)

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
        ("pbr_fence_shed_closeup.png", 62.0, (-6.5, -33.5, 31.8), (-9.0, -12.0, 28.2)),
        ("pbr_sheep_closeup.png", 72.0, (-34.0, -14.0, 35.5), (-22.0, 6.0, 27.8)),
        ("pbr_wall_cliff_closeup.png", 56.0, (44.0, -18.0, 44.5), (22.0, 15.0, 31.5)),
        ("pbr_wagon_closeup.png", 50.0, (12.5, -15.5, 34.5), (2.0, -1.0, 29.4)),
        ("pbr_trees_closeup.png", 58.0, (-56.0, -6.0, 41.0), (-36.0, 17.5, 31.5)),
    ]:
        cam_data.lens = lens_mm
        cam_obj.location = cloc
        cam_obj.rotation_euler = (mathutils.Vector(ctgt) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        sc.render.filepath = str(work_dir / fname)
        bpy.ops.render.render(write_still=True)

    print(f"[PastoV05 HeavyBake Done] {eff_alb}px + 12 renders {render_res}px@{render_samples}s en {time.time() - t0:.1f}s.", flush=True)


def run_finalize_local(work_dir: Path, glb_name: str = "tile_pbr_v05.glb") -> None:
    import bpy

    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import campo_pbr_bake as cpb

    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=str(work_dir / "pasto_v05_gpu_bake.blend"))
    bpy.ops.object.select_all(action="DESELECT")

    atlas_specs = [
        ("Catan_Pasto_Terrain", "terrain", "Catan_Pasto_Terrain_PBR", 0.96),
        ("Catan_Pasto_Structures", "structures", "Catan_Pasto_Structures_PBR", 0.92),
        ("Catan_Pasto_Flock", "flock", "Catan_Pasto_Flock_PBR", 0.88),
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
    print(f"[PastoV05 FinalizeLocal Done] {summary}", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description="Horneado Heavy-Compute PBR 8K/4K Pasto v05")
    p.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    p.add_argument("--stage", choices=["gen-hq", "prep-local", "gpu-bake-only", "finalize-local"], required=True)
    p.add_argument("--device", default="gpu")
    p.add_argument("--terrain-res", type=int, default=8192)
    p.add_argument("--alb-res", type=int, default=8192)
    p.add_argument("--orm-res", type=int, default=4096)
    p.add_argument("--bake-samples", type=int, default=16)
    p.add_argument("--nrm-samples", type=int, default=8)
    p.add_argument("--render-res", type=int, default=2048)
    p.add_argument("--render-samples", type=int, default=96)
    p.add_argument("--glb-name", default="tile_pbr_v05.glb")
    args = p.parse_args(argv)

    wd = Path(args.work_dir).resolve()
    if args.stage == "gen-hq":
        generate_pasto_v05_locked_maps(wd, res=args.terrain_res)
    elif args.stage == "prep-local":
        run_prep_local(wd, terrain_res=args.terrain_res)
    elif args.stage == "gpu-bake-only":
        run_gpu_bake_only(
            wd,
            device_pref=args.device,
            alb_res=args.alb_res,
            orm_res=args.orm_res,
            bake_samples=args.bake_samples,
            nrm_samples=args.nrm_samples,
            render_res=args.render_res,
            render_samples=args.render_samples,
        )
    else:
        run_finalize_local(wd, glb_name=args.glb_name)


if __name__ == "__main__":
    main()
