"""
Horneado Multi-Atlas PBR 3x4K + Shaders Procedurales 3D para Catán Montaña v08 (`Zero-Idle GPU`):
  Preserva al 100% la geometría estanca v07-shrubs8k (`6,149,730 Δ`, watertight, χ=2, 0.20mm FDM),
  transfiere normales personalizadas exactas antes de dividir en 3 atlas 4K equilibrados (~2.05M Δ c/u):
    - `Catan_Montana_Summits` (Z >= 37.70 mm): cumbres, aristas, circos glaciares y nieve alpina
    - `Catan_Montana_Cliffs`  (30.02 <= Z < 37.70 mm): escarpes medios, cañón y bloques de talud
    - `Catan_Montana_Valley`  (Z < 30.02 mm): valle fluvial, pradera, 1,650 arbustos y 1,100 guijarros
    - `Catan_Montana_Plinth`  (zócalo hexagonal 1K Gunmetal)
  y evalúa en Cycles GPU OPTIX por téxel 3D: estratos tectónicos Wave + fractura mineral Voronoi
  (granito), moteado Voronoi foliar (arbustos/musgo), facetas cristalinas de ventisca (nieve) y AO 3D.
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = REPO_ROOT / "Tableros-Catan" / "losetas" / "montana" / "work_v08"
DEFAULT_SRC_DIR = REPO_ROOT / "Tableros-Catan" / "losetas" / "montana" / "work"

Z_VALLEY_MAX = 30.02
Z_CLIFFS_MAX = 37.70


def _build_montana_lighting(sc) -> None:
    import bpy
    import mathutils

    for obj in list(sc.collection.objects):
        if obj.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(obj, do_unlink=True)

    world = bpy.data.worlds.new("MontanaPBR_World")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background") or nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.48, 0.54, 0.62, 1.0)
    bg.inputs["Strength"].default_value = 0.72

    lights = [
        ("KeySun", "SUN", 2.85, (1.0, 0.96, 0.90), math.radians(16.0), (130.0, -110.0, 210.0)),
        ("FillSky", "SUN", 1.10, (0.76, 0.86, 1.00), math.radians(42.0), (-150.0, 95.0, 150.0)),
        ("RimBack", "SUN", 0.95, (1.00, 0.90, 0.78), math.radians(28.0), (10.0, 180.0, 120.0)),
    ]
    for name, ltype, en, col, ang, loc in lights:
        ld = bpy.data.lights.new(name, type=ltype)
        ld.energy = en
        ld.color = col
        ld.angle = ang
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (mathutils.Vector((0.0, 0.0, 38.0)) - mathutils.Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(lo)


def _setup_atlas_pbr_material(
    obj,
    out_dir: Path,
    prefix: str,
    mat_name: str,
    pack_images: bool = False,
    nrm_strength: float = 0.95,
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


def _build_montana_bake_material(mat_name: str, im_alb_src, im_hp_src):
    import bpy

    m = bpy.data.materials.new(mat_name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    # UV_Src lee baked_albedo.png (8K) + macro_hp_height_8k.png (8K) de v07
    uv_src = nt.nodes.new("ShaderNodeUVMap")
    uv_src.uv_map = "UV_Src"

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = im_alb_src
    t_alb.extension = "EXTEND"
    nt.links.new(uv_src.outputs["UV"], t_alb.inputs["Vector"])

    t_hp = nt.nodes.new("ShaderNodeTexImage")
    t_hp.image = im_hp_src
    t_hp.extension = "EXTEND"
    nt.links.new(uv_src.outputs["UV"], t_hp.inputs["Vector"])

    # Geometría 3D en espacio objeto/mundo (continua entre los 3 objetos!)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_pos = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep_pos.inputs["Vector"])
    sep_nrm = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_nrm.inputs["Vector"])

    def _m(op: str, a, b=None):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        if hasattr(a, "node"):
            nt.links.new(a, n.inputs[0])
        else:
            n.inputs[0].default_value = float(a)
        if b is not None:
            if hasattr(b, "node"):
                nt.links.new(b, n.inputs[1])
            else:
                n.inputs[1].default_value = float(b)
        return n.outputs["Value"]

    def _mr(val_sock, fmin: float, fmax: float, tmin: float, tmax: float, clamp: bool = True):
        r = nt.nodes.new("ShaderNodeMapRange")
        r.clamp = clamp
        r.inputs["From Min"].default_value = fmin
        r.inputs["From Max"].default_value = fmax
        r.inputs["To Min"].default_value = tmin
        r.inputs["To Max"].default_value = tmax
        nt.links.new(val_sock, r.inputs["Value"])
        return r.outputs["Result"]

    # Detección semántica por téxel 4K: snow_w, veg_w, rock_w
    sep_rgb = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(t_alb.outputs["Color"], sep_rgb.inputs["Color"])
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(t_alb.outputs["Color"], bw.inputs["Color"])

    mx_rb = _m("MAXIMUM", sep_rgb.outputs["Red"], sep_rgb.outputs["Blue"])
    mx_rgb = _m("MAXIMUM", sep_rgb.outputs["Green"], mx_rb)
    mn_rb = _m("MINIMUM", sep_rgb.outputs["Red"], sep_rgb.outputs["Blue"])
    mn_rgb = _m("MINIMUM", sep_rgb.outputs["Green"], mn_rb)
    chroma = _m("SUBTRACT", mx_rgb, mn_rgb)

    snow_lum = _mr(bw.outputs["Val"], 0.46, 0.64, 0.0, 1.0)
    snow_sat = _mr(chroma, 0.05, 0.16, 1.0, 0.0)
    snow_slope = _mr(sep_nrm.outputs["Z"], 0.44, 0.68, 0.0, 1.0)
    snow_z = _mr(sep_pos.outputs["Z"], 31.0, 38.0, 0.0, 1.0)
    snow_w = _m("MULTIPLY", _m("MULTIPLY", snow_lum, snow_sat), _m("MULTIPLY", snow_slope, snow_z))

    g_dom = _m("SUBTRACT", sep_rgb.outputs["Green"], _m("MULTIPLY", mx_rb, 0.96))
    veg_col = _mr(g_dom, 0.005, 0.050, 0.0, 1.0)
    veg_z = _mr(sep_pos.outputs["Z"], 41.0, 33.5, 0.0, 1.0)
    veg_w = _m("MULTIPLY", veg_col, _m("MULTIPLY", veg_z, _m("SUBTRACT", 1.0, snow_w)))

    rock_w = _m("SUBTRACT", 1.0, _m("MAXIMUM", snow_w, veg_w))

    # --- 1. Granito / Escarpes / Taludes: estratos Wave + fractura Voronoi + mica Noise ---
    map_strata = nt.nodes.new("ShaderNodeMapping")
    map_strata.inputs["Scale"].default_value = (1.15, 1.15, 2.35)
    nt.links.new(geom.outputs["Position"], map_strata.inputs["Vector"])

    wave_rock = nt.nodes.new("ShaderNodeTexWave")
    wave_rock.wave_type = "BANDS"
    wave_rock.bands_direction = "Z"
    wave_rock.inputs["Scale"].default_value = 7.2
    wave_rock.inputs["Distortion"].default_value = 6.2
    wave_rock.inputs["Detail"].default_value = 7.0
    nt.links.new(map_strata.outputs["Vector"], wave_rock.inputs["Vector"])

    vor_rock = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_rock.inputs["Scale"].default_value = 15.0
    vor_rock.inputs["Randomness"].default_value = 0.85
    nt.links.new(geom.outputs["Position"], vor_rock.inputs["Vector"])

    n_rock = nt.nodes.new("ShaderNodeTexNoise")
    n_rock.inputs["Scale"].default_value = 24.0
    n_rock.inputs["Detail"].default_value = 11.0
    n_rock.inputs["Roughness"].default_value = 0.72
    nt.links.new(geom.outputs["Position"], n_rock.inputs["Vector"])

    mix_r1 = nt.nodes.new("ShaderNodeMix")
    mix_r1.data_type = "FLOAT"
    mix_r1.inputs["Factor"].default_value = 0.45
    nt.links.new(wave_rock.outputs["Factor"], mix_r1.inputs[2])
    nt.links.new(vor_rock.outputs["Distance"], mix_r1.inputs[3])

    mix_rock = nt.nodes.new("ShaderNodeMix")
    mix_rock.data_type = "FLOAT"
    mix_rock.inputs["Factor"].default_value = 0.40
    nt.links.new(mix_r1.outputs[0], mix_rock.inputs[2])
    nt.links.new(n_rock.outputs["Fac"], mix_rock.inputs[3])

    # --- 2. Nieve alpina: dunas de ventisca Wave + cristalillos Voronoi ---
    wave_snow = nt.nodes.new("ShaderNodeTexWave")
    wave_snow.wave_type = "BANDS"
    wave_snow.bands_direction = "DIAGONAL"
    wave_snow.inputs["Scale"].default_value = 9.0
    wave_snow.inputs["Distortion"].default_value = 4.2
    wave_snow.inputs["Detail"].default_value = 5.0
    nt.links.new(geom.outputs["Position"], wave_snow.inputs["Vector"])

    vor_snow = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_snow.inputs["Scale"].default_value = 26.0
    vor_snow.inputs["Randomness"].default_value = 0.90
    nt.links.new(geom.outputs["Position"], vor_snow.inputs["Vector"])

    mix_snow = nt.nodes.new("ShaderNodeMix")
    mix_snow.data_type = "FLOAT"
    mix_snow.inputs["Factor"].default_value = 0.35
    nt.links.new(wave_snow.outputs["Factor"], mix_snow.inputs[2])
    nt.links.new(vor_snow.outputs["Distance"], mix_snow.inputs[3])

    # --- 3. Botánica valle/arbustos/musgo: células Voronoi de hojas + Noise ---
    vor_veg = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_veg.inputs["Scale"].default_value = 18.0
    vor_veg.inputs["Randomness"].default_value = 0.88
    nt.links.new(geom.outputs["Position"], vor_veg.inputs["Vector"])

    n_veg = nt.nodes.new("ShaderNodeTexNoise")
    n_veg.inputs["Scale"].default_value = 12.0
    n_veg.inputs["Detail"].default_value = 9.0
    n_veg.inputs["Roughness"].default_value = 0.65
    nt.links.new(geom.outputs["Position"], n_veg.inputs["Vector"])

    mix_veg = nt.nodes.new("ShaderNodeMix")
    mix_veg.data_type = "FLOAT"
    mix_veg.inputs["Factor"].default_value = 0.45
    nt.links.new(vor_veg.outputs["Distance"], mix_veg.inputs[2])
    nt.links.new(n_veg.outputs["Fac"], mix_veg.inputs[3])

    # Combinar altura/detalle ponderada por clase
    det_scalar = _m(
        "ADD",
        _m("ADD", _m("MULTIPLY", rock_w, mix_rock.outputs[0]), _m("MULTIPLY", snow_w, mix_snow.outputs[0])),
        _m("MULTIPLY", veg_w, mix_veg.outputs[0]),
    )

    # Ganancia de contraste albedo: conservadora en nieve [0.93..1.07] y viva en roca/musgo [0.76..1.22]
    gain_rock_veg = _mr(det_scalar, 0.16, 0.84, 0.76, 1.22)
    gain_snow = _mr(mix_snow.outputs[0], 0.16, 0.84, 0.93, 1.07)
    alb_gain = nt.nodes.new("ShaderNodeMix")
    alb_gain.data_type = "FLOAT"
    nt.links.new(snow_w, alb_gain.inputs["Factor"])
    nt.links.new(gain_rock_veg, alb_gain.inputs[2])
    nt.links.new(gain_snow, alb_gain.inputs[3])

    # Cycles raytraced Ambient Occlusion inter-objetos
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 12
    ao.only_local = False
    ao.inputs["Distance"].default_value = 3.2
    ao_ramp = _mr(ao.outputs["AO"], 0.15, 1.0, 0.74, 1.04)

    mul_ao = nt.nodes.new("ShaderNodeMix")
    mul_ao.data_type = "RGBA"
    mul_ao.blend_type = "MULTIPLY"
    mul_ao.inputs["Factor"].default_value = 1.0
    nt.links.new(t_alb.outputs["Color"], mul_ao.inputs[6])
    nt.links.new(ao_ramp, mul_ao.inputs[7])

    mul_det = nt.nodes.new("ShaderNodeMix")
    mul_det.data_type = "RGBA"
    mul_det.blend_type = "MULTIPLY"
    mul_det.inputs["Factor"].default_value = 1.0
    nt.links.new(mul_ao.outputs[2], mul_det.inputs[6])
    nt.links.new(alb_gain.outputs[0], mul_det.inputs[7])

    # Roughness físico por clase + modulación micro
    r_base = _m(
        "ADD",
        _m("ADD", _m("MULTIPLY", rock_w, 0.68), _m("MULTIPLY", snow_w, 0.42)),
        _m("MULTIPLY", veg_w, 0.80),
    )
    r_var = _mr(det_scalar, 0.15, 0.85, -0.14, 0.14)
    r_clamp = nt.nodes.new("ShaderNodeClamp")
    r_clamp.inputs["Min"].default_value = 0.24
    r_clamp.inputs["Max"].default_value = 0.96
    nt.links.new(_m("ADD", r_base, r_var), r_clamp.inputs["Value"])

    # Bump combinado: macro_hp_height_8k + detalle procedural 3D
    hp_bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(t_hp.outputs["Color"], hp_bw.inputs["Color"])
    bump_h = _m("ADD", _m("MULTIPLY", hp_bw.outputs["Val"], 0.55), _m("MULTIPLY", det_scalar, 0.45))

    bump_str = _m(
        "ADD",
        _m("ADD", _m("MULTIPLY", rock_w, 0.44), _m("MULTIPLY", snow_w, 0.20)),
        _m("MULTIPLY", veg_w, 0.36),
    )
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.18
    nt.links.new(bump_str, bump.inputs["Strength"])
    nt.links.new(bump_h, bump.inputs["Height"])

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.name = "BakeEmit"
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(mul_det.outputs[2], emit.inputs["Color"])

    comb_orm = nt.nodes.new("ShaderNodeCombineColor")
    comb_orm.name = "CombineORM"
    nt.links.new(ao.outputs["AO"], comb_orm.inputs["Red"])
    nt.links.new(r_clamp.outputs["Result"], comb_orm.inputs["Green"])
    comb_orm.inputs["Blue"].default_value = 0.0

    nt.links.new(mul_det.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(r_clamp.outputs["Result"], bsdf.inputs["Roughness"])
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = 0.0
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return m


def _unwrap_via_welded_proxy(sc, o_s, vs_sub: np.ndarray, fs_sub: np.ndarray, dec_ratio: float = 0.018) -> float:
    import bpy
    import mathutils
    from mathutils.bvhtree import BVHTree

    me_s = o_s.data
    proxy_me = me_s.copy()
    proxy_me.materials.clear()
    proxy_obj = bpy.data.objects.new(f"{o_s.name}_Proxy", proxy_me)
    sc.collection.objects.link(proxy_obj)

    bpy.ops.object.select_all(action="DESELECT")
    proxy_obj.select_set(True)
    bpy.context.view_layer.objects.active = proxy_obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=0.0002)
    bpy.ops.object.mode_set(mode="OBJECT")

    mod = proxy_obj.modifiers.new("Dec", "DECIMATE")
    mod.ratio = float(dec_ratio)
    bpy.ops.object.modifier_apply(modifier="Dec")

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.select_mode(type="FACE")
    bpy.ops.uv.smart_project(angle_limit=math.radians(89.0), island_margin=0.0, area_weight=1.0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(shape_method="CONCAVE", margin_method="FRACTION", margin=0.0005, rotate=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    pme = proxy_obj.data
    p_n_v = len(pme.vertices)
    p_n_p = len(pme.polygons)
    p_n_l = len(pme.loops)
    assert p_n_l == 3 * p_n_p

    p_co = np.empty(p_n_v * 3, dtype=np.float64)
    pme.vertices.foreach_get("co", p_co)
    PV = p_co.reshape(p_n_v, 3)

    p_lv = np.empty(p_n_l, dtype=np.int32)
    pme.loops.foreach_get("vertex_index", p_lv)
    PF = p_lv.reshape(p_n_p, 3)

    p_uv_flat = np.empty(p_n_l * 2, dtype=np.float64)
    pme.uv_layers["UVMap"].data.foreach_get("uv", p_uv_flat)
    PUV = p_uv_flat.reshape(p_n_p, 3, 2)

    bvh = BVHTree.FromPolygons(PV.tolist(), PF.tolist(), all_triangles=True)
    centroids = vs_sub[fs_sub].mean(axis=1)
    hit_idx = np.empty(len(fs_sub), dtype=np.int32)
    for fi, c in enumerate(centroids):
        _, _, idx, _ = bvh.find_nearest(mathutils.Vector((float(c[0]), float(c[1]), float(c[2]))))
        hit_idx[fi] = int(idx)

    PA = PV[PF[hit_idx, 0]]
    PB = PV[PF[hit_idx, 1]]
    PC = PV[PF[hit_idx, 2]]
    v0 = PB - PA
    v1 = PC - PA
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    denom = np.maximum(d00 * d11 - d01 * d01, 1e-16)

    UVA = PUV[hit_idx, 0]
    UVB = PUV[hit_idx, 1]
    UVC = PUV[hit_idx, 2]

    dst_uv = np.empty((len(fs_sub), 3, 2), dtype=np.float32)
    for ci in range(3):
        P = vs_sub[fs_sub[:, ci]]
        v2 = P - PA
        d20 = np.einsum("ij,ij->i", v2, v0)
        d21 = np.einsum("ij,ij->i", v2, v1)
        wb = np.clip((d11 * d20 - d01 * d21) / denom, 0.0, 1.0)
        wc = np.clip((d00 * d21 - d01 * d20) / denom, 0.0, 1.0)
        wa = np.clip(1.0 - wb - wc, 0.0, 1.0)
        wsum = np.maximum(wa + wb + wc, 1e-8)
        wa, wb, wc = wa / wsum, wb / wsum, wc / wsum
        dst_uv[:, ci, :] = np.clip(
            wa[:, None] * UVA + wb[:, None] * UVB + wc[:, None] * UVC,
            0.001, 0.999,
        ).astype(np.float32)

    me_s.uv_layers["UVMap"].data.foreach_set("uv", dst_uv.ravel())
    me_s.update()

    bpy.data.objects.remove(proxy_obj, do_unlink=True)
    bpy.data.meshes.remove(proxy_me)

    uv_t = dst_uv.astype(np.float64)
    area = 0.5 * np.abs((uv_t[:, 1, 0] - uv_t[:, 0, 0]) * (uv_t[:, 2, 1] - uv_t[:, 0, 1]) - (uv_t[:, 2, 0] - uv_t[:, 0, 0]) * (uv_t[:, 1, 1] - uv_t[:, 0, 1])).sum()
    return float(area * 100.0)


def run_prep_local(work_dir: Path, src_dir: Path) -> None:
    import bpy

    work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    src_glb = src_dir / "tile_viewer.glb"
    src_alb = src_dir / "baked_albedo.png"
    src_hp = src_dir / "macro_hp_height_8k.png"
    src_pl = work_dir / "plinth_albedo_1k.png"
    if not src_pl.exists():
        src_pl = src_dir / "plinth_albedo_1k.png"

    print(f"[Montana v08 PrepLocal] Importando geometría exacta v07 desde {src_glb}...", flush=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src_glb))
    src_obj = bpy.data.objects["Catan_Hero360"]
    me_src = src_obj.data
    me_src.polygons.foreach_set("use_smooth", [True] * len(me_src.polygons))
    me_src.update()

    n_v = len(me_src.vertices)
    n_p = len(me_src.polygons)
    n_l = len(me_src.loops)
    assert n_l == 3 * n_p, f"Se esperaba malla triangular, n_l={n_l}, 3*n_p={3*n_p}"

    co = np.empty(n_v * 3, dtype=np.float64)
    me_src.vertices.foreach_get("co", co)
    V = co.reshape(n_v, 3)

    lv = np.empty(n_l, dtype=np.int32)
    me_src.loops.foreach_get("vertex_index", lv)
    F = lv.reshape(n_p, 3)

    pm = np.empty(n_p, dtype=np.int32)
    me_src.polygons.foreach_get("material_index", pm)

    fc = np.empty(n_p * 3, dtype=np.float32)
    me_src.polygons.foreach_get("center", fc)
    FC = fc.reshape(n_p, 3)

    cn = np.empty(n_l * 3, dtype=np.float32)
    me_src.corner_normals.foreach_get("vector", cn)
    CN = cn.reshape(n_p, 3, 3)

    uv_src_flat = np.empty(n_l * 2, dtype=np.float32)
    me_src.uv_layers.active.data.foreach_get("uv", uv_src_flat)
    UV_SRC = uv_src_flat.reshape(n_p, 3, 2)

    z = FC[:, 2]
    ter = pm >= 1
    masks = {
        "Plinth": pm == 0,
        "Valley": ter & (z < Z_VALLEY_MAX),
        "Cliffs": ter & (z >= Z_VALLEY_MAX) & (z < Z_CLIFFS_MAX),
        "Summits": ter & (z >= Z_CLIFFS_MAX),
    }
    print({k: int(v.sum()) for k, v in masks.items()}, flush=True)

    # Limpiar escena y cargar imágenes fuente 8K UNA sola vez
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"

    im_alb_src = bpy.data.images.load(str(src_alb), check_existing=True)
    im_alb_src.colorspace_settings.name = "sRGB"
    im_hp_src = bpy.data.images.load(str(src_hp), check_existing=True)
    im_hp_src.colorspace_settings.name = "Non-Color"

    def _extract_sub(mask_f: np.ndarray):
        sub_f = F[mask_f]
        u_v, inv = np.unique(sub_f.ravel(), return_inverse=True)
        return V[u_v], inv.reshape(-1, 3), CN[mask_f].reshape(-1, 3), UV_SRC[mask_f].reshape(-1, 2)

    # Objeto 0: Plinth
    Vp, Fp, _, UVp = _extract_sub(masks["Plinth"])
    me_pl = bpy.data.meshes.new("Catan_Montana_Plinth_Mesh")
    me_pl.from_pydata(Vp.tolist(), [], Fp.tolist())
    uv_pl = me_pl.uv_layers.new(name="UVMap")
    uv_pl.active = True
    uv_pl.active_render = True
    uv_pl.data.foreach_set("uv", UVp.ravel())
    me_pl.update()

    m_pl = bpy.data.materials.new("Plinth_Gunmetal")
    m_pl.use_nodes = True
    nt_p = m_pl.node_tree
    bsdf_p = next(n for n in nt_p.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf_p.inputs["Roughness"].default_value = 0.44
    if "Metallic" in bsdf_p.inputs:
        bsdf_p.inputs["Metallic"].default_value = 0.22
    t_pl = nt_p.nodes.new("ShaderNodeTexImage")
    im_pl = bpy.data.images.load(str(src_pl), check_existing=False)
    im_pl.colorspace_settings.name = "sRGB"
    im_pl.pack()
    t_pl.image = im_pl
    nt_p.links.new(t_pl.outputs["Color"], bsdf_p.inputs["Base Color"])
    me_pl.materials.append(m_pl)
    sc.collection.objects.link(bpy.data.objects.new("Catan_Montana_Plinth", me_pl))

    # Objetos 1..3: Summits, Cliffs, Valley
    for key in ("Summits", "Cliffs", "Valley"):
        t_sub = time.time()
        Vs, Fs, CNs, UVs = _extract_sub(masks[key])
        obj_name = f"Catan_Montana_{key}"
        me_s = bpy.data.meshes.new(f"{obj_name}_Mesh")
        me_s.from_pydata(Vs.tolist(), [], Fs.tolist())
        me_s.polygons.foreach_set("use_smooth", [True] * len(Fs))
        me_s.normals_split_custom_set(CNs.tolist())

        uv_old = me_s.uv_layers.new(name="UV_Src")
        uv_old.data.foreach_set("uv", UVs.ravel())
        uv_new = me_s.uv_layers.new(name="UVMap")
        uv_new.active = True
        uv_new.active_render = True
        me_s.update()

        o_s = bpy.data.objects.new(obj_name, me_s)
        sc.collection.objects.link(o_s)
        me_s.materials.append(_build_montana_bake_material(f"Bake_{key}", im_alb_src, im_hp_src))

        dec_r = 0.030 if key == "Valley" else 0.018
        uv_pct = _unwrap_via_welded_proxy(sc, o_s, Vs, Fs, dec_ratio=dec_r)
        print(f"[Montana PrepLocal] {obj_name}: {len(Fs):,} Δ, UV_fill={uv_pct:.1f}% ({time.time() - t_sub:.1f}s)", flush=True)

    blend_out = work_dir / "montana_gpu_bake.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out), compress=True)
    print(f"[Montana PrepLocal Done] {blend_out} ({blend_out.stat().st_size / (1024*1024):.1f} MB) en {time.time() - t0:.1f}s.", flush=True)


def run_gpu_bake_only(work_dir: Path, device_pref: str = "gpu", alb_res: int = 4096, orm_res: int = 2048) -> None:
    import bpy
    import mathutils

    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import macro_bake_helpers as mbh

    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=str(work_dir / "montana_gpu_bake.blend"))
    mbh.relink_blend_images([work_dir, work_dir.parent / "work"])

    sc = bpy.context.scene
    dev_used = mbh.configure_cycles_device(sc, device_pref=device_pref)
    if device_pref == "gpu" and not dev_used.startswith("GPU"):
        raise RuntimeError(f"Se exigió GPU OPTIX/CUDA pero se detectó {dev_used}")

    plinth_obj = bpy.data.objects.get("Catan_Montana_Plinth")
    if plinth_obj is not None:
        plinth_obj.hide_render = True

    atlas_specs = [
        ("Catan_Montana_Summits", "baked_summits_", "Catan_Montana_Summits_PBR", 0.96),
        ("Catan_Montana_Cliffs", "baked_cliffs_", "Catan_Montana_Cliffs_PBR", 0.98),
        ("Catan_Montana_Valley", "baked_valley_", "Catan_Montana_Valley_PBR", 0.92),
    ]

    for obj_name, prefix, _, _ in atlas_specs:
        obj = bpy.data.objects[obj_name]
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        nt = obj.data.materials[0].node_tree
        out_node = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        emit = nt.nodes["BakeEmit"]
        comb_orm = nt.nodes["CombineORM"]
        alb_src_sock = emit.inputs["Color"].links[0].from_socket

        tb = nt.nodes.new("ShaderNodeTexImage")
        nt.nodes.active = tb
        sc.render.bake.margin = 3
        sc.render.bake.use_clear = True

        def _bake(bname: str, res: int, cs: str, btype: str, spp: int, out_p: Path):
            t_b = time.time()
            im = bpy.data.images.new(bname, width=res, height=res, alpha=False)
            im.colorspace_settings.name = cs
            tb.image = im
            sc.cycles.samples = spp
            sc.cycles.use_denoising = False
            if btype == "NORMAL":
                bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT")
            else:
                bpy.ops.object.bake(type=btype)
            im.filepath_raw = str(out_p)
            im.file_format = "PNG"
            im.save()
            bpy.data.images.remove(im)
            gc.collect()
            print(f"  [GpuBake] {out_p.name} ({res}x{res}, {btype}) en {time.time() - t_b:.1f}s", flush=True)

        nt.links.new(alb_src_sock, emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out_node.inputs["Surface"])
        _bake(f"BakAlb_{obj_name}", alb_res, "sRGB", "EMIT", 6, work_dir / f"{prefix}albedo.png")

        nt.links.new(comb_orm.outputs["Color"], emit.inputs["Color"])
        _bake(f"BakORM_{obj_name}", orm_res, "Non-Color", "EMIT", 6, work_dir / f"{prefix}orm.png")

        nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
        _bake(f"BakNrm_{obj_name}", alb_res, "Non-Color", "NORMAL", 2, work_dir / f"{prefix}normal.png")

    # Liberar 8K fuente antes de los renders PBR
    for im in list(bpy.data.images):
        if "baked_albedo" in im.name or "macro_hp_height" in im.name:
            bpy.data.images.remove(im)
    gc.collect()

    if plinth_obj is not None:
        plinth_obj.hide_render = False
    for obj_name, prefix, mat_name, nrm_s in atlas_specs:
        _setup_atlas_pbr_material(bpy.data.objects[obj_name], work_dir, prefix, mat_name, pack_images=False, nrm_strength=nrm_s)

    _build_montana_lighting(sc)
    sc.cycles.samples = 32
    sc.cycles.use_denoising = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.resolution_x = 1024
    sc.render.resolution_y = 1024

    cam_data = bpy.data.cameras.new("PBRCam")
    cam_data.type = "PERSP"
    cam_data.sensor_width = 36.0
    cam_data.lens = 18.0 / math.tan(math.radians(15.68 * 0.5))
    cam_obj = bpy.data.objects.new("PBRCam", cam_data)
    sc.collection.objects.link(cam_obj)
    sc.camera = cam_obj

    pbr_dir = work_dir / "pbr_views"
    pbr_dir.mkdir(parents=True, exist_ok=True)
    r_horiz, cam_z = 399.87, 365.78
    target = mathutils.Vector((0.0, 0.0, 38.0))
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
    cam_obj.location = (22.0, -48.0, 56.0)
    cam_obj.rotation_euler = (mathutils.Vector((-4.0, -14.0, 28.5)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = str(work_dir / "pbr_valley_closeup.png")
    bpy.ops.render.render(write_still=True)

    cam_data.lens = 60.0
    cam_obj.location = (-36.0, -40.0, 74.0)
    cam_obj.rotation_euler = (mathutils.Vector((2.0, 4.0, 48.0)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = str(work_dir / "pbr_peaks_closeup.png")
    bpy.ops.render.render(write_still=True)

    print(f"[Montana GpuBakeOnly Done] 3x4K Maps + 9 Renders en {time.time() - t0:.1f}s.", flush=True)


def run_finalize_local(work_dir: Path, glb_name: str = "tile_pbr_v08.glb") -> None:
    import bpy

    t0 = time.time()
    try:
        sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
        import campo_pbr_bake as cpb
        cpb._assemble_pbr_mosaic(work_dir)
    except Exception:
        pass

    bpy.ops.wm.open_mainfile(filepath=str(work_dir / "montana_gpu_bake.blend"))
    bpy.ops.object.select_all(action="DESELECT")

    for obj_name, prefix, mat_name, nrm_s in [
        ("Catan_Montana_Summits", "baked_summits_", "Catan_Montana_Summits_PBR", 0.96),
        ("Catan_Montana_Cliffs", "baked_cliffs_", "Catan_Montana_Cliffs_PBR", 0.98),
        ("Catan_Montana_Valley", "baked_valley_", "Catan_Montana_Valley_PBR", 0.92),
    ]:
        o = bpy.data.objects[obj_name]
        if "UV_Src" in o.data.uv_layers:
            o.data.uv_layers.remove(o.data.uv_layers["UV_Src"])
        _setup_atlas_pbr_material(o, work_dir, prefix, mat_name, pack_images=True, nrm_strength=nrm_s)
        o.select_set(True)

    pl_obj = bpy.data.objects.get("Catan_Montana_Plinth")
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
    print(f"[Montana FinalizeLocal Done] {glb_out} ({glb_out.stat().st_size / (1024*1024):.2f} MB) en {time.time() - t0:.1f}s.", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description="Horneado PBR Multi-Atlas Montaña (Zero-Idle GPU)")
    p.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    p.add_argument("--src-dir", default=str(DEFAULT_SRC_DIR))
    p.add_argument("--stage", choices=["prep-local", "gpu-bake-only", "finalize-local"], required=True)
    p.add_argument("--device", default="gpu")
    p.add_argument("--alb-res", type=int, default=4096)
    p.add_argument("--orm-res", type=int, default=2048)
    p.add_argument("--glb-name", default="tile_pbr_v08.glb")
    args = p.parse_args(argv)

    work_dir = Path(args.work_dir).resolve()
    src_dir = Path(args.src_dir).resolve()
    if args.stage == "prep-local":
        run_prep_local(work_dir, src_dir)
    elif args.stage == "gpu-bake-only":
        run_gpu_bake_only(work_dir, device_pref=args.device, alb_res=args.alb_res, orm_res=args.orm_res)
    else:
        run_finalize_local(work_dir, glb_name=args.glb_name)


if __name__ == "__main__":
    main()
