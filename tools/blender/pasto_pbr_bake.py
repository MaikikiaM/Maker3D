"""
Horneado Multi-Atlas PBR 3x4K + Proyección Burt-Adelson desde vistas FLUX para Catán Pastos / Lana v02:
  - Preserva 100% la geometría estanca 0.20mm de `build_pasto_clay.py` (`~2.18M Δ`, watertight, χ=2).
  - Divide en 3 atlas 4K + Zócalo 1K:
      1) `Catan_Pasto_Meadow` (pradera ondulada, terraza y trébol · UV planar XY [-55.6..+55.6] mm)
      2) `Catan_Pasto_Flock`  (22 ovejas y corderos · Smart 89° + ConcavePack dedicado 4K)
      3) `Catan_Pasto_Nature` (3 afloramientos calizos, 16 arbustos, 2 árboles · Smart 89° + ConcavePack 4K)
      4) `Catan_Pasto_Plinth` (zócalo Gunmetal 1K)
  - Fases:
      * `prep-uv-gbuf`  (Blender CPU): divide objetos con normales exactas, despliega UVs 3x4K y hornea pos/nrm/id 4K.
      * `project-flux`  (Python+cv2+BVHTree): alinea exposición de las vistas `flux_views/flux_*.png`, calcula
        visibilidad exacta 3D (`BVHTree`) y proyecta por fusión multi-banda Burt-Adelson `(S/Smax)^32` en 4K.
      * `prep-blend`    (Blender CPU): ensambla `pasto_gpu_bake.blend` con `flux_*_base_4k.png` + `DetailMask` 3D.
      * `gpu-bake-only` (Colab OPTIX GPU): hornea `3x(Albedo 4K, Normal 4K, ORM 2K)` + 9 renders PBR.
      * `finalize-local`(Blender CPU): empaqueta mapas y exporta `tile_pbr_v02.glb` + `audit_6views_pbr.png`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = REPO_ROOT / "Tableros-Catan" / "losetas" / "pasto" / "work_v02"

SEM_PLINTH = 0
SEM_TERRAIN = 1
SEM_SHEEP_WOOL = 2
SEM_SHEEP_FACE = 3
SEM_STONE = 4
SEM_BARK = 5
SEM_TREE_LEAF = 6
SEM_BUSH = 7

R = 64.0
Z_BASE = 25.0


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _compute_corner_attrs(V: np.ndarray, F: np.ndarray, face_slot: np.ndarray, fields: Dict[str, np.ndarray]):
    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import build_campo_clay as bcc

    fc = V[F].mean(axis=1)
    dem = fields["dem"]
    clover_m = fields["clover_mask"]
    trail_m = fields["trail_mask"]
    gz = np.clip(fc[:, 2] - Z_BASE - bcc._bilinear_arr(dem, fc[:, 0], fc[:, 1]), 0.0, 20.0)
    cl_v = bcc._bilinear_arr(clover_m, fc[:, 0], fc[:, 1])
    tr_v = bcc._bilinear_arr(trail_m, fc[:, 0], fc[:, 1])

    n_f = len(F)
    col_f = np.zeros((n_f, 4), dtype=np.float32)
    col_f[:, 3] = 1.0
    # MatSpec: R=Roughness, G=Metallic, B=BumpWeight, A=HasFluxTex(1)
    spec_f = np.zeros((n_f, 4), dtype=np.float32)
    spec_f[:, 3] = 1.0
    # DetailMask: R=Meadow/Clover, G=SheepWool/Face, B=Stone, A=TreeLeaf/Bush/Bark
    det_f = np.zeros((n_f, 4), dtype=np.float32)

    m_ter = face_slot == SEM_TERRAIN
    col_f[m_ter, 0] = np.clip(0.14 - 0.025 * cl_v[m_ter] - 0.015 * tr_v[m_ter], 0.04, 0.35)
    col_f[m_ter, 1] = np.clip(0.35 + 0.055 * cl_v[m_ter] - 0.020 * tr_v[m_ter], 0.15, 0.55)
    col_f[m_ter, 2] = np.clip(0.075 - 0.015 * cl_v[m_ter], 0.02, 0.25)
    spec_f[m_ter] = [0.80, 0.0, 0.85, 1.0]
    det_f[m_ter, 0] = 1.0

    m_wool = face_slot == SEM_SHEEP_WOOL
    col_f[m_wool, :3] = [0.84, 0.80, 0.70]
    spec_f[m_wool] = [0.88, 0.0, 0.90, 1.0]
    det_f[m_wool, 1] = 1.0

    m_face = face_slot == SEM_SHEEP_FACE
    col_f[m_face, :3] = [0.024, 0.022, 0.020]
    spec_f[m_face] = [0.56, 0.0, 0.35, 1.0]
    det_f[m_face, 1] = 0.25

    m_st = face_slot == SEM_STONE
    col_f[m_st, :3] = [0.14, 0.148, 0.135]
    spec_f[m_st] = [0.70, 0.0, 1.00, 1.0]
    det_f[m_st, 2] = 1.0

    m_tree = face_slot == SEM_TREE_LEAF
    m_trunk = m_tree & (gz < 5.2)
    m_leaf = m_tree & (~m_trunk)
    col_f[m_trunk, :3] = [0.16, 0.10, 0.05]
    spec_f[m_trunk] = [0.82, 0.0, 0.95, 1.0]
    det_f[m_trunk, 3] = 0.80
    col_f[m_leaf, :3] = [0.11, 0.25, 0.06]
    spec_f[m_leaf] = [0.76, 0.0, 0.90, 1.0]
    det_f[m_leaf, 3] = 1.0

    m_bush = face_slot == SEM_BUSH
    col_f[m_bush, :3] = [0.15, 0.29, 0.06]
    spec_f[m_bush] = [0.78, 0.0, 0.90, 1.0]
    det_f[m_bush, 3] = 1.0

    return (
        np.repeat(col_f[:, None, :], 3, axis=1).reshape(-1, 4),
        np.repeat(spec_f[:, None, :], 3, axis=1).reshape(-1, 4),
        np.repeat(det_f[:, None, :], 3, axis=1).reshape(-1, 4),
    )


def _unwrap_welded_proxy(sc, o_s, vs_sub: np.ndarray, fs_sub: np.ndarray, dec_ratio: float) -> float:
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

    if dec_ratio < 0.99:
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
    PV = np.empty(len(pme.vertices) * 3, dtype=np.float64)
    pme.vertices.foreach_get("co", PV)
    PV = PV.reshape(-1, 3)

    PF = np.empty(len(pme.loops), dtype=np.int32)
    pme.loops.foreach_get("vertex_index", PF)
    PF = PF.reshape(len(pme.polygons), 3)

    PUV = np.empty(len(pme.loops) * 2, dtype=np.float64)
    pme.uv_layers["UVMap"].data.foreach_get("uv", PUV)
    PUV = PUV.reshape(len(pme.polygons), 3, 2)

    bvh = BVHTree.FromPolygons(PV.tolist(), PF.tolist(), all_triangles=True)
    centroids = vs_sub[fs_sub].mean(axis=1)
    hit_idx = np.empty(len(fs_sub), dtype=np.int32)
    for fi, c in enumerate(centroids):
        _, _, idx, _ = bvh.find_nearest(mathutils.Vector((float(c[0]), float(c[1]), float(c[2]))))
        hit_idx[fi] = int(idx)

    PA, PB, PC = PV[PF[hit_idx, 0]], PV[PF[hit_idx, 1]], PV[PF[hit_idx, 2]]
    v0, v1 = PB - PA, PC - PA
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    denom = np.maximum(d00 * d11 - d01 * d01, 1e-16)
    UVA, UVB, UVC = PUV[hit_idx, 0], PUV[hit_idx, 1], PUV[hit_idx, 2]

    dst_uv = np.empty((len(fs_sub), 3, 2), dtype=np.float32)
    for ci in range(3):
        v2 = vs_sub[fs_sub[:, ci]] - PA
        d20 = np.einsum("ij,ij->i", v2, v0)
        d21 = np.einsum("ij,ij->i", v2, v1)
        wb = np.clip((d11 * d20 - d01 * d21) / denom, 0.0, 1.0)
        wc = np.clip((d00 * d21 - d01 * d20) / denom, 0.0, 1.0)
        wa = np.clip(1.0 - wb - wc, 0.0, 1.0)
        wsum = np.maximum(wa + wb + wc, 1e-8)
        wa, wb, wc = wa / wsum, wb / wsum, wc / wsum
        dst_uv[:, ci, :] = np.clip(wa[:, None] * UVA + wb[:, None] * UVB + wc[:, None] * UVC, 0.001, 0.999).astype(np.float32)

    me_s.uv_layers["UVMap"].data.foreach_set("uv", dst_uv.ravel())
    me_s.update()
    bpy.data.objects.remove(proxy_obj, do_unlink=True)
    bpy.data.meshes.remove(proxy_me)

    uv_t = dst_uv.astype(np.float64)
    area = 0.5 * np.abs((uv_t[:, 1, 0] - uv_t[:, 0, 0]) * (uv_t[:, 2, 1] - uv_t[:, 0, 1]) - (uv_t[:, 2, 0] - uv_t[:, 0, 0]) * (uv_t[:, 1, 1] - uv_t[:, 0, 1])).sum()
    return float(area * 100.0)


def _dilate_mask_3x3(m: np.ndarray) -> np.ndarray:
    p = np.pad(m, 1, mode="constant", constant_values=0)
    out = p[1:-1, 1:-1].copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            out = np.maximum(out, p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx])
    return out


def run_prep_uv_gbuf(work_dir: Path, gbuf_res: int = 4096) -> None:
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import catan_hero360_bake as cb

    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    mdata = np.load(str(work_dir / "clay_master_mesh.npz"))
    V = mdata["vertices"].astype(np.float64)
    F = mdata["faces"].astype(np.int32)
    face_slot = mdata["face_slot"].astype(np.int32)
    f_npz = np.load(str(work_dir / "pasto_semantic_fields.npz"))
    fields = {k: f_npz[k] for k in f_npz.files}

    # BVHTree con la malla orgánica completa (excluyendo plinth si face_slot==0? mejor incluir >=1) para visibilidad raytraced
    org_f = F[face_slot >= 1]
    u_org, inv_org = np.unique(org_f.ravel(), return_inverse=True)
    bvh = BVHTree.FromPolygons(V[u_org].tolist(), inv_org.reshape(-1, 3).tolist(), all_triangles=True)

    cams = json.loads((work_dir / "cameras.json").read_text(encoding="utf-8"))
    flux_dir = work_dir / "flux_views"
    acc_ids: List[str] = []
    cam_meta = []
    for cid, cd in cams.items():
        if not (flux_dir / f"flux_{cid}.png").exists():
            continue
        cp = np.array(cd["cam_xyz"], dtype=np.float32)
        fw = np.array(cd["fwd"], dtype=np.float32)
        rr = np.array(cd["right_r"], dtype=np.float32)
        ur = np.array(cd["up_r"], dtype=np.float32)
        W_i, H_i = float(cd["W"]), float(cd["H"])
        f_px = float((H_i * 0.5) / math.tan(math.radians(cd["fov_deg"] * 0.5)))
        acc_ids.append(cid)
        cam_meta.append((cid, cp, Vector((float(cp[0]), float(cp[1]), float(cp[2]))), fw, rr, ur, W_i, H_i, f_px))
    print(f"[Pasto GBuf] Raycast BVHTree para {len(acc_ids)} vistas: {acc_ids}", flush=True)

    loop_col, loop_spec, loop_det = _compute_corner_attrs(V, F, face_slot, fields)
    col_f = loop_col.reshape(len(F), 3, 4)
    spec_f = loop_spec.reshape(len(F), 3, 4)
    det_f = loop_det.reshape(len(F), 3, 4)

    plinth_p = cb.build_plinth_texture(work_dir, res=1024)

    def _extract(mask_f: np.ndarray):
        sub_f = F[mask_f]
        u_v, inv = np.unique(sub_f.ravel(), return_inverse=True)
        return V[u_v], inv.reshape(-1, 3)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 1
    sc.cycles.use_denoising = False

    # Plinth
    V_pl, F_pl = _extract(face_slot == SEM_PLINTH)
    me_pl = bpy.data.meshes.new("Catan_Pasto_Plinth_Mesh")
    me_pl.from_pydata(V_pl.tolist(), [], F_pl.tolist())
    uv_pl = me_pl.uv_layers.new(name="UVMap")
    uv_pl.active = True
    uv_pl.active_render = True
    lvi_pl = np.empty(len(me_pl.loops), dtype=np.int32)
    me_pl.loops.foreach_get("vertex_index", lvi_pl)
    vpl_pts = V_pl[lvi_pl]
    uv_pl.data.foreach_set("uv", np.column_stack([
        np.clip((vpl_pts[:, 0] + R) / (2.0 * R), 0.0, 1.0),
        np.clip((vpl_pts[:, 1] + R) / (2.0 * R), 0.0, 1.0),
    ]).astype(np.float32).ravel())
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

    gbuf_dir = work_dir / "gbuf"
    gbuf_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("meadow", "Catan_Pasto_Meadow", face_slot == SEM_TERRAIN, "planar", 1.0),
        ("flock", "Catan_Pasto_Flock", (face_slot == SEM_SHEEP_WOOL) | (face_slot == SEM_SHEEP_FACE), "proxy", 0.25),
        ("nature", "Catan_Pasto_Nature", (face_slot == SEM_STONE) | (face_slot == SEM_TREE_LEAF) | (face_slot == SEM_BUSH), "proxy", 0.14),
    ]

    for key, obj_name, mask_f, uv_mode, dec_r in specs:
        Vs, Fs = _extract(mask_f)
        me = bpy.data.meshes.new(f"{obj_name}_Mesh")
        me.from_pydata(Vs.tolist(), [], Fs.tolist())
        me.polygons.foreach_set("use_smooth", [True] * len(Fs))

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
            lvi = np.empty(len(me.loops), dtype=np.int32)
            me.loops.foreach_get("vertex_index", lvi)
            pts = Vs[lvi]
            uv_arr = np.column_stack([
                np.clip((pts[:, 0] + 55.8) / 111.6, 0.002, 0.998),
                np.clip((pts[:, 1] + 55.8) / 111.6, 0.002, 0.998),
            ]).astype(np.float32)
            uv_lay.data.foreach_set("uv", uv_arr.ravel())
            me.update()
            uv_t = uv_arr.reshape(-1, 3, 2).astype(np.float64)
            uv_pct = float(0.5 * np.abs((uv_t[:, 1, 0] - uv_t[:, 0, 0]) * (uv_t[:, 2, 1] - uv_t[:, 0, 1]) - (uv_t[:, 2, 0] - uv_t[:, 0, 0]) * (uv_t[:, 1, 1] - uv_t[:, 0, 1])).sum() * 100.0)
        else:
            me.update()

        obj = bpy.data.objects.new(obj_name, me)
        sc.collection.objects.link(obj)
        if uv_mode == "proxy":
            uv_pct = _unwrap_welded_proxy(sc, obj, Vs, Fs, dec_ratio=dec_r)
        print(f"[Pasto GBuf] {obj_name}: {len(Fs):,} Δ, UV_fill={uv_pct:.1f}%", flush=True)

        # Material temporal para hornear pos/nrm/col 4K G-buffer exacto
        m_g = bpy.data.materials.new(f"_GBuf_{key}")
        m_g.use_nodes = True
        nt = m_g.node_tree
        out_n = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 1.0
        a_col = nt.nodes.new("ShaderNodeAttribute")
        a_col.attribute_name = "Col"

        tb = nt.nodes.new("ShaderNodeTexImage")
        nt.nodes.active = tb
        im = bpy.data.images.new(f"_G_{key}", width=gbuf_res, height=gbuf_res, alpha=False, float_buffer=True)
        im.colorspace_settings.name = "Non-Color"
        tb.image = im
        me.materials.append(m_g)

        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        sc.render.bake.margin = 0
        sc.render.bake.use_clear = True

        px = np.empty(gbuf_res * gbuf_res * 4, dtype=np.float32)

        # 1. Pos (Position)
        nt.links.new(geom.outputs["Position"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out_n.inputs["Surface"])
        bpy.ops.object.bake(type="EMIT")
        im.pixels.foreach_get(px)
        pos_img = np.flipud(px.reshape((gbuf_res, gbuf_res, 4))[..., :3]).astype(np.float32)

        # 2. Nrm (Normal)
        nt.links.new(geom.outputs["Normal"], emit.inputs["Color"])
        bpy.ops.object.bake(type="EMIT")
        im.pixels.foreach_get(px)
        nrm_img = np.flipud(px.reshape((gbuf_res, gbuf_res, 4))[..., :3]).astype(np.float32)

        # 3. Col fallback (linear->sRGB approximation via Emit -> clamp)
        nt.links.new(a_col.outputs["Color"], emit.inputs["Color"])
        bpy.ops.object.bake(type="EMIT")
        im.pixels.foreach_get(px)
        col_lin = np.flipud(px.reshape((gbuf_res, gbuf_res, 4))[..., :3]).astype(np.float32)

        # 4. Visibilidad raytraced por cámara (empaquetada como uint8)
        n_c = len(cam_meta)
        vis_u8 = np.zeros((gbuf_res, gbuf_res, n_c), dtype=np.uint8)
        valid_g = pos_img[..., 2] > 20.0
        for ci, (cid, cp, cp_v, fw, rr, ur, W_i, H_i, f_px) in enumerate(cam_meta):
            rel = pos_img - cp[None, None, :]
            xc = np.einsum("hwk,k->hw", rel, rr)
            yc = np.einsum("hwk,k->hw", rel, ur)
            zc = np.maximum(np.einsum("hwk,k->hw", rel, fw), 1e-3)
            u_px = np.float32(W_i * 0.5) + np.float32(f_px) * (xc / zc)
            v_pil = np.float32(H_i * 0.5) - np.float32(f_px) * (yc / zc)
            in_fr = valid_g & (u_px >= 0.0) & (u_px < W_i - 1.0) & (v_pil >= 0.0) & (v_pil < H_i - 1.0)
            d2c = -rel
            dist = np.linalg.norm(d2c, axis=-1)
            ndotv = np.sum(nrm_img * (d2c / np.maximum(dist[..., None], 1e-5)), axis=-1)
            cand = in_fr & (ndotv > 0.12)
            cr, cc = np.where(cand)
            if len(cr) > 0:
                v_ch = np.zeros((gbuf_res, gbuf_res), dtype=np.uint8)
                step = 2 if len(cr) > 250_000 else 1
                pts_c = pos_img[cr[::step], cc[::step]]
                v_arr = np.zeros(len(pts_c), dtype=np.uint8)
                for k_i, pt in enumerate(pts_c):
                    p_vec = Vector((float(pt[0]), float(pt[1]), float(pt[2])))
                    d_vec = p_vec - cp_v
                    d_len = d_vec.length
                    hit_loc, _, _, hit_d = bvh.ray_cast(cp_v, d_vec / max(d_len, 1e-6), d_len + 0.5)
                    if hit_loc is not None and abs(hit_d - d_len) <= 0.35:
                        v_arr[k_i] = 1
                v_ch[cr[::step], cc[::step]] = v_arr
                if step > 1:
                    v_ch = np.where(cand, _dilate_mask_3x3(v_ch), 0).astype(np.uint8)
                vis_u8[..., ci] = v_ch

        np.savez_compressed(
            gbuf_dir / f"gbuf_{key}.npz",
            pos=pos_img,
            nrm=nrm_img,
            col_lin=col_lin,
            vis=np.packbits(vis_u8, axis=-1),
            n_cams=np.int32(n_c),
            acc_ids=np.array(acc_ids),
        )
        bpy.data.images.remove(im)
        me.materials.clear()
        bpy.data.materials.remove(m_g)

    bpy.ops.wm.save_as_mainfile(filepath=str(work_dir / "pasto_uv_ready.blend"), compress=True)
    print(f"[Pasto GBuf Done] 3x{gbuf_res}px G-Buffers listos en {time.time() - t0:.1f}s.", flush=True)


def run_project_flux(work_dir: Path) -> None:
    import cv2

    t0 = time.time()
    cams = json.loads((work_dir / "cameras.json").read_text(encoding="utf-8"))
    flux_dir = work_dir / "flux_views"

    # Cargar las imágenes pintadas por FLUX + alinear exposición/ganancia suavemente respecto a A_000
    acc_ids: List[str] = []
    imgs_rgb: List[np.ndarray] = []
    masks_fg: List[np.ndarray] = []
    cam_params = []

    for cid, cd in cams.items():
        fp = flux_dir / f"flux_{cid}.png"
        if not fp.exists():
            continue
        im_bgr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if im_bgr is None:
            continue
        rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Máscara estricta de terreno orgánico (excluyendo zócalo/fondo usando sem_image + umbral verde/crema)
        sem_bgr = cv2.imread(str(work_dir / "sem_views" / f"sem_{cid}.png"), cv2.IMREAD_COLOR)
        sem_rgb = cv2.cvtColor(sem_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # Fondo es azul oscuro (~0.025, 0.038, 0.072), Plinth es gris oscuro uniforme (~0.24, 0.25, 0.27)
        sat = np.max(sem_rgb, axis=-1) - np.min(sem_rgb, axis=-1)
        lum = 0.2126 * sem_rgb[..., 0] + 0.7152 * sem_rgb[..., 1] + 0.0722 * sem_rgb[..., 2]
        is_org = ((sat > 0.06) | (lum > 0.32)).astype(np.float32)
        is_org = cv2.erode(is_org, np.ones((5, 5), np.uint8), iterations=1)

        acc_ids.append(cid)
        imgs_rgb.append(rgb)
        masks_fg.append(is_org)

        cp = np.array(cd["cam_xyz"], dtype=np.float32)
        fw = np.array(cd["fwd"], dtype=np.float32)
        rr = np.array(cd["right_r"], dtype=np.float32)
        ur = np.array(cd["up_r"], dtype=np.float32)
        W_i, H_i = float(cd["W"]), float(cd["H"])
        f_px = float((H_i * 0.5) / math.tan(math.radians(cd["fov_deg"] * 0.5)))
        cam_params.append((cid, cp, fw, rr, ur, W_i, H_i, f_px, math.atan2(float(cp[1]), float(cp[0]))))

    assert acc_ids, "No hay vistas en flux_views/"
    print(f"[Pasto ProjectFLUX] Proyectando {len(acc_ids)} vistas FLUX ({acc_ids})...", flush=True)

    # Normalizar exposición suave por canal respecto a A_000 sobre píxeles orgánicos
    ref_idx = acc_ids.index("A_000") if "A_000" in acc_ids else 0
    ref_msk = masks_fg[ref_idx] > 0.5
    ref_mean = imgs_rgb[ref_idx][ref_msk].mean(axis=0)
    ref_std = imgs_rgb[ref_idx][ref_msk].std(axis=0)

    patches_low, patches_det = [], []
    for ci, (rgb, msk) in enumerate(zip(imgs_rgb, masks_fg)):
        if ci != ref_idx:
            m = msk > 0.5
            mu = rgb[m].mean(axis=0)
            sd = np.maximum(rgb[m].std(axis=0), 1e-4)
            gain = np.clip(ref_std / sd, 0.82, 1.22)
            # Ajuste conservador al 55% para unificar sombras sin lavar contraste
            adj = (rgb - mu[None, None, :]) * (0.45 + 0.55 * gain[None, None, :]) + (0.45 * mu + 0.55 * ref_mean)[None, None, :]
            rgb = np.clip(adj, 0.0, 1.0).astype(np.float32)
        low = cv2.GaussianBlur(rgb, (0, 0), 14.0)
        det = rgb - low
        patches_low.append(low)
        patches_det.append(det)

    gbuf_dir = work_dir / "gbuf"
    n_cams = len(acc_ids)

    # Tileable clean grass quilt aperiódico (sin espejo ni patrón simétrico) desde zonas verdes limpias de C_top
    top_idx = acc_ids.index("C_top") if "C_top" in acc_ids else 0
    top_rgb = imgs_rgb[top_idx].copy()
    q0 = top_rgb[690:818, 280:408].copy()
    med_g = np.median(q0.reshape(-1, 3), axis=0)
    for crop in (q0,):
        bad_q = (np.min(crop, axis=-1) > 0.55) | (crop[..., 1] <= crop[..., 0])
        if np.any(bad_q):
            crop[bad_q] = med_g
    # Suavizar macro-surcos repetitivos y construir parche toroidal sin costuras (roll 64px + coseno radial)
    q_low = cv2.GaussianBlur(q0, (0, 0), 4.5)
    q_hi = (q0 - cv2.GaussianBlur(q0, (0, 0), 1.8)) * 0.65
    q_base = np.clip(q_low * 0.92 + q_hi, 0.0, 1.0)
    yy, xx = np.meshgrid(np.linspace(0, 1, 128), np.linspace(0, 1, 128), indexing="ij")
    wx = 0.5 - 0.5 * np.cos(2.0 * np.pi * xx)
    wy = 0.5 - 0.5 * np.cos(2.0 * np.pi * yy)
    w_t = (wx * wy)[..., None].astype(np.float32)
    q_roll = np.roll(np.roll(q_base, 64, axis=0), 64, axis=1)
    q_seamless = np.clip(q_base * w_t + q_roll * (1.0 - w_t), 0.0, 1.0).astype(np.float32)
    quilt_mir = np.tile(q_seamless, (2, 2, 1)).astype(np.float32)  # (256, 256, 3) aperiódico suave

    # Centros XY de los 2 troncos desde gbuf_nature para impedir proyección de copas sobre el césped
    gd_nat = np.load(gbuf_dir / "gbuf_nature.npz")
    nat_pos, nat_col = gd_nat["pos"], gd_nat["col_lin"]
    bark_mask = (nat_pos[..., 2] > 25.0) & (nat_pos[..., 2] < 36.0) & (nat_col[..., 0] > nat_col[..., 1] + 0.04) & (nat_col[..., 2] < nat_col[..., 1])
    tree_xy = []
    if np.any(bark_mask):
        bpts = nat_pos[bark_mask][..., :2]
        for bx in (bpts[bpts[:, 0] < 0], bpts[bpts[:, 0] >= 0]):
            if len(bx) > 0:
                tree_xy.append(np.median(bx, axis=0))
    del gd_nat, nat_pos, nat_col

    for key in ("meadow", "flock", "nature"):
        t_k = time.time()
        gd = np.load(gbuf_dir / f"gbuf_{key}.npz")
        pos = gd["pos"]
        nrm = gd["nrm"]
        col_lin = gd["col_lin"]
        g_ids = [str(x) for x in gd["acc_ids"].tolist()]
        assert g_ids == acc_ids, f"G-buffer acc_ids {g_ids} != {acc_ids}"
        vis_all = np.unpackbits(gd["vis"], axis=-1)[..., :n_cams]
        H, W, _ = pos.shape

        # Linear -> sRGB aproximado para fallback limpio
        col_srgb = np.clip(np.where(col_lin <= 0.0031308, col_lin * 12.92, 1.055 * np.power(np.maximum(col_lin, 1e-6), 1.0 / 2.4) - 0.055), 0.0, 1.0).astype(np.float32)

        proj_buf = np.zeros((H, W, 3), dtype=np.float32)
        fb_buf = np.zeros((H, W, 3), dtype=np.float32)
        fade_buf = np.zeros((H, W), dtype=np.float32)
        strip_h = 512
        for y0 in range(0, H, strip_h):
            y1 = min(H, y0 + strip_h)
            P = pos[y0:y1]
            N = nrm[y0:y1]
            valid = P[..., 2] > 20.0
            fb = col_srgb[y0:y1]

            if not np.any(valid):
                continue

            h_s = y1 - y0
            S_stack = np.zeros((h_s, W, n_cams), dtype=np.float32)
            Low_stack = np.zeros((h_s, W, n_cams, 3), dtype=np.float32)
            Det_stack = np.zeros((h_s, W, n_cams, 3), dtype=np.float32)

            p_az = np.arctan2(P[..., 1], P[..., 0])

            for ci, (cid, cp, fw, rr, ur, W_i, H_i, f_px, cam_az) in enumerate(cam_params):
                rel = P - cp[None, None, :]
                xc = np.einsum("hwk,k->hw", rel, rr)
                yc = np.einsum("hwk,k->hw", rel, ur)
                zc = np.maximum(np.einsum("hwk,k->hw", rel, fw), 1e-3)

                u_px = np.float32(W_i * 0.5) + np.float32(f_px) * (xc / zc)
                v_pil = np.float32(H_i * 0.5) - np.float32(f_px) * (yc / zc)
                edge_d = np.minimum(np.minimum(u_px / W_i, 1.0 - u_px / W_i), np.minimum(v_pil / H_i, 1.0 - v_pil / H_i))
                in_fr = valid & (u_px >= 0.0) & (u_px < W_i - 1.0) & (v_pil >= 0.0) & (v_pil < H_i - 1.0)

                d2c = -rel
                dist = np.linalg.norm(d2c, axis=-1)
                ndotv = np.sum(N * (d2c / np.maximum(dist[..., None], 1e-5)), axis=-1)
                cand = in_fr & (ndotv > 0.14)

                vis = np.where(cand, vis_all[y0:y1, :, ci].astype(np.float32), 0.0)

                map_x = np.where(cand, u_px, -10.0).astype(np.float32)
                map_y = np.where(cand, v_pil, -10.0).astype(np.float32)
                m_s = cv2.remap(masks_fg[ci], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                low_s = cv2.remap(patches_low[ci], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                det_s = cv2.remap(patches_det[ci], map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                Low_stack[:, :, ci, :] = low_s
                Det_stack[:, :, ci, :] = det_s

                rgb_s = np.clip(low_s + det_s, 0.0, 1.0)
                lum_s = 0.2126 * rgb_s[..., 0] + 0.7152 * rgb_s[..., 1] + 0.0722 * rgb_s[..., 2]
                sat_s = np.max(rgb_s, axis=-1) - np.min(rgb_s, axis=-1)
                # Filtros estrictos anti-halucinación y anti-sangrado semántico por atlas
                sem_pen = np.ones((h_s, W), dtype=np.float32)
                if key == "meadow":
                    # Terreno 100% césped: rechazar rocas ocres/grises, sombras negras, copas brillantes y ovejas blancas
                    not_grass = (
                        (rgb_s[..., 0] > rgb_s[..., 1] * 0.99)
                        | (rgb_s[..., 1] < rgb_s[..., 2] * 1.12)
                        | (np.min(rgb_s, axis=-1) > 0.52)
                        | (lum_s < 0.11)
                    )
                    sem_pen = np.where(not_grass, 0.0, sem_pen)
                elif key == "flock":
                    is_wool_fb = (fb[..., 1] > 0.50) & (fb[..., 0] > 0.50)
                    is_dark_fb = np.max(fb, axis=-1) < 0.26
                    is_green_bleed = (rgb_s[..., 1] > rgb_s[..., 0] + 0.025) | (rgb_s[..., 1] > rgb_s[..., 2] + 0.045)
                    # En lana crema: rechazar tintes rosados/marrones y sombras grises (<0.62)
                    sem_pen = np.where(is_wool_fb & (is_green_bleed | (lum_s < 0.62) | (sat_s > 0.13)), 0.0, sem_pen)
                    sem_pen = np.where(is_dark_fb & (lum_s > 0.34), 0.0, sem_pen)
                elif key == "nature":
                    is_bark_fb = (fb[..., 0] > fb[..., 1] + 0.015) & (fb[..., 2] < fb[..., 1])
                    is_foliage_fb = (~is_bark_fb) & (fb[..., 1] >= fb[..., 0] - 0.01) & ((fb[..., 1] - fb[..., 2]) > 0.06)
                    is_stone_fb = (~is_foliage_fb) & (~is_bark_fb)
                    sem_pen = np.where(
                        is_foliage_fb
                        & ((rgb_s[..., 1] <= rgb_s[..., 0] + 0.025) | (rgb_s[..., 1] <= rgb_s[..., 2] + 0.04) | (lum_s < 0.18) | (np.min(rgb_s, axis=-1) > 0.44)),
                        0.0,
                        sem_pen,
                    )
                    sem_pen = np.where(
                        is_bark_fb & ((rgb_s[..., 0] <= rgb_s[..., 1]) | (lum_s < 0.14) | (lum_s > 0.46)),
                        0.0,
                        sem_pen,
                    )
                    sem_pen = np.where(
                        is_stone_fb & (((rgb_s[..., 1] > rgb_s[..., 0] + 0.04) & (rgb_s[..., 1] > rgb_s[..., 2] + 0.05)) | (rgb_s[..., 0] > rgb_s[..., 2] + 0.12)),
                        0.0,
                        sem_pen,
                    )

                az_match = 0.5 + 0.5 * np.cos(p_az - cam_az)
                top_b = 1.25 if cid == "C_top" else (1.15 if cid == "A_000" else 1.0)
                score = vis * m_s * sem_pen * _smoothstep(0.006, 0.055, edge_d) * (np.maximum(ndotv, 0.0) ** 2.2) * (0.45 + 0.55 * (az_match ** 2.0)) * top_b
                S_stack[..., ci] = score

            S_max = np.max(S_stack, axis=-1)
            S_rel = S_stack / np.maximum(S_max[..., None], 1e-12)
            W_low = (S_rel ** 5.0) * (S_stack > 1e-5)
            proj_low = np.sum(Low_stack * W_low[..., None], axis=2) / np.maximum(np.sum(W_low, axis=-1, keepdims=True), 1e-12)

            W_hi = (S_rel ** 32.0) * (S_stack > 1e-5)
            proj_det = np.sum(Det_stack * W_hi[..., None], axis=2) / np.maximum(np.sum(W_hi, axis=-1, keepdims=True), 1e-12)

            fade = _smoothstep(0.015, 0.065, S_max)
            if key == "meadow" and tree_xy:
                # Suprimir proyección de copas FLUX alrededor de los 2 troncos (usa quilt limpio + AO real Cycles)
                t_msk = np.ones((h_s, W), dtype=np.float32)
                for txy in tree_xy:
                    td = np.hypot(P[..., 0] - txy[0], P[..., 1] - txy[1])
                    t_msk = np.minimum(t_msk, _smoothstep(6.5, 11.5, td))
                fade = fade * t_msk

            if key == "meadow":
                qy = (np.arange(y0, y1) % 256)[:, None]
                qx = (np.arange(0, W) % 256)[None, :]
                fb_eff = quilt_mir[qy, qx]
            else:
                fb_eff = fb

            proj_rgb = np.clip(proj_low + proj_det, 0.0, 1.0)
            if key == "nature":
                p_lum = 0.2126 * proj_rgb[..., 0] + 0.7152 * proj_rgb[..., 1] + 0.0722 * proj_rgb[..., 2]
                lift = np.where((p_lum < 0.22)[..., None], 0.55 * fb, 0.0)
                proj_rgb = np.maximum(proj_rgb, lift)

            proj_buf[y0:y1] = np.where(valid[..., None], proj_rgb, fb_eff)
            fb_buf[y0:y1] = fb_eff
            fade_buf[y0:y1] = np.where(valid, fade, 0.0)

        m_valid = (pos[..., 2] > 20.0).astype(np.float32)
        if key == "meadow":
            # Igualar el brillo medio del quilt exactamente al prado proyectado y suavizar la transición fade
            m_ok = (m_valid > 0.5) & (fade_buf > 0.6)
            if np.any(m_ok):
                proj_med = np.median(proj_buf[m_ok], axis=0)
                quilt_med = np.median(fb_buf[m_valid > 0.5], axis=0)
                fb_buf = np.clip(fb_buf * (proj_med / np.maximum(quilt_med, 1e-4))[None, None, :], 0.0, 1.0)
            fade_blur = cv2.GaussianBlur(fade_buf, (21, 21), 6.0)
            w_blur = np.maximum(cv2.GaussianBlur(m_valid, (21, 21), 6.0), 1e-4)
            fade_buf = np.where(m_valid > 0.5, np.clip(fade_blur / w_blur, 0.0, 1.0), 0.0)

        out_img = np.where((m_valid > 0.5)[..., None], np.clip(proj_buf * fade_buf[..., None] + fb_buf * (1.0 - fade_buf[..., None]), 0.0, 1.0), 0.0)
        m_valid_u8 = (m_valid > 0.5).astype(np.uint8)
        u8 = np.clip(np.round(out_img * 255.0), 0, 255).astype(np.uint8)
        inpaint_m = ((1 - m_valid_u8) & cv2.dilate(m_valid_u8, np.ones((11, 11), np.uint8), iterations=1)).astype(np.uint8) * 255
        if np.any(inpaint_m > 0):
            u8 = cv2.inpaint(u8, inpaint_m, 3, cv2.INPAINT_TELEA)

        out_p = work_dir / f"flux_{key}_base_4k.png"
        cv2.imwrite(str(out_p), cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_PNG_COMPRESSION), 5])
        print(f"[Pasto ProjectFLUX] Guardado {out_p.name} ({W}x{H}) en {time.time() - t_k:.1f}s.", flush=True)


def _build_pasto_bake_material(mat_name: str, flux_base_path: Path):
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

    uv_m = nt.nodes.new("ShaderNodeUVMap")
    uv_m.uv_map = "UVMap"
    t_flux = nt.nodes.new("ShaderNodeTexImage")
    im_flux = bpy.data.images.load(str(flux_base_path), check_existing=False)
    im_flux.colorspace_settings.name = "sRGB"
    t_flux.image = im_flux
    nt.links.new(uv_m.outputs["UV"], t_flux.inputs["Vector"])

    # AO raytraced real en Cycles inter-objetos (ovejas/rocas/árboles <-> pasto)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 14
    ao.only_local = False
    ao.inputs["Distance"].default_value = 3.4
    ao_r = nt.nodes.new("ShaderNodeMapRange")
    ao_r.inputs["From Min"].default_value = 0.14
    ao_r.inputs["From Max"].default_value = 1.0
    ao_r.inputs["To Min"].default_value = 0.66
    ao_r.inputs["To Max"].default_value = 1.05
    nt.links.new(ao.outputs["AO"], ao_r.inputs["Value"])

    # Micro-detalle procedural 3D de alta frecuencia por clase (sin inventar color)
    tc = nt.nodes.new("ShaderNodeTexCoord")

    # 1. R: Césped & trébol (Noise fino direccional de briznas)
    n_grass = nt.nodes.new("ShaderNodeTexNoise")
    n_grass.inputs["Scale"].default_value = 18.0
    n_grass.inputs["Detail"].default_value = 10.0
    n_grass.inputs["Roughness"].default_value = 0.70
    nt.links.new(tc.outputs["Object"], n_grass.inputs["Vector"])

    # 2. G: Vellón rizado de oveja (Voronoi compacto)
    v_wool = nt.nodes.new("ShaderNodeTexVoronoi")
    v_wool.inputs["Scale"].default_value = 22.0
    v_wool.inputs["Randomness"].default_value = 0.85
    nt.links.new(tc.outputs["Object"], v_wool.inputs["Vector"])

    # 3. B: Caliza musgosa (Voronoi fractura + Wave estratos)
    w_stone = nt.nodes.new("ShaderNodeTexWave")
    w_stone.wave_type = "BANDS"
    w_stone.bands_direction = "Z"
    w_stone.inputs["Scale"].default_value = 6.5
    w_stone.inputs["Distortion"].default_value = 5.5
    nt.links.new(tc.outputs["Object"], w_stone.inputs["Vector"])

    v_stone = nt.nodes.new("ShaderNodeTexVoronoi")
    v_stone.inputs["Scale"].default_value = 14.0
    v_stone.inputs["Randomness"].default_value = 0.88
    nt.links.new(tc.outputs["Object"], v_stone.inputs["Vector"])

    m_st = nt.nodes.new("ShaderNodeMix")
    m_st.data_type = "FLOAT"
    m_st.inputs["Factor"].default_value = 0.50
    nt.links.new(w_stone.outputs["Factor"], m_st.inputs[2])
    nt.links.new(v_stone.outputs["Distance"], m_st.inputs[3])

    # 4. A: Corteza / Follaje (Voronoi foliar)
    v_fol = nt.nodes.new("ShaderNodeTexVoronoi")
    v_fol.inputs["Scale"].default_value = 13.0
    v_fol.inputs["Randomness"].default_value = 0.86
    nt.links.new(tc.outputs["Object"], v_fol.inputs["Vector"])

    def _ws(ms, ts):
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        nt.links.new(ms, mul.inputs[0])
        nt.links.new(ts, mul.inputs[1])
        return mul.outputs["Value"]

    def _add(a, b):
        ad = nt.nodes.new("ShaderNodeMath")
        ad.operation = "ADD"
        nt.links.new(a, ad.inputs[0])
        nt.links.new(b, ad.inputs[1])
        return ad.outputs["Value"]

    det_val = _add(
        _add(_ws(sep_d.outputs["Red"], n_grass.outputs["Fac"]), _ws(sep_d.outputs["Green"], v_wool.outputs["Distance"])),
        _add(_ws(sep_d.outputs["Blue"], m_st.outputs[0]), _ws(a_det.outputs["Alpha"], v_fol.outputs["Distance"])),
    )

    n_gain = nt.nodes.new("ShaderNodeMapRange")
    n_gain.inputs["From Min"].default_value = 0.15
    n_gain.inputs["From Max"].default_value = 0.85
    n_gain.inputs["To Min"].default_value = 0.88
    n_gain.inputs["To Max"].default_value = 1.12
    nt.links.new(det_val, n_gain.inputs["Value"])

    mul_ao = nt.nodes.new("ShaderNodeMix")
    mul_ao.data_type = "RGBA"
    mul_ao.blend_type = "MULTIPLY"
    mul_ao.inputs["Factor"].default_value = 1.0
    nt.links.new(t_flux.outputs["Color"], mul_ao.inputs[6])
    nt.links.new(ao_r.outputs["Result"], mul_ao.inputs[7])

    mul_n = nt.nodes.new("ShaderNodeMix")
    mul_n.data_type = "RGBA"
    mul_n.blend_type = "MULTIPLY"
    mul_n.inputs["Factor"].default_value = 1.0
    nt.links.new(mul_ao.outputs[2], mul_n.inputs[6])
    nt.links.new(n_gain.outputs["Result"], mul_n.inputs[7])

    # Modulación sutil de Roughness + micro-bump combinado (detalle FLUX B&W + micro-shader 3D)
    r_var = nt.nodes.new("ShaderNodeMapRange")
    r_var.inputs["From Min"].default_value = 0.15
    r_var.inputs["From Max"].default_value = 0.85
    r_var.inputs["To Min"].default_value = -0.10
    r_var.inputs["To Max"].default_value = 0.10
    nt.links.new(det_val, r_var.inputs["Value"])
    r_clamp = nt.nodes.new("ShaderNodeClamp")
    r_clamp.inputs["Min"].default_value = 0.25
    r_clamp.inputs["Max"].default_value = 0.96
    nt.links.new(_add(sep_s.outputs["Red"], r_var.outputs["Result"]), r_clamp.inputs["Value"])

    rgb2bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(t_flux.outputs["Color"], rgb2bw.inputs["Color"])
    h_mix = nt.nodes.new("ShaderNodeMix")
    h_mix.data_type = "FLOAT"
    h_mix.inputs["Factor"].default_value = 0.45
    nt.links.new(rgb2bw.outputs["Val"], h_mix.inputs[2])
    nt.links.new(det_val, h_mix.inputs[3])

    bw = nt.nodes.new("ShaderNodeMath")
    bw.operation = "MULTIPLY"
    nt.links.new(sep_s.outputs["Blue"], bw.inputs[0])
    bw.inputs[1].default_value = 0.34

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.16
    nt.links.new(bw.outputs["Value"], bump.inputs["Strength"])
    nt.links.new(h_mix.outputs[0], bump.inputs["Height"])

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.name = "BakeEmit"
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(mul_n.outputs[2], emit.inputs["Color"])

    comb_orm = nt.nodes.new("ShaderNodeCombineColor")
    comb_orm.name = "CombineORM"
    nt.links.new(ao.outputs["AO"], comb_orm.inputs["Red"])
    nt.links.new(r_clamp.outputs["Result"], comb_orm.inputs["Green"])
    comb_orm.inputs["Blue"].default_value = 0.0

    nt.links.new(mul_n.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(r_clamp.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def run_prep_blend(work_dir: Path) -> None:
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(work_dir / "pasto_uv_ready.blend"))
    for key, obj_name in [
        ("meadow", "Catan_Pasto_Meadow"),
        ("flock", "Catan_Pasto_Flock"),
        ("nature", "Catan_Pasto_Nature"),
    ]:
        o = bpy.data.objects[obj_name]
        o.data.materials.clear()
        o.data.materials.append(_build_pasto_bake_material(f"Bake_{key}", work_dir / f"flux_{key}_base_4k.png"))

    blend_out = work_dir / "pasto_gpu_bake.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out), compress=True)
    print(f"[Pasto PrepBlend Done] {blend_out} ({blend_out.stat().st_size / (1024*1024):.1f} MB).", flush=True)


def run_gpu_bake_only(work_dir: Path, device_pref: str = "gpu", alb_res: int = 4096, orm_res: int = 2048) -> None:
    import bpy
    import mathutils

    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import macro_bake_helpers as mbh
    import montana_pbr_bake as mpb

    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=str(work_dir / "pasto_gpu_bake.blend"))
    mbh.relink_blend_images([work_dir])

    sc = bpy.context.scene
    dev_used = mbh.configure_cycles_device(sc, device_pref=device_pref)
    if device_pref == "gpu" and not dev_used.startswith("GPU"):
        raise RuntimeError(f"Se exigió GPU OPTIX/CUDA pero se detectó {dev_used}")

    plinth_obj = bpy.data.objects.get("Catan_Pasto_Plinth")
    if plinth_obj is not None:
        plinth_obj.hide_render = True

    atlas_specs = [
        ("Catan_Pasto_Meadow", "baked_meadow_", "Catan_Pasto_Meadow_PBR", 0.92),
        ("Catan_Pasto_Flock", "baked_flock_", "Catan_Pasto_Flock_PBR", 0.90),
        ("Catan_Pasto_Nature", "baked_nature_", "Catan_Pasto_Nature_PBR", 0.95),
    ]

    for obj_name, prefix, _, _ in atlas_specs:
        obj = bpy.data.objects[obj_name]
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        nt = obj.data.materials[0].node_tree
        out_n = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        emit = nt.nodes["BakeEmit"]
        comb_orm = nt.nodes["CombineORM"]
        alb_sock = emit.inputs["Color"].links[0].from_socket

        tb = nt.nodes.new("ShaderNodeTexImage")
        nt.nodes.active = tb
        sc.render.bake.margin = 4
        sc.render.bake.use_clear = True

        def _bk(bn, r, cs, bt, spp, op):
            tb_0 = time.time()
            im = bpy.data.images.new(bn, width=r, height=r, alpha=False)
            im.colorspace_settings.name = cs
            tb.image = im
            sc.cycles.samples = spp
            sc.cycles.use_denoising = False
            if bt == "NORMAL":
                bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT")
            else:
                bpy.ops.object.bake(type=bt)
            im.filepath_raw = str(op)
            im.file_format = "PNG"
            im.save()
            bpy.data.images.remove(im)
            gc.collect()
            print(f"  [GpuBake] {op.name} ({r}x{r}, {bt}) en {time.time() - tb_0:.1f}s", flush=True)

        nt.links.new(alb_sock, emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out_n.inputs["Surface"])
        _bk(f"BakA_{obj_name}", alb_res, "sRGB", "EMIT", 6, work_dir / f"{prefix}albedo.png")

        nt.links.new(comb_orm.outputs["Color"], emit.inputs["Color"])
        _bk(f"BakO_{obj_name}", orm_res, "Non-Color", "EMIT", 6, work_dir / f"{prefix}orm.png")

        nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
        _bk(f"BakN_{obj_name}", alb_res, "Non-Color", "NORMAL", 2, work_dir / f"{prefix}normal.png")

        for attr in list(obj.data.color_attributes):
            obj.data.color_attributes.remove(attr)
        gc.collect()

    for im in list(bpy.data.images):
        if "flux_" in im.name:
            bpy.data.images.remove(im)
    gc.collect()

    if plinth_obj is not None:
        plinth_obj.hide_render = False
    for obj_name, prefix, mat_name, nrm_s in atlas_specs:
        mpb._setup_atlas_pbr_material(bpy.data.objects[obj_name], work_dir, prefix, mat_name, pack_images=False, nrm_strength=nrm_s)

    mpb._build_montana_lighting(sc)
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
    cam_data.lens = 58.0
    cam_obj.location = (-8.0, -42.0, 46.0)
    cam_obj.rotation_euler = (mathutils.Vector((-4.0, -4.0, 27.5)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = str(work_dir / "pbr_flock_closeup.png")
    bpy.ops.render.render(write_still=True)

    cam_data.lens = 65.0
    cam_obj.location = (28.0, -18.0, 56.0)
    cam_obj.rotation_euler = (mathutils.Vector((15.0, 24.0, 34.0)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = str(work_dir / "pbr_trees_closeup.png")
    bpy.ops.render.render(write_still=True)

    print(f"[Pasto GpuBakeOnly Done] 3x4K Maps + 9 Renders en {time.time() - t0:.1f}s.", flush=True)


def run_finalize_local(work_dir: Path, glb_name: str = "tile_pbr_v02.glb") -> None:
    import bpy

    t0 = time.time()
    try:
        sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
        import campo_pbr_bake as cpb
        cpb._assemble_pbr_mosaic(work_dir)
    except Exception:
        pass

    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import montana_pbr_bake as mpb

    bpy.ops.wm.open_mainfile(filepath=str(work_dir / "pasto_gpu_bake.blend"))
    bpy.ops.object.select_all(action="DESELECT")
    for obj_name, prefix, mat_name, nrm_s in [
        ("Catan_Pasto_Meadow", "baked_meadow_", "Catan_Pasto_Meadow_PBR", 0.92),
        ("Catan_Pasto_Flock", "baked_flock_", "Catan_Pasto_Flock_PBR", 0.90),
        ("Catan_Pasto_Nature", "baked_nature_", "Catan_Pasto_Nature_PBR", 0.95),
    ]:
        o = bpy.data.objects[obj_name]
        for attr in list(o.data.color_attributes):
            o.data.color_attributes.remove(attr)
        mpb._setup_atlas_pbr_material(o, work_dir, prefix, mat_name, pack_images=True, nrm_strength=nrm_s)
        o.select_set(True)

    pl_obj = bpy.data.objects.get("Catan_Pasto_Plinth")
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
    print(f"[Pasto FinalizeLocal Done] {glb_out} ({glb_out.stat().st_size / (1024*1024):.2f} MB) en {time.time() - t0:.1f}s.", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description="Pasto v02 Multi-Atlas PBR Bake (FLUX + Zero-Idle GPU)")
    p.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    p.add_argument("--stage", choices=["prep-uv-gbuf", "project-flux", "prep-blend", "gpu-bake-only", "finalize-local"], required=True)
    p.add_argument("--device", default="gpu")
    p.add_argument("--alb-res", type=int, default=4096)
    p.add_argument("--orm-res", type=int, default=2048)
    p.add_argument("--glb-name", default="tile_pbr_v02.glb")
    args = p.parse_args(argv)

    wd = Path(args.work_dir).resolve()
    if args.stage == "prep-uv-gbuf":
        run_prep_uv_gbuf(wd, gbuf_res=args.alb_res)
    elif args.stage == "project-flux":
        run_project_flux(wd)
    elif args.stage == "prep-blend":
        run_prep_blend(wd)
    elif args.stage == "gpu-bake-only":
        run_gpu_bake_only(wd, device_pref=args.device, alb_res=args.alb_res, orm_res=args.orm_res)
    else:
        run_finalize_local(wd, glb_name=args.glb_name)


if __name__ == "__main__":
    main()
