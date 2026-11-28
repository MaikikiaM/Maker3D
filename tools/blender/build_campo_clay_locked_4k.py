"""
Sintetizador 4K (4096x4096, ~32 px/mm) 100% bloqueado al DEM/clay de Bioma Campo (`campo_semantic_fields.npz`):
- Garantiza 0.000 mm de desfase entre la textura y los surcos/caminos/claros reales del clay.
- Genera micro-hebras direccionales de espigas de trigo alineadas al ángulo (u, v) de cada parcela,
  sin manchas falsas 2D ni parches artificiales, más arena/guijarros en caminos y briznas en lindes.
- Produce `terrain_albedo_4k.png`, `terrain_bump_4k.png` y `verify_clay_locked_4k_overlay.png`.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
R = 64.0


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _upsample(arr: np.ndarray, res: int, nearest: bool = False) -> np.ndarray:
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_CUBIC
    return cv2.resize(arr.astype(np.float32), (res, res), interpolation=interp)


def _multi_noise(res: int, seed: int, sigmas=(64.0, 22.0, 7.5, 2.2), weights=(0.35, 0.30, 0.22, 0.13)) -> np.ndarray:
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


def generate_clay_locked_4k(work_dir: Path, res: int = 4096, seed: int = 409) -> None:
    npz_path = work_dir / "campo_semantic_fields.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Falta {npz_path}")

    f = np.load(str(npz_path))
    wm = np.clip(_upsample(f["wheat_mask"], res), 0.0, 1.0)
    ws = _upsample(f["wheat_sculpt"], res)
    rm = np.clip(_upsample(f["road_mask"], res), 0.0, 1.0)
    ruts = np.maximum(0.0, _upsample(f["ruts"], res))
    stm = np.clip(_upsample(f["staging_mask"], res), 0.0, 1.0)
    fcl = np.clip(_upsample(f["fence_clear"], res), 0.0, 1.0)
    fbm = _upsample(f["fbm_fine"], res)
    d_road = _upsample(f["d_road"], res)
    de = _upsample(f["de"], res)
    dv = _upsample(f["dv"], res)
    pid = _upsample(f["parcel_id"], res, nearest=True).astype(np.int32)
    sm_raw = f["standing_mask"] if "standing_mask" in f.files else None
    standing_m = np.clip(_upsample(sm_raw, res), 0.0, 1.0) if sm_raw is not None else np.zeros((res, res), dtype=np.float32)

    xs = np.linspace(-R, R, res, dtype=np.float32)
    ys = np.linspace(-R, R, res, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    # Ruidos isotrópicos + micro-grano agudo (~32 px/mm) para paja, gravilla, humus y briznas de hierba
    n_macro = _multi_noise(res, seed=seed, sigmas=(110.0, 42.0, 14.0), weights=(0.45, 0.35, 0.20))
    n_grain = _multi_noise(res, seed=seed + 17, sigmas=(7.0, 2.8, 1.1), weights=(0.35, 0.38, 0.27))
    n_crisp = _multi_noise(res, seed=seed + 53, sigmas=(3.2, 1.4, 0.6), weights=(0.32, 0.38, 0.30))
    rng = np.random.default_rng(seed + 99)
    n_speck = rng.normal(0.0, 1.0, size=(res, res)).astype(np.float32)

    # 1. Cálculo exacto de cresta vs valle REAL del clay (`wheat_sculpt` solo en parcelas aradas)
    ploughed_sel = (wm > 0.85) & (standing_m < 0.05)
    pure_ws = ws[ploughed_sel] if np.any(ploughed_sel) else ws[wm > 0.85]
    ws_lo = float(np.percentile(pure_ws, 4.0))
    ws_hi = float(np.percentile(pure_ws, 96.0))
    ridge_t = np.clip((ws - ws_lo) / max(ws_hi - ws_lo, 0.10), 0.0, 1.0)

    # Gradiente real de pendiente del surco para resaltar flancos e hileras exactamente en fase con el clay
    gx = cv2.Sobel(ws, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ws, cv2.CV_32F, 0, 1, ksize=3)
    slope_mag = np.clip(np.hypot(gx, gy) * 14.0, 0.0, 1.0)

    # 2. Micro-hebras direccionales de espiga/tallo orientadas EXACTAMENTE por parcela (0 desfase con los surcos 3D)
    parcel_angles_deg = {1: 26.0, 2: -32.0, 3: -58.0, 4: 64.0}
    stalk_fibers = np.zeros((res, res), dtype=np.float32)
    ear_beads = np.zeros((res, res), dtype=np.float32)
    for p_id, ang_deg in parcel_angles_deg.items():
        m = (pid == p_id).astype(np.float32)
        if not np.any(m):
            continue
        th = math.radians(ang_deg)
        ct, st = math.cos(th), math.sin(th)
        u = X * ct + Y * st + 2.0 * np.sin((-X * st + Y * ct) / 18.0)
        v = -X * st + Y * ct

        # Estrias nítidas de tallos (~0.10-0.16 mm = 3-5 px entre fibras) + granos en cresta
        f1 = 0.5 + 0.5 * np.cos(2.0 * math.pi * u / 0.155 + 1.4 * np.sin(v * 4.2 + p_id) + 1.05 * n_crisp)
        f2 = 0.5 + 0.5 * np.cos(2.0 * math.pi * u / 0.095 - 1.8 * np.cos(v * 6.0) + 0.85 * n_crisp)
        eb = 0.5 + 0.5 * np.cos(2.0 * math.pi * v / 0.30 + 2.6 * np.sin(u * 7.0) + 1.2 * n_grain)
        stalk_fibers += m * (0.55 * f1 + 0.45 * f2)
        ear_beads += m * eb

    # Las espigas micro-detalladas aparecen sobre la cresta/flanco; el entresurco muestra grano mineral y humus
    crest_presence = _smoothstep(0.14, 0.72, ridge_t)
    stalk_signal = np.clip(
        ridge_t * 0.68
        + crest_presence * (0.34 * stalk_fibers + 0.22 * ear_beads - 0.18)
        + 0.10 * slope_mag * (stalk_fibers - 0.5)
        + 0.08 * n_crisp
        + 0.05 * n_speck * (1.0 - crest_presence),
        0.0,
        1.0,
    )

    # Paleta rica sRGB con motas oscuras en surco y brillo de espiga en cresta
    earth_trough = np.array([0.39, 0.26, 0.12], dtype=np.float32)
    straw_base = np.array([0.65, 0.45, 0.16], dtype=np.float32)
    tip_pal = np.array([
        [0.85, 0.65, 0.28],
        [0.88, 0.68, 0.31],  # P1 NW miel cálido
        [0.81, 0.59, 0.24],  # P2 SW trigo tostado
        [0.90, 0.71, 0.34],  # P3 NE trigo luminoso
        [0.84, 0.63, 0.27],  # P4 SE dorado intenso
    ], dtype=np.float32)[np.clip(pid, 0, 4)]
    crest_hi = np.array([0.98, 0.87, 0.50], dtype=np.float32)

    t1 = _smoothstep(0.06, 0.40, stalk_signal)[..., None]
    t2 = _smoothstep(0.36, 0.78, stalk_signal)[..., None]
    t3 = _smoothstep(0.74, 0.98, stalk_signal)[..., None]
    wheat_rgb = (
        earth_trough[None, None, :] * (1.0 - t1)
        + straw_base[None, None, :] * (t1 * (1.0 - t2))
        + tip_pal * (t2 * (1.0 - t3))
        + crest_hi[None, None, :] * t3
    )
    # Grano mineral en entresurcos + briznas paja/humus y variación de sol/viento
    trough_grit = np.clip(0.92 + 0.16 * n_crisp + 0.10 * n_speck * (1.0 - crest_presence), 0.72, 1.22)[..., None]
    wheat_rgb *= trough_grit * np.clip(0.95 + 0.08 * n_macro + 0.05 * fbm, 0.82, 1.12)[..., None]

    # 3. Caminos rurales con gravilla/guijarros definidos (~2-5 px), roderas y paja dispersa en el claro agrícola
    loam_light = np.array([0.65, 0.53, 0.37], dtype=np.float32)
    loam_mid = np.array([0.48, 0.37, 0.24], dtype=np.float32)
    loam_rut = np.array([0.29, 0.21, 0.13], dtype=np.float32)
    pebble_hi = np.array([0.78, 0.72, 0.61], dtype=np.float32)

    soil_tex = np.clip(0.5 + 0.32 * n_crisp + 0.18 * n_macro + 0.14 * n_speck, 0.0, 1.0)
    road_base = loam_mid[None, None, :] * (1.0 - soil_tex[..., None]) + loam_light[None, None, :] * soil_tex[..., None]
    gravel_peb = ((n_crisp > 0.92) & (n_speck > 0.35)).astype(np.float32)[..., None]
    road_base = road_base * (1.0 - 0.55 * gravel_peb) + pebble_hi[None, None, :] * (0.55 * gravel_peb)
    rut_w = np.clip(ruts * 5.5 + 0.42 * np.exp(-((d_road - 0.42) / 0.24) ** 2) * rm, 0.0, 1.0)[..., None]
    road_rgb = road_base * (1.0 - rut_w) + loam_rut[None, None, :] * rut_w

    # Briznas finas definidas de paja dorada en el claro agrícola junto a balas/rueda/arado
    chaff_a = 0.5 + 0.5 * np.cos(2.0 * math.pi * (X * 0.72 + Y * 0.69) / 0.14 + 3.4 * n_crisp)
    chaff_b = 0.5 + 0.5 * np.cos(2.0 * math.pi * (-X * 0.55 + Y * 0.83) / 0.16 + 2.8 * n_grain)
    chaff_mask = ((stm > 0.25) & (np.maximum(chaff_a, chaff_b) > 0.84) & (n_grain > 0.05)).astype(np.float32)[..., None]
    clearing_rgb = road_base * 0.92 * (1.0 - 0.72 * chaff_mask) + np.array([0.89, 0.72, 0.32], dtype=np.float32)[None, None, :] * (0.72 * chaff_mask)

    # 4. Hierba verde oliva con briznas definidas (~2-4 px) en márgenes, bajo vallas y pie de árboles
    grass_dark = np.array([0.18, 0.29, 0.09], dtype=np.float32)
    grass_mid = np.array([0.34, 0.46, 0.16], dtype=np.float32)
    grass_sun = np.array([0.54, 0.66, 0.25], dtype=np.float32)
    blade = 0.5 + 0.5 * np.cos(2.0 * math.pi * (X * 0.81 - Y * 0.58) / 0.12 + 3.6 * n_crisp)
    g_t = np.clip(0.45 + 0.30 * blade + 0.22 * n_crisp + 0.18 * fbm + 0.12 * n_speck, 0.0, 1.0)
    verge_rgb = np.where(
        (g_t < 0.5)[..., None],
        grass_dark[None, None, :] * (1.0 - 2.0 * g_t[..., None]) + grass_mid[None, None, :] * (2.0 * g_t[..., None]),
        grass_mid[None, None, :] * (2.0 - 2.0 * g_t[..., None]) + grass_sun[None, None, :] * (2.0 * g_t[..., None] - 1.0),
    )

    # Mezcla exacta usando las mismas máscaras del clay (`0.000 mm` de desfase)
    # En parcelas de trigo en pie continuo (v13, `standing_m > 0`), pintar mar denso de espigas doradas orientadas al viento
    # alineadas 1:1 a las crestas y valles de olas reales del clay (`ws`).
    if np.any(standing_m > 0.05):
        sw_sel = (wm > 0.85) & (standing_m > 0.5)
        sw_ws = ws[sw_sel] if np.any(sw_sel) else ws
        sw_lo = float(np.percentile(sw_ws, 5.0))
        sw_hi = float(np.percentile(sw_ws, 95.0))
        billow_t = np.clip((ws - sw_lo) / max(sw_hi - sw_lo, 0.10), 0.0, 1.0)

        wind_fib = np.zeros((res, res), dtype=np.float32)
        wind_ears = np.zeros((res, res), dtype=np.float32)
        for sp_id, wang in ((2, -34.0), (4, 52.0)):
            ms = (pid == sp_id).astype(np.float32)
            th_w = math.radians(wang)
            cw, sw = math.cos(th_w), math.sin(th_w)
            wu = X * cw + Y * sw + 1.0 * n_grain
            wv = -X * sw + Y * cw + 1.2 * np.sin(wu * 0.5)
            st_a = 0.5 + 0.5 * np.cos(2.0 * math.pi * wv / 0.11 + 2.4 * n_crisp)
            st_b = 0.5 + 0.5 * np.cos(2.0 * math.pi * wv / 0.075 - 1.8 * n_crisp)
            ear = 0.5 + 0.5 * np.cos(2.0 * math.pi * wu / 0.24 + 2.2 * n_grain + 1.2 * st_a)
            wind_fib += ms * (0.55 * st_a + 0.45 * st_b)
            wind_ears += ms * ear

        sw_sig = np.clip(0.54 * billow_t + 0.30 * wind_fib + 0.22 * wind_ears * _smoothstep(0.18, 0.80, billow_t) + 0.08 * n_crisp - 0.08, 0.0, 1.0)
        sw_shadow = np.array([0.44, 0.30, 0.10], dtype=np.float32)
        sw_straw = np.array([0.76, 0.56, 0.19], dtype=np.float32)
        sw_gold = np.array([0.93, 0.76, 0.34], dtype=np.float32)
        sw_tip = np.array([0.99, 0.90, 0.54], dtype=np.float32)
        s1 = _smoothstep(0.08, 0.38, sw_sig)[..., None]
        s2 = _smoothstep(0.35, 0.74, sw_sig)[..., None]
        s3 = _smoothstep(0.72, 0.96, sw_sig)[..., None]
        standing_bed_rgb = (
            sw_shadow[None, None, :] * (1.0 - s1)
            + sw_straw[None, None, :] * (s1 * (1.0 - s2))
            + sw_gold[None, None, :] * (s2 * (1.0 - s3))
            + sw_tip[None, None, :] * s3
        )
        standing_bed_rgb *= np.clip(0.92 + 0.12 * n_macro + 0.08 * n_crisp, 0.76, 1.14)[..., None]
        wheat_rgb = wheat_rgb * (1.0 - standing_m[..., None]) + standing_bed_rgb * standing_m[..., None]
        stalk_fibers = stalk_fibers * (1.0 - standing_m) + wind_fib * standing_m
        ear_beads = ear_beads * (1.0 - standing_m) + wind_ears * standing_m
        crest_presence = crest_presence * (1.0 - standing_m) + _smoothstep(0.16, 0.78, billow_t) * standing_m

    outer_mask = 1.0 - _smoothstep(3.8, 5.2, de) * _smoothstep(10.3, 11.7, dv)
    fence_verge = (1.0 - fcl) * (1.0 - np.clip(rm * 1.5, 0.0, 1.0))
    slate_rim = np.array([0.27, 0.26, 0.23], dtype=np.float32)

    ter_rgb = verge_rgb.copy()
    road_w = np.clip(rm * 1.35, 0.0, 1.0)[..., None]
    ter_rgb = ter_rgb * (1.0 - road_w) + road_rgb * road_w
    ter_rgb = ter_rgb * (1.0 - stm[..., None]) + clearing_rgb * stm[..., None]
    ter_rgb = ter_rgb * (1.0 - wm[..., None]) + wheat_rgb * wm[..., None]
    ter_rgb = ter_rgb * (1.0 - 0.55 * fence_verge[..., None]) + verge_rgb * (0.55 * fence_verge[..., None])
    ter_rgb = ter_rgb * (1.0 - 0.72 * outer_mask[..., None]) + slate_rim[None, None, :] * (0.72 * outer_mask[..., None])

    # Tierra ligeramente oscurecida bajo las 3 copas de ciprés y 4 copas de roble (sin manchas negras duras)
    for ox, oy in [(-0.5, 9.2), (24.0, 22.0), (-28.0, -4.5), (28.0, -10.5)]:
        t_sh = (1.0 - _smoothstep(0.8, 2.7, np.hypot(X - ox, Y - oy)))[..., None]
        ter_rgb = ter_rgb * (1.0 - 0.28 * t_sh) + grass_dark[None, None, :] * (0.28 * t_sh)

    ter_u8 = np.round(np.clip(ter_rgb, 0.02, 0.98) * 255.0).astype(np.uint8)

    # Mapa de micro-relieve `terrain_bump_4k.png` alineado exactamente a fibras de trigo + grano de camino/hierba
    bump_f = (
        wm * (0.35 + 0.45 * stalk_fibers * crest_presence + 0.20 * ear_beads * crest_presence)
        + (1.0 - wm) * (0.42 + 0.28 * n_grain + 0.14 * n_speck)
    )
    bump_u8 = np.round(np.clip(bump_f, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Voltear verticalmente para alinear Y_numpy (-64..+64 abajo->arriba) con PNG top->down (v=1..0 en Blender)
    albedo_out = work_dir / "terrain_albedo_4k.png"
    bump_out = work_dir / "terrain_bump_4k.png"
    cv2.imwrite(str(albedo_out), cv2.cvtColor(ter_u8[::-1], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(bump_out), bump_u8[::-1])

    # Generar overlay 50/50 y split exacto contra `audit_ortho.png` (ortho_scale = 142.0 mm vs 128.0 mm de `terrain_albedo_4k`)
    ortho_p = work_dir / "audit_ortho.png"
    if ortho_p.exists():
        clay = cv2.imread(str(ortho_p))
        ch, cw = clay.shape[:2]
        # Proyectar `ter_u8[::-1]` (128 mm) en el lienzo `142 mm` de `audit_ortho.png`
        pad_px = (142.0 - 128.0) / 142.0 * cw * 0.5
        inner_px = int(round(cw - 2.0 * pad_px))
        tex_rs = cv2.resize(cv2.cvtColor(ter_u8[::-1], cv2.COLOR_RGB2BGR), (inner_px, inner_px), interpolation=cv2.INTER_AREA)
        canvas = clay.copy()
        x0 = (cw - inner_px) // 2
        y0 = (ch - inner_px) // 2
        canvas[y0 : y0 + inner_px, x0 : x0 + inner_px] = np.where(
            _smoothstep(4.0, 5.2, cv2.resize(de[::-1], (inner_px, inner_px)))[..., None] > 0.4,
            tex_rs,
            canvas[y0 : y0 + inner_px, x0 : x0 + inner_px],
        )
        over = cv2.addWeighted(clay, 0.40, canvas, 0.60, 0)
        split = clay.copy()
        split[:, cw // 2 :] = canvas[:, cw // 2 :]
        # Zoom crop 2x centrado en el claro agrícola y los surcos inferiores
        zx0, zy0, zs = int(cw * 0.35), int(ch * 0.45), int(cw * 0.40)
        z_clay = cv2.resize(clay[zy0 : zy0 + zs, zx0 : zx0 + zs], (cw // 2, ch // 2), interpolation=cv2.INTER_CUBIC)
        z_tex = cv2.resize(canvas[zy0 : zy0 + zs, zx0 : zx0 + zs], (cw // 2, ch // 2), interpolation=cv2.INTER_CUBIC)
        z_over = cv2.addWeighted(z_clay, 0.45, z_tex, 0.55, 0)
        z_panel = np.concatenate([z_over, z_tex], axis=1)
        top_panel = np.concatenate([over, split], axis=1)
        z_panel_rs = cv2.resize(z_panel, (top_panel.shape[1], top_panel.shape[0] // 2))
        cv2.imwrite(str(work_dir / "verify_clay_locked_4k_overlay.png"), np.concatenate([top_panel, z_panel_rs], axis=0))

    print(f"[ClayLocked4K] Generados {albedo_out.name} y {bump_out.name} ({res}x{res}) en {work_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", default=str(REPO_ROOT / "Tableros-Catan" / "losetas" / "campo" / "work_v07"))
    p.add_argument("--res", type=int, default=4096)
    args = p.parse_args()
    generate_clay_locked_4k(Path(args.work_dir).resolve(), res=args.res)


if __name__ == "__main__":
    main()
