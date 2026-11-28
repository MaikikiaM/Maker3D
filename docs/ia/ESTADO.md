# ESTADO VIVO DEL PROYECTO — Maker3D (`C:\Users\migue\Antigravity\Maker3D`)

## Misión Actual
Suite modular CAD/Mesh/Escultura 3D con IA (**Maker3D 2.0**) para piezas paramétricas exactas (B-Rep / OpenSCAD+BOSL2), losetas modulares (`Tableros-Catan`), miniaturas orgánicas (Image-to-3D + Blender 5.3) y visores WebGL móviles (`Visores-HTML`).
**Último hito completado (`25/11/2026` — `montana_hero360 v07-shrubs8k` Entregado · `0` créditos Colab):** Corregido el desenfoque/liso del valle mediante proyección multi-banda Burt-Adelson `(S/Smax)^32` (`Laplacian std` `0.0433` → `0.10811`), `Quilt 2K` perimetral y esculpido botánico `3D` (`908` mini-arbustos en cojín + `1,200` guijarros facetados, `0` cráteres).

## Arquitectura y Estado de Motores (OPERATIVA)
- **Hardware Objetivo FDM:** **InfiMech MX Pro** (`8` cabezales independientes, OrcaSlicer), **exclusivamente boquillas `0.20 mm` + `PLA` con técnicas Full Color**.
- **Motores Locales:** `Blender 5.3.0`, `OrcaSlicer 2.5.2` (`%LOCALAPPDATA%\Programs\OrcaSlicer\orca-slicer.exe`), `PrusaSlicer 2.9.7` (`INDX` + `ColorMix`), `OpenSCAD Nightly 2026.11.21` (`Manifold + BOSL2`), `Bambu Studio 02.08.02.61`, `Node v24` + `@gltf-transform/cli 4.5.1`, Python 3.12 (`build123d`, `pymeshlab`, `landlab`, `lib3mf`, `trimesh`, `manifold3d`, `opencv-python`). `python tools/env_check.py` -> `PASS`.
- **Cómputo Remoto Colab Pro (`Zero-Idle GPU 4 Fases`):**
  - `drive_staging.py`: pre-subida a Google Drive (`Maker3D_Colab_Staging`, scope `drive.file`) **con GPU apagada (`0` créditos)** y descarga tras `DeleteRuntime`.
  - `colab_api_runner.py`: `SCOPES = colaboratory + drive.file`, `timeout=(10,60)`, 5 reintentos kernel, sonda `__KERNEL_OK__` (`<25s`) y `check-drive`.
  - `run_v05_passb_autonomous.py`: separación `prep-local` (caché `BVHTree` `np.packbits` `~1.2 MB`) → `gpu-bake-only` (`~2–2.5 min` `L4 OPTIX` puros, `flush=True`, `[TELEM]` en `t=0s`) → `finalize-local` (CPU local).
- **MCPs Verificados:** `build123d`, `openscad`, `blender`.

## Estado `Tableros-Catan` (Reordenado) + `montana v08-pbr` + `campo v12-pbr`
- **Estructura limpia:** `Tableros-Catan/losetas/<bioma>/work/` (`montana`, `bosque`, `colina`, `pasto`, `campo`, `desierto`, `oro`, `oceano`), `Tableros-Catan/docs/`, `Tableros-Catan/assets/`, `Tableros-Catan/legacy/` y `Tableros-Catan/archivo/` (scripts `tools/` desacoplados con `--tile <bioma>` / `--work-dir`).
- **`losetas/montana` (`v08-pbr` Multi-Atlas 3×4K Micro-Texel · Entregado):**
  - Geometría `v07-shrubs8k` preservada al 100% con normales continuas exactas (`6,149,730 Δ`, `watertight=true`, `χ=2`, `degen=0`, `thin_wall=0.0%`, `overhangs=0.162%`, `6/6` pads `25.011 mm`, `catan_montana_hero360_v07.3mf`).
  - Separación por terciles de cota en 3 atlas `4K` reales (`Summits` `Z >= 37.70mm` `41.6%` UV; `Cliffs` `30.02..37.70mm` `42.8%` UV; `Valley` `< 30.02mm` `21.3%` UV) desplegados vía proxy soldado + transferencia baricéntrica `BVHTree` + shaders procedurales 3D por téxel en Cycles (`Wave Z` tectónico + `Voronoi` mineral granito, `Wave DIAGONAL` ventisca/cristales en nieve, `Voronoi` foliar en arbustos/musgo y AO 3D).
  - Horneado `NVIDIA L4 OPTIX` (`356.7 s` Blender / `448.2 s` GPU, `DeleteRuntime` previo a descarga) -> **`612,029` tonos RGB únicos** (`28.71M` px activos en `3×4K`); `tile_pbr_v08.glb` (`467.51 MB`), visor `Visores-HTML/catan-bioma-montana-v08-pbr.html` (`106.32 MB` > `50 MB`, excluido en `.gitignore`, `82.95%` ahorro `meshopt+webp`), archivado en `Tableros-Catan/losetas/montana/versiones/v08_pbr_multi_atlas/` y enlazado en `Visores-HTML/index.html` (`v01`–`v07` preservados).
- **`losetas/campo` (`v12-pbr` Multi-Atlas 3×4K Micro-Texel · Entregado):**
  - Geometría `v11` preservada al 100% (`3,873,538 Δ`, `watertight=true`, `χ=2`, `degen=0`, `repaired=false`, `overhangs=0.345%`, `thin_wall=0.0%`, `6/6` pads `25.0 mm`, imán `5.2 mm`).
  - Rediseño total de densidad real de téxeles (`--multi-atlas`): separación en 3 atlas `4K` reales (`Catan_Campo_Terrain` UV planar `[-53.6..+53.6] mm` -> `63.9%` UV; `Catan_Campo_Props` `Smart89+pack_islands(CONCAVE)` -> `46.2%` UV [+51× densidad por prop]; `Catan_Campo_Wheat` -> `44.2%` UV) + shaders procedurales 3D `DetailMask` RGBA (`Voronoi`/foliaje, `Wave Z`/veta madera, `Wave+Voronoi`/paja, mineral/forja) y micro-grano/surco nítido `4K` (`terrain_albedo_4k.png`/`terrain_bump_4k.png`).
  - Horneado `3×4K` Cycles `Tesla T4 OPTIX` (`767.9 s` Blender / `848.7 s` GPU, `DeleteRuntime` previo a descarga) -> **`207,375` tonos RGB únicos**; `tile_pbr_v12.glb` (`285.39 MB`), visor `Visores-HTML/catan-bioma-campo-v12-pbr.html` (`55.377 MB` > `50 MB`, excluido en `.gitignore`, `85.45%` ahorro `meshopt+webp 4K`), enlazado como `Bioma 5N` en `Visores-HTML/index.html` (`v01`–`v11` preservados) y archivado en `Tableros-Catan/losetas/campo/versiones/v12_pbr_multi_atlas/`.
- **Trazabilidad:** `tools/blender/build_v07_shrubs.py --tile montana`, `tools/blender/build_campo_clay.py`, `tools/blender/build_campo_clay_locked_4k.py`, `tools/blender/campo_pbr_bake.py`, `tools/colab/run_campo_pbr_colab.py`, `Tableros-Catan/losetas/montana/versiones/v07_shrubs8k/`, `Tableros-Catan/losetas/campo/versiones/v12_pbr_multi_atlas/`, [montana_hero360_v07_showcase.md](file:///C:/Users/migue/.gemini/antigravity/brain/34342c68-2385-41c9-a165-20883e62734d/montana_hero360_v07_showcase.md) y `TELEMETRIA_CUOTAS.md`.

## Próximas Tareas Prioritarias
1. Revisión del usuario del visor multi-atlas `Visores-HTML/catan-bioma-campo-v12-pbr.html`.
2. Resto de biomas (`bosque`, `colina`, `pasto`, `desierto`, `oro`, `oceano`) con el estándar `Maker3D 2.0`.
