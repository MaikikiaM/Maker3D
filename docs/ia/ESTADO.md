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

## Estado `Tableros-Catan` (Reordenado) + `montana v07-shrubs8k`
- **Estructura limpia:** `Tableros-Catan/losetas/<bioma>/work/` (`montana`, `bosque`, `colina`, `pasto`, `campo`, `desierto`, `oro`, `oceano`), `Tableros-Catan/docs/`, `Tableros-Catan/assets/`, `Tableros-Catan/legacy/` y `Tableros-Catan/archivo/` (scripts `tools/` desacoplados con `--tile <bioma>` / `--work-dir`).
- **`losetas/montana` (`v07-shrubs8k`):** `6,149,730 Δ`, `watertight=true`, `χ=2`, `degen=0`, `thin_wall=0.0%`, `overhangs=0.162%`, `6/6` pads `25.011 mm`, `catan_montana_hero360_v07.3mf` (`99.50 MB`). Visores `v07-shrubs8k.html` (`75.81 MB` en `.gitignore`) y `...-raw.html` (`575.11 MB`) en `Sol Alpino` con `0` errores WebGL.
- **`losetas/campo` (`v11-pbr` Híbrido Denso En Pie + Arado · 8K OPTIX · Entregado):**
  - Geometría `v11` (`--wheat-style hybrid`): Parcelas `1` y `3` con surcos arados `v07` (`0.88 mm` + textura `4K` bloqueada al clay `v09`), y Parcelas `2` y `4` pobladas con **`3,686` espigas aguzadas con grano esculpido** (`min_sp = 0.59–0.68 mm`, curvatura paralela función de la cota `z` sin cruces, cobertura hasta `w_val >= 0.30` sobre lecho dorado de rastrojo `1.32–1.90 mm`, sin huecos de suelo). Validada `--nozzle-mm 0.2`: `3,873,538 Δ`, `watertight=true`, `χ=2`, `degen=0`, `repaired=false`, **`overhangs=0.345%`**, **`thin_wall=0.0%`**, `6/6` pads `25.0 mm`, imán `5.2 mm`.
  - Horneado `8K` Cycles `Tesla T4 SHAPE_HIGHMEM OPTIX` (`351.0 s` Blender / `427.1 s` GPU, `DeleteRuntime` previo a descarga) -> `tile_pbr_v11.glb` (`185.51 MB`), visor `Visores-HTML/catan-bioma-campo-v11-pbr.html` (`42.5 MiB` `< 50 MB`, `82.82%` ahorro `meshopt+webp 4K`, `0` errores WebGL), enlazado como `Bioma 5M` en `Visores-HTML/index.html` (conservando `v01`–`v10`) y archivado en `Tableros-Catan/losetas/campo/versiones/v11_pbr_hybrid_dense/`.
- **Trazabilidad:** `tools/blender/build_v07_shrubs.py --tile montana`, `tools/blender/build_campo_clay.py`, `tools/blender/build_campo_clay_locked_4k.py`, `tools/blender/campo_pbr_bake.py`, `tools/colab/run_campo_pbr_colab.py`, `Tableros-Catan/losetas/montana/versiones/v07_shrubs8k/`, `Tableros-Catan/losetas/campo/versiones/v11_pbr_hybrid_dense/`, [montana_hero360_v07_showcase.md](file:///C:/Users/migue/.gemini/antigravity/brain/34342c68-2385-41c9-a165-20883e62734d/montana_hero360_v07_showcase.md) y `TELEMETRIA_CUOTAS.md`.

## Próximas Tareas Prioritarias
1. Revisión del usuario del visor denso `Visores-HTML/catan-bioma-campo-v11-pbr.html`.
2. Resto de biomas (`bosque`, `colina`, `pasto`, `desierto`, `oro`, `oceano`) con el estándar `Maker3D 2.0`.
