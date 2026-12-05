"""
Orquestador Colab Pro Heavy-Compute (`A100` / `L4` + Caché Persistente Drive `Maker3D_Colab_Cache`)
para Pasto v05 Multi-Atlas `8K/4K` + Renders `2048px @ 96 samples`:
  - Fase 1 (PC Local): `gen-hq` (`terrain_albedo_hq.png` + `terrain_bump_hq.png` 8K) + `prep-local`
    -> `pasto_v05_gpu_bake.blend`, paquete tar hacia Drive Staging.
  - Fase 2 (Drive Cache + Staging): busca `blender-5.3.0-linux-x64.tar.xz` en `Maker3D_Colab_Cache`;
    sube paquete de escena a `Maker3D_Colab_Staging` antes de crear runtime.
  - Fase 3 (Colab GPU Pesado `A100` -> `L4` -> `G4` -> `T4`):
      * Usa Blender cacheado de Drive (o lo descarga 1 vez y lo guarda en `Maker3D_Colab_Cache`).
      * Ejecuta `--stage gpu-bake-only --device gpu` con horneado `8K/4K` (24s AO, 16s Bake, 8s Normal)
        y 12 renders `2048x2048` a `96 samples Cycles OPTIX + Denoise`.
      * Sube resultados a Drive y ejecuta `DeleteRuntime` en `finally` ANTES de descargar al PC local.
  - Fase 4 (PC Local): descarga Drive + limpieza + `--stage finalize-local` + mosaico `audit_6views_pbr.png`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "colab"))
sys.path.insert(0, str(REPO_ROOT / "tools"))
import colab_api_runner as cr  # noqa: E402
import drive_staging as ds  # noqa: E402
import tool_paths as tp  # noqa: E402

CACHE_FOLDER_NAME = "Maker3D_Colab_Cache"
BLENDER_CACHE_NAME = "blender-5.3.0-linux-x64.tar.xz"
BLENDER_URL = "https://download.blender.org/release/Blender5.3/blender-5.3.0-linux-x64.tar.xz"


def _find_cached_file_id(creds, folder_id: str, filename: str) -> Optional[str]:
    tok = ds._auth_token(creds)
    q = f"'{folder_id}' in parents and name = '{filename}' and trashed = false"
    r = requests.get(
        f"{ds.DRIVE_API}/files",
        headers={"Authorization": f"Bearer {tok}"},
        params={"q": q, "pageSize": 5, "fields": "files(id,name,size)"},
        timeout=(10, 25),
    )
    r.raise_for_status()
    files = r.json().get("files", [])
    if files and int(files[0].get("size", 0) or 0) > 100_000_000:
        return str(files[0]["id"])
    return None


def _build_remote_script(
    oauth_token: str,
    file_id: str,
    sha256: str,
    staging_folder_id: str,
    cache_folder_id: str,
    cached_blender_id: Optional[str],
    alb_res: int,
    orm_res: int,
    bake_samples: int,
    nrm_samples: int,
    render_res: int,
    render_samples: int,
) -> str:
    helpers = ds.build_remote_drive_helpers_code()
    cb_id = cached_blender_id or ""
    return f"""
import json, os, shutil, subprocess, tarfile, threading, time
from pathlib import Path

stop_telem = threading.Event()
def _telem_loop():
    while not stop_telem.is_set():
        try:
            smi = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                 "--format=csv,noheader,nounits"],
                text=True,
            ).strip().splitlines()[0].split(",")
            print(f"[TELEM] GPU={{smi[0].strip()}} util={{smi[1].strip()}}% vram={{smi[2].strip()}}/{{smi[3].strip()}}MiB temp={{smi[4].strip()}}C", flush=True)
        except Exception as e:
            print("[TELEM_ERR]", e, flush=True)
        stop_telem.wait(5.0)

threading.Thread(target=_telem_loop, daemon=True).start()
{helpers}
try:
    t0 = time.time()
    run_dir = Path("/content/pasto_v05")
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    bdir = Path("/content/blender-5.3.0-linux-x64")
    bbin = bdir / "blender"
    if not bbin.exists():
        tgz = Path("/content/{BLENDER_CACHE_NAME}")
        if "{cb_id}":
            print("[CACHE] Descargando Blender 5.3.0 desde Maker3D_Colab_Cache (Drive interno)...", flush=True)
            _drive_download("{oauth_token}", "{cb_id}", str(tgz))
        else:
            print("[CACHE] Descargando Blender 5.3.0 oficial y guardando en Maker3D_Colab_Cache...", flush=True)
            subprocess.run(["wget", "-q", "-O", str(tgz), "{BLENDER_URL}"], check=True)
            try:
                _drive_upload("{oauth_token}", str(tgz), "{cache_folder_id}", "{BLENDER_CACHE_NAME}")
                print("[CACHE] Blender 5.3.0 cacheado en Drive para próximas sesiones.", flush=True)
            except Exception as ce:
                print("[CACHE WARN] No se pudo guardar en Drive Cache:", ce, flush=True)
        subprocess.run(["tar", "-xf", str(tgz), "-C", "/content"], check=True)
        tgz.unlink(missing_ok=True)
    subprocess.run("apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y libxrender1 libxi6 libxxf86vm1 libxfixes3 libgl1 libxkbcommon0 > /dev/null", shell=True, check=True)

    in_tar = run_dir / "pasto_v05_in.tar"
    _drive_download("{oauth_token}", "{file_id}", str(in_tar), "{sha256}")
    with tarfile.open(in_tar, "r:*") as tf:
        tf.extractall(run_dir)
    in_tar.unlink()

    cmd = [
        str(bbin), "-b", "--python-exit-code", "1",
        "--python", str(run_dir / "tools/blender/pasto_v05_pbr_bake.py"),
        "--",
        "--work-dir", str(run_dir / "work_v05"),
        "--stage", "gpu-bake-only",
        "--device", "gpu",
        "--alb-res", "{alb_res}",
        "--orm-res", "{orm_res}",
        "--bake-samples", "{bake_samples}",
        "--nrm-samples", "{nrm_samples}",
        "--render-res", "{render_res}",
        "--render-samples", "{render_samples}",
    ]
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, errors="replace")
    for ln in p.stdout:
        print("[BLENDER] " + ln.rstrip(), flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Blender pasto v05 heavy gpu-bake-only falló (rc={{rc}})")

    files_to_pack = [
        "baked_terrain_albedo.png", "baked_terrain_normal.png", "baked_terrain_orm.png",
        "baked_structures_albedo.png", "baked_structures_normal.png", "baked_structures_orm.png",
        "baked_flock_albedo.png", "baked_flock_normal.png", "baked_flock_orm.png",
        "audit_ortho_pbr.png", "pbr_fence_shed_closeup.png", "pbr_sheep_closeup.png",
        "pbr_wall_cliff_closeup.png", "pbr_wagon_closeup.png", "pbr_trees_closeup.png",
        "pbr_views/pbr_000.png", "pbr_views/pbr_060.png", "pbr_views/pbr_120.png",
        "pbr_views/pbr_180.png", "pbr_views/pbr_240.png", "pbr_views/pbr_300.png",
    ]
    w = run_dir / "work_v05"
    existing = [f for f in files_to_pack if (w / f).exists()]
    out_tar = Path("/content/pasto_v05_out.tar.gz")
    subprocess.run(["tar", "--use-compress-program=gzip -1", "-cf", str(out_tar), "-C", str(w)] + existing, check=True)
    meta = _drive_upload("{oauth_token}", str(out_tar), "{staging_folder_id}", f"pasto_v05_out_{{int(time.time())}}.tar.gz")
    out_tar.unlink()
    shutil.rmtree(run_dir, ignore_errors=True)
    meta["gpu_elapsed_s"] = round(time.time() - t0, 1)
    print("OUT_MANIFEST:" + json.dumps(meta), flush=True)
finally:
    stop_telem.set()
"""


def main() -> None:
    p = argparse.ArgumentParser(description="Colab Heavy-Compute Bake para Pasto v05 (A100/L4 + Drive Cache)")
    p.add_argument("--work-dir", default=str(REPO_ROOT / "Tableros-Catan" / "losetas" / "pasto" / "work_v05"))
    p.add_argument("--terrain-res", type=int, default=8192)
    p.add_argument("--alb-res", type=int, default=8192)
    p.add_argument("--orm-res", type=int, default=4096)
    p.add_argument("--bake-samples", type=int, default=16)
    p.add_argument("--nrm-samples", type=int, default=8)
    p.add_argument("--render-res", type=int, default=2048)
    p.add_argument("--render-samples", type=int, default=96)
    p.add_argument("--glb-name", default="tile_pbr_v05.glb")
    p.add_argument("--skip-prep", action="store_true")
    args = p.parse_args()

    wd = Path(args.work_dir).resolve()
    blender_exe = tp.find_blender()
    script_p = str(REPO_ROOT / "tools/blender/pasto_v05_pbr_bake.py")

    if not args.skip_prep or not (wd / "pasto_v05_gpu_bake.blend").exists():
        print(f"[Fase 1] Ejecutando gen-hq ({args.terrain_res}px) + prep-local en PC...", flush=True)
        subprocess.run([sys.executable, script_p, "--work-dir", str(wd), "--stage", "gen-hq", "--terrain-res", str(args.terrain_res)], cwd=str(REPO_ROOT), check=True)
        subprocess.run([blender_exe, "-b", "--python-exit-code", "1", "--python", script_p, "--", "--work-dir", str(wd), "--stage", "prep-local", "--terrain-res", str(args.terrain_res)], cwd=str(REPO_ROOT), check=True)

    scratch = wd / "_colab_tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    in_tar = scratch / "pasto_v05_in.tar"
    with tarfile.open(in_tar, "w") as tf:
        for rel in ("pasto_v05_gpu_bake.blend", "plinth_albedo_1k.png", "terrain_albedo_hq.png", "terrain_bump_hq.png"):
            if (wd / rel).exists():
                tf.add(wd / rel, arcname=f"work_v05/{rel}")
        for rel in ("tools/blender/pasto_v05_pbr_bake.py", "tools/blender/pasto_v04_pbr_bake.py", "tools/blender/campo_pbr_bake.py", "tools/blender/macro_bake_helpers.py"):
            tf.add(REPO_ROOT / rel, arcname=rel)
    print(f"[Fase 1] Paquete {in_tar.name} = {in_tar.stat().st_size / (1024*1024):.1f} MB", flush=True)

    creds = cr.get_credentials(interactive=False, require_drive=True)
    proj = cr._read_project_id()

    print("[Fase 2] Verificando caché Blender en Drive + subiendo escena...", flush=True)
    cache_folder_id = ds.ensure_staging_folder(creds, CACHE_FOLDER_NAME)
    cached_blender_id = _find_cached_file_id(creds, cache_folder_id, BLENDER_CACHE_NAME)
    print(f"[Fase 2] Cache Blender Drive ID = {cached_blender_id or 'NO_CACHED_YET'}", flush=True)

    staging_folder_id = ds.ensure_staging_folder(creds)
    in_meta = ds.upload_staging_file(creds, in_tar, folder_id=staging_folder_id)
    in_tar.unlink(missing_ok=True)

    out_manifest: Dict[str, Any] = {}
    rt_name = ""
    try:
        specs = cr.list_runtime_specs(creds, proj)
        # Prioridad pesada: A100 HIGHMEM/STD -> L4 -> G4 -> T4 HIGHMEM -> T4
        candidates = cr.rank_gpu_specs(specs, accel_req="auto", prefer_highmem=True)
        candidates = sorted(
            candidates,
            key=lambda s: (0 if "A100" in s.get("accelerator", "") else 1 if "L4" in s.get("accelerator", "") else 2, 0 if "HIGHMEM" in s.get("shape", "") else 1),
        )
        rt = None
        for attempt in range(3):
            for spec_key in candidates:
                try:
                    print(f"[Fase 3] Provisionando GPU Colab Heavy (intento {attempt + 1}/3): {spec_key}...", flush=True)
                    rt = cr.create_runtime(creds, proj, spec_key)
                    break
                except Exception as exc:
                    print(f"  Sin disponibilidad {spec_key.get('accelerator')}: {exc}", flush=True)
            if rt is not None:
                break
            if attempt < 2:
                time.sleep(20)
        if rt is None:
            raise RuntimeError("No se pudo provisionar ninguna GPU Colab tras 3 intentos.")
        rt_name = rt["name"]
        conn = cr.get_runtime(creds, proj, rt_name)["connectionInfo"]
        fresh_tok = ds._auth_token(creds)
        remote_code = _build_remote_script(
            fresh_tok, in_meta["file_id"], in_meta["sha256"],
            staging_folder_id, cache_folder_id, cached_blender_id,
            args.alb_res, args.orm_res, args.bake_samples, args.nrm_samples, args.render_res, args.render_samples,
        )

        def _cb(stream: str, line: str) -> None:
            if line.startswith("OUT_MANIFEST:"):
                out_manifest.update(json.loads(line[len("OUT_MANIFEST:") :]))
            print(line, flush=True)

        rc = cr.execute_jupyter_code(conn, remote_code, timeout_s=5400, line_cb=_cb)
        if rc != 0 or not out_manifest.get("file_id"):
            raise RuntimeError(f"Colab Heavy GPU bake falló (rc={rc}, out_manifest={out_manifest})")
    finally:
        if rt_name:
            print(f"[Fase 3] Ejecutando DeleteRuntime antes de descargar ({rt_name})...", flush=True)
            cr.delete_runtime(creds, proj, rt_name)
            rem = cr.list_runtimes(creds, proj)
            print(f"[Fase 3] Runtimes activos tras DeleteRuntime: {[r.get('name') for r in rem]}", flush=True)
        ds.delete_staging_file(creds, in_meta["file_id"])

    out_tar = scratch / "pasto_v05_out.tar.gz"
    print("[Fase 4] Descargando resultados 8K/2K desde Drive...", flush=True)
    try:
        ds.download_staging_file(creds, out_manifest["file_id"], out_tar, expected_sha256=out_manifest.get("sha256"))
    finally:
        ds.delete_staging_file(creds, out_manifest["file_id"])
    with tarfile.open(out_tar, "r:gz") as tf:
        tf.extractall(wd)
    out_tar.unlink(missing_ok=True)

    print(f"[Fase 4] Ejecutando finalize-local -> {args.glb_name}...", flush=True)
    subprocess.run([blender_exe, "-b", "--python-exit-code", "1", "--python", script_p, "--", "--work-dir", str(wd), "--stage", "finalize-local", "--glb-name", args.glb_name], cwd=str(REPO_ROOT), check=True)
    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import campo_pbr_bake as cpb
    cpb._assemble_pbr_mosaic(wd)
    print("=== Pasto v05 Heavy-Compute Multi-Atlas completado ===", flush=True)


if __name__ == "__main__":
    main()
