"""
Orquestador Zero-Idle GPU (4 Fases) para horneado PBR Multi-Atlas 3x4K de Bioma Montaña v08:
  - Fase 1 (PC Local, 0 créditos): `montana_pbr_bake.py --stage prep-local` + paquete tar.
  - Fase 2 (Drive Staging, GPU APAGADA = 0 créditos): subida resumable a `Maker3D_Colab_Staging`.
  - Fase 3 (Colab NVIDIA OPTIX): descarga Drive + `--stage gpu-bake-only --device gpu`
    + subida Drive + `delete_runtime()` inmediato ANTES de descargar al PC local.
  - Fase 4 (PC Local, 0 créditos): descarga Drive + limpieza Drive + `--stage finalize-local`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "colab"))
sys.path.insert(0, str(REPO_ROOT / "tools"))
import colab_api_runner as cr  # noqa: E402
import drive_staging as ds  # noqa: E402
import tool_paths as tp  # noqa: E402


def _build_remote_script(
    oauth_token: str,
    file_id: str,
    sha256: str,
    staging_folder_id: str,
    alb_res: int,
    orm_res: int,
) -> str:
    helpers = ds.build_remote_drive_helpers_code()
    return f"""
import json, os, shutil, subprocess, tarfile, threading, time
from pathlib import Path

stop_telem = threading.Event()
def _telem_loop():
    while not stop_telem.is_set():
        try:
            smi = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                text=True,
            ).strip().splitlines()[0].split(",")
            print(f"[TELEM] GPU={{smi[0].strip()}} util={{smi[1].strip()}}% vram={{smi[2].strip()}}/{{smi[3].strip()}}MiB temp={{smi[4].strip()}}C", flush=True)
        except Exception as e:
            print("[TELEM_ERR]", e, flush=True)
        stop_telem.wait(4.0)

threading.Thread(target=_telem_loop, daemon=True).start()
{helpers}
try:
    t0 = time.time()
    run_dir = Path("/content/montana_v08")
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    bdir = Path("/content/blender-5.3.0-linux-x64")
    bbin = bdir / "blender"
    if not bbin.exists():
        print("[STAGE] Instalando Blender 5.3.0 Linux x64...", flush=True)
        tgz = Path("/content/blender53.tar.xz")
        subprocess.run(["wget", "-q", "-O", str(tgz), "https://download.blender.org/release/Blender5.3/blender-5.3.0-linux-x64.tar.xz"], check=True)
        subprocess.run(["tar", "-xf", str(tgz), "-C", "/content"], check=True)
        tgz.unlink()
    subprocess.run("apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y libxrender1 libxi6 libxxf86vm1 libxfixes3 libgl1 libxkbcommon0 > /dev/null", shell=True, check=True)

    in_tar = run_dir / "montana_in.tar"
    print("[STAGE] Descargando insumos desde Drive...", flush=True)
    _drive_download("{oauth_token}", "{file_id}", str(in_tar), "{sha256}")
    with tarfile.open(in_tar, "r:*") as tf:
        tf.extractall(run_dir)
    in_tar.unlink()

    cmd = [
        str(bbin), "-b", "--python-exit-code", "1",
        "--python", str(run_dir / "tools/blender/montana_pbr_bake.py"),
        "--",
        "--work-dir", str(run_dir / "work_v08"),
        "--src-dir", str(run_dir / "work"),
        "--stage", "gpu-bake-only",
        "--device", "gpu",
        "--alb-res", "{alb_res}",
        "--orm-res", "{orm_res}",
    ]
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, errors="replace")
    for ln in p.stdout:
        print("[BLENDER] " + ln.rstrip(), flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Blender montana gpu-bake-only falló (rc={{rc}})")

    files_to_pack = [
        "baked_summits_albedo.png", "baked_summits_normal.png", "baked_summits_orm.png",
        "baked_cliffs_albedo.png", "baked_cliffs_normal.png", "baked_cliffs_orm.png",
        "baked_valley_albedo.png", "baked_valley_normal.png", "baked_valley_orm.png",
        "audit_ortho_pbr.png", "pbr_valley_closeup.png", "pbr_peaks_closeup.png",
        "pbr_views/pbr_000.png", "pbr_views/pbr_060.png", "pbr_views/pbr_120.png",
        "pbr_views/pbr_180.png", "pbr_views/pbr_240.png", "pbr_views/pbr_300.png",
    ]
    w = run_dir / "work_v08"
    existing = [f for f in files_to_pack if (w / f).exists()]
    out_tar = Path("/content/montana_v08_out.tar.gz")
    subprocess.run(["tar", "--use-compress-program=gzip -1", "-cf", str(out_tar), "-C", str(w)] + existing, check=True)
    meta = _drive_upload("{oauth_token}", str(out_tar), "{staging_folder_id}", f"montana_v08_out_{{int(time.time())}}.tar.gz")
    out_tar.unlink()
    shutil.rmtree(run_dir, ignore_errors=True)
    meta["gpu_elapsed_s"] = round(time.time() - t0, 1)
    print("OUT_MANIFEST:" + json.dumps(meta), flush=True)
finally:
    stop_telem.set()
"""


def main() -> None:
    p = argparse.ArgumentParser(description="Colab Zero-Idle Bake para Montaña v08 Multi-Atlas 3x4K")
    p.add_argument("--work-dir", default=str(REPO_ROOT / "Tableros-Catan" / "losetas" / "montana" / "work_v08"))
    p.add_argument("--src-dir", default=str(REPO_ROOT / "Tableros-Catan" / "losetas" / "montana" / "work"))
    p.add_argument("--alb-res", type=int, default=4096)
    p.add_argument("--orm-res", type=int, default=2048)
    p.add_argument("--glb-name", default="tile_pbr_v08.glb")
    p.add_argument("--skip-prep", action="store_true")
    args = p.parse_args()

    wd = Path(args.work_dir).resolve()
    sd = Path(args.src_dir).resolve()
    blender_exe = tp.find_blender()

    if not args.skip_prep or not (wd / "montana_gpu_bake.blend").exists():
        print("[Fase 1] Ejecutando prep-local para Montaña v08 (0 créditos Colab)...", flush=True)
        res = subprocess.run(
            [blender_exe, "-b", "--python-exit-code", "1",
             "--python", str(REPO_ROOT / "tools/blender/montana_pbr_bake.py"),
             "--", "--work-dir", str(wd), "--src-dir", str(sd), "--stage", "prep-local"],
            cwd=str(REPO_ROOT), text=True, encoding="utf-8", errors="replace",
        )
        if res.returncode != 0:
            raise RuntimeError(f"prep-local falló (rc={res.returncode})")

    scratch = wd / "_colab_tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    in_tar = scratch / "montana_v08_in.tar"
    with tarfile.open(in_tar, "w") as tf:
        for rel in ("montana_gpu_bake.blend", "plinth_albedo_1k.png"):
            if (wd / rel).exists():
                tf.add(wd / rel, arcname=f"work_v08/{rel}")
        for rel in ("baked_albedo.png", "macro_hp_height_8k.png", "plinth_albedo_1k.png"):
            if (sd / rel).exists():
                tf.add(sd / rel, arcname=f"work/{rel}")
        for rel in ("tools/blender/montana_pbr_bake.py", "tools/blender/macro_bake_helpers.py"):
            tf.add(REPO_ROOT / rel, arcname=rel)
    print(f"[Fase 1] Paquete {in_tar.name} = {in_tar.stat().st_size / (1024*1024):.1f} MB", flush=True)

    creds = cr.get_credentials(interactive=False, require_drive=True)
    proj = cr._read_project_id()

    print("[Fase 2] Subiendo paquete a Drive con GPU APAGADA (0 créditos)...", flush=True)
    folder_id = ds.ensure_staging_folder(creds)
    in_meta = ds.upload_staging_file(creds, in_tar, folder_id=folder_id)
    in_tar.unlink(missing_ok=True)

    out_manifest: Dict[str, Any] = {}
    rt_name = ""
    try:
        specs = cr.list_runtime_specs(creds, proj)
        candidates = cr.rank_gpu_specs(specs, accel_req="auto", prefer_highmem=True)
        rt = None
        for attempt in range(2):
            for spec_key in candidates:
                try:
                    print(f"[Fase 3] Provisionando GPU Colab (intento {attempt + 1}/2): {spec_key}...", flush=True)
                    rt = cr.create_runtime(creds, proj, spec_key)
                    break
                except Exception as exc:
                    print(f"  Sin disponibilidad {spec_key.get('accelerator')}: {exc}", flush=True)
            if rt is not None:
                break
            if attempt < 1:
                time.sleep(15)
        if rt is None:
            raise RuntimeError("No se pudo provisionar ninguna GPU Colab.")
        rt_name = rt["name"]
        conn = cr.get_runtime(creds, proj, rt_name)["connectionInfo"]
        fresh_tok = ds._auth_token(creds)
        remote_code = _build_remote_script(fresh_tok, in_meta["file_id"], in_meta["sha256"], folder_id, args.alb_res, args.orm_res)

        def _cb(stream: str, line: str) -> None:
            if line.startswith("OUT_MANIFEST:"):
                out_manifest.update(json.loads(line[len("OUT_MANIFEST:"):]))
            print(line, flush=True)

        rc = cr.execute_jupyter_code(conn, remote_code, timeout_s=3600, line_cb=_cb)
        if rc != 0 or not out_manifest.get("file_id"):
            raise RuntimeError(f"Colab GPU bake falló (rc={rc}, out_manifest={out_manifest})")
    finally:
        if rt_name:
            print(f"[Fase 3] Ejecutando DeleteRuntime inmediato ANTES de descargar ({rt_name})...", flush=True)
            cr.delete_runtime(creds, proj, rt_name)
            rem = cr.list_runtimes(creds, proj)
            print(f"[Fase 3] Runtimes activos tras DeleteRuntime: {[r.get('name') for r in rem]}", flush=True)
        ds.delete_staging_file(creds, in_meta["file_id"])

    out_tar = scratch / "montana_v08_out.tar.gz"
    print("[Fase 4] Descargando mapas 3x4K desde Drive (GPU apagada = 0 créditos)...", flush=True)
    try:
        ds.download_staging_file(creds, out_manifest["file_id"], out_tar, expected_sha256=out_manifest.get("sha256"))
    finally:
        ds.delete_staging_file(creds, out_manifest["file_id"])
    with tarfile.open(out_tar, "r:gz") as tf:
        tf.extractall(wd)
    out_tar.unlink(missing_ok=True)

    print(f"[Fase 4] Ejecutando finalize-local -> {args.glb_name} (0 créditos)...", flush=True)
    res2 = subprocess.run(
        [blender_exe, "-b", "--python-exit-code", "1",
         "--python", str(REPO_ROOT / "tools/blender/montana_pbr_bake.py"),
         "--", "--work-dir", str(wd), "--src-dir", str(sd), "--stage", "finalize-local", "--glb-name", args.glb_name],
        cwd=str(REPO_ROOT), text=True, encoding="utf-8", errors="replace",
    )
    if res2.returncode != 0:
        raise RuntimeError(f"finalize-local falló (rc={res2.returncode})")

    sys.path.insert(0, str(REPO_ROOT / "tools" / "blender"))
    import campo_pbr_bake as cpb
    cpb._assemble_pbr_mosaic(wd)
    print("=== Montaña v08 Multi-Atlas 3x4K completado con Zero-Idle GPU ===", flush=True)


if __name__ == "__main__":
    main()
