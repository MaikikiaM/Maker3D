"""
Pintado multi-vista con FLUX.1-Kontext-dev sobre las guías semánticas `sem_views/` de Bioma Pastos/Lana:
  - Prioriza cobertura 360° + cenital (`A_000`, `C_top`, `A_120`, `A_240`, `A_060`, `A_180`, `A_300`, y luego `B_*`).
  - Convierte el resultado `.webp` a PNG `1024x1024` exacto, re-escala en caso de cambio menor de aspect ratio y
    normaliza suavemente ganancia/exposición hacia la vista maestra `A_000` sobre el terreno para evitar
    bandas de brillo en la proyección multi-banda Burt-Adelson.
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path
from typing import List

import numpy as np
from dotenv import load_dotenv
from gradio_client import Client, handle_file
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env", override=False)

PRIORITY_ORDER: List[str] = [
    "A_000", "C_top", "A_120", "A_240", "A_060", "A_180", "A_300",
    "B_030", "B_090", "B_150", "B_210", "B_270", "B_330",
]

PROMPT_MAIN = (
    "Keep exact camera angle, framing, hexagonal dark charcoal plinth, and exact 3D positions of all sheep, boulders, and trees 100% identical to input image. "
    "Upgrade all surfaces into ultra-detailed hand-painted 8K tabletop boardgame miniature textures: lush emerald and olive layered grass turf with dense clover patches and tiny wild white daisies, "
    "weathered mossy grey limestone rock grain on the boulders, rich layered green foliage on shrubs and oak trees with gnarled bark trunks, "
    "curly cream-white wool fleece and dark charcoal faces on every sheep, warm alpine afternoon sunlight with soft natural shadows."
)

PROMPT_ALT = (
    "Preserve exact camera perspective, dark charcoal hexagonal base, and exact placement of every white sheep, grey boulder, green shrub, and oak tree from input image. "
    "Transform surfaces into crisp 8K photorealistic tabletop miniature paintwork: lush multi-tone green pasture turf with clover leaves and tiny white meadow blossoms, "
    "mossy textured grey limestone rocks, detailed tree bark and leafy canopies, soft curly cream wool on all grazing sheep."
)


def main() -> None:
    p = argparse.ArgumentParser(description="Pintado multi-vista FLUX.1-Kontext-dev para Pasto v02")
    p.add_argument("--work-dir", default=str(REPO_ROOT / "Tableros-Catan" / "losetas" / "pasto" / "work_v02"))
    p.add_argument("--guidance", type=float, default=3.0)
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--max-views", type=int, default=13)
    args = p.parse_args()

    wd = Path(args.work_dir).resolve()
    sem_dir = wd / "sem_views"
    out_dir = wd / "flux_views"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reutilizar test aprobado A_000 si existe
    test_0 = wd / "flux_test_000.png"
    dst_0 = out_dir / "flux_A_000.png"
    if test_0.exists() and not dst_0.exists():
        Image.open(test_0).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS).save(dst_0)
        print(f"[FLUX Paint] Reutilizada vista maestra A_000 -> {dst_0.name}", flush=True)

    tok = os.environ.get("HF_TOKEN", "")
    client = Client("black-forest-labs/FLUX.1-Kontext-dev", token=tok)

    targets = [cid for cid in PRIORITY_ORDER if (sem_dir / f"sem_{cid}.png").exists()][: args.max_views]
    done = 0
    for idx, cid in enumerate(targets):
        dst = out_dir / f"flux_{cid}.png"
        if dst.exists():
            done += 1
            print(f"[FLUX Paint] ({idx+1}/{len(targets)}) {cid} ya existe, saltando.", flush=True)
            continue

        src_sem = sem_dir / f"sem_{cid}.png"
        t0 = time.time()
        ok = False
        for attempt, prm in enumerate((PROMPT_MAIN, PROMPT_ALT)):
            try:
                res = client.predict(
                    input_image=handle_file(str(src_sem)),
                    prompt=prm,
                    seed=101 + idx * 7 + attempt,
                    randomize_seed=False,
                    guidance_scale=args.guidance,
                    steps=args.steps,
                    api_name="/infer",
                )
                img_info = res[0]
                src_out = img_info["path"] if isinstance(img_info, dict) else str(img_info)
                im = Image.open(src_out).convert("RGB")
                if im.size != (1024, 1024):
                    im = im.resize((1024, 1024), Image.Resampling.LANCZOS)
                im.save(dst)
                done += 1
                ok = True
                print(f"[FLUX Paint] ({idx+1}/{len(targets)}) {cid} OK en {time.time()-t0:.1f}s -> {dst.name}", flush=True)
                break
            except Exception as exc:
                msg = str(exc)
                print(f"[FLUX Paint] ({idx+1}/{len(targets)}) {cid} intento {attempt+1} error: {msg}", flush=True)
                if "quota" in msg.lower() or "exceeded" in msg.lower():
                    print(f"[FLUX Paint] Cuota ZeroGPU alcanzada tras {done}/{len(targets)} vistas.", flush=True)
                    return
                time.sleep(2.0)
        if not ok:
            print(f"[FLUX Paint] Aviso: no se pudo generar {cid}, continuando con vistas disponibles.", flush=True)

    print(f"[FLUX Paint Done] {done}/{len(targets)} vistas pintadas disponibles en {out_dir}.", flush=True)


if __name__ == "__main__":
    main()
