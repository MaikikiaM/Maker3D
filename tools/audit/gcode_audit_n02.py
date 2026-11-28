"""
Lamina una malla STL/3MF con perfil real 0.20 mm (Bambu Studio CLI a1_n02)
y audita retracciones, viajes e islas de extrusión en G-code (global y Z > 29 mm).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import tool_paths as tp  # noqa: E402


def parse_gcode_metrics(gcode_text: str, z_thresh: float = 29.0) -> Dict[str, Any]:
    header = gcode_text[:6000]
    summary: Dict[str, Any] = {}
    for pat, key in [
        (r"total estimated time:\s*([^\r\n;]+)", "estimated_time"),
        (r"estimated printing time[^=]*=\s*([^\r\n;]+)", "estimated_time_alt"),
        (r"total layer number:\s*(\d+)", "layer_count"),
        (r"total filament length \[mm\]\s*:\s*([0-9.]+)", "filament_length_mm"),
        (r"total filament weight \[g\]\s*:\s*([0-9.]+)", "filament_weight_g"),
    ]:
        m = re.search(pat, header, flags=re.IGNORECASE)
        if m and key not in summary:
            summary[key] = m.group(1).strip()

    cur_x, cur_y, cur_z = 0.0, 0.0, 0.0
    total_retracts = 0
    total_travels = 0
    total_travel_mm = 0.0

    z_retracts = 0
    z_travels = 0
    z_travel_mm = 0.0
    z_extrusions = 0

    wheat_band_retracts = 0
    wheat_band_travels = 0
    wheat_band_travel_mm = 0.0
    wheat_band_layers: Dict[float, Dict[str, int]] = {}

    re_x = re.compile(r"X(-?[0-9.]+)")
    re_y = re.compile(r"Y(-?[0-9.]+)")
    re_z = re.compile(r"Z(-?[0-9.]+)")
    re_e = re.compile(r"E(-?[0-9.]+)")

    # Bambu/Orca coloca centro de cama ~ (128, 128)
    # Estimamos centro XY de pieza cuando z_z_min -> promedio para localizar Parcelas 2+4 (Y < centro_y)
    bed_cx, bed_cy = 128.0, 128.0
    xs_low, ys_low = [], []
    in_wheat_band = False

    lines = gcode_text.splitlines()
    for ln in lines:
        if ln.startswith(";") or not ln:
            mz_c = re.search(r";\s*(?:Z_HEIGHT:|Z:)\s*([0-9.]+)", ln)
            if mz_c:
                cur_z = float(mz_c.group(1))
            continue
        cmd = ln.split(";", 1)[0].strip()
        if not (cmd.startswith("G0 ") or cmd.startswith("G1 ")):
            continue

        mx, my, mz, me = re_x.search(cmd), re_y.search(cmd), re_z.search(cmd), re_e.search(cmd)
        nx = float(mx.group(1)) if mx else cur_x
        ny = float(my.group(1)) if my else cur_y
        nz = float(mz.group(1)) if mz else cur_z
        de = float(me.group(1)) if me else 0.0

        if 20.0 <= nz <= 24.0 and (mx or my) and de > 0 and len(xs_low) < 500:
            xs_low.append(nx)
            ys_low.append(ny)
            if len(xs_low) == 500:
                bed_cx = sum(xs_low) / len(xs_low)
                bed_cy = sum(ys_low) / len(ys_low)

        dx, dy = nx - cur_x, ny - cur_y
        dist_xy = math.hypot(dx, dy)
        is_retract = (me is not None) and (de < -0.05) and (dist_xy < 1.5)
        is_travel = (dist_xy > 0.05) and (me is None or de <= 0.0)
        is_ext = (dist_xy > 0.01) and (de > 0.0)

        if is_retract:
            total_retracts += 1
        if is_travel:
            total_travels += 1
            total_travel_mm += dist_xy

        if nz > z_thresh:
            if is_retract:
                z_retracts += 1
            if is_travel:
                z_travels += 1
                z_travel_mm += dist_xy
            if is_ext:
                z_extrusions += 1

        if 29.0 <= nz <= 33.8:
            lyr = round(nz, 2)
            st = wheat_band_layers.setdefault(lyr, {"retracts": 0, "travels": 0, "extrusions": 0, "south_retracts": 0})
            if is_retract:
                wheat_band_retracts += 1
                st["retracts"] += 1
                if cur_y < bed_cy - 1.0:
                    st["south_retracts"] += 1
            if is_travel:
                wheat_band_travels += 1
                wheat_band_travel_mm += dist_xy
                st["travels"] += 1
            if is_ext:
                st["extrusions"] += 1

        cur_x, cur_y, cur_z = nx, ny, nz

    south_band_retracts = sum(v["south_retracts"] for v in wheat_band_layers.values())
    max_lyr_retracts = max((v["retracts"] for v in wheat_band_layers.values()), default=0)
    max_south_retracts = max((v["south_retracts"] for v in wheat_band_layers.values()), default=0)
    mean_lyr_retracts = round(wheat_band_retracts / max(len(wheat_band_layers), 1), 1)

    return {
        "slicer_header": summary,
        "total_retractions": total_retracts,
        "total_travels": total_travels,
        "total_travel_m": round(total_travel_mm / 1000.0, 2),
        f"z_gt_{z_thresh}_retractions": z_retracts,
        f"z_gt_{z_thresh}_travels": z_travels,
        f"z_gt_{z_thresh}_travel_m": round(z_travel_mm / 1000.0, 2),
        f"z_gt_{z_thresh}_extrusion_segs": z_extrusions,
        "wheat_band_29_33_8_layers": len(wheat_band_layers),
        "wheat_band_retractions": wheat_band_retracts,
        "wheat_band_travels": wheat_band_travels,
        "wheat_band_travel_m": round(wheat_band_travel_mm / 1000.0, 2),
        "wheat_band_south_parcel24_retractions": south_band_retracts,
        "wheat_band_max_retracts_per_layer": max_lyr_retracts,
        "wheat_band_max_south_retracts_per_layer": max_south_retracts,
        "wheat_band_mean_retracts_per_layer": mean_lyr_retracts,
    }


def _resolve_bambu_json(json_path: Path) -> Dict[str, Any]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    parent = data.get("inherits")
    if parent:
        cand = json_path.parent / f"{parent}.json"
        if cand.exists():
            base = _resolve_bambu_json(cand)
            base.update(data)
            return base
    return data


def main() -> None:
    p = argparse.ArgumentParser(description="Audita laminado real 0.20mm y retracciones G-code.")
    p.add_argument("--input", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--printer", default="a1_n02")
    p.add_argument("--z-thresh", type=float, default=29.0)
    p.add_argument("--reuse-existing", action="store_true")
    args = p.parse_args()

    in_path = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_3mf = out_dir / f"{in_path.stem}_{args.printer}.gcode.3mf"

    slice_elapsed = 0.0
    if not (args.reuse_existing and out_3mf.exists()):
        b = tp.find_bambu_studio()
        exe = b["bambu_studio_exe"]
        prof = b["profiles"][args.printer]
        mach_j = _resolve_bambu_json(Path(prof["machine"]))
        proc_j = _resolve_bambu_json(Path(prof["process"]))
        fila_j = _resolve_bambu_json(Path(prof["filament"]))
        mach_tmp = out_dir / "_resolved_machine.json"
        proc_tmp = out_dir / "_resolved_process.json"
        fila_tmp = out_dir / "_resolved_filament.json"
        mach_tmp.write_text(json.dumps(mach_j, indent=2), encoding="utf-8")
        proc_tmp.write_text(json.dumps(proc_j, indent=2), encoding="utf-8")
        fila_tmp.write_text(json.dumps(fila_j, indent=2), encoding="utf-8")
        if out_3mf.exists():
            out_3mf.unlink()
        t0 = time.time()
        cmd = [
            exe, "--slice", "0", "--debug", "2",
            "--load-settings", f"{mach_tmp};{proc_tmp}",
            "--load-filaments", str(fila_tmp),
            "--export-3mf", str(out_3mf),
            str(in_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=str(out_dir))
        slice_elapsed = round(time.time() - t0, 1)
        if res.returncode != 0 or not out_3mf.exists():
            raise RuntimeError(f"Bambu CLI falló (rc={res.returncode}):\n{res.stderr[-1200:]}\n{res.stdout[-1200:]}")

    with zipfile.ZipFile(out_3mf, "r") as z:
        gcode_txt = z.read("Metadata/plate_1.gcode").decode("utf-8", errors="replace")

    metrics = parse_gcode_metrics(gcode_txt, z_thresh=args.z_thresh)
    metrics["slice_elapsed_s"] = slice_elapsed
    metrics["sliced_3mf"] = str(out_3mf)
    rep_p = out_dir / "gcode_audit_n02.json"
    rep_p.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
