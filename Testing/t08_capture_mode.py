#!/usr/bin/env python3
"""t08: uji resolusi capture per mode (Devices/camera.py CAPTURE_MODES). Jalankan di Jetson saat
main.py mati (kamera dipakai eksklusif). Tidak menggerakkan motor.

Per mode: buka pipeline, ukur FPS video live selama --stream-s detik, ambil --shots foto (waktu
capture, ukuran berkas, resolusi nyata), rekam CPU proses gst-launch dan total. Lalu bidang
pandang antar-mode dibandingkan: tiap foto dicocokkan dengan mode
1920x1080 lewat SIFT + RANSAC (skala, rotasi, kotak bidang pandang), untuk memeriksa skala µm/px
antar-mode. Butuh sampel bertekstur di bawah lensa.

    ~/venvs/compvis/bin/python Testing/t08_capture_mode.py --out test_logs_t08
Keluaran: <out>/capture_mode.csv, <out>/fov.csv, <out>/foto_<mode>.jpg
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np
import psutil

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from Hardware.Devices import camera as cam  # noqa: E402
from common import ensure_exclusive_hardware  # noqa: E402


def gst_cpu():
    tot = 0.0
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").startswith("gst-launch"):
            try:
                tot += p.cpu_percent(None)
            except psutil.Error:
                pass
    return tot


def measure(mode, args, writer):
    core = cam.IMX477CameraCore()
    core.capture_mode = mode
    t_open = time.monotonic()
    if not core.open():
        writer.writerow({"mode": mode, "catatan": "pipeline gagal dibuka"})
        return None
    open_s = time.monotonic() - t_open
    time.sleep(2.0)  # biarkan eksposur otomatis stabil
    gst_cpu(); psutil.cpu_percent(None)
    n0, t0 = 0, time.monotonic()
    last = core.last_frame_time_ns
    while time.monotonic() - t0 < args.stream_s:
        if core.last_frame_time_ns != last:
            last = core.last_frame_time_ns
            n0 += 1
        time.sleep(0.002)
    fps = n0 / (time.monotonic() - t0)
    cpu_gst, cpu_tot = gst_cpu(), psutil.cpu_percent(None)
    stream_img = core.capture_frame()
    shots = []
    foto = None
    for i in range(args.shots):
        t = time.monotonic()
        jpg = core.capture_still_jpeg()
        dt = (time.monotonic() - t) * 1000
        if jpg is None:
            shots.append((dt, 0, None))
            continue
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        shots.append((dt, len(jpg), img.shape[1::-1]))
        foto = img
        time.sleep(0.5)
    core.close()
    ok = [s for s in shots if s[2]]
    row = {"mode": mode, "buka_pipeline_s": round(open_s, 2),
           "stream_wxh": f"{stream_img.shape[1]}x{stream_img.shape[0]}" if stream_img is not None else "",
           "stream_fps": round(fps, 1), "cpu_gst_pct": round(cpu_gst, 1), "cpu_total_pct": round(cpu_tot, 1),
           "foto_berhasil": f"{len(ok)}/{args.shots}",
           "foto_wxh": f"{ok[0][2][0]}x{ok[0][2][1]}" if ok else "",
           "capture_ms_rata": round(float(np.mean([s[0] for s in ok])), 1) if ok else "",
           "capture_ms_maks": round(float(np.max([s[0] for s in ok])), 1) if ok else "",
           "ukuran_kb_rata": round(float(np.mean([s[1] for s in ok])) / 1024, 1) if ok else "", "catatan": ""}
    writer.writerow(row)
    print(row, flush=True)
    if foto is not None:
        cv2.imwrite(os.path.join(args.out, f"foto_{mode}.jpg"), foto)
    return foto


def fov_compare(ref, img):
    """Skala dan rotasi img terhadap ref (foto mode 1920x1080) dari pencocokan SIFT + RANSAC
    (similaritas 4 DOF), serta kotak bidang pandang ref di dalam img. Skala 2,0 berarti satu
    piksel ref = dua piksel img pada bidang pandang yang sama."""
    g1 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(4000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        return None
    good = [a for a, b in cv2.BFMatcher().knnMatch(d1, d2, k=2) if a.distance < 0.75 * b.distance]
    if len(good) < 4:
        return None
    src = np.float32([k1[g.queryIdx].pt for g in good])
    dst = np.float32([k2[g.trainIdx].pt for g in good])
    A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if A is None:
        return None
    scale = float(np.hypot(A[0, 0], A[1, 0]))
    rot = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
    box = (A @ np.array([[0, 0, 1], [g1.shape[1], g1.shape[0], 1]], dtype=float).T).T.ravel()
    return len(good), int(inl.sum()), round(scale, 4), round(rot, 2), " ".join(str(round(v)) for v in box)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="test_logs_t08")
    ap.add_argument("--modes", default=",".join(cam.CAPTURE_MODES))
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--stream-s", type=float, default=10.0)
    args = ap.parse_args()
    ensure_exclusive_hardware()
    os.makedirs(args.out, exist_ok=True)
    fields = ["mode", "buka_pipeline_s", "stream_wxh", "stream_fps", "cpu_gst_pct", "cpu_total_pct", "foto_berhasil",
              "foto_wxh", "capture_ms_rata", "capture_ms_maks", "ukuran_kb_rata", "catatan"]
    fotos = {}
    with open(os.path.join(args.out, "capture_mode.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for mode in args.modes.split(","):
            fotos[mode] = measure(mode, args, w)
            f.flush()
            time.sleep(1.0)
    ref = fotos.get("1920x1080")
    if ref is not None:
        with open(os.path.join(args.out, "fov.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["mode", "pasangan_cocok", "inlier", "skala_relatif_ke_1920x1080", "rotasi_derajat",
                        "kotak_fov_1920x1080_di_gambar_ini"])
            for mode, img in fotos.items():
                r = fov_compare(ref, img) if img is not None else None
                if r is not None:
                    w.writerow([mode, *r])
                    print("FOV", mode, r, flush=True)


if __name__ == "__main__":
    main()
