#!/usr/bin/env python3
"""t07 otomatis: putus koneksi Jetson saat motor bergerak, lewat `nmcli radio wifi off/on`.

Jalankan DI JETSON, dengan main.py hidup (TEST_LOGGING=1 TEST_TELEMETRY_INTERVAL=0.05).
Env: BASE_URL, TEST_USER, TEST_PASS.

Tiap percobaan (lihat t07_watchdog_protocol.md):
 1. Dari titik awal A, kirim jog panjang (default 3 mm, F30, kira-kira 6 detik) sebagai Pilot.
 2. Setelah 0,8 detik (motor sedang bergerak), matikan Wi-Fi Jetson.
 3. Tunggu --off-s detik, nyalakan Wi-Fi, tunggu Edge dan klien tersambung lagi.
 4. Catat posisi berhenti. Motor harus berhenti sebelum jog selesai (watchdog FEED_HOLD).
 5. Kirim jog kecil 0,1 mm: motor harus bergerak 0,1 mm saja, tanpa melanjutkan sisa jog lama.
 6. Kembali ke A (G90), ganti arah jog untuk percobaan berikutnya.
Wi-Fi SELALU dinyalakan lagi (blok finally). Keluaran: watchdog_trials.csv; watchdog_log.csv dan
telemetry.csv ditulis main.py.
"""
import argparse
import asyncio
import json
import subprocess
import time

from common import DEFAULT_LOG_DIR, append_row, client_ws_url, connect_as_pilot, login


def wifi(on):
    subprocess.run(["nmcli", "radio", "wifi", "on" if on else "off"], check=True, timeout=20)


async def wait_online(base, timeout=120):
    import requests
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if requests.get(f"{base}/api/hardware/telemetry/stats", timeout=5).json().get("edgeOnline"):
                return True
        except Exception:
            pass
        await asyncio.sleep(1)
    return False


class Link:
    def __init__(self, base):
        self.base = base
        self.ws = None
        self.tel = None
        self.task = None

    async def connect(self):
        _, token = login()
        self.ws = await connect_as_pilot(client_ws_url(self.base, token))
        self.tel = None
        self.task = asyncio.create_task(self.reader())

    async def reader(self):
        try:
            async for raw in self.ws:
                if isinstance(raw, bytes) or len(raw) > 200_000:
                    continue
                m = json.loads(raw)
                if m.get("event") == "TELEMETRY_DATA" and m.get("position"):
                    self.tel = m
        except Exception:
            pass

    async def drop(self):
        if self.task:
            self.task.cancel()
        try:
            await asyncio.wait_for(self.ws.close(), 2)
        except Exception:
            pass

    async def send(self, gcode):
        await self.ws.send(json.dumps({"action": "MOVE_MOTOR", "gcode": gcode}))

    def pos(self):
        p = self.tel["position"]
        return float(p["X"]), float(p["Y"])

    async def idle(self, timeout=60):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            await asyncio.sleep(0.3)
            if self.tel and self.tel.get("status") == "Idle":
                now = self.pos()
                if now == last:
                    return True
                last = now
        return False


async def run(args):
    base, _ = login()
    link = Link(base)
    await link.connect()
    await link.idle(20)
    ax, ay = link.pos()
    print(f"Titik awal A: X{ax:.3f} Y{ay:.3f}", flush=True)
    try:
        for trial in range(1, args.trials + 1):
            sign = 1 if trial % 2 else -1
            await link.send(f"G1 X{sign * args.jog:.3f} F{args.feed}")
            await asyncio.sleep(args.cut_after)
            t_cut = time.time_ns()
            wifi(False)
            await link.drop()
            await asyncio.sleep(args.off_s)
            wifi(True)
            t_on = time.time_ns()
            back = await wait_online(base)
            await link.connect()
            await link.idle(30)
            sx, _ = link.pos()
            travelled = (sx - ax) * sign
            stopped_early = travelled < args.jog - 0.01

            # Jog kecil: harus 0,1 mm saja, tanpa sisa jog lama.
            await link.send(f"G1 X{sign * 0.1:.3f} F250")
            await asyncio.sleep(1.0)
            await link.idle(30)
            mx, _ = link.pos()
            small = (mx - sx) * sign
            no_residual = abs(small - 0.1) < 0.02

            append_row(args.log_dir, "watchdog_trials", trial=trial, t_cut_ns=t_cut, t_wifi_on_ns=t_on,
                       edge_back=back, jog_mm=sign * args.jog, travelled_mm=round(travelled, 3),
                       stopped_early=stopped_early, small_move_mm=round(small, 3), no_residual=no_residual)
            print(f"Percobaan {trial}: berhenti setelah {travelled:.3f} dari {args.jog} mm "
                  f"({'berhenti' if stopped_early else 'TIDAK berhenti'}); jog 0,1 mm -> {small:.3f} mm "
                  f"({'tanpa sisa' if no_residual else 'ADA SISA'})", flush=True)

            await link.send("G90")
            await asyncio.sleep(0.3)
            await link.send(f"G1 X{ax:.3f} Y{ay:.3f} F250")
            await asyncio.sleep(1.0)
            await link.idle(60)
    finally:
        wifi(True)
        try:
            await wait_online(base)
            if link.ws is None or link.ws.close_code is not None:
                await link.connect()
            await link.send("G90")
            await asyncio.sleep(0.3)
            await link.send(f"G1 X{ax:.3f} Y{ay:.3f} F250")
            await link.idle(60)
            print(f"Akhir: X{link.pos()[0]:.3f} Y{link.pos()[1]:.3f}", flush=True)
        finally:
            await link.drop()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--jog", type=float, default=3.0, help="mm")
    parser.add_argument("--feed", type=float, default=30.0, help="mm/menit")
    parser.add_argument("--cut-after", type=float, default=0.8, help="detik setelah jog dikirim")
    parser.add_argument("--off-s", type=float, default=8.0, help="lama Wi-Fi mati")
    parser.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
