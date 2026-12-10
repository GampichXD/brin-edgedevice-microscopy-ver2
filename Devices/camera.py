import cv2
import platform
import os
import threading
import time
import subprocess
import struct
import atexit
import re
from datetime import datetime

FRAME_STALE_NS = 5_000_000_000  # frame lebih tua dari ini berarti pipeline kamera sudah mati
SAFE_CAPTURE_NAME = re.compile(r"[A-Za-z0-9._-]+\.(jpg|jpeg|png)")

# Resolusi hasil capture yang bisa dipilih Admin. Nilai: (mode sensor w, h, fps,
# ukuran stream w, h, ukuran foto penuh atau None). Video live selalu diperkecil oleh
# nvvidconv (hardware) supaya FPS tetap; foto resolusi penuh lewat cabang kedua pipeline yang
# dikompres FULL_RATE kali per detik (jpegenc di CPU: ~140 ms per foto 4032x3040).
# "1280x720" = perilaku lama: foto = frame stream, tanpa cabang kedua.
CAPTURE_MODES = {
    "1280x720": (1920, 1080, 30, 1280, 720, None),
    "1920x1080": (1920, 1080, 30, 1280, 720, (1920, 1080)),
    "3840x2160": (3840, 2160, 30, 1280, 720, (3840, 2160)),
    "4032x3040": (4032, 3040, 21, 1280, 960, (4032, 3040)),
}
DEFAULT_CAPTURE_MODE = "1280x720"
FULL_RATE = 2              # foto resolusi penuh per detik
FULL_JPEG_QUALITY = 90
# Foto penuh harus dibaca sedikitnya selama ini setelah perintah capture datang, supaya
# frame-nya diambil SETELAH perintah (bukan saat meja masih bergetar): waktu antre +
# konversi + kompresi pipeline sekitar 150-250 ms.
FULL_FRESH_AFTER_S = 0.3
FULL_WAIT_TIMEOUT_S = 3.0
MODE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "capture_mode.json")


def load_capture_mode():
    """Mode tersimpan di Jetson (bertahan setelah reboot); bawaan bila tidak ada/rusak."""
    try:
        import json
        with open(MODE_FILE) as f:
            mode = json.load(f).get("mode")
        return mode if mode in CAPTURE_MODES else DEFAULT_CAPTURE_MODE
    except Exception:
        return DEFAULT_CAPTURE_MODE


def save_capture_mode(mode):
    import json
    tmp = MODE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"mode": mode}, f)
    os.replace(tmp, MODE_FILE)

class IMX477CameraCore:
    def __init__(self, sensor_id=0, width=1280, height=720, fps=30):
        self.sensor_id = sensor_id
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None
        self.shutter_speed = None
        self.iso = None
        self.applying = False  # True selama pipeline di-restart untuk pengaturan baru
        self.proc = None
        self.capture_mode = load_capture_mode()
        # Cabang foto resolusi penuh (mode selain 1280x720).
        self.full_jpeg = None
        self.full_time_ns = None
        self.full_lock = threading.Lock()
        self.full_cond = threading.Condition(self.full_lock)
        self._full_r = None
        self.full_thread = None

        # Threading untuk live streaming anti-blocking
        self.jpeg_frame = None   # Menyimpan JPEG bytes mentah (sudah terkompresi)
        self.last_frame_time_ns = None  # epoch ns saat jpeg_frame terakhir diambil dari kamera
        self.started = False
        self.read_lock = threading.Lock()
        self.thread = None

        # Mendaftarkan pembersihan otomatis saat script mati
        atexit.register(self.close)

    def open(self):
        """Membuka lensa hardware kamera secara eksklusif dan menyalakan background thread."""
        if self.started:
            return True

        current_os = platform.system()
        try:
            if current_os == "Windows":
                print("[CORE CAMERA] Berjalan di Windows. Mengunci Webcam Laptop via DirectShow...")
                self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                if not self.cap.isOpened():
                    print("[CORE CAMERA WARNING] DirectShow gagal, mencoba default backend...")
                    self.cap = cv2.VideoCapture(0)
                
                if not self.cap.isOpened():
                    print("[CORE CAMERA ERROR] Gagal membuka kamera di Windows.")
                    return False

                self.started = True
                self.thread = threading.Thread(target=self._update_loop_opencv, daemon=True)
                self.thread.start()
                print("[CORE CAMERA SUCCESS] Webcam berhasil dibuka (Windows mode).")
                return True
            
            else:
                # Jetson Linux: Gunakan GStreamer + jpegenc → pipe.
                # Coba maksimal 2x; di antara percobaan, reset nvargus-daemon
                # untuk melepas sensor yang mungkin 'bocor' dari sesi sebelumnya.
                for attempt in (1, 2):
                    first_frame = self._spawn_gst_pipeline()
                    if first_frame is not None:
                        with self.read_lock:
                            self.jpeg_frame = first_frame
                            self.last_frame_time_ns = time.time_ns()
                        self.started = True
                        self.thread = threading.Thread(target=self._update_loop_gst, daemon=True)
                        self.thread.start()
                        if self._full_r is not None:
                            self.full_thread = threading.Thread(target=self._update_loop_full, daemon=True)
                            self.full_thread.start()
                        print("[CORE CAMERA SUCCESS] IMX477 terhubung, frame JPEG mengalir ke buffer.")
                        return True

                    print(f"[CORE CAMERA ERROR] Percobaan {attempt}/2 gagal mendapat frame.")
                    self._kill_gst_proc(hard=True)
                    if attempt == 1:
                        self._reset_nvargus_daemon()

                print("[CORE CAMERA ERROR] Kamera tetap tidak bisa dibuka. "
                      "Jalankan manual: sudo systemctl restart nvargus-daemon")
                return False

        except Exception as e:
            print(f"[CORE CAMERA CRITICAL ERROR] Gagal membuka kamera: {e}")
            import traceback; traceback.print_exc()
            return False

    def _gst_command(self, full_fd=None):
        # Injeksi exposure & gain dari pengaturan kamera (shutter µs, ISO).
        src = ["nvarguscamerasrc", f"sensor-id={self.sensor_id}"]
        if self.shutter_speed:
            ns = int(float(self.shutter_speed)) * 1000  # µs -> ns
            src.append(f"exposuretimerange={ns} {ns}")
            src.append("aelock=true")
        if self.iso:
            g = max(1.0, min(22.0, float(self.iso) / 100.0))   # ISO ~-> analog gain
            src.append(f"gainrange={g:.2f} {g:.2f}")
            src.append("aelock=true")
        sw, sh, sfps, vw, vh, full = CAPTURE_MODES.get(self.capture_mode, CAPTURE_MODES[DEFAULT_CAPTURE_MODE])
        self.width, self.height = vw, vh
        caps = f"video/x-raw(memory:NVMM),width={sw},height={sh},framerate={sfps}/1,format=NV12"
        stream = [
            "queue", "max-size-buffers=2", "leaky=2", "!",
            "nvvidconv", "!",
            f"video/x-raw,width={vw},height={vh},format=(string)I420", "!",
            "queue", "max-size-buffers=2", "leaky=2", "!",
            "jpegenc", "quality=80", "!",
            "queue", "max-size-buffers=2", "leaky=2", "!",
            "multipartmux", "boundary=FRAME", "!",
            "fdsink", "fd=1", "sync=false",
        ]
        if full is None or full_fd is None:
            return ["gst-launch-1.0", "-q", *src, "!", caps, "!", *stream]
        fw, fh = full
        return [
            "gst-launch-1.0", "-q", *src, "!", caps, "!", "tee", "name=t",
            "t.", "!", *stream,
            "t.", "!", "queue", "max-size-buffers=1", "leaky=2", "!",
            "videorate", "drop-only=true", f"max-rate={FULL_RATE}", "!",
            "nvvidconv", "!",
            f"video/x-raw,width={fw},height={fh},format=(string)I420", "!",
            "queue", "max-size-buffers=1", "leaky=2", "!",
            "jpegenc", f"quality={FULL_JPEG_QUALITY}", "!",
            "multipartmux", "boundary=FULL", "!",
            "fdsink", f"fd={full_fd}", "sync=false",
        ]

    def _spawn_gst_pipeline(self):
        """Jalankan gst-launch dan kembalikan frame JPEG pertama (atau None)."""
        # Hanya SIGINT (tidak pernah SIGKILL) ke gst-launch lama supaya
        # nvargus-daemon sempat melepas sensor dengan bersih.
        subprocess.run(["killall", "-2", "gst-launch-1.0"],
                       stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        time.sleep(3.0)  # beri argus daemon waktu melepas & re-enumerate sensor

        full = CAPTURE_MODES.get(self.capture_mode, CAPTURE_MODES[DEFAULT_CAPTURE_MODE])[5]
        print(f"[CORE CAMERA] Membuka IMX477 via GStreamer JPEG-pipe (Sensor ID: {self.sensor_id}, "
              f"mode capture {self.capture_mode})...")
        if full is None:
            self.proc = subprocess.Popen(self._gst_command(), stdout=subprocess.PIPE,
                                         stderr=None, bufsize=0)
        else:
            # Pipa kedua untuk foto resolusi penuh; ujung tulisnya diwariskan ke gst-launch.
            r, w = os.pipe()
            try:
                self.proc = subprocess.Popen(self._gst_command(full_fd=w), stdout=subprocess.PIPE,
                                             stderr=None, bufsize=0, pass_fds=(w,))
            finally:
                os.close(w)
            self._full_r = os.fdopen(r, "rb", buffering=0)
            with self.full_lock:
                self.full_jpeg = None
                self.full_time_ns = None
        return self._read_one_multipart_frame(timeout=8.0)

    def _kill_gst_proc(self, hard=False):
        """Hentikan proses gst-launch milik instance ini. SIGINT dulu (EOS bersih),
        SIGKILL hanya bila hard=True dan proses membandel."""
        if self.proc is None:
            return
        import signal as _signal
        try:
            if self.proc.stdout:
                try:
                    self.proc.stdout.close()  # kirim EOF ke fdsink -> pipeline EOS
                except Exception:
                    pass
            self.proc.send_signal(_signal.SIGINT)
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    if hard:
                        print("[CORE CAMERA WARNING] gst-launch tidak merespons, SIGKILL. "
                              "nvargus-daemon mungkin perlu di-restart.")
                        self.proc.kill()
        finally:
            self.proc = None

    def _reset_nvargus_daemon(self):
        """Best-effort restart nvargus-daemon untuk melepas sensor yang 'bocor'.
        Butuh sudo tanpa password (tambahkan rule sudoers) agar berjalan otomatis."""
        print("[CORE CAMERA] Mereset nvargus-daemon untuk melepas sensor...")
        # Pastikan tidak ada klien gst yang menahan socket saat daemon direstart.
        subprocess.run(["killall", "-9", "gst-launch-1.0"],
                       stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        for cmd in (["sudo", "-n", "systemctl", "restart", "nvargus-daemon"],
                    ["systemctl", "restart", "nvargus-daemon"]):
            try:
                r = subprocess.run(cmd, stderr=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, timeout=15)
                if r.returncode == 0:
                    time.sleep(5.0)  # daemon butuh beberapa detik untuk enumerasi sensor CSI
                    return True
            except Exception:
                pass
        print("[CORE CAMERA WARNING] Gagal restart nvargus-daemon otomatis "
              "(perlu 'sudo NOPASSWD' untuk systemctl). Jika kamera tetap gagal, "
              "channel VI kernel kemungkinan bocor — perlu reboot Jetson.")
        return False

    def _read_one_multipart_frame(self, timeout=5.0):
        """Membaca satu frame JPEG dari multipart/x-mixed-replace stream.
        Format: --FRAME\r\nContent-Type: image/jpeg\r\nContent-Length: N\r\n\r\n<data>\r\n
        """
        if self.proc is None or self.proc.stdout is None:
            return None

        start = time.time()
        buf = b""
        
        # Import fcntl for non-blocking read
        import fcntl
        import select

        fd = self.proc.stdout.fileno()
        # Set non-blocking
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)

        try:
            while time.time() - start < timeout:
                # Wait for data with timeout
                ready, _, _ = select.select([self.proc.stdout], [], [], 0.5)
                if not ready:
                    if self.proc.poll() is not None:
                        print("[CORE CAMERA ERROR] GStreamer process exited unexpectedly.")
                        return None
                    continue

                chunk = self.proc.stdout.read(4096)
                if not chunk:
                    continue
                buf += chunk

                # Look for JPEG magic bytes: FF D8 ... FF D9
                start_idx = buf.find(b'\xff\xd8')
                if start_idx == -1:
                    # Keep last few bytes in case marker spans chunks
                    buf = buf[-4:]
                    continue

                end_idx = buf.find(b'\xff\xd9', start_idx + 2)
                if end_idx == -1:
                    # Frame not complete yet, keep reading
                    continue

                # Extract JPEG bytes
                jpeg_bytes = buf[start_idx:end_idx + 2]
                return jpeg_bytes

        except Exception as e:
            print(f"[CORE CAMERA] Frame read error: {e}")
        
        return None

    def _update_loop_gst(self):
        """Loop internal thread: terus membaca frame JPEG dari GStreamer pipe."""
        sleep_time = 1.0 / self.fps
        
        while self.started:
            try:
                frame = self._read_one_multipart_frame(timeout=2.0)
                if frame is not None:
                    with self.read_lock:
                        self.jpeg_frame = frame
                        self.last_frame_time_ns = time.time_ns()
                else:
                    # GStreamer mungkin putus
                    if self.proc and self.proc.poll() is not None:
                        print("[CORE CAMERA WARNING] GStreamer process mati, menghentikan loop.")
                        break
                    time.sleep(sleep_time)
            except Exception as e:
                print(f"[CORE CAMERA STREAM ERROR] {e}")
                time.sleep(0.1)

    def _update_loop_opencv(self):
        """Loop internal thread untuk OpenCV VideoCapture (Windows)."""
        while self.started and self.cap is not None:
            success, frame = self.cap.read()
            if success:
                cv2.putText(frame, "WEBCAM LAPTOP (MOCK IMX477)", (30, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                ret, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret:
                    with self.read_lock:
                        self.jpeg_frame = buf.tobytes()
                        self.last_frame_time_ns = time.time_ns()
            else:
                time.sleep(0.02)
            time.sleep(1.0 / self.fps)

    def _update_loop_full(self):
        """Thread pembaca foto resolusi penuh dari pipa kedua (format multipart JPEG)."""
        f = self._full_r
        buf = b""
        while self.started and f is not None:
            try:
                chunk = f.read(262144)
            except Exception:
                break
            if not chunk:
                break  # pipeline ditutup
            buf += chunk
            while True:
                a = buf.find(b"\xff\xd8")
                if a < 0:
                    buf = buf[-4:]
                    break
                b = buf.find(b"\xff\xd9", a + 2)
                if b < 0:
                    buf = buf[a:]
                    break
                jpeg = buf[a:b + 2]
                buf = buf[b + 2:]
                with self.full_cond:
                    self.full_jpeg = jpeg
                    self.full_time_ns = time.time_ns()
                    self.full_cond.notify_all()

    def full_resolution(self):
        """(lebar, tinggi) foto hasil capture untuk mode aktif."""
        full = CAPTURE_MODES.get(self.capture_mode, CAPTURE_MODES[DEFAULT_CAPTURE_MODE])[5]
        return full or (self.width, self.height)

    def capture_still_jpeg(self, timeout=FULL_WAIT_TIMEOUT_S):
        """JPEG untuk disimpan sebagai foto. Mode 1280x720: frame stream terbaru (seperti
        dulu). Mode lain: foto resolusi penuh yang diambil SETELAH perintah ini dipanggil;
        None kalau tidak tiba dalam batas waktu (tidak pernah diganti resolusi lain)."""
        if CAPTURE_MODES.get(self.capture_mode, CAPTURE_MODES[DEFAULT_CAPTURE_MODE])[5] is None:
            return self.capture_jpeg_bytes()
        after = time.time_ns() + int(FULL_FRESH_AFTER_S * 1e9)
        deadline = time.monotonic() + timeout
        with self.full_cond:
            while self.full_time_ns is None or self.full_time_ns < after:
                left = deadline - time.monotonic()
                if left <= 0:
                    print(f"[CORE CAMERA ERROR] Foto resolusi penuh ({self.capture_mode}) tidak tiba "
                          f"dalam {timeout:.1f} s.")
                    return None
                self.full_cond.wait(left)
            return self.full_jpeg

    def set_capture_mode(self, mode):
        """Ganti resolusi capture (restart pipeline ~2-3 s). Mode disimpan di Jetson. Kalau
        pipeline gagal dengan mode baru, kembali ke mode sebelumnya. True kalau berlaku."""
        if mode not in CAPTURE_MODES:
            print(f"[CORE CAMERA ERROR] Mode capture tidak dikenal: {mode}")
            return False
        prev = self.capture_mode
        if mode == prev and self.started:
            return True
        self.capture_mode = mode
        if self.cap is not None:  # Windows/OpenCV: tidak ada mode sensor, cukup dicatat
            save_capture_mode(mode)
            return True
        self.applying = True
        try:
            print(f"[CORE CAMERA] Mengganti mode capture {prev} -> {mode} (restart pipeline)...")
            if self.started or self.proc is not None:
                self.close()
                time.sleep(0.6)
            if self.open():
                save_capture_mode(mode)
                return True
            print(f"[CORE CAMERA ERROR] Pipeline gagal pada mode {mode}; kembali ke {prev}.")
            self.capture_mode = prev
            self.close()
            time.sleep(0.6)
            self.open()
            return False
        finally:
            self.applying = False

    def capture_frame(self):
        """Mengambil satu frame teranyar sebagai numpy array BGR.
        Decode dari JPEG bytes yang tersimpan di buffer.
        """
        if not self.started:
            return None

        with self.read_lock:
            jpeg_bytes = self.jpeg_frame

        if jpeg_bytes is None:
            return None

        try:
            import numpy as np
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return frame
        except Exception as e:
            print(f"[CORE CAMERA] Decode error: {e}")
            return None

    def is_alive(self) -> bool:
        """True kalau kamera benar-benar masih menghasilkan frame baru."""
        if not self.started or self.last_frame_time_ns is None:
            return False
        return time.time_ns() - self.last_frame_time_ns < FRAME_STALE_NS

    def reopen(self) -> bool:
        self.close()
        return bool(self.open())

    def capture_jpeg_bytes(self):
        """Mengambil JPEG bytes langsung (tanpa perlu decode ke numpy).
        Lebih efisien untuk streaming via WebSocket.
        """
        if not self.started:
            return None
        with self.read_lock:
            return self.jpeg_frame

    def apply_settings(self, shutter_speed=None, iso=None, reset=False):
        """Terapkan shutter (µs) dan ISO apa adanya; reset=True = otomatis. Kalau pipeline
        gagal start dengan nilai baru, kembali ke nilai sebelumnya supaya kamera tidak mati.
        Mengembalikan True kalau nilai baru berlaku."""
        prev = (self.shutter_speed, self.iso)
        if reset:  # kembali ke eksposur otomatis, seperti saat main.py baru dinyalakan
            self.shutter_speed = self.iso = None
        if shutter_speed is not None:
            self.shutter_speed = int(float(shutter_speed))
        if iso is not None:
            self.iso = int(float(iso))

        # Windows/OpenCV: coba set properti langsung.
        if self.cap is not None:
            try:
                if self.shutter_speed:
                    self.cap.set(cv2.CAP_PROP_EXPOSURE, self.shutter_speed)
                if self.iso:
                    self.cap.set(cv2.CAP_PROP_GAIN, self.iso)
            except Exception:
                pass
            return True

        # Jetson/GStreamer: exposure/gain hanya bisa diset saat pipeline dibuat, jadi pipeline
        # di-restart. Kamera yang sedang mati juga dibuka ulang di sini, sehingga tombol
        # Terapkan/Default bisa memulihkan kamera tanpa restart main.py.
        was_running = self.started and self.proc is not None
        self.applying = True
        try:
            print(f"[CORE CAMERA] Menerapkan shutter={self.shutter_speed}µs iso={self.iso} (restart pipeline)...")
            if was_running:
                self.close()
                time.sleep(0.6)
            if self.open():
                return True
            print(f"[CORE CAMERA ERROR] Pipeline gagal dengan shutter={self.shutter_speed} iso={self.iso}; "
                  f"kembali ke shutter={prev[0]} iso={prev[1]}.")
            self.shutter_speed, self.iso = prev
            self.close()
            time.sleep(0.6)
            self.open()
            return False
        except Exception as e:
            print(f"[CORE CAMERA ERROR] Gagal restart untuk apply settings: {e}")
            return False
        finally:
            self.applying = False

    def capture_to_bytes(self, quality=75):
        """Mengembalikan JPEG bytes untuk kompatibilitas backward."""
        # Di Jetson mode, jpeg_frame sudah terkompresi, langsung kembalikan
        return self.capture_jpeg_bytes()

    def save_snapshot(self, output_dir, prefix="IMG", coord_x=0.0, coord_y=0.0, requested_filename=None):
        """Menyimpan foto pada resolusi capture yang dipilih (lihat CAPTURE_MODES)."""
        # Frame basi dari pipeline yang sudah mati tidak boleh tersimpan sebagai citra baru.
        if self.last_frame_time_ns is not None and time.time_ns() - self.last_frame_time_ns >= FRAME_STALE_NS:
            print("[CORE CAMERA ERROR] Frame terakhir sudah basi, citra tidak diambil.")
            return None
        jpeg_bytes = self.capture_still_jpeg()
        if jpeg_bytes is None:
            return None
        if self.last_frame_time_ns is not None and time.time_ns() - self.last_frame_time_ns >= FRAME_STALE_NS:
            print("[CORE CAMERA ERROR] Frame terakhir sudah basi, citra tidak diambil.")
            return None

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Nama dari luar disaring: tidak boleh menulis di luar output_dir. Kalau tidak
        # cocok, pakai nama otomatis (VPS menangani tile yang tak kunjung tiba).
        requested_filename = os.path.basename(str(requested_filename)) if requested_filename else None
        if requested_filename and SAFE_CAPTURE_NAME.fullmatch(requested_filename):
            filename = requested_filename
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{prefix}_{timestamp}_X{str(coord_x).replace('.','_')}_Y{str(coord_y).replace('.','_')}.jpg"

        file_path = os.path.join(output_dir, filename)

        try:
            with open(file_path, 'wb') as f:
                f.write(jpeg_bytes)
            print(f"[CORE CAMERA SUCCESS] Gambar dataset tersimpan: {file_path}")
            return filename
        except Exception as e:
            print(f"[CORE CAMERA ERROR] Gagal menulis berkas gambar ke disk: {e}")
            return None

    def close(self):
        """Melepas sensor kamera dan mematikan background thread dengan aman."""
        if not self.started and self.proc is None and self.cap is None:
            return

        # Hentikan loop pembaca DULU agar tidak ada race saat pipe ditutup.
        self.started = False
        if self.thread:
            self.thread.join(timeout=3.0)
            self.thread = None

        if self.proc:
            print("[CORE CAMERA] Menutup pipeline GStreamer dengan bersih...")
            self._kill_gst_proc(hard=True)

        if self._full_r is not None:
            try:
                self._full_r.close()
            except Exception:
                pass
            self._full_r = None
        if self.full_thread:
            self.full_thread.join(timeout=3.0)
            self.full_thread = None

        if self.cap:
            self.cap.release()
            self.cap = None

        print("[CORE CAMERA] Kunci sensor hardware kamera resmi dibebaskan.")


camera_core = IMX477CameraCore()