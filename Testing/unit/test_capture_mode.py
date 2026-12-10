"""Resolusi capture: pipeline per mode, mode tersimpan di Jetson, kembali ke mode lama bila gagal,
dan foto resolusi penuh harus diambil SETELAH perintah capture datang."""
import threading
import time

from Hardware.Devices import camera as cam


def _cam(monkeypatch, tmp_path, mode="1280x720"):
    monkeypatch.setattr(cam, "MODE_FILE", str(tmp_path / "capture_mode.json"))
    c = cam.IMX477CameraCore()
    c.capture_mode = mode
    return c


def _joined(cmd):
    return " ".join(cmd)


def test_mode_bawaan_sama_dengan_pipeline_lama(monkeypatch, tmp_path):
    c = _cam(monkeypatch, tmp_path)
    cmd = _joined(c._gst_command())
    assert "width=1920,height=1080,framerate=30/1" in cmd
    assert "width=1280,height=720" in cmd
    assert "tee" not in cmd and "fd=1" in cmd


def test_mode_4k_punya_cabang_foto_penuh(monkeypatch, tmp_path):
    c = _cam(monkeypatch, tmp_path, "3840x2160")
    cmd = _joined(c._gst_command(full_fd=7))
    assert "width=3840,height=2160,framerate=30/1" in cmd
    assert "tee name=t" in cmd
    assert "width=1280,height=720" in cmd          # video live tetap kecil
    assert "fdsink fd=7" in cmd and f"max-rate={cam.FULL_RATE}" in cmd
    assert c.full_resolution() == (3840, 2160)


def test_mode_resolusi_penuh_4_banding_3(monkeypatch, tmp_path):
    c = _cam(monkeypatch, tmp_path, "4032x3040")
    cmd = _joined(c._gst_command(full_fd=9))
    assert "width=4032,height=3040,framerate=21/1" in cmd
    assert "width=1280,height=960" in cmd          # stream mengikuti rasio 4:3
    assert c.full_resolution() == (4032, 3040)


def test_mode_tersimpan_dan_dibaca_ulang(monkeypatch, tmp_path):
    monkeypatch.setattr(cam, "MODE_FILE", str(tmp_path / "capture_mode.json"))
    assert cam.load_capture_mode() == cam.DEFAULT_CAPTURE_MODE
    cam.save_capture_mode("1920x1080")
    assert cam.load_capture_mode() == "1920x1080"
    (tmp_path / "capture_mode.json").write_text('{"mode": "999x1"}')
    assert cam.load_capture_mode() == cam.DEFAULT_CAPTURE_MODE


def _fake_pipeline(monkeypatch, c, fail_mode=None):
    c.started, c.proc = True, object()
    calls = []

    def fake_close():
        calls.append(("close", c.capture_mode))
        c.started, c.proc = False, None

    def fake_open():
        ok = c.capture_mode != fail_mode
        calls.append(("open", c.capture_mode, ok))
        if ok:
            c.started, c.proc = True, object()
        return ok
    monkeypatch.setattr(c, "close", fake_close)
    monkeypatch.setattr(c, "open", fake_open)
    monkeypatch.setattr(cam.time, "sleep", lambda s: None)
    return calls


def test_ganti_mode_restart_pipeline_dan_disimpan(monkeypatch, tmp_path):
    c = _cam(monkeypatch, tmp_path)
    calls = _fake_pipeline(monkeypatch, c)
    assert c.set_capture_mode("3840x2160") is True
    assert c.capture_mode == "3840x2160"
    assert ("open", "3840x2160", True) in calls
    assert cam.load_capture_mode() == "3840x2160"


def test_ganti_mode_gagal_kembali_ke_mode_lama(monkeypatch, tmp_path):
    c = _cam(monkeypatch, tmp_path)
    calls = _fake_pipeline(monkeypatch, c, fail_mode="4032x3040")
    assert c.set_capture_mode("4032x3040") is False
    assert c.capture_mode == "1280x720"
    assert calls[-1] == ("open", "1280x720", True)
    assert cam.load_capture_mode() == cam.DEFAULT_CAPTURE_MODE   # mode gagal tidak disimpan


def test_mode_tidak_dikenal_ditolak(monkeypatch, tmp_path):
    c = _cam(monkeypatch, tmp_path)
    calls = _fake_pipeline(monkeypatch, c)
    assert c.set_capture_mode("640x480") is False
    assert c.capture_mode == "1280x720" and calls == []


def test_foto_penuh_harus_diambil_setelah_perintah(monkeypatch, tmp_path):
    c = _cam(monkeypatch, tmp_path, "3840x2160")
    monkeypatch.setattr(cam, "FULL_FRESH_AFTER_S", 0.05)
    with c.full_cond:  # foto lama sebelum perintah: tidak boleh dipakai
        c.full_jpeg, c.full_time_ns = b"lama", time.time_ns()

    def produce():
        time.sleep(0.15)
        with c.full_cond:
            c.full_jpeg, c.full_time_ns = b"baru", time.time_ns()
            c.full_cond.notify_all()
    threading.Thread(target=produce).start()
    assert c.capture_still_jpeg(timeout=2.0) == b"baru"


def test_foto_penuh_tidak_tiba_tidak_diganti_resolusi_lain(monkeypatch, tmp_path):
    c = _cam(monkeypatch, tmp_path, "4032x3040")
    c.jpeg_frame, c.started = b"stream-kecil", True
    assert c.capture_still_jpeg(timeout=0.2) is None


def test_mode_bawaan_memakai_frame_stream(monkeypatch, tmp_path):
    c = _cam(monkeypatch, tmp_path)
    c.jpeg_frame, c.started = b"stream", True
    assert c.capture_still_jpeg() == b"stream"
