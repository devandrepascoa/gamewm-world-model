"""Evaluations browser: /api/evals, /eval/<id>/<file> (Range + containment), page markers."""
import http.client
import json
import os
import threading
from pathlib import Path

import pytest

from gamewm.scripts import dashboard


def _write_eval(reports: Path, name: str, step: int, when: float, windows):
    d = reports / name
    d.mkdir(parents=True)
    (d / "results.json").write_text(json.dumps({
        "ckpt": "/tmp/fake_ckpt.pt",
        "step": step,
        "steps": 3,
        "horizons": [16, 48, 80],
        "windows": windows,
    }))
    for w in windows:
        (d / ("compare_%s.mp4" % w["name"])).write_bytes(bytes(range(256)) * 4)
    os.utime(d / "results.json", (when, when))
    os.utime(d, (when, when))
    return d


def _win(name, start, psnr):
    return {
        "name": name, "start": start,
        "cum_1s_psnr": psnr, "cum_3s_psnr": psnr - 1.0, "cum_5s_psnr": psnr - 2.0,
        "band_0_16_psnr": psnr, "band_16_48_psnr": psnr - 1.0,
        "band_48_80_psnr": psnr - 2.0,
    }


@pytest.fixture()
def live_server(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    reports.mkdir()
    old = 1_700_000_000.0
    _write_eval(reports, "edm96_eval_old", 500, old, [_win("run_old", 10, 10.0)])
    new = _write_eval(reports, "edm96_eval_new", 6000, old + 100,
                      [_win("run_a", 100, 14.0), _win("run_b", 200, 12.0)])
    # a video without a matching results window must still be enumerated and served
    (new / "bonus_clip.mp4").write_bytes(bytes(range(256)) * 4)
    # symlink escapes are neither listed nor served
    secret = tmp_path / "secret.mp4"
    secret.write_bytes(b"secret")
    (new / "leak.mp4").symlink_to(secret)

    dashboard._EVAL_CACHE.clear()
    monkeypatch.setattr(dashboard, "REPORTS", reports)
    monkeypatch.setattr(dashboard, "CKPT", tmp_path / "ckpt")

    srv = dashboard.ThreadingHTTPServer(("127.0.0.1", 0), dashboard.Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield ("127.0.0.1", srv.server_address[1])
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)


def _get(addr, path, headers=None):
    conn = http.client.HTTPConnection(addr[0], addr[1], timeout=5)
    try:
        conn.request("GET", path, headers=headers or {})
        resp = conn.getresponse()
        return resp, resp.read()
    finally:
        conn.close()


def test_api_lists_evals_newest_first_with_videos(live_server):
    resp, body = _get(live_server, "/api/evals")
    assert resp.status == 200
    assert resp.getheader("Content-Type").startswith("application/json")
    data = json.loads(body)
    evals = data["evals"]
    assert [e["id"] for e in evals] == ["edm96_eval_new", "edm96_eval_old"]
    new, old = evals
    assert new["step"] == 6000
    assert new["n_windows"] == 2
    assert new["mtime"].endswith("Z")
    assert new["summary"]["mean_cum_psnr"] == {"1s": 13.0, "3s": 12.0, "5s": 11.0}
    assert new["summary"]["horizons"] == [16, 48, 80]
    files = [v["file"] for v in new["videos"]]
    assert files == ["compare_run_a.mp4", "compare_run_b.mp4", "bonus_clip.mp4"]
    assert new["videos"][0]["window_name"] == "run_a"
    assert new["videos"][0]["start"] == 100
    assert new["videos"][0]["cum_1s_psnr"] == 14.0
    assert new["videos"][2]["start"] is None
    assert old["step"] == 500 and old["n_windows"] == 1
    # the leaked symlink is not advertised
    assert "leak.mp4" not in files


def test_eval_video_serving_and_range(live_server):
    payload = bytes(range(256)) * 4
    url = "/eval/edm96_eval_new/compare_run_a.mp4"
    resp, body = _get(live_server, url)
    assert resp.status == 200
    assert resp.getheader("Content-Type") == "video/mp4"
    assert resp.getheader("Accept-Ranges") == "bytes"
    assert body == payload

    resp, body = _get(live_server, url, {"Range": "bytes=10-19"})
    assert resp.status == 206
    assert resp.getheader("Content-Range") == "bytes 10-19/1024"
    assert resp.getheader("Content-Type") == "video/mp4"
    assert body == payload[10:20]

    resp, body = _get(live_server, url, {"Range": "bytes=-16"})
    assert resp.status == 206
    assert resp.getheader("Content-Range") == "bytes 1008-1023/1024"
    assert body == payload[-16:]


def test_eval_traversal_and_unknowns_404(live_server):
    paths = [
        "/eval/edm96_eval_new/..%2f..%2fetc%2fpasswd",
        "/eval/edm96_eval_new/%2e%2e%2f%2e%2e%2fetc%2fpasswd",
        "/eval/..%2fedm96_eval_new%2fcompare_run_a.mp4",
        "/eval/edm96_eval_new/leak.mp4",
        "/eval/edm96_eval_new/nope.mp4",
        "/eval/nope/compare_run_a.mp4",
        "/eval/edm96_eval_new/compare_run_a.txt",
    ]
    for path in paths:
        resp, _ = _get(live_server, path)
        assert resp.status in (400, 404), (path, resp.status)


def test_page_has_no_evaluations_tab_but_api_stays(live_server):
    """The Evaluations browser was removed on purpose (commit 50fda0d); the API/routes remain."""
    resp, body = _get(live_server, "/")
    assert resp.status == 200
    html = body.decode()
    for gone in ('id="evals"', 'id="evaltabs"', 'id="evalgrid"', 'id="evalsum"'):
        assert gone not in html
    api, _ = _get(live_server, "/api/evals")
    assert api.status == 200
