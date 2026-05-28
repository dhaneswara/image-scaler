import io
import time

from PIL import Image
from fastapi.testclient import TestClient

from server.app import create_app


def _png_bytes(size=(8, 8), color=(100, 150, 200)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _fake_upscale(image, content, scale, progress=None):
    return image.resize((image.width * scale, image.height * scale))


def _client(tmp_path):
    return TestClient(create_app(upscale_fn=_fake_upscale, work_dir=tmp_path))


def _poll(client, job_id):
    for _ in range(200):
        status = client.get(f"/api/jobs/{job_id}").json()
        if status["status"] == "done":
            return status
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_device_endpoint(tmp_path):
    response = _client(tmp_path).get("/api/device")
    assert response.status_code == 200
    assert "device" in response.json()


def test_single_upscale_flow(tmp_path):
    client = _client(tmp_path)
    response = client.post(
        "/api/jobs",
        data={"scale": "4", "content": "photo"},
        files=[("files", ("a.png", _png_bytes(), "image/png"))])
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    status = _poll(client, job_id)
    assert status["files"][0]["status"] == "done"
    result = client.get(f"/api/jobs/{job_id}/result")
    assert result.status_code == 200
    assert result.headers["content-type"] == "image/png"


def test_batch_returns_zip(tmp_path):
    client = _client(tmp_path)
    response = client.post(
        "/api/jobs",
        data={"scale": "2", "content": "anime"},
        files=[("files", ("a.png", _png_bytes(), "image/png")),
               ("files", ("b.png", _png_bytes(), "image/png"))])
    job_id = response.json()["job_id"]
    _poll(client, job_id)
    result = client.get(f"/api/jobs/{job_id}/result")
    assert result.headers["content-type"] == "application/zip"


def test_unknown_job_404(tmp_path):
    assert _client(tmp_path).get("/api/jobs/nope").status_code == 404


def test_batch_with_corrupt_file_isolated(tmp_path):
    client = _client(tmp_path)
    response = client.post(
        "/api/jobs",
        data={"scale": "2", "content": "photo"},
        files=[("files", ("good.png", _png_bytes(), "image/png")),
               ("files", ("bad.png", b"not an image", "image/png"))])
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    status = _poll(client, job_id)
    assert [f["status"] for f in status["files"]] == ["done", "error"]
