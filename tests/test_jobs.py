import time

from PIL import Image

from server.jobs import JobManager


def _stub_upscale(image, content, scale):
    return image.resize((image.width * scale, image.height * scale))


def _wait(job, timeout=5.0):
    start = time.time()
    while job.status != "done" and time.time() - start < timeout:
        time.sleep(0.01)
    return job


def test_single_job_completes(tmp_path):
    mgr = JobManager(tmp_path, _stub_upscale)
    job_id = mgr.create([("a.png", Image.new("RGB", (8, 8)))],
                        {"scale": 4, "content": "photo"})
    job = _wait(mgr.get(job_id))
    assert job.status == "done"
    assert job.files[0].status == "done"
    assert job.progress == 1.0


def test_batch_continues_after_one_failure(tmp_path):
    def flaky(image, content, scale):
        if image.width == 1:
            raise ValueError("bad image")
        return image.resize((image.width * scale, image.height * scale))

    mgr = JobManager(tmp_path, flaky)
    job_id = mgr.create(
        [("ok.png", Image.new("RGB", (8, 8))),
         ("bad.png", Image.new("RGB", (1, 1))),
         ("ok2.png", Image.new("RGB", (8, 8)))],
        {"scale": 2, "content": "photo"})
    job = _wait(mgr.get(job_id))
    assert [f.status for f in job.files] == ["done", "error", "done"]
    assert "bad image" in job.files[1].error


def test_result_path_single_vs_zip(tmp_path):
    mgr = JobManager(tmp_path, _stub_upscale)
    one = mgr.create([("a.png", Image.new("RGB", (8, 8)))],
                     {"scale": 2, "content": "photo"})
    _wait(mgr.get(one))
    _, media_one, _ = mgr.result_path(one)
    assert media_one == "image/png"

    many = mgr.create([("a.png", Image.new("RGB", (8, 8))),
                       ("b.png", Image.new("RGB", (8, 8)))],
                      {"scale": 2, "content": "photo"})
    _wait(mgr.get(many))
    _, media_many, _ = mgr.result_path(many)
    assert media_many == "application/zip"
