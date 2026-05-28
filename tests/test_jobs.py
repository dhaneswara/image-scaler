import io
import time

from PIL import Image

from server.jobs import JobManager


def _png(size=(8, 8), color=(100, 150, 200)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _stub_upscale(image, content, scale, progress=None):
    return image.resize((image.width * scale, image.height * scale))


def _wait(job, timeout=5.0):
    start = time.time()
    while job.status != "done" and time.time() - start < timeout:
        time.sleep(0.01)
    return job


def test_single_job_completes(tmp_path):
    mgr = JobManager(tmp_path, _stub_upscale)
    job_id = mgr.create([("a.png", _png())], {"scale": 4, "content": "photo"})
    job = _wait(mgr.get(job_id))
    assert job.status == "done"
    assert job.files[0].status == "done"
    assert job.progress == 1.0


def test_batch_continues_after_corrupt_file(tmp_path):
    mgr = JobManager(tmp_path, _stub_upscale)
    job_id = mgr.create(
        [("ok.png", _png()),
         ("bad.png", b"not an image"),
         ("ok2.png", _png())],
        {"scale": 2, "content": "photo"})
    job = _wait(mgr.get(job_id))
    assert [f.status for f in job.files] == ["done", "error", "done"]
    assert job.files[1].error  # a decode error message was recorded


def test_batch_same_stem_no_overwrite(tmp_path):
    mgr = JobManager(tmp_path, _stub_upscale)
    job_id = mgr.create([("img.png", _png()), ("img.png", _png())],
                        {"scale": 2, "content": "photo"})
    job = _wait(mgr.get(job_id))
    paths = {f.output_path for f in job.files}
    assert len(paths) == 2  # distinct output files, no overwrite


def test_result_path_single_vs_zip(tmp_path):
    mgr = JobManager(tmp_path, _stub_upscale)
    one = mgr.create([("a.png", _png())], {"scale": 2, "content": "photo"})
    _wait(mgr.get(one))
    _, media_one, _ = mgr.result_path(one)
    assert media_one == "image/png"

    many = mgr.create([("a.png", _png()), ("b.png", _png())],
                      {"scale": 2, "content": "photo"})
    _wait(mgr.get(many))
    _, media_many, _ = mgr.result_path(many)
    assert media_many == "application/zip"


def test_progress_callback_is_wired(tmp_path):
    calls = []

    def upscale_with_progress(image, content, scale, progress=None):
        assert callable(progress)
        progress(0.5)
        calls.append(0.5)
        return image.resize((image.width * scale, image.height * scale))

    mgr = JobManager(tmp_path, upscale_with_progress)
    job_id = mgr.create([("a.png", _png())], {"scale": 2, "content": "photo"})
    job = _wait(mgr.get(job_id))
    assert job.status == "done"
    assert job.progress == 1.0
    assert calls == [0.5]
