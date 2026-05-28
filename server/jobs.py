import io
import threading
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass
class FileResult:
    name: str
    status: str = "pending"   # pending | done | error
    error: str = ""
    output_path: str = ""


@dataclass
class Job:
    id: str
    options: dict
    files: list               # list[FileResult]
    progress: float = 0.0
    status: str = "running"   # running | done


class JobManager:
    def __init__(self, work_dir, upscale_fn, max_workers=1):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.upscale_fn = upscale_fn
        self.jobs = {}
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

    def create(self, items, options):
        """items: list[(name, image_bytes)]; options: {'scale': int, 'content': str}."""
        job_id = uuid.uuid4().hex
        job = Job(id=job_id, options=options,
                  files=[FileResult(name=name) for name, _ in items])
        with self.lock:
            self.jobs[job_id] = job
        self.executor.submit(self._run, job, items)
        return job_id

    def _run(self, job, items):
        out_dir = self.work_dir / job.id
        out_dir.mkdir(parents=True, exist_ok=True)
        total = len(items)
        for index, (name, data) in enumerate(items):
            file_result = job.files[index]

            def on_progress(frac, _index=index):
                job.progress = (_index + frac) / total

            try:
                image = Image.open(io.BytesIO(data)).convert("RGB")
                result = self.upscale_fn(image, job.options["content"],
                                         job.options["scale"], progress=on_progress)
                out_path = out_dir / f"{Path(name).stem}_x{job.options['scale']}_{index}.png"
                result.save(out_path)
                file_result.output_path = str(out_path)
                file_result.status = "done"
            except Exception as exc:  # decode or upscale failure: isolate per file
                file_result.status = "error"
                file_result.error = str(exc)
            job.progress = (index + 1) / total
        job.status = "done"

    def get(self, job_id):
        with self.lock:
            return self.jobs.get(job_id)

    def result_path(self, job_id):
        """Return (path, media_type, filename) for download, or None if not ready."""
        job = self.get(job_id)
        if job is None or job.status != "done":
            return None
        done = [f for f in job.files if f.status == "done"]
        if not done:
            return None
        if len(done) == 1:
            path = Path(done[0].output_path)
            return path, "image/png", path.name
        zip_path = self.work_dir / job.id / "results.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for f in done:
                zf.write(f.output_path, Path(f.output_path).name)
        return zip_path, "application/zip", "results.zip"
