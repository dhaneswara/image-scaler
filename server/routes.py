import io

from fastapi import File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from engine.providers import expected_device_label


def register_routes(app, manager):
    @app.get("/api/device")
    def device():
        return {"device": expected_device_label()}

    @app.post("/api/jobs")
    async def create_job(files: list[UploadFile] = File(...),
                         scale: int = Form(...),
                         content: str = Form(...)):
        items = []
        for upload in files:
            data = await upload.read()
            image = Image.open(io.BytesIO(data)).convert("RGB")
            items.append((upload.filename, image))
        job_id = manager.create(items, {"scale": scale, "content": content})
        return {"job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        job = manager.get(job_id)
        if job is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        return {
            "id": job.id,
            "status": job.status,
            "progress": job.progress,
            "files": [{"name": f.name, "status": f.status, "error": f.error}
                      for f in job.files],
        }

    @app.get("/api/jobs/{job_id}/result")
    def job_result(job_id: str):
        resolved = manager.result_path(job_id)
        if resolved is None:
            return JSONResponse({"error": "not ready"}, status_code=404)
        path, media_type, filename = resolved
        return FileResponse(str(path), media_type=media_type, filename=filename)
