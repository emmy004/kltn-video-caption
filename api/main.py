"""REST API demo (Mục 3.5.2). Khung — hiện thực ở tuần 3.

  POST /upload           → {"job_id": ...}
  GET  /status/{job_id}  → {"status": "queued|processing|done|error", "step": ...}
  GET  /result/{job_id}  → {"srt_url", "segments": [...], "caption", "hashtags"}

Chạy: uvicorn api.main:app --reload
Chế độ trên máy cá nhân: biến môi trường KLTN_DEMO_MODE=mock trả kết quả đã lưu sẵn.
"""

from __future__ import annotations

import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile

app = FastAPI(title="KLTN Video Caption Demo")
JOBS: dict[str, dict] = {}


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"status": "queued", "filename": file.filename}
    # TODO: lưu file, đưa vào hàng đợi, worker chạy pipeline tuần tự
    return {"job_id": job_id}


@app.get("/status/{job_id}")
def status(job_id: str) -> dict:
    if job_id not in JOBS:
        raise HTTPException(404, "job không tồn tại")
    return {"job_id": job_id, **JOBS[job_id]}


@app.get("/result/{job_id}")
def result(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "job không tồn tại")
    if job["status"] != "done":
        raise HTTPException(409, f"job đang ở trạng thái {job['status']}")
    return job["result"]
