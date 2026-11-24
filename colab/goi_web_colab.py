"""Upload video to the running Colab Web API and download JSON/SRT."""
import argparse
import json
import time
import uuid
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("ket_qua_colab"))
    parser.add_argument("--wait", type=float, default=900)
    args = parser.parse_args()
    if not args.video.is_file() or args.video.stat().st_size > 150 * 1024 * 1024:
        parser.error("Video must exist and be at most 150 MiB")
    base = args.url.rstrip("/")
    boundary = uuid.uuid4().hex
    header = (f'--{boundary}\r\nContent-Disposition: form-data; name="video"; filename="video.mp4"\r\n'
              'Content-Type: application/octet-stream\r\n\r\n').encode()
    body = header + args.video.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = Request(base + "/api/video", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urlopen(request, timeout=180) as response:
        job_id = json.load(response)["ma"]
    print("Job:", job_id, flush=True)
    deadline = time.monotonic() + args.wait
    while time.monotonic() < deadline:
        with urlopen(base + "/api/video/" + job_id, timeout=30) as response:
            job = json.load(response)
        print(job.get("buoc", job["trang_thai"]), flush=True)
        if job["trang_thai"] == "loi":
            raise RuntimeError(job["loi"])
        if job["trang_thai"] == "hoan_thanh":
            args.out.mkdir(parents=True, exist_ok=True)
            for kind, name in [("json", "ket_qua.json"), ("srt", "phu_de.srt")]:
                with urlopen(f"{base}/api/video/{job_id}/tep/{kind}", timeout=30) as response:
                    (args.out / name).write_bytes(response.read())
            print(json.dumps(job["ket_qua"].get("thoi_gian", {}), ensure_ascii=False))
            print("Saved:", args.out.resolve())
            return
        time.sleep(2)
    raise TimeoutError(f"Wait expired; job {job_id} may still be running on Colab")


if __name__ == "__main__":
    main()
