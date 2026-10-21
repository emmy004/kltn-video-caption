"""Sinh notebooks/kaggle_run.ipynb: chạy pipeline trên Kaggle cho tập dev (hoặc test).

python notebooks/make_kaggle_nb.py
"""

import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# Chạy pipeline trên Kaggle (tập dev / test)

Làm mờ → phân đoạn → Whisper → InternVideo2 → Prompt Fusion → SRT, caption, hashtag, cho các video trong `splits/<SPLIT>.txt`.

**Hai giai đoạn** (bước `gate` dùng BGE-M3 chạy trên máy cá nhân vì xung đột thư viện trên Kaggle):

| Giai đoạn | Chạy ở | Việc |
|---|---|---|
| `PHASE = 1` | Kaggle | prep → segment → asr → visual, fusion các cấu hình không cần cổng độ tương đồng |
| gate | Máy cá nhân | `python -m src.pipeline --stage gate --split dev` trên kết quả phase 1 |
| `PHASE = 2` | Kaggle | fusion `full` (hệ thống đầy đủ), dùng `gate.json` từ máy cá nhân |

**Trước khi chạy** (chi tiết: `docs/KAGGLE.md`)
1. *Add Input* → dataset dữ liệu (riêng tư) gồm `raw_videos/v001.mp4…`, `metadata.csv`, `splits/dev.txt`, `splits/test.txt`.
   Phase 2: thêm dataset chứa thư mục `cache/` đã chạy gate trên máy.
2. *Add-ons → Secrets*: `GITHUB_TOKEN`, `HF_TOKEN` (bật cả hai).
3. *Accelerator*: GPU T4 (x1 hoặc x2). *Internet*: On.
4. Chạy dài thì dùng **Save Version → Save & Run All (Commit)**: chạy nền tới 12 giờ, tắt trình duyệt vẫn chạy,
   kết quả nằm ở tab *Output* của phiên bản. Phiên tương tác (Edit) tắt là mất `/kaggle/working`.
""")

code("""
# ==== THIẾT LẬP ====
SPLIT = "dev"            # dev | test (test chỉ chạy MỘT lần, sau khi đã chốt cấu hình trên dev)
PHASE = 1                # 1: đến visual + fusion không cần gate | 2: fusion full (cần cache có gate.json)
LIMIT = None             # vd 3 để chạy thử nhanh 3 video đầu của split; None = tất cả
FUSION_MODEL = None      # None = Vistral-7B-Chat; hoặc "Qwen/Qwen2.5-7B-Instruct"
FUSION_ONE_GPU = True    # ép mô hình ngôn ngữ chạy trên 1 GPU (chia 2 GPU T4 làm chậm sinh token)
MAX_HOURS = 11.0         # dừng bắt đầu cấu hình mới khi đã chạy quá số giờ này, để kịp đóng gói kết quả

# Cấu hình chạy ở mỗi phase, theo thứ tự ưu tiên (hết giờ thì các cấu hình cuối bị bỏ)
PHASE_VARIANTS = {
    1: ["ablation_tv", "ablation_t", "ablation_v", "corr_raw", "corr_text", "gate_llm"],
    2: ["full"],
}
# Cấu hình giống hệt nhau (cùng đầu vào, cùng cách hiệu chỉnh, cùng cổng): chạy một lần rồi chép kết quả
ALIASES = {"ablation_tv": ["gate_always", "corr_visual"], "full": ["gate_similarity"]}

REPO = "emmy004/kltn-video-caption"
BRANCH = "main"
WORK = "/kaggle/working"
CODE_DIR = f"{WORK}/kltn"
DATA_ROOT = f"{WORK}/data"
RUN_CONFIG = f"{WORK}/run.yaml"

import time
T_START = time.time()
""")

code("""
# ==== LẤY CODE TỪ GITHUB (repo riêng tư, dùng token trong Secrets) ====
import os, shutil, subprocess
from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()
token = secrets.get_secret("GITHUB_TOKEN")
try:
    os.environ["HF_TOKEN"] = secrets.get_secret("HF_TOKEN").strip()
    print("Đã nạp HF_TOKEN.")
except Exception:
    print("Không có HF_TOKEN: Vistral sẽ báo lỗi 401/403.")

os.chdir(WORK)  # chạy lại ô này: đang đứng trong CODE_DIR thì phải ra ngoài trước khi xóa
shutil.rmtree(CODE_DIR, ignore_errors=True)
r = subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", BRANCH,
                    f"https://x-access-token:{token}@github.com/{REPO}.git", CODE_DIR],
                   capture_output=True, text=True)
if r.returncode != 0:
    raise RuntimeError("Clone thất bại (kiểm tra GITHUB_TOKEN và tên repo):\\n" + r.stderr.replace(token, "***"))
os.chdir(CODE_DIR)
print("Code:", subprocess.run(["git", "log", "--oneline", "-1"], capture_output=True, text=True).stdout)
""")

code("""
# ==== CÀI THƯ VIỆN ====
# KHÔNG cài requirements.txt (sentence-transformers sẽ nâng transformers, làm hỏng InternVideo2).
!pip install -q faster-whisper==1.1.0 silero-vad==5.1.2 soundfile scenedetect==0.6.5 jiwer pyyaml
!pip install -q -r requirements-colab.txt
!pip install -q --force-reinstall --no-deps transformers==4.39.1 peft==0.5.0
# Mô hình phát hiện khuôn mặt cho bước làm mờ (không có trong Git)
!mkdir -p models && wget -q -O models/face_detection_yunet_2023mar.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
!nvidia-smi --query-gpu=name,memory.total --format=csv
""")

code("""
# ==== CHUẨN BỊ DỮ LIỆU ====
from pathlib import Path
import pandas as pd, yaml

def find_one(name, must_contain=None):
    hits = sorted(p for p in Path("/kaggle/input").rglob(name) if must_contain is None or must_contain(p))
    return hits[0] if hits else None

meta_src = find_one("metadata.csv", lambda p: (p.parent / "raw_videos").is_dir())
if meta_src is None:
    raise SystemExit("Không thấy dataset có metadata.csv và thư mục raw_videos/ trong /kaggle/input — kiểm tra Add Input.")
DATA_IN = meta_src.parent
print("Dữ liệu:", DATA_IN)

ids = [l.strip() for l in (DATA_IN / "splits" / f"{SPLIT}.txt").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
if LIMIT:
    ids = ids[:LIMIT]
missing = [v for v in ids if not (DATA_IN / "raw_videos" / f"{v}.mp4").is_file()]
if missing:
    raise SystemExit(f"Thiếu {len(missing)} video trong raw_videos/: {missing[:10]}")

root = Path(DATA_ROOT)
(root / "raw_videos").mkdir(parents=True, exist_ok=True)
(root / "splits").mkdir(exist_ok=True)
for v in ids:  # liên kết, không chép (input chỉ đọc, video nặng)
    dst = root / "raw_videos" / f"{v}.mp4"
    if not dst.exists():
        dst.symlink_to(DATA_IN / "raw_videos" / f"{v}.mp4")
shutil.copyfile(meta_src, root / "metadata.csv")
(root / "splits" / f"{SPLIT}.txt").write_text("\\n".join(ids) + "\\n", encoding="utf-8")

# Phase 2 (hoặc chạy tiếp sau khi phiên trước bị ngắt): nạp cache đã có
cache_in = find_one("segments.json", lambda p: p.parent.name in ids and p.parent.parent.name == "cache")
if cache_in is not None:
    shutil.copytree(cache_in.parent.parent, root / "cache", dirs_exist_ok=True)
    have_gate = sum((root / "cache" / v / "gate.json").exists() for v in ids)
    print(f"Đã nạp cache từ {cache_in.parent.parent} ({have_gate}/{len(ids)} video có gate.json)")
if PHASE == 2:
    no_gate = [v for v in ids if not (root / "cache" / v / "gate.json").exists()]
    if no_gate:
        raise SystemExit(f"PHASE 2 cần gate.json (chạy bước gate trên máy cá nhân). Thiếu: {no_gate[:10]}")

cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
cfg["paths"].update(data_root=DATA_ROOT, metadata=f"{DATA_ROOT}/metadata.csv", splits_dir=f"{DATA_ROOT}/splits")
cfg["asr"]["compute_type"] = "float16"
if FUSION_MODEL:
    cfg["fusion"]["model"] = FUSION_MODEL
Path(RUN_CONFIG).write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

meta = pd.read_csv(root / "metadata.csv", encoding="utf-8-sig").set_index("video_id").loc[ids]
print(f"{len(ids)} video ({SPLIT}), mô hình ngôn ngữ: {cfg['fusion']['model']}")
print(meta.groupby(["topic", "has_speech"]).size().unstack(fill_value=0))
""")

code("""
# ==== CHẠY PIPELINE ====
import sys, json

def run(stage, *extra, one_gpu=False):
    cmd = [sys.executable, "-m", "src.pipeline", "--stage", stage, "--split", SPLIT, "--config", RUN_CONFIG, *extra]
    print(f"\\n===== {stage} {' '.join(extra)}", flush=True)
    t0 = time.time()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if one_gpu:
        env["CUDA_VISIBLE_DEVICES"] = "0"
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    lines = []
    for line in p.stdout:
        lines.append(line)
        if " INFO " in line or "Error" in line or "error" in line or line.startswith("[fusion]"):
            print(line, end="", flush=True)
    if p.wait() != 0:
        print("".join(lines[-40:]))
        raise RuntimeError(f"Bước {stage} lỗi (xem log ở trên)")
    print(f"-> xong sau {(time.time() - t0) / 60:.1f} phút (tổng {(time.time() - T_START) / 3600:.2f} giờ)")

def copy_alias(src, dst):
    \"\"\"Cấu hình trùng hệt: chép fusion.<src>.json thành fusion.<dst>.json, đổi tên variant.\"\"\"
    for v in ids:
        f = Path(DATA_ROOT, "cache", v, f"fusion.{src}.json")
        if f.exists():
            data = json.loads(f.read_text(encoding="utf-8"))
            data["variant"], data["copied_from"] = dst, src
            f.with_name(f"fusion.{dst}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

if PHASE == 1:
    for stage in ["check", "prep", "segment", "asr", "visual"]:
        run(stage)

done = []
for variant in PHASE_VARIANTS[PHASE]:
    if (time.time() - T_START) / 3600 > MAX_HOURS:
        print(f"\\n!!! Đã chạy {(time.time() - T_START) / 3600:.1f} giờ > MAX_HOURS: bỏ qua {variant} và các cấu hình sau")
        break
    run("fusion", "--variant", variant, one_gpu=FUSION_ONE_GPU)  # corr_raw vẫn gọi mô hình cho caption, hashtag
    for alias in ALIASES.get(variant, []):
        copy_alias(variant, alias)
    done += [variant, *ALIASES.get(variant, [])]
for v in done:
    run("export", "--variant", v)
print("\\nĐã chạy:", done)
""")

code("""
# ==== TỐC ĐỘ VÀ LỖI ====
rows = []
for v in done:
    for vid in ids:
        f = Path(DATA_ROOT, "cache", vid, f"fusion.{v}.json")
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        st = d.get("llm_stats") or {}
        rows.append({"variant": v, "video": vid, "giay": round(d.get("elapsed_sec", 0)), "thu_lai_json": d.get("llm_retries", 0),
                     "dung_lai_transcript": sum(1 for o in d["segments"] if o.get("fallback")),
                     "luot_goi": st.get("calls", 0), "token_sinh": st.get("new_tokens", 0),
                     "token_s": st.get("tokens_per_sec", 0), "cham_max": st.get("hit_max_new_tokens", 0),
                     "copied": bool(d.get("copied_from"))})
stats = pd.DataFrame(rows)
if len(stats):
    real = stats[~stats["copied"]]
    print(real.groupby("variant")[["giay", "luot_goi", "token_sinh", "cham_max", "dung_lai_transcript", "thu_lai_json"]].sum())
    print("\\nToken/giây trung bình:", round(real.loc[real["token_s"] > 0, "token_s"].mean(), 2))
    print("Giây trung bình mỗi video mỗi cấu hình:", round(real.groupby("variant")["giay"].mean().mean(), 1))
""")

code("""
# ==== XEM NHANH 2 VIDEO ====
load = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
show = done[:1] + [v for v in done if v == "full"]
for vid in ids[:2]:
    for v in show:
        out = load(Path(DATA_ROOT, "outputs", v, f"{vid}.json"))
        if not out:
            continue
        print("=" * 90, f"\\n{vid} [{v}]")
        for c in out["segments"]:
            print(f"  [{c['start']:5.1f}-{c['end']:5.1f}] {c['text']}")
        print(f"  Caption : {out['caption']}")
        print(f"  Hashtag : {' '.join(out['hashtags'])}")
""")

code("""
# ==== ĐÓNG GÓI KẾT QUẢ (Output -> ket_qua_<split>_phase<N>.zip) ====
# Chỉ gói cache, outputs, metadata, splits; KHÔNG gói video, âm thanh (nặng, đã có ở máy cá nhân).
import zipfile
zip_path = Path(WORK, f"ket_qua_{SPLIT}_phase{PHASE}.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for sub in ["cache", "outputs", "splits", "metadata.csv"]:
        p = Path(DATA_ROOT, sub)
        for f in ([p] if p.is_file() else sorted(p.rglob("*")) if p.exists() else []):
            if f.is_file():
                z.write(f, f.relative_to(DATA_ROOT))
print(f"{zip_path.name}: {zip_path.stat().st_size / 1e6:.1f} MB")
print("Tải ở tab Output, giải nén vào D:\\\\kltn-video-caption\\\\data\\\\ket_qua_" + f"{SPLIT}_phase{PHASE}")
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
out = Path(__file__).with_name("kaggle_run.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok", out, len(cells), "cells")
