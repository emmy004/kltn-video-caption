"""Runtime nhúng trong notebook test; giữ nguyên code mô hình đã chốt trên dev."""
import copy
import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def safe_extract(archive, destination, prefix=''):
    base = Path(destination).resolve()
    for member in archive.infolist():
        if member.is_dir() or not member.filename.startswith(prefix):
            continue
        relative = member.filename[len(prefix):]
        target = (base / relative).resolve()
        if not target.is_relative_to(base):
            raise ValueError('ZIP có đường dẫn ngoài thư mục đích')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(member))


def select_one(override, candidates, label, optional=False):
    if override:
        path = Path(override)
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    found = sorted(set(candidates))
    if optional and not found:
        return None
    if len(found) != 1:
        raise ValueError(f'Điền {label} ở ô 1. Tìm thấy: {found}')
    return found[0]


def execute(command, cwd, env=None):
    process = subprocess.Popen([str(x) for x in command], cwd=str(cwd), env=env,
                               start_new_session=True)
    started = time.monotonic()
    try:
        while True:
            try:
                code = process.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                print(f'Vẫn xử lý: {(time.monotonic()-started)/60:.1f} phút', flush=True)
        if code:
            raise RuntimeError(f'Bước chạy lỗi, mã {code}; xem log phía trên.')
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def validate_inputs(data, annotations, selection):
    dev = (data / 'splits/dev.txt').read_text(encoding='utf-8-sig').split()
    test = (data / 'splits/test.txt').read_text(encoding='utf-8-sig').split()
    if len(dev) != 40 or len(set(dev)) != 40 or len(test) != 160 or len(set(test)) != 160 or set(dev) & set(test):
        raise ValueError('Cần đúng 40 dev, 160 test, không trùng/giao nhau.')
    if set(dev) != set(selection['video_ids']) or selection['split'] != 'dev':
        raise ValueError('Split dev khác tập đã dùng chốt cấu hình.')
    metadata = load_rows(data / 'metadata.csv')
    if len(metadata) != 200 or {r['video_id'] for r in metadata} != set(dev + test):
        raise ValueError('Metadata phải đủ 200 mã khớp dev/test.')
    missing = [v for v in test if not (data / 'raw_videos' / f'{v}.mp4').is_file()]
    if missing:
        raise ValueError(f'Thiếu video: {missing}')
    refs = load_rows(annotations / 'ref_captions.csv')
    if len(refs) != 200 or {r['video_id'] for r in refs} != set(dev + test):
        raise ValueError('ref_captions.csv cần đủ 200 ID, không trùng.')
    for r in refs:
        if not all(r.get(c, '').strip() for c in ('caption_1', 'caption_2')):
            raise ValueError(f'Thiếu caption: {r["video_id"]}')
        if r['caption_1'].strip() == r['caption_2'].strip():
            raise ValueError(f'Hai caption giống nhau: {r["video_id"]}')
    for name in ('ref_transcripts.csv', 'ref_srt.csv', 'ref_hashtags.csv'):
        if not (annotations / name).is_file():
            raise FileNotFoundError(annotations / name)
    return test, metadata


class TestRun:
    REAL_VARIANTS = ('full', 'ablation_t', 'ablation_v', 'ablation_tv',
                     'corr_raw', 'corr_text', 'gate_llm')
    ALIASES = {'full': ('gate_similarity',), 'ablation_tv': ('gate_always', 'corr_visual')}

    def __init__(self, run_dir, frozen, data, annotations, with_media=False):
        import yaml
        self.run_dir, self.frozen = Path(run_dir), Path(frozen)
        self.code = self.frozen / 'code'
        self.root = self.run_dir / 'data'
        self.root.mkdir(parents=True, exist_ok=True)
        self.with_media = with_media
        self.selection = json.loads((self.frozen / 'selection.json').read_text(encoding='utf-8'))
        self.ids, self.metadata = validate_inputs(Path(data), Path(annotations), self.selection)
        self.cfg = yaml.safe_load((self.frozen / 'selected_config.yaml').read_text(encoding='utf-8'))
        self.cfg['paths'].update(data_root=str(self.root), metadata=str(Path(data) / 'metadata.csv'),
            raw_videos=str(Path(data) / 'raw_videos'), splits_dir=str(self.run_dir / 'splits'))
        for name in ('cache', 'outputs', 'annotations', 'results', 'audio', 'blurred_videos', 'frames'):
            self.cfg['paths'][name] = name
        self.cfg['fusion']['prompt_dir'] = str(self.frozen / 'prompts')
        self.cfg['blur']['model_path'] = str(self.code / 'models/face_detection_yunet_2023mar.onnx')
        if any(self.cfg['gate'][k] != self.selection['gate'][k] for k in ('d_min','theta')):
            raise ValueError('Ngưỡng trong config khác selection.json')
        prompt = self.selection['selected_prompt']
        for kind in ('speech', 'non_speech', 'video'):
            if sha(self.frozen / 'prompts' / f'{kind}.yaml') != self.selection['prompt_hashes'][f'{prompt}/{kind}.yaml']:
                raise ValueError('Prompt không khớp bản đã chốt trên dev')
        config_identity = copy.deepcopy(self.cfg)
        config_identity.pop('paths')
        config_identity['fusion'].pop('prompt_dir')
        config_identity['blur'].pop('model_path')
        self.identity = dict(version=1, ids=self.ids, metadata_sha256=sha(Path(data) / 'metadata.csv'),
            selection_sha256=sha(self.frozen / 'selection.json'), configuration=config_identity,
            code={str(p.relative_to(self.code)): sha(p) for p in sorted(
                list((self.code/'src').rglob('*.py'))+[self.code/'run_selected.py',self.code/'mistral_runner.py'])},
            prompts={p.name:sha(p) for p in sorted((self.frozen / 'prompts').glob('*.yaml'))})
        old = self.run_dir / 'identity.json'
        if old.exists() and json.loads(old.read_text()) != self.identity:
            raise ValueError('RUN_DIR chứa lượt khác cấu hình/code; chọn thư mục mới.')
        dump(old, self.identity)
        ann_dest = self.root / 'annotations'
        ann_dest.mkdir(exist_ok=True)
        for p in Path(annotations).glob('*.csv'):
            if p.name in ('ref_captions.csv','ref_transcripts.csv','ref_srt.csv','ref_hashtags.csv',
                          'ref_scenes.csv','gap_labels.csv'):
                shutil.copy2(p, ann_dest / p.name)
        dump(self.run_dir / 'annotation_hashes.json', {p.name:sha(p) for p in ann_dest.glob('*.csv')})
        self.config_path = self.write_config(self.ids, 'all_test')
        self.gate_python = self.run_dir / 'gate_venv/bin/python'

    def write_config(self, ids, name):
        import yaml
        splits = self.run_dir / 'splits' / name
        splits.mkdir(parents=True, exist_ok=True)
        (splits / 'test.txt').write_text('\n'.join(ids) + '\n', encoding='utf-8')
        cfg = copy.deepcopy(self.cfg)
        cfg['paths']['splits_dir'] = str(splits)
        path = self.run_dir / f'{name}.yaml'
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')
        return path

    def restore(self, source):
        with zipfile.ZipFile(source) as z:
            manifest = json.loads(z.read('manifest.json'))
            if manifest.get('identity') != self.identity:
                raise ValueError('Checkpoint test khác code/cấu hình/split; không thể dùng chung.')
            safe_extract(z, self.root, 'data/')
            for name in ('timings.json','reused_preprocessing.json'):
                key='provenance/'+name
                if key in z.namelist() and not (self.run_dir/name).exists():
                    (self.run_dir/name).write_bytes(z.read(key))
        # Luôn dùng annotations vừa được chọn ở lượt này, không dùng bản cũ trong ZIP.
        print('Đã khôi phục cache/outputs từ', source)

    def reuse_preprocessing(self, source):
        """Chỉ dùng segments/asr của bảng 4.1 khi đủ bằng chứng cấu hình và code khớp."""
        source=Path(source)
        if source.is_dir():
            packed=self.run_dir/'preprocessing_repacked.zip'
            with zipfile.ZipFile(packed,'w',zipfile.ZIP_DEFLATED) as z:
                z.write(source/'manifest.json','manifest.json')
                for vid in self.ids:
                    for stage in ('segments','asr'):
                        p=source/'cache'/vid/f'{stage}.json'
                        if p.is_file():z.write(p,p.relative_to(source))
            source=packed
        with zipfile.ZipFile(source) as z:
            m = json.loads(z.read('manifest.json'))['identity']
            if m['test_ids'] != self.ids or m['metadata_sha256'] != self.identity['metadata_sha256']:
                raise ValueError('Checkpoint 4.1 khác dataset/split.')
            for key in ('segmentation','asr'):
                if m['configuration'][key] != self.cfg[key]:
                    raise ValueError(f'Checkpoint 4.1 khác {key}.')
            if m['configuration']['face_model_sha256'] != sha(self.cfg['blur']['model_path']):
                raise ValueError('Mô hình làm mờ khác checkpoint 4.1.')
            if m['configuration']['blur'] != {k:v for k,v in self.cfg['blur'].items() if k!='model_path'}:
                raise ValueError('Tham số làm mờ khác checkpoint 4.1.')
            critical = ('src/pipeline.py','src/common/schema.py','src/data/audio.py',
                        'src/data/blur.py','src/asr/whisper_asr.py','src/asr/normalize.py',
                        'src/segmentation/merge.py','src/segmentation/vad.py','src/segmentation/shots.py')
            if any(m['code_sha256'].get(k) != sha(self.code / k) for k in critical):
                raise ValueError('Code phân đoạn/ASR khác bản đã chốt, cần chạy mới.')
            for vid in self.ids:
                for stage in ('segments','asr'):
                    name=f'cache/{vid}/{stage}.json'
                    if name not in z.namelist():
                        continue
                    target = self.root / name
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(z.read(name))
        print('Đã dùng lại segments/asr 4.1; thời gian lượt này không đại diện toàn pipeline mới.')
        dump(self.run_dir / 'reused_preprocessing.json', {'source':str(source), 'sha256':sha(source)})

    def checkpoint(self):
        destination=self.run_dir.parent / 'chuong4_test_checkpoint.zip'
        temporary=destination.with_suffix('.tmp')
        folders=['cache','outputs','results'] + (['audio','blurred_videos'] if self.with_media else [])
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('manifest.json',json.dumps({'identity':self.identity},ensure_ascii=False))
            for name in folders:
                for p in sorted((self.root/name).rglob('*')):
                    if p.is_file() and not p.is_symlink() and '.tmp' not in p.name:
                        z.write(p,'data/'+p.relative_to(self.root).as_posix())
            for name in ('timings.json','annotation_hashes.json','reused_preprocessing.json'):
                p=self.run_dir/name
                if p.exists():z.write(p,'provenance/'+name)
        temporary.replace(destination)
        print('Checkpoint:',destination, f'({destination.stat().st_size/1e6:.1f} MB)',flush=True)
        return destination

    def stage(self, name, config, variant=None, python=None):
        if name=='gate':
            import yaml
            current=yaml.safe_load(Path(config).read_text(encoding='utf-8'))
            current['asr']['device']='cuda'  # Giống môi trường BGE-M3 khi chọn ngưỡng trên dev.
            gate_config=Path(config).with_name(Path(config).stem+'_gate.yaml')
            gate_config.write_text(yaml.safe_dump(current,allow_unicode=True,sort_keys=False),encoding='utf-8')
            config=gate_config
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONIOENCODING='utf-8')
        env.pop('KLTN_DATA_ROOT',None)
        python=python or sys.executable
        runner=self.code/'run_selected.py' if name!='gate' else self.run_dir/'plain_runner.py'
        cmd=[python,'-u',runner,'--stage',name,'--split','test','--config',config]
        if variant:cmd+=['--variant',variant]
        start=time.monotonic()
        print('Bắt đầu:',name,variant or '',flush=True)
        try:
            execute(cmd,self.code,env)
        finally:
            path=self.run_dir/'timings.json'
            records=json.loads(path.read_text()) if path.exists() else []
            records.append(dict(stage=name,variant=variant,config=Path(config).name,
                                elapsed_sec=round(time.monotonic()-start,2)))
            dump(path,records)
            self.checkpoint()

    def complete(self, vid):
        variants=list(self.REAL_VARIANTS)+[v for values in self.ALIASES.values() for v in values]
        return all((self.root/'cache'/vid/f'fusion.{v}.json').is_file() and
                   (self.root/'outputs'/v/f'{vid}.json').is_file()
                   for v in variants)

    def run_batch(self, number):
        if number not in range(1,9):raise ValueError('Đợt từ 1 đến 8')
        batch=self.ids[(number-1)*20:number*20]
        if not self.gate_python.is_file():raise ValueError('Chạy ô cài môi trường gate trước.')
        pending=[v for v in batch if not self.complete(v)]
        print(f'Đợt {number}/8: còn {len(pending)}/20 video',flush=True)
        if not pending:return self.checkpoint()
        config=self.write_config(pending,f'batch_{number:02d}')
        need_visual=[v for v in pending if not (self.root/'cache'/v/'visual.json').is_file()]
        if need_visual:
            prep=self.write_config(need_visual,f'prep_{number:02d}')
            # Mỗi video riêng để sửa file media tạo dở và thấy tiến độ ngay.
            for index,vid in enumerate(need_visual,1):
                print(f'Chuẩn bị {index}/{len(need_visual)}: {vid}',flush=True)
                one=self.write_config([vid],f'one_{vid}')
                media=[self.root/'blurred_videos'/f'{vid}.mp4', self.root/'audio'/f'{vid}.wav']
                for p in media:
                    if not p.exists():continue
                    try:
                        def duration(path):
                            return float(subprocess.check_output(['ffprobe','-v','error','-show_entries',
                                'format=duration','-of','default=nw=1:nk=1',str(path)],text=True))
                        valid=abs(duration(p)-duration(Path(self.cfg['paths']['raw_videos'])/f'{vid}.mp4'))<=0.5
                    except (ValueError,subprocess.CalledProcessError):valid=False
                    if not valid:p.unlink()
                self.stage('prep',one)
            for stage in ('segment','asr','visual'):
                self.stage(stage,prep)
        self.stage('gate',config,python=str(self.gate_python))
        for variant in self.REAL_VARIANTS:
            self.stage('fusion',config,variant)
            self.stage('export',config,variant)
        for src,targets in self.ALIASES.items():
            for vid in pending:
                original=json.loads((self.root/'cache'/vid/f'fusion.{src}.json').read_text())
                for target in targets:
                    value=copy.deepcopy(original)
                    value.update(variant=target,copied_from=src)
                    dump(self.root/'cache'/vid/f'fusion.{target}.json',value)
            for target in targets:self.stage('export',config,target)
        if not all(self.complete(v) for v in batch):raise RuntimeError('Đợt còn thiếu kết quả')
        print(f'Đợt {number} đã hoàn tất; tải checkpoint trước khi kết thúc phiên.',flush=True)
        return self.checkpoint()
