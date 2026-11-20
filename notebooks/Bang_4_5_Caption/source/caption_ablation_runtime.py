"""Điều phối riêng bảng ablation caption, dùng chung lớp TestRun đã kiểm tra."""
import json,os,sys,zipfile
from pathlib import Path
import chapter4_test_runtime as base

class CaptionRun(base.TestRun):
    def reuse_preprocessing(self,source):
        import shutil
        source=Path(source)
        archive=zipfile.ZipFile(source) if source.is_file() else None
        try:
            def get(name):return archive.read(name) if archive else (source/name).read_bytes()
            m=json.loads(get('manifest.json'))['identity']
            if set(m.get('test_ids',[]))!=set(self.ids):raise ValueError('Cache khác danh sách test.')
            for key in ('asr','segmentation'):
                if m['configuration'][key]!=self.cfg[key]:raise ValueError(f'Cache khác cấu hình {key}.')
            critical=('src/pipeline.py','src/asr/whisper_asr.py','src/asr/normalize.py','src/common/schema.py',
                      'src/segmentation/merge.py','src/segmentation/vad.py','src/segmentation/shots.py')
            if any(m['code_sha256'].get(k)!=base.sha(self.code/k) for k in critical):
                raise ValueError('Code ASR/phân đoạn trong checkpoint khác code đã chốt.')
            if m.get('metadata_sha256')!=self.identity['metadata_sha256']:
                print('Metadata đã được lưu lại; ID test khớp, dùng nhãn trong metadata hiện tại.')
            for vid in self.ids:
                for kind in ('segments','asr'):
                    dest=self.root/'cache'/vid/f'{kind}.json'
                    if not dest.exists():
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        dest.write_bytes(get(f'cache/{vid}/{kind}.json'))
            base.dump(self.run_dir/'reused_preprocessing.json',{'source':str(source),'identity':m})
        finally:
            if archive:archive.close()

    def complete(self,vid):
        return all((self.root/'cache'/vid/f'caption_only.{variant}.json').is_file()
                   for variant in ('ablation_t','ablation_v','ablation_tv'))

    def checkpoint(self):
        destination=self.run_dir.parent/'caption_ablation_checkpoint.zip'
        temporary=destination.with_suffix('.tmp')
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('manifest.json',json.dumps({'kind':'caption_ablation_v1','identity':self.identity,
                'runner_sha256':base.sha(self.run_dir/'caption_ablation_runner.py')},ensure_ascii=False))
            for name in ('cache','results'):
                for p in sorted((self.root/name).rglob('*')):
                    if p.is_file() and not p.is_symlink() and '.tmp' not in p.name:
                        z.write(p,'data/'+p.relative_to(self.root).as_posix())
            for name in ('timings.json','annotation_hashes.json','reused_preprocessing.json'):
                p=self.run_dir/name
                if p.exists():z.write(p,'provenance/'+name)
        temporary.replace(destination)
        print('Checkpoint:',destination,flush=True)
        return destination

    def restore(self,source):
        with zipfile.ZipFile(source) as z:
            m=json.loads(z.read('manifest.json'))
            if m.get('kind')!='caption_ablation_v1' or m.get('runner_sha256')!=base.sha(self.run_dir/'caption_ablation_runner.py'):
                raise ValueError('Checkpoint khác notebook/mã sinh caption.')
        super().restore(source)

    def run_batch(self,number):
        if number not in range(1,9):raise ValueError('Đợt từ 1 đến 8')
        batch=self.ids[(number-1)*20:number*20]
        pending=[v for v in batch if not self.complete(v)]
        print(f'Đợt {number}: còn {len(pending)}/20 video',flush=True)
        if not pending:return self.checkpoint()
        # Chỉ dùng cache ASR sẵn có; không gọi Whisper ở notebook này.
        missing=[v for v in pending if not (self.root/'cache'/v/'asr.json').is_file()
                 or not (self.root/'cache'/v/'segments.json').is_file()]
        if missing:raise ValueError(f'Thiếu cache ASR/phân đoạn: {missing}. Thêm checkpoint 4.1 trước.')
        visual_ids=[v for v in pending if not (self.root/'cache'/v/'visual.json').is_file()]
        if visual_ids:
            config=self.write_config(visual_ids,f'visual_batch_{number}')
            # Xóa media tạo dở nếu không đọc được hoặc thời lượng lệch video gốc.
            import subprocess
            def duration(p):
                return float(subprocess.check_output(['ffprobe','-v','error','-show_entries',
                    'format=duration','-of','default=nw=1:nk=1',str(p)],text=True))
            for vid in visual_ids:
                for p in (self.root/'blurred_videos'/f'{vid}.mp4',self.root/'audio'/f'{vid}.wav'):
                    if p.exists():
                        try:valid=abs(duration(p)-duration(Path(self.cfg['paths']['raw_videos'])/f'{vid}.mp4'))<=0.5
                        except (ValueError,subprocess.CalledProcessError):valid=False
                        if not valid:p.unlink()
                self.stage('prep',self.write_config([vid],f'prep_{vid}'))
            self.stage('visual',config)
        config=self.write_config(pending,f'caption_batch_{number}')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONIOENCODING='utf-8')
        env.pop('KLTN_DATA_ROOT',None)
        env['PYTHONPATH']=str(self.code)
        try:
            base.execute([sys.executable,'-u',self.run_dir/'caption_ablation_runner.py','--config',config],self.code,env)
        finally:self.checkpoint()
        if not all(self.complete(v) for v in batch):raise RuntimeError('Đợt còn thiếu caption')
        print(f'Đã xong đợt {number}; tải checkpoint trước khi dừng phiên.',flush=True)
        return self.checkpoint()
