import csv,json,importlib.util,runpy,shutil,sys,tempfile,types,zipfile
from pathlib import Path
import chapter4_test_runtime as base
from caption_ablation_runtime import CaptionRun

project=Path('D:/kltn-video-caption')
with tempfile.TemporaryDirectory() as temporary:
    w=Path(temporary);frozen=w/'frozen'
    with zipfile.ZipFile(project/'notebooks/Dev_ cấu hình/dev40_selected_config.zip') as z:base.safe_extract(z,frozen)
    data=w/'input';(data/'raw_videos').mkdir(parents=True)
    shutil.copytree(project/'data/kltn-data/splits',data/'splits')
    shutil.copy2(project/'data/kltn-data/metadata.csv',data/'metadata.csv')
    ids=(data/'splits/test.txt').read_text().split()
    for vid in ids:(data/'raw_videos'/f'{vid}.mp4').touch()
    ann=w/'annotations';ann.mkdir()
    with (ann/'ref_captions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['video_id','caption_1','caption_2'])
        for i in range(1,201):writer.writerow([f'v{i:03d}','REFERENCE_SENTINEL_ONE','REFERENCE_SENTINEL_TWO'])
    for name in ('ref_transcripts.csv','ref_srt.csv','ref_hashtags.csv'):(ann/name).write_text('video_id\n')
    run=CaptionRun(w/'run',frozen,data,ann)
    (run.run_dir/'caption_ablation_runner.py').write_text(Path('caption_ablation_runner.py').read_text())
    run.reuse_preprocessing(project/'notebooks/bang4-1-thongkephandoan/bang_4_1_checkpoint_160.zip')
    for vid in ids:
        segments=json.loads((run.root/'cache'/vid/'segments.json').read_text())['segments']
        base.dump(run.root/'cache'/vid/'visual.json',{'results':[{'segment_idx':s['idx'],'text':'A person prepares food.'} for s in segments]})
    sys.path.insert(0,str(run.code))
    import src.fusion.vistral as vistral
    calls=[]
    class Spy(vistral.MockLLM):
        def generate(self,messages):
            calls.append(messages[-1]['content'])
            return json.dumps({'caption':'Một người đang chuẩn bị món ăn.','hashtags':[]})
    vistral.VistralFusion=lambda *args:Spy()
    torch=types.ModuleType('torch');torch.manual_seed=lambda seed:None
    sys.modules['torch']=torch
    chosen=['v001','v142','v002']
    # v142 không lời; v002 cố tình thiếu transcript để kiểm tra không loại mẫu.
    base.dump(run.root/'cache/v002/asr.json',{'results':[]})
    cfg=run.write_config(chosen,'fixture')
    sys.argv=['caption_ablation_runner.py','--config',str(cfg)]
    runpy.run_path('caption_ablation_runner.py',run_name='__main__')
    assert all(run.complete(v) for v in chosen)
    assert not any('REFERENCE_SENTINEL' in c for c in calls)
    assert len(calls)==5,len(calls)  # 3 cho v001, 1 cho v142, 1 cho v002.
    assert any('[TRANSCRIPT]\n' in c and '[VISUAL]\n' not in c for c in calls)
    assert any('[VISUAL]\n' in c and '[TRANSCRIPT]\n' not in c for c in calls)
    assert any('[VISUAL]\n' in c and '[TRANSCRIPT]\n' in c for c in calls)
    assert json.loads((run.root/'cache/v142/caption_only.ablation_tv.json').read_text())['copied_from']=='ablation_v'
    before=len(calls);runpy.run_path('caption_ablation_runner.py',run_name='__main__');assert len(calls)==before
    checkpoint=run.checkpoint()
    other=CaptionRun(w/'other',frozen,data,ann)
    (other.run_dir/'caption_ablation_runner.py').write_text(Path('caption_ablation_runner.py').read_text())
    other.restore(checkpoint);assert all(other.complete(v) for v in chosen)
    assert not other.complete(ids[-1])
    # Kiểm tra ô chấm điểm giữ đủ mẫu và đúng tập con, không thử tải mô hình.
    for vid in ids:
        for variant in ('ablation_t','ablation_v','ablation_tv'):
            path=run.root/'cache'/vid/f'caption_only.{variant}.json'
            if not path.exists():base.dump(path,{'video':{'caption':''}})
    import src.eval.metrics as metrics
    metrics.bleu_cider=lambda refs,hyps:{'BLEU-1':0.1,'BLEU-4':0.01,'CIDEr':0.2}
    sys.argv=['caption_ablation_eval.py','--config',str(run.config_path)]
    runpy.run_path('caption_ablation_eval.py',run_name='__main__')
    with (run.root/'results/caption_ablation/bang_4_5_caption_ablation.csv').open(encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
    assert [int(x['Số video']) for x in r]==[112,112,48,160,112,48,160]
    assert any(int(x['Caption rỗng'])>0 for x in r)
print('PASS: C1/C2/C3 input separation, no reference leakage, non-speech reuse, empty-caption coverage, resume, checkpoint restore, 112/48/160 scoring subsets.')
