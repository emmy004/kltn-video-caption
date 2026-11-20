import copy
import contextlib
import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import chapter4_test_runtime as rt

project=Path('D:/kltn-video-caption')
with tempfile.TemporaryDirectory() as temp:
    base=Path(temp)
    frozen=base/'frozen'
    with zipfile.ZipFile(project/'notebooks/Dev_ cấu hình/dev40_selected_config.zip') as z:
        rt.safe_extract(z,frozen)
    data=base/'input'
    (data/'raw_videos').mkdir(parents=True)
    shutil.copytree(project/'data/kltn-data/splits',data/'splits')
    shutil.copy2(project/'data/kltn-data/metadata.csv',data/'metadata.csv')
    ids=(data/'splits/test.txt').read_text().split()
    for vid in ids:(data/'raw_videos'/f'{vid}.mp4').touch()
    run=rt.TestRun(base/'run',frozen,data,project/'data/annotations')
    assert len(run.ids)==160
    run.reuse_preprocessing(project/'notebooks/bang4-1-thongkephandoan/bang_4_1_checkpoint_160.zip')
    assert all((run.root/'cache'/v/'segments.json').exists() for v in ids)
    checkpoint=run.checkpoint()
    other=rt.TestRun(base/'other',frozen,data,project/'data/annotations')
    other.restore(checkpoint)
    assert all((other.root/'cache'/v/'asr.json').exists() for v in ids)
    # Wrong configuration must not restore into an existing run.
    original=copy.deepcopy(other.identity)
    other.identity['configuration']['gate']['theta']=0.123
    try:
        other.restore(checkpoint)
        raise AssertionError('Accepted foreign configuration')
    except ValueError:pass
    other.identity=original
    # ZIP traversal must be rejected.
    bad=io.BytesIO()
    with zipfile.ZipFile(bad,'w') as z:z.writestr('../escape.txt','bad')
    bad.seek(0)
    with zipfile.ZipFile(bad) as z:
        try:
            rt.safe_extract(z,base/'safe')
            raise AssertionError('Accepted traversal')
        except ValueError:pass
    # Fake stage executes no models: verify 20-video split, aliases and resume skips.
    run.gate_python.parent.mkdir(parents=True)
    run.gate_python.touch()
    for vid in ids[:20]:rt.dump(run.root/'cache'/vid/'visual.json',{'results':[]})
    import yaml
    calls=[]
    def fake_stage(stage,config,variant=None,python=None):
        cfg=yaml.safe_load(Path(config).read_text())
        part=(Path(cfg['paths']['splits_dir'])/'test.txt').read_text().split()
        assert part==ids[:20] and not set(part)&set(run.selection['video_ids'])
        calls.append((stage,variant))
        for vid in part:
            if stage=='fusion':rt.dump(run.root/'cache'/vid/f'fusion.{variant}.json',{'variant':variant,'video':{'caption':'fixture'}})
            if stage=='export':rt.dump(run.root/'outputs'/variant/f'{vid}.json',{'caption':'fixture'})
    run.stage=fake_stage
    run.run_batch(1)
    assert all(run.complete(v) for v in ids[:20]) and not run.complete(ids[20])
    assert json.loads((run.root/'cache'/ids[0]/'fusion.gate_similarity.json').read_text())['copied_from']=='full'
    count=len(calls)
    run.run_batch(1)
    assert len(calls)==count
    # Real stage orchestration persists checkpoint even on subprocess failure.
    original_execute=rt.execute
    def fail(*args,**kwargs):raise RuntimeError('expected simulated subprocess failure')
    rt.execute=fail
    try:
        other.stage('gate',other.config_path,python='fixture-python')
        raise AssertionError('Expected failure')
    except RuntimeError as error:assert 'simulated' in str(error)
    finally:rt.execute=original_execute
    assert (other.run_dir/'timings.json').is_file()
    gate_cfg=yaml.safe_load(other.config_path.with_name(other.config_path.stem+'_gate.yaml').read_text())
    assert gate_cfg['asr']['device']=='cuda' and other.cfg['asr']['device']=='cpu'
print('PASS: 160 split, compatible 4.1 reuse, checkpoint restore, identity guard, ZIP guard, 20-video batches, aliases, resume, failure checkpoint, gate device.')
