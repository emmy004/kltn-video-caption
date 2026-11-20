import csv
import importlib.util
import json
import tempfile
import zipfile
from pathlib import Path

import table42_asr as mod

project=Path('D:/kltn-video-caption')
data=project/'data/kltn-data'
checkpoint=project/'notebooks/bang4-1-thongkephandoan/bang_4_1_checkpoint_160.zip'
spec=importlib.util.spec_from_file_location('original_normalize',project/'src/asr/normalize.py')
orig=importlib.util.module_from_spec(spec);spec.loader.exec_module(orig)
for text in ('Ừm, Tôi đang ĂN bánh!!!','à và à; 123.45', 'thì thì ờ ăn  cơm','Hà-Nội _ kiểm tra'):
    assert mod.normalize_for_wer(text)==orig.normalize_for_wer(text)
rows=mod.read_csv(data/'metadata.csv')
test=(data/'splits/test.txt').read_text().split()
selected=[r for r in rows if r['video_id'] in test and r['has_speech']=='1']
assert len(selected)==112
with tempfile.TemporaryDirectory() as temporary:
    work=Path(temporary)
    refs=[];empty=0
    fixture=work/'fixture.zip'
    with zipfile.ZipFile(checkpoint) as zin,zipfile.ZipFile(fixture,'w',zipfile.ZIP_DEFLATED) as zout:
        zout.writestr('manifest.json',zin.read('manifest.json'))
        for row in selected:
            vid=row['video_id'];value=json.loads(zin.read(f'cache/{vid}/asr.json'))
            reference=' '.join(p['norm_text'] for p in value['results'] if p.get('norm_text'))
            if vid in ('v001','v002','v003'):
                hyp={'v001':'tôi đang ăn cơm','v002':'tôi ăn cơm','v003':'tôi đang ăn cơm'}[vid]
                reference={'v001':'tôi đang ăn bánh','v002':'tôi đang ăn cơm','v003':'tôi ăn cơm'}[vid]
                value['results']=[dict(segment_idx=0,norm_text=hyp,dropped_hallucinations=['fixture flagged'] if vid=='v001' else [])]
            elif not mod.normalize_for_wer(reference):
                reference='kiểm tra';empty+=1
            refs.append(dict(video_id=vid,transcript=reference))
            zout.writestr(f'cache/{vid}/asr.json',json.dumps(value,ensure_ascii=False))
    ref=work/'refs.csv';mod.write_csv(ref,refs)
    table,details=mod.evaluate(data,ref,fixture,work/'result',n_bootstrap=200)
    assert len(table)==5 and len(details)==112
    assert sum(r['S'] for r in details)==1
    assert sum(r['D'] for r in details)==1+2*empty
    assert sum(r['I'] for r in details)==1
    totals=mod.read_csv(work/'result/bang_4_2_so_lieu_goc.csv')[-1]
    assert abs(float(totals['WER_pct'])-100*(3+2*empty)/sum(r['N'] for r in details))<1e-10
    assert mod.bootstrap_ci(details,200)==mod.bootstrap_ci(details,200)
    refs.pop();mod.write_csv(work/'missing.csv',refs)
    try:
        mod.evaluate(data,work/'missing.csv',fixture,work/'bad',100)
        raise AssertionError('Silently accepted missing reference')
    except ValueError as e:assert 'thiếu transcript' in str(e)
    extracted=work/'unpacked'
    with zipfile.ZipFile(fixture) as z:z.extractall(extracted)
    folder_table,_=mod.evaluate(data,ref,extracted,work/'folder_result',200)
    assert folder_table==table
    (extracted/'cache/v001/asr.json').unlink()
    try:
        mod.evaluate(data,ref,extracted,work/'bad2',100)
        raise AssertionError('Silently accepted missing ASR')
    except ValueError as e:assert 'Thiếu ASR' in str(e)
print('PASS: normalization matches project, 112 test coverage, known S/D/I edits, weighted corpus WER, deterministic CI, ZIP/folder parity, missing-reference/cache guards.')
