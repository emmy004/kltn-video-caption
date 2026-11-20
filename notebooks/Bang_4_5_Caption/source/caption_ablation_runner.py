"""Sinh caption cấp video, bỏ các lượt tạo/hiệu chỉnh phụ đề không dùng trong bảng caption."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.common.config import load_config
from src.common.schema import Segment,to_dict
from src.fusion import vistral
from src.fusion.configs import VARIANTS
from src.fusion.run import _video_level
from src.postprocess.parse import generate_json

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    cfg=load_config(args.config)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    vistral.PROMPT_DIR=Path(cfg['fusion']['prompt_dir'])
    import csv
    with Path(cfg['paths']['metadata']).open(encoding='utf-8-sig',newline='') as f:
        metadata={r['video_id']:r for r in csv.DictReader(f)}
    ids=(Path(cfg['paths']['splits_dir'])/'test.txt').read_text().split()
    cache=Path(cfg['paths']['cache'])
    fz=cfg['fusion'];llm=None
    try:
        for vi,vid in enumerate(ids,1):
            folder=cache/vid
            timeline=json.loads((folder/'segments.json').read_text())
            segments=[Segment(**s) for s in timeline['segments']]
            a=json.loads((folder/'asr.json').read_text())
            v=json.loads((folder/'visual.json').read_text())
            transcripts={r['segment_idx']:r['norm_text'] for r in a['results'] if r.get('norm_text')}
            visuals={r['segment_idx']:r['text'] for r in v['results']}
            for variant in ('ablation_t','ablation_v','ablation_tv'):
                dest=folder/f'caption_only.{variant}.json'
                if dest.is_file():continue
                if variant=='ablation_t' and str(metadata[vid]['has_speech'])=='0':
                    save(dest,{'variant':variant,'video':{'caption':'','skipped':True},'reason':'C1 không áp dụng video không lời'})
                    continue
                # C2 và C3 có cùng đầu vào khi không có transcript: dùng cùng một đầu ra.
                if variant=='ablation_tv' and not transcripts:
                    source=folder/'caption_only.ablation_v.json'
                    value=json.loads(source.read_text())
                    value.update(variant=variant,copied_from='ablation_v',elapsed_sec=0.0)
                    save(dest,value)
                    continue
                if llm is None:
                    llm=vistral.VistralFusion(fz['model'],fz['load_in_4bit'],fz['max_new_tokens'],fz['temperature'])
                retries=0
                def ask(name,context,required):
                    nonlocal retries
                    data,n=generate_json(llm.generate,vistral.build_messages(vistral.load_template(name),context,metadata[vid]['topic']),required,fz['max_retries'])
                    retries+=n
                    return data
                start=time.perf_counter()
                result=_video_level(segments,transcripts,visuals,VARIANTS[variant],ask,[])
                save(dest,{'variant':variant,'video':to_dict(result),'elapsed_sec':time.perf_counter()-start,
                           'retries':retries,'llm_stats':llm.pop_stats(),'mode':'caption_only'})
                print(f'caption {vi}/{len(ids)} {vid} {variant}: {result.caption}',flush=True)
    finally:
        if llm is not None:llm.unload()

if __name__=='__main__':main()
