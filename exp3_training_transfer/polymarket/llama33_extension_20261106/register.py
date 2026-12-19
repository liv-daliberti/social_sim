"""Freeze this extension before its first forecast."""
from pathlib import Path
import json
import shutil
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fixed_history'))
import incremental as parent
import study

if __name__=='__main__':
    design=parent.HERE/'artifacts/frozen_incremental_20261106'
    plan,m=parent.load(design)
    assert len(plan)==1580 and m['n_markets']==316
    files=list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))+[HERE/'PROTOCOL.md']
    files += [Path(a['path']) for a in m['frozen_artifacts']]
    files += [HERE.parent/'data/exp3b_registered/manifest.json',HERE.parents[2]/'exp3_training_transfer/mechanism_family/run_mechanism_rl.py',
        HERE.parents[2]/'exp3_training_transfer/biased_news/forecast_scoring.py',
        HERE.parents[2]/'.runtime/oat/oat/learners/base.py',HERE.parents[2]/'.runtime/oat/oat/algorithms/ppo.py',
        HERE.parents[2]/'.runtime/oat/oat/interface.py']
    study.write_new(HERE/'plan.jsonl',plan,lines=True)
    files.append(HERE/'plan.jsonl')
    result=dict(status='registered_exploratory_extension',created_at=parent.now(),model_id='meta-llama/Llama-3.3-70B-Instruct',
        revision='6f6073b423013f6a7d4d9f39144961bfbfbc386b',seeds=[42,43,44],n_markets=316,n_prompts=1580,n_draws=31600,
        materials_release=m['release'],decoding=study.DECODING,artifacts=[parent.artifact(p) for p in sorted(set(files))])
    study.write_new(HERE/'registration.json',result)
    study.write_new(HERE/'manifest.json',result)
    print('Registered 316 markets, base plus three seeds, 31,600 draws')
