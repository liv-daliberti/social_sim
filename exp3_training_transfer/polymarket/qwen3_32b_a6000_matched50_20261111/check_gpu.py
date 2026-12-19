"""Record and enforce the requested four-A6000 training allocation."""
import json
import os
from pathlib import Path
import torch

if __name__ == '__main__':
    names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(names)!=4 or any(n!='NVIDIA RTX A6000' for n in names):
        raise ValueError('Expected four RTX A6000 GPUs: '+repr(names))
    print(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],stage=os.environ['STAGE'],gpus=names)),flush=True)
