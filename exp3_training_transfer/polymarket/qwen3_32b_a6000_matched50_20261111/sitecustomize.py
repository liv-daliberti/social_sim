"""Give each inference worker private local compiler caches before torch imports."""
import os
from pathlib import Path

def isolate():
    root=os.environ.get('QWEN_INFERENCE_CACHE_ROOT')
    if not root:return
    directory=Path(root)/('pid_'+str(os.getpid()))
    for name,leaf in [('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor')]:
        target=directory/leaf;target.mkdir(parents=True,exist_ok=True);os.environ[name]=str(target)
isolate()
if hasattr(os,'register_at_fork'):os.register_at_fork(after_in_child=isolate)
