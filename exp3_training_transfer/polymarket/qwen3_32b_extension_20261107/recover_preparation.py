"""Resume pinned weights using bounded HTTP ranges and verified cache publication.

Operational recovery only: preserves the original registration and base identity.
Unlike the installed Hub streaming retry loop, explicitly retries interrupted
chunked responses. Partial files remain resumable after a job interruption.
"""
import concurrent.futures
import json
import os
from pathlib import Path
import time

os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='60'
import requests
from filelock import FileLock
from huggingface_hub import HfApi, hf_hub_download
from config import MODEL_ID, MODEL_KEY, REVISION
from prepare import digest

HERE=Path(__file__).resolve().parent
CACHE=HERE.parents[2]/'.runtime/hf_home/hub'
REPO_FOLDER='models--'+MODEL_ID.replace('/','--')
ROOT=CACHE/REPO_FOLDER
SNAPSHOT=ROOT/'snapshots'/REVISION
RANGE_BYTES=32*1024*1024


def retry(call, label):
    for attempt in range(1,31):
        try:return call()
        except (requests.RequestException, OSError) as error:
            print(json.dumps(dict(event='retry',file=label,attempt=attempt,error=type(error).__name__)),flush=True)
            if attempt==30:raise
            time.sleep(min(attempt,10))


def download_weight(info):
    name=info.rfilename;expected=info.lfs.sha256;size=info.size
    blob=ROOT/'blobs'/expected;partial=blob.with_name(expected+'.incomplete')
    lock=CACHE/'.locks'/REPO_FOLDER/(expected+'.lock')
    lock.parent.mkdir(parents=True,exist_ok=True);blob.parent.mkdir(parents=True,exist_ok=True)
    destination=SNAPSHOT/name
    with FileLock(str(lock)):
        if blob.exists():
            if blob.stat().st_size!=size or digest(blob)!=expected:raise ValueError('Existing blob is invalid: '+name)
        else:
            if partial.exists() and partial.stat().st_size>size:raise ValueError('Oversized partial: '+name)
            session=requests.Session()
            while not partial.exists() or partial.stat().st_size<size:
                def chunk():
                    start=partial.stat().st_size if partial.exists() else 0
                    if start==size:return
                    end=min(size-1,start+RANGE_BYTES-1)
                    url=f'https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}'
                    with session.get(url,params={'download':'true','range_start':start},
                                     headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(20,60)) as response:
                        response.raise_for_status()
                        required=f'bytes {start}-{end}/{size}'
                        if response.status_code!=206 or response.headers.get('Content-Range')!=required:
                            raise requests.RequestException('Server did not honor exact requested range')
                        position=start
                        with partial.open('ab') as f:
                            try:
                                for block in response.iter_content(1024*1024):
                                    if position+len(block)>end+1:raise ValueError('Range overflow')
                                    f.write(block);position+=len(block)
                            finally:
                                f.flush();os.fsync(f.fileno())
                        if position!=end+1:raise requests.RequestException('Short range response')
                retry(chunk,name)
                current=partial.stat().st_size
                print(json.dumps(dict(event='progress',file=name,bytes=current,total=size)),flush=True)
            if digest(partial)!=expected:raise ValueError('Upstream SHA256 mismatch: '+name)
            os.replace(partial,blob)
            session.close()
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.is_symlink() or destination.exists():
            if not destination.exists() or digest(destination)!=expected:raise ValueError('Snapshot path mismatch: '+name)
        else:destination.symlink_to(os.path.relpath(blob,destination.parent))
    print(json.dumps(dict(event='verified',file=name,bytes=size,sha256=expected)),flush=True)
    return name,expected


def main():
    info=retry(lambda:HfApi().model_info(MODEL_ID,revision=REVISION,files_metadata=True,token=False),'metadata')
    if info.sha!=REVISION:raise ValueError('Unexpected upstream revision')
    entries={f.rfilename:f for f in info.siblings}
    small=['config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json',
           'generation_config.json','vocab.json','merges.txt','added_tokens.json','special_tokens_map.json']
    for name in small:
        if name in entries:
            retry(lambda: hf_hub_download(MODEL_ID,name,revision=REVISION,cache_dir=str(CACHE),token=False),name)
    index=json.loads((SNAPSHOT/'model.safetensors.index.json').read_text())
    weights=sorted(set(index['weight_map'].values()))
    if len(weights)!=17:raise ValueError('Unexpected shard count')
    print(json.dumps(dict(event='resume',model=MODEL_ID,revision=REVISION,shards=len(weights),range_bytes=RANGE_BYTES)),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        hashes=dict(pool.map(download_weight,[entries[n] for n in weights]))
    for name in small:
        if name in entries:
            if (SNAPSHOT/name).stat().st_size!=entries[name].size:raise ValueError('Wrong file size: '+name)
    for name in ['config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json']:
        hashes[name]=digest(SNAPSHOT/name)
    result=dict(model_key=MODEL_KEY,model_id=MODEL_ID,revision=REVISION,snapshot=str(SNAPSHOT),
                files_sha256=hashes,upstream_weight_hashes_verified=True)
    target=HERE/'base_manifest.json'
    if target.exists():
        if json.loads(target.read_text())!=result:raise ValueError('Existing base manifest differs')
    else:
        with target.open('x') as f:json.dump(result,f,indent=2)
    print('Preparation complete: all 17 weight shards verified',flush=True)


if __name__=='__main__':main()
