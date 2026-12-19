"""Verify stream-interruption recovery without touching the real model cache."""
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import recover_preparation as recovery


class RecoveryTests(unittest.TestCase):
    def test_interrupted_stream_resumes_exact_written_offset(self):
        payload=b'abcdefghij';checksum=hashlib.sha256(payload).hexdigest();starts=[]
        class Response:
            status_code=206
            def __init__(self,start,end):
                self.start,self.end=start,end
                self.headers={'Content-Range':f'bytes {start}-{end}/10'}
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def raise_for_status(self):pass
            def iter_content(self,size):
                if self.start==0:
                    yield payload[:2]
                    raise recovery.requests.exceptions.ChunkedEncodingError('interrupted')
                yield payload[self.start:self.end+1]
        class Session:
            def get(self,url,params,headers,**kwargs):
                start,end=map(int,headers['Range'].removeprefix('bytes=').split('-'))
                starts.append(start);return Response(start,end)
            def close(self):pass
        with tempfile.TemporaryDirectory() as temp:
            cache=Path(temp);root=cache/recovery.REPO_FOLDER;snapshot=root/'snapshots'/recovery.REVISION
            with patch.multiple(recovery,CACHE=cache,ROOT=root,SNAPSHOT=snapshot,RANGE_BYTES=4),patch.object(recovery.requests,'Session',Session),patch.object(recovery.time,'sleep'):
                info=SimpleNamespace(rfilename='weight.safetensors',size=10,lfs=SimpleNamespace(sha256=checksum))
                self.assertEqual(recovery.download_weight(info),('weight.safetensors',checksum))
                self.assertEqual((snapshot/'weight.safetensors').read_bytes(),payload)
                self.assertEqual(starts,[0,2,6])
                recovery.download_weight(info)
                self.assertEqual(starts,[0,2,6])

    def test_corrupted_complete_blob_is_not_published(self):
        with tempfile.TemporaryDirectory() as temp:
            cache=Path(temp);root=cache/recovery.REPO_FOLDER;snapshot=root/'snapshots'/recovery.REVISION
            checksum=hashlib.sha256(b'good').hexdigest();(root/'blobs').mkdir(parents=True)
            (root/'blobs'/checksum).write_bytes(b'evil')
            with patch.multiple(recovery,CACHE=cache,ROOT=root,SNAPSHOT=snapshot):
                info=SimpleNamespace(rfilename='weight.safetensors',size=4,lfs=SimpleNamespace(sha256=checksum))
                with self.assertRaises(ValueError):recovery.download_weight(info)
                self.assertFalse((snapshot/'weight.safetensors').exists())


if __name__=='__main__':unittest.main()
