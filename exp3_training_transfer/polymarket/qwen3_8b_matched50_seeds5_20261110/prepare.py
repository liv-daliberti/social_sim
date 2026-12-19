"""Verify the retained base weights and frozen source inputs before training."""
from pathlib import Path
import hashlib
import extension as ext

def main():
    _,base=ext.validate()
    for name,expected in base['files_sha256'].items():
        path=Path(base['snapshot'])/name
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
        if h.hexdigest()!=expected:raise ValueError('Base weight/input changed: '+name)
        print('Verified '+name,flush=True)
    print('All retained base files match pinned hashes',flush=True)

if __name__=='__main__':main()
