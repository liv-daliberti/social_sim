"""Apply the frozen news instrument to one registered trajectory checkpoint."""
import argparse
from pathlib import Path
import common

def main():
    p=argparse.ArgumentParser();p.add_argument('--item',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    common.check_sources();item,adapter=common.resolve(a.item)
    def resolve(spec,key,system):
        if key!=item['model_key'] or system!=item['system']:raise ValueError('Identity mismatch')
        return adapter
    common.ext.resolve_adapter=resolve
    common.ext.run_unit(common.DESIGN,item['model_key'],item['system'],common.HERE/'results'/item['key'],dry_run=a.dry_run)

if __name__=='__main__':main()
