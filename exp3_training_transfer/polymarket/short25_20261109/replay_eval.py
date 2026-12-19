import argparse,subprocess,sys
import common

def main():
    p=argparse.ArgumentParser();p.add_argument('--model-key',required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    common.check_sources()
    subprocess.run([sys.executable,str(common.HERE/'register.py'),'--model-key',a.model_key,'--seed',str(a.seed)],check=True)
    for step in common.ext.read(common.HERE/'manifest.json')['evaluation_steps']:
        item=common.HERE/'items'/f'short25_{a.model_key}_seed{a.seed}_step{step:03d}.json'
        subprocess.run([sys.executable,'-u',str(common.HERE/'run_item.py'),'--item',str(item)],check=True)

if __name__=='__main__':main()
