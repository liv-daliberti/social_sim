"""Check the actual early-stop expression and preserve all other trainer code."""
import ast,json,subprocess,py_compile
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent

def main():
    old=HERE.parent/'trajectory_20261109';checked=[]
    for model in ['qwen3_4b','qwen3_8b','llama3_1_8b']:
        before=(old/(model+'_trainer.py')).read_text();after=(HERE/(model+'_trainer.py')).read_text()
        expected=before.replace('self.args.max_queries = np.inf','self.args.max_queries = 25 * args.rollout_batch_size * args.num_samples - 1  # Stop after 25 full rounds; preserve dataset and scheduler horizon.')
        assert after==expected
        tree=ast.parse(after)
        assignment=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(ast.unparse(t)=='self.args.max_queries' for t in n.targets))
        limit=eval(compile(ast.Expression(assignment.value),'<stop-limit>','eval'),{'args':SimpleNamespace(rollout_batch_size=16,num_samples=8)})
        runtime=HERE.parents[2]/'.runtime/oat/oat/learners/base.py'
        tree=ast.parse(runtime.read_text())
        condition=next(n.test for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=='self.get_current_query() > self.args.max_queries')
        current=0;obj=SimpleNamespace(args=SimpleNamespace(max_queries=limit),get_current_query=lambda:current)
        rounds=0
        while True:
            rounds+=1;current+=16*8
            if eval(compile(ast.Expression(condition),'<actual-stop-condition>','eval'),{'self':obj}):break
            assert rounds<=25
        assert (rounds,current,limit)==(25,3200,3199)
        checked.append(dict(model=model,rounds=rounds,responses=current,query_limit=limit,trainer_diff='only early-stop limit'))
    for f in HERE.glob('*.py'):py_compile.compile(str(f),doraise=True)
    for f in HERE.glob('*.sbatch'):subprocess.run(['bash','-n',str(f)],check=True)
    result=dict(status='pass',checks=checked,training_data_horizon=4800,saved_endpoint_convention='step25 evaluated; final26 must have identical weights')
    (HERE/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
