"""Lightweight checks for training-budget and scheduler regression risks."""
import ast
from pathlib import Path
import unittest
from counters import verify_counters

HERE=Path(__file__).resolve().parent

class RestartTests(unittest.TestCase):
    def log(self, rounds, updates):
        return repr({'misc/global_step':rounds,'misc/query_step':rounds*128,
                     'misc/policy_sgd_step':updates,'misc/pi_beta_version':rounds,
                     'train/policy_grad_norm_nan':0,'train/policy_grad_norm_inf':0})
    def test_correct_budget(self):
        self.assertEqual(verify_counters(self.log(50,400),50)['misc/policy_sgd_step'],400)
        self.assertEqual(verify_counters(self.log(2,16),2)['misc/policy_sgd_step'],16)
    def test_replayed_updates_rejected(self):
        with self.assertRaises(ValueError):verify_counters(self.log(50,792),50)
    def test_actual_stop_branch(self):
        tree=ast.parse((HERE/'run_mechanism_rl_ray_owner.py').read_text())
        learner=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BiasedNewsLearner')
        init=next(n for n in learner.body if isinstance(n,ast.FunctionDef) and n.name=='_init')
        assignment=next(n for n in init.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='rounds')
        expression=compile(ast.Expression(assignment.value),'<rounds>','eval')
        self.assertEqual(eval(expression,{},dict(stage='canary')),2)
        self.assertEqual(eval(expression,{},dict(stage='full')),50)
    def test_new_hardware_no_cancelled_dependency(self):
        for name in ['train_node302_ray_owner.sbatch','train_node302_ray_owner.sh']:
            s=(HERE/name).read_text()
            self.assertIn('--gres=gpu:a6000:4',s)
            self.assertNotIn('--nodelist=',s)
            self.assertNotIn('--dependency=',s)
        s=(HERE/'train_node302_ray_owner.sh').read_text()
        self.assertIn('--pi_buffer_maxlen_per_device 64',s)
        self.assertIn('--num_gpus_per_actor 2',s)

if __name__=='__main__':unittest.main()
