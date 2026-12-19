"""CPU checks for expensive-run failure barriers and scheduling order."""
import unittest
from pathlib import Path
from config import MODEL_ID, TEMPLATE
from submit import graph, command
from verify_training import verify_counters


class CampaignChecks(unittest.TestCase):
    def test_same_generation_and_nonthinking_topology(self):
        self.assertEqual(MODEL_ID,'Qwen/Qwen3-32B')
        self.assertEqual(TEMPLATE,'auto_no_think')
        train=(Path(__file__).parent/'train.sbatch').read_text()
        self.assertIn('TEMPLATE=auto_no_think; GPUS=4',train)
        self.assertIn('--num_gpus_per_actor 2',train)
        self.assertIn('--rollout_batch_size_per_device 8',train)
        self.assertIn('--pi_buffer_maxlen_per_device 64',train)

    def test_all_seed_jobs_are_canary_gated(self):
        jobs=graph();by_key={j['key']:j for j in jobs}
        def ancestors(key):
            parents=by_key[key]['dependencies']
            return set(parents).union(*(ancestors(p) for p in parents))
        self.assertEqual([j['seed'] for j in jobs if j['stage']=='full'],[42,43,44])
        for seed in [42,43,44]:
            self.assertIn('canary',ancestors(f'full_{seed}'))
            self.assertIn(f'full_{seed}',ancestors(f'inference_seed_{seed}'))
            self.assertIn(f'inference_seed_{seed}',ancestors('analysis'))
        self.assertIn('inference_base',ancestors('analysis'))
        ids={}
        for i,j in enumerate(jobs):
            cmd=command(j,ids)
            if j['dependencies']:
                self.assertIn('--dependency=afterok:'+':'.join(ids[p] for p in j['dependencies']),cmd)
            ids[j['key']]=str(i+1)

    def test_completion_rejects_missing_rounds(self):
        def log(rounds):
            return '\n'.join(f"'{k}': {v}," for k,v in {
                'misc/global_step':rounds,'misc/query_step':rounds*128,
                'misc/policy_sgd_step':rounds*8,'misc/pi_beta_version':rounds,
                'train/policy_grad_norm_nan':0,'train/policy_grad_norm_inf':0}.items())
        verify_counters(log(2),2)
        verify_counters(log(300),300)
        with self.assertRaises(ValueError):verify_counters(log(299),300)
        with self.assertRaises(ValueError):verify_counters(log(300).replace("'train/policy_grad_norm_nan': 0", "'train/policy_grad_norm_nan': 1"),300)
        with self.assertRaises(ValueError):verify_counters(log(300).replace("'misc/query_step': 38400", "'misc/query_step': 9600"),300)


if __name__=='__main__':unittest.main()
