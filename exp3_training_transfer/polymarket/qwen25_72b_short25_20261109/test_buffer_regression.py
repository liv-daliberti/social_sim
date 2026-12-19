"""Regression for the rank-local replay that inflated the 72B update budget."""
from collections import deque
from pathlib import Path
import re
import unittest

HERE = Path(__file__).resolve().parent


def simulate(capacity, rounds=25):
    buffer = deque(maxlen=capacity)
    cumulative = 0
    history = []
    # Four learners, global batch16, local microbatch1: accumulation = 4.
    for round_id in range(1, rounds + 1):
        buffer.extend((round_id, i) for i in range(4 * 8))
        cumulative += len(buffer) // 4
        history.append((cumulative, {r for r, _ in buffer}))
    return history


class BufferRegression(unittest.TestCase):
    def test_original_configuration_reproduces_observed_updates(self):
        text = (HERE / 'reports/full_qwen25_72b_seed42_j32179300/train.log').read_text(errors='replace')
        observed = [int(float(v)) for v in re.findall(r"'misc/policy_sgd_step': ([0-9.]+)", text)]
        expected = [0] + [n for n, _ in simulate(64)]
        # Repeated endpoint logging does not represent another update.
        deduplicated = list(dict.fromkeys(observed))
        self.assertEqual(deduplicated, expected)
        self.assertEqual(expected[-1], 392)
        self.assertEqual(simulate(64)[1][1], {1, 2})

    def test_corrected_capacity_has_no_stale_samples(self):
        for r, (updates, generations) in enumerate(simulate(32), 1):
            self.assertEqual(updates, r * 8)
            self.assertEqual(generations, {r})

    def test_original_verifier_rejects_regression_and_accepts_fixed_budget(self):
        from counters import verify_counters
        def log(sgd):
            return str({'misc/global_step': 25, 'misc/query_step': 3200,
                        'misc/policy_sgd_step': sgd, 'misc/pi_beta_version': 25,
                        'train/policy_grad_norm_nan': 0, 'train/policy_grad_norm_inf': 0})
        with self.assertRaises(ValueError):
            verify_counters(log(simulate(64)[-1][0]), 25)
        self.assertEqual(verify_counters(log(simulate(32)[-1][0]), 25)['misc/policy_sgd_step'], 200)

    def test_launch_correction_only_changes_buffer_and_provenance(self):
        original = (HERE / 'train_node302_ray_owner.sh').read_text()
        fixed = (HERE / 'train_buffer32.sh').read_text()
        restored = fixed.replace('--pi_buffer_maxlen_per_device 32', '--pi_buffer_maxlen_per_device 64')
        restored = restored.replace('cp "$CAMPAIGN/train_buffer32.sh"', 'cp "$CAMPAIGN/train_node302_ray_owner.sh"')
        restored = restored.replace('cp "$CAMPAIGN/buffer32_amendment.json" "$OUT/buffer32_amendment.json"\n', '')
        self.assertEqual(original, restored)


if __name__ == '__main__':
    unittest.main()
