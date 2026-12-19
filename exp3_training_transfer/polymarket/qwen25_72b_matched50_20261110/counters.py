"""Fail closed on incomplete training or invalid final adapter tensors."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def verify_counters(text, rounds):
    text = re.sub(r'\x1b\[[0-9;]*m', '', text)
    result = {}
    # Query counts are summed over ranks; other counters are averaged.
    expected = {'misc/global_step':rounds, 'misc/query_step':rounds*128,
                'misc/policy_sgd_step':rounds*8, 'misc/pi_beta_version':rounds}
    for key, final in expected.items():
        values = [float(x) for x in re.findall("'"+re.escape(key)+r"': ([-0-9.e+]+)", text)]
        if not values or values[-1] != final:
            raise ValueError(f'Incomplete {key}: {values[-1:]}, expected {final}')
        result[key] = values[-1]
    for suffix in ['nan','inf']:
        values = [float(x) for x in re.findall(r"'train/policy_grad_norm_"+suffix+r"': ([-0-9.e+]+)", text)]
        if not values or any(x != 0 for x in values):
            raise ValueError('Missing or nonfinite gradient-norm check: '+suffix)
    return result

