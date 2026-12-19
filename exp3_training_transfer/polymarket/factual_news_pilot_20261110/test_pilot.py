import copy
import unittest
from pilot import loss,validate_rows

class PilotTests(unittest.TestCase):
    def row(self):
        return dict(task_id='x',cutoff='2026-01-02T00:00:00Z',publication='2026-01-03T00:00:00Z',
                    forecast='2026-01-04T00:00:00Z',close='2026-01-05T00:00:00Z',y=1,
                    price_history=[dict(ts='2026-01-01T00:00:00Z')],
                    no_news='same history\nAdditional information: None',with_news='same history\nAdditional information: news')
    def test_value_sign(self):
        self.assertAlmostEqual(loss(.5,1)-loss(.8,1),.21)
        self.assertLess(loss(.5,0)-loss(.8,0),0)
    def test_invalid_is_not_dropped(self): self.assertEqual(loss(None,1),1)
    def test_temporal_leakage(self):
        r=self.row();validate_rows([r]);r['publication']=r['close']
        with self.assertRaises(AssertionError):validate_rows([r])
    def test_changed_history(self):
        r=self.row();r['with_news']='other history\nAdditional information: news'
        with self.assertRaises(AssertionError):validate_rows([r])
    def test_future_price(self):
        r=self.row();r['price_history'][0]['ts']=r['forecast']
        with self.assertRaises(AssertionError):validate_rows([r])
    def test_duplicate_tasks(self):
        r=self.row()
        with self.assertRaises(AssertionError):validate_rows([r,copy.deepcopy(r)])

if __name__=='__main__':unittest.main()
