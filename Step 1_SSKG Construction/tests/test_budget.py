import pathlib,sys,unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from sskg_construction.llm_client import BudgetGuard,LLMCallError

class BudgetTests(unittest.TestCase):
    def test_reserves_before_attempt_and_tracks_actual_usage(self):
        b=BudgetGuard(1.0,2,0.15,0.60)
        reserve=b.reserve_attempt(1000,1000)
        b.settle(reserve,{"prompt_tokens":100,"completion_tokens":50})
        self.assertEqual(b.attempts,1)
        self.assertEqual(b.actual_usd,0.000045)
        self.assertEqual(b.reserved_usd,0.0)

    def test_attempt_and_spend_caps_block_before_sending(self):
        b=BudgetGuard(0.00001,1,0.15,0.60)
        with self.assertRaises(LLMCallError):b.reserve_attempt(100000,4096)
        c=BudgetGuard(1.0,1,0.15,0.60);c.reserve_attempt(1,1)
        with self.assertRaises(LLMCallError):c.reserve_attempt(1,1)

if __name__=='__main__':unittest.main()
