import unittest
import numpy as np
from aml.validation.design import select, diagnose, GROUPS


class DesignTest(unittest.TestCase):
    def test_training_dependencies(self):
        names = ["na_days_since_last_pair", "x_first_pair_ever", "x_const",
                 "product_code_vec_CC", "product_code_vec_AC", "x_activity", "x_linear"]
        raw = np.array([[i%2,i%2,1,i%3==0,i%3==1,i,i*2+i%2] for i in range(20)],float)
        with np.errstate(invalid="ignore"):
            corr = np.corrcoef(raw.T)
        std = raw.std(axis=0)
        selected, dropped = select(names, std, corr, "reduced")
        self.assertEqual(selected, [1,4,5])
        self.assertEqual(dropped["product_code_vec_CC"], "reference category")
        self.assertEqual(diagnose(names, std, corr)["constants"], ["x_const"])
        self.assertEqual(select(names,std,corr,"full150")[0],list(range(len(names))))

    def test_no_indirect_counts(self):
        names = ["x_log_amount","x_AML007","x_AML007_missing","x_AML009",
                 "x_rules_triggered_count","x_high_priority_rules_count","x_medium_priority_rules_count"]
        def kept(key):
            return select(names,np.ones(len(names)),np.eye(len(names)),key)[0]
        self.assertEqual(kept("no007"),[0,3])
        self.assertEqual(kept("no009"),[0,1,2])
        self.assertEqual(kept("no_both"),[0])
        self.assertEqual(kept("base"),[0])
        self.assertIn("no003",GROUPS["ablation"])
