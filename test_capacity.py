import tempfile
import unittest
from pathlib import Path
import pandas as pd
from capacity import compare


class Capacity(unittest.TestCase):
    def test_alignment_and_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = pd.DataFrame(dict(row_id=range(20), y_true=[0]*16+[1]*4,
                                     probability_calibrated=[i/20 for i in range(20)]))
            data.to_csv(root/"logistic_regression_test_probabilities.csv", index=False)
            path = root/"gradient_boosting_test_probabilities.csv"
            data.iloc[::-1].to_csv(path, index=False)
            result = compare(root, 30)
            self.assertEqual(list(result.defaults), [1, 2, 4]*2)
            self.assertTrue((result.delta_low == 0).all() and (result.delta_high == 0).all())
            data.probability_calibrated = 1 - data.probability_calibrated
            data.to_csv(path, index=False)
            self.assertEqual(compare(root, 30).iloc[-1].defaults, 0)
            data.iloc[1:].to_csv(path, index=False)
            with self.assertRaises(ValueError):
                compare(root, 30)
