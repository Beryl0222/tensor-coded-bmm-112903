from pathlib import Path
import json
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def test_exchange_bundle(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        x, y = bundle["items"]
        for item in [x, y]:
            a, b = map(np.asarray, (item["left"], item["right"]))
            self.assertEqual(a.shape[1], b.shape[0])
            self.assertEqual(a.shape[0] % bundle["row_parts"], 0)
        self.assertGreaterEqual(len(bundle["points"]), bundle["row_parts"] + 2 * bundle["max_errors"] + bundle["max_erasures"])
        self.assertEqual(len(set(bundle["points"].values())), len(bundle["points"]))
        self.assertIn("error", {row[1] for row in bundle["responses"][x["id"]]})
        self.assertIn("missing", {row[1] for row in bundle["responses"][x["id"]]})
        self.assertNotEqual(x["weight_id"], y["weight_id"])
