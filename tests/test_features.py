import unittest
import pandas as pd
import numpy as np
from features import Features, RAW
from train import clean
from generate_demo import generate
class Tests(unittest.TestCase):
    def test_zero_views(self):
        x=generate(20)[RAW].head(1).copy(); x['views']=0
        self.assertTrue(np.isnan(Features().transform(x).engagement_rate.iloc[0]))
    def test_engagement(self):
        x=generate(20)[RAW].head(1).copy(); x['views']=100; x['likes']=10; x['comments']=5
        self.assertAlmostEqual(Features().transform(x).engagement_rate.iloc[0],.15)
    def test_clean(self):
        x=generate(100); y=clean(pd.concat([x,x])); self.assertFalse(y.duplicated().any())
    def test_prediction(self):
        import joblib
        from pathlib import Path
        p=Path('artifacts/model.joblib')
        if not p.exists(): self.skipTest('Train first')
        model=joblib.load(p); x=generate(100)[RAW].head(5); self.assertTrue(np.isfinite(model.predict(x)).all())
