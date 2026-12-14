import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
NUM = ['views','likes','comments','watch_time_minutes','video_length_minutes','subscribers']
CAT = ['category','device','country']
TARGET = 'ad_revenue_usd'
RAW = NUM + CAT
EXTRA = ['engagement_rate','average_watch_minutes']
class Features(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X[RAW].copy()
        for c in NUM:
            X[c] = pd.to_numeric(X[c], errors='coerce').replace([np.inf,-np.inf],np.nan)
            X.loc[X[c]<0,c] = np.nan
        for c in CAT:
            X[c] = X[c].map(lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else np.nan)
        denominator = X.views.where(X.views>0)
        X['engagement_rate'] = (X.likes+X.comments)/denominator
        X['average_watch_minutes'] = X.watch_time_minutes/denominator
        return X
