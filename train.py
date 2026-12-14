import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GroupShuffleSplit, GridSearchCV, GroupKFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
from features import Features, NUM, CAT, EXTRA, RAW, TARGET

def clean(df):
    missing=set(RAW+[TARGET,'video_id','date'])-set(df.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    df=df.drop_duplicates().copy()
    df[TARGET]=pd.to_numeric(df[TARGET],errors='coerce')
    df=df.loc[np.isfinite(df[TARGET]) & (df[TARGET]>=0) & df.video_id.notna()].copy()
    df[RAW]=Features().transform(df)[RAW]
    return df

def pipeline(model):
    pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),NUM+EXTRA),('cat',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='Unknown')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CAT)])
    return Pipeline([('features',Features()),('preprocess',pre),('model',model)])

def metrics(y,p):
    return dict(r2=r2_score(y,p),rmse=np.sqrt(mean_squared_error(y,p)),mae=mean_absolute_error(y,p))

def train(path,out,source):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(path); df=clean(raw)
    if df.video_id.nunique()<10: raise ValueError('Need at least 10 distinct video IDs')
    df.to_csv(out/'cleaned.csv',index=False)
    q=df[NUM+[TARGET]].quantile([.25,.75]); iqr=q.loc[.75]-q.loc[.25]
    audit={'raw_rows':len(raw),'clean_rows':len(df),'duplicates':int(raw.duplicated().sum()),'missing':raw.isna().sum().to_dict(),'iqr_outliers':((df[NUM+[TARGET]]<q.loc[.25]-1.5*iqr)|(df[NUM+[TARGET]]>q.loc[.75]+1.5*iqr)).sum().to_dict()}
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    df[NUM+[TARGET]].describe().to_csv(out/'summary.csv')
    df.groupby('category',dropna=False)[TARGET].agg(['mean','median','count']).to_csv(out/'category.csv')
    corr=Features().transform(df).select_dtypes('number').assign(ad_revenue_usd=df[TARGET]).corr(); corr.to_csv(out/'correlation.csv')
    fig,ax=plt.subplots(figsize=(10,8)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(corr)),corr.columns,rotation=90); ax.set_yticks(range(len(corr)),corr.columns); fig.colorbar(im); fig.tight_layout(); fig.savefig(out/'correlation.png'); plt.close(fig)
    fig,ax=plt.subplots(); ax.hist(df[TARGET],bins=50); ax.set(xlabel='Revenue USD',ylabel='Records'); fig.tight_layout(); fig.savefig(out/'revenue.png'); plt.close(fig)
    X=df[RAW]; y=df[TARGET]; groups=df.video_id.astype(str)
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,groups))
    Xtr,Xte=X.iloc[tr],X.iloc[te]; ytr,yte=y.iloc[tr],y.iloc[te]; g=groups.iloc[tr]
    models={'Linear Regression':(LinearRegression(),{}),'Ridge Regression':(Ridge(),{'model__alpha':[.1,10]}),'Decision Tree':(DecisionTreeRegressor(random_state=42),{'model__max_depth':[6,12]}),'Random Forest':(RandomForestRegressor(n_estimators=40,random_state=42,n_jobs=-1),{'model__max_depth':[8,14]}),'Gradient Boosting':(GradientBoostingRegressor(random_state=42,n_estimators=60),{'model__max_depth':[2,3]})}
    rows=[]; fitted={}
    for name,(model,grid) in models.items():
        search=GridSearchCV(pipeline(model),grid,cv=GroupKFold(3),scoring='neg_root_mean_squared_error',n_jobs=1)
        search.fit(Xtr,ytr,groups=g); fitted[name]=search.best_estimator_
        rows.append(dict(model=name,cv_rmse=-search.best_score_,**metrics(yte,search.predict(Xte)),parameters=str(search.best_params_)))
    scores=pd.DataFrame(rows).sort_values('cv_rmse'); scores.to_csv(out/'metrics.csv',index=False)
    best=scores.iloc[0]['model']; model=fitted[best]; joblib.dump(model,out/'model.joblib',compress=3)
    sample=Xte.sample(min(1000,len(Xte)),random_state=42); imp=permutation_importance(model,sample,yte.loc[sample.index],n_repeats=3,random_state=42,scoring='neg_root_mean_squared_error')
    pd.DataFrame({'feature':RAW,'importance':imp.importances_mean}).sort_values('importance',ascending=False).to_csv(out/'importance.csv',index=False)
    pd.DataFrame({'actual':yte,'predicted':model.predict(Xte)}).to_csv(out/'predictions.csv',index=False)
    meta={'source':source,'model':best,'categories':{c:sorted(df[c].dropna().unique().tolist()) for c in CAT},'defaults':{c:float(df[c].median()) if df[c].notna().any() else 0. for c in NUM},'train_rows':len(tr),'test_rows':len(te)}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)); print(scores.to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',default='artifacts'); p.add_argument('--source',required=True,choices=['demo','official']); a=p.parse_args(); train(a.data,a.out,a.source)
