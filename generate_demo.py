import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def generate(n=120000):
    r=np.random.default_rng(42)
    views=r.lognormal(9,1.3,n).astype(int)
    length=r.uniform(2,30,n)
    country=r.choice(['US','IN','UK','CA','DE'],n)
    category=r.choice(['Technology','Education','Gaming','Music','Lifestyle'],n)
    device=r.choice(['Mobile','Desktop','TV','Tablet'],n)
    rate=pd.Series(country).map({'US':5,'IN':0.8,'UK':4,'CA':4.5,'DE':3}).to_numpy()
    df=pd.DataFrame(dict(video_id=[f'v{i//3}' for i in range(n)],date=pd.Timestamp('2025-01-01')+pd.to_timedelta(r.integers(0,365,n),unit='D'),views=views,likes=(views*r.uniform(.01,.1,n)).astype(int),comments=(views*r.uniform(.001,.02,n)).astype(int),watch_time_minutes=views*length*r.uniform(.2,.8,n),video_length_minutes=length,subscribers=r.integers(100,1000000,n),category=category,device=device,country=country,ad_revenue_usd=np.maximum(0,views/1000*rate*(1+length/60)+r.normal(0,5,n))))
    for c in ['views','likes','comments','country','watch_time_minutes']:
        df.loc[r.choice(n,int(n*.05),replace=False),c]=np.nan
    return pd.concat([df,df.sample(frac=.02,random_state=42)],ignore_index=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--rows',type=int,default=120000); p.add_argument('--output',default='data/demo.csv'); a=p.parse_args(); Path(a.output).parent.mkdir(parents=True,exist_ok=True); generate(a.rows).to_csv(a.output,index=False)
