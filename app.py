from pathlib import Path
import json, joblib
import pandas as pd
import streamlit as st
from features import NUM,CAT
st.set_page_config(page_title='Content Monetization Modeler',page_icon='📊',layout='wide')
A=Path(__file__).resolve().parent/'artifacts'
@st.cache_resource
def load():
    return joblib.load(A/'model.joblib'),json.loads((A/'metadata.json').read_text())
st.title('Content Monetization Modeler')
try: model,meta=load()
except (OSError,ValueError) as e:
    st.error(f'Train the model first: {e}'); st.stop()
if meta['source']=='demo': st.warning('Demo synthetic data — not official GUVI results or real YouTube earnings.')
st.caption(f"Selected model: {meta['model']} · {meta['source']} dataset")
predict,analytics,evaluation=st.tabs(['Revenue prediction','Visual analytics','Model evaluation'])
with predict:
    with st.form('prediction'):
        values={}; cols=st.columns(2)
        for i,c in enumerate(NUM):
            values[c]=cols[i%2].number_input(c.replace('_',' ').title(),min_value=0.,value=meta['defaults'][c])
        for i,c in enumerate(CAT): values[c]=cols[i%2].selectbox(c.title(),meta['categories'][c] or ['Unknown'])
        submitted=st.form_submit_button('Predict revenue')
    if submitted:
        if values['video_length_minutes']<=0: st.error('Video length must be positive.')
        else:
            p=float(model.predict(pd.DataFrame([values]))[0]); st.metric('Estimated revenue (USD)',f'${max(0,p):,.2f}')
            if p<0: st.caption('Negative raw prediction displayed as zero.')
            if values['views']>0: st.metric('Engagement rate',f"{(values['likes']+values['comments'])/values['views']:.2%}")
            st.caption('Estimate for the supplied video-day metrics; not a guaranteed payout.')
with analytics:
    st.image(str(A/'revenue.png')); st.image(str(A/'correlation.png'))
    st.bar_chart(pd.read_csv(A/'category.csv').set_index('category')['mean']); st.caption('Mean revenue by category (not causal).')
    st.json(json.loads((A/'audit.json').read_text()),expanded=False)
with evaluation:
    scores=pd.read_csv(A/'metrics.csv'); st.dataframe(scores,hide_index=True); st.bar_chart(scores.set_index('model')['rmse']); st.caption('Test RMSE; model selected using training cross-validation RMSE.')
    st.bar_chart(pd.read_csv(A/'importance.csv').set_index('feature')); st.caption('Permutation importance: increase in RMSE when a feature is shuffled; not causal.')
    st.scatter_chart(pd.read_csv(A/'predictions.csv').head(2000),x='actual',y='predicted')
