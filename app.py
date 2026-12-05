import time
import requests
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, brier_score_loss

st.set_page_config(page_title='BTC Hourly Hybrid', layout='centered')
BASE='https://api.exchange.coinbase.com/products/BTC-USD'

@st.cache_data(ttl=60)
def candles():
    end=pd.Timestamp.now(tz='UTC').floor('5min')
    rows=[]
    for i in range(15):
        b=end-pd.Timedelta(minutes=5*290*i); a=b-pd.Timedelta(minutes=5*290)
        r=requests.get(BASE+'/candles',params={'start':a.isoformat(),'end':b.isoformat(),'granularity':300},timeout=15)
        r.raise_for_status(); rows.extend(r.json()); time.sleep(.15)
    d=pd.DataFrame(rows,columns=['time','low','high','open','close','volume']).drop_duplicates('time')
    d.index=pd.to_datetime(d.pop('time'),unit='s',utc=True)
    d=d.sort_index().loc[lambda x:x.index<end].asfreq('5min')
    # Use completed bars only; index denotes closing time.
    d.index+=pd.Timedelta(minutes=5)
    return d

def features(d):
    c=d.close; r=np.log(c).diff(); delta=c.diff(); gain=delta.clip(lower=0).rolling(14).mean(); loss=(-delta.clip(upper=0)).rolling(14).mean()
    f=pd.DataFrame(index=d.index)
    f['r5']=r; f['r15']=np.log(c/c.shift(3)); f['r30']=np.log(c/c.shift(6)); f['r60']=np.log(c/c.shift(12))
    f['ema']=c.ewm(span=6).mean()/c.ewm(span=18).mean()-1
    f['rsi']=(gain/(gain+loss).replace(0,np.nan)).fillna(.5)
    f['volume']=np.log((d.volume+1)/(d.volume.rolling(24).mean()+1))
    f['vol']=r.rolling(24).std(); f['range']=(d.high-d.low)/c
    return f

M=['r5','r15','r30','r60','ema','rsi','volume']
S=['distance','vol','range','remaining']

def dataset(d):
    f=features(d); c=d.close
    # Historical hourly contracts: opening reference is the completed close at the hour.
    hour=f.index.floor('h'); start=c.reindex(hour).to_numpy()
    finish=c.reindex(hour+pd.Timedelta(hours=1)).to_numpy()
    f['distance']=np.log(c/start); f['remaining']=(60-f.index.minute)/60
    f['target']=np.where(np.isfinite(finish), (finish>=start).astype(float),np.nan)
    f['target']=f.target.where(np.isfinite(start)); f['end']=hour+pd.Timedelta(hours=1)
    return f.replace([np.inf,-np.inf],np.nan)

def fit_predict(train,test):
    ps=[]; models=[]
    for cols in (M,S):
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
        model.fit(train[cols],train.target.astype(int)); ps.append(model.predict_proba(test[cols])[:,1]); models.append(model)
    return ps,models

st.title('BTC · 1-hour hybrid predictor')
st.caption('Coinbase BTC-USD proxy • completed 5-minute bars • prediction only')
if st.button('Refresh market data'): st.cache_data.clear()
try:
    d=candles(); response=requests.get(BASE+'/ticker',timeout=10); response.raise_for_status(); spot=float(response.json()['price'])
    f=dataset(d); now=pd.Timestamp.now(tz='UTC'); start=now.floor('h'); end=start+pd.Timedelta(hours=1)
    if f.index[-1] < now.floor('5min') or f.index[-1].floor('h')!=start: raise ValueError('Latest completed candle is stale or missing.')
    ref=float(d.close.get(start,np.nan))
    if not np.isfinite(ref): raise ValueError('Hourly opening reference unavailable.')
    target=st.number_input('Contract opening / price to beat (USD)',min_value=1.,value=ref,step=1.,format='%.2f',key=str(start))
    st.caption('Default is Coinbase hourly opening proxy. Enter the exact contract reference if different.')
    train=f.dropna(subset=M+S+['target']); train=train[train.end<=f.index[-1]]
    cut=train.index[int(len(train)*.75)].floor('h'); a=train[train.end<=cut]; b=train[train.index>=cut]
    if len(a)<100 or len(b)<50: raise ValueError('Insufficient historical data.')
    p,_=fit_predict(a,b); blend=(p[0]+p[1])/2
    latest=f.iloc[[-1]].copy(); latest['distance']=np.log(spot/target); latest['remaining']=(end-now).total_seconds()/3600
    if latest[M+S].isna().any().any(): raise ValueError('Recent candle data has gaps.')
    _,models=fit_predict(train,latest); pm,ps=[m.predict_proba(latest[cols])[0,1] for m,cols in zip(models,(M,S))]; ph=(pm+ps)/2
    st.metric('Current Coinbase BTC price',f'${spot:,.2f}'); st.write(f'Price to beat: ${target:,.2f} · Minutes remaining: {(end-now).total_seconds()/60:.1f}')
    st.write(f'Contract ends: {end.tz_convert("America/New_York"):%I:%M %p ET}')
    for name,pv in [('Momentum model',pm),('Statistical model',ps),('Hybrid model',ph)]:
        st.write(f'**{name}:** {pv:.1%} UP / {1-pv:.1%} DOWN'); st.progress(float(pv))
    st.subheader('Prediction: '+('UP' if ph>=.5 else 'DOWN'))
    st.write('Model agreement: '+('Yes' if (pm>=.5)==(ps>=.5) else 'No'))
    st.caption('Raw model estimates, not calibrated probabilities. Live spot is used for distance; historical testing uses candle closes.')
    st.subheader('Historical holdout test')
    results=[]
    for name,v in [('Momentum',p[0]),('Statistical',p[1]),('Hybrid',blend),('50% baseline',np.full(len(b),.5))]:
        results.append({'Model':name,'Accuracy':f'{accuracy_score(b.target,v>=.5):.1%}','Brier loss (lower better)':round(brier_score_loss(b.target,v),4)})
    st.dataframe(pd.DataFrame(results),hide_index=True); st.caption(f'{len(b)} five-minute snapshots across {b.end.nunique()} hourly contracts; snapshots within an hour are correlated. Chronological split; no future labels in training.')
    st.line_chart(d.close.tail(144)); st.warning('Coinbase is not necessarily the settlement feed. No profitability or accuracy guarantee. Research only; no automated orders.')
except Exception as e:
    st.error(f'Unable to calculate a prediction: {e}'); st.stop()
