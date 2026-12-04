"""Paper-only horizon research. No brokerage or order submission."""
from pathlib import Path
import argparse, datetime as dt, hashlib, html, json, time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor

ROOT=Path(__file__).resolve().parent
FILES={'BTC-USD':'coinbase_btcusd_365d.csv','ETH-USD':'ETH-USD_365d.csv','SOL-USD':'SOL-USD_365d.csv'}
ASSETS=list(FILES); FEE=.0025; SLIP=.001; CAP=.2; BUFFER=.0025
WARM=60; TRAIN=120; TEST=45; HORIZONS=(24,48,72,168)
MODELS=('LightGBM','Ridge'); FEATURES=['r1','r6','r24','r72','r168','r504','ema10','ema30','vol24','vol168','range24','volume_z','btc24','btc168']
COLUMNS=['timestamp','open','high','low','close','volume']

def load(path):
    d=pd.read_csv(path)
    if list(d.columns)!=COLUMNS or d.empty or not np.isfinite(d.to_numpy()).all(): raise ValueError(f'Invalid CSV: {path}')
    if not (d.timestamp%3600==0).all() or not (d.timestamp.diff().dropna()>0).all(): raise ValueError(f'Invalid timestamps: {path}')
    if not ((d[['open','high','low','close']]>0).all().all() and (d.volume>=0).all() and (d.high>=d[['open','close','low']].max(axis=1)).all() and (d.low<=d[['open','close','high']].min(axis=1)).all()): raise ValueError(f'Invalid OHLCV: {path}')
    return d.set_index(pd.to_datetime(d.pop('timestamp'),unit='s',utc=True))

def net(gross,multiple=1):
    return (1+gross)*(1-SLIP*multiple)*(1-FEE*multiple)/((1+SLIP*multiple)*(1+FEE*multiple))-1

def segments(data):
    ix=data[ASSETS[0]].index
    for a in ASSETS[1:]: ix=ix.intersection(data[a].index)
    ix=ix.sort_values()
    if not len(ix): return
    split=np.flatnonzero(np.diff(ix.asi8)!=pd.Timedelta(hours=1).value)+1
    for idx in np.split(np.arange(len(ix)),split):
        if len(idx): yield {a:data[a].loc[ix[idx]] for a in ASSETS}

def features(d):
    c=d.close.shift(1); v=d.volume.shift(1); ret=c.pct_change(); f=pd.DataFrame(index=d.index)
    for k in (1,6,24,72,168,504): f[f'r{k}']=c.pct_change(k)
    for k in (10,30): f[f'ema{k}']=c/c.ewm(span=k*24,adjust=False,min_periods=k*24).mean()-1
    for k in (24,168): f[f'vol{k}']=ret.rolling(k).std()
    f['range24']=((d.high-d.low)/d.close).shift(1).rolling(24).mean()
    lv=np.log1p(v); f['volume_z']=(lv-lv.rolling(168).mean())/lv.rolling(168).std().replace(0,np.nan)
    return f

def panel(data,h):
    f={a:features(d) for a,d in data.items()}
    for a,d in f.items():
        d['btc24']=f['BTC-USD'].r24; d['btc168']=f['BTC-USD'].r168; d['asset']=a
        d['gross']=data[a].open.shift(-h)/data[a].open-1
    return pd.concat(f.values()).sort_index(kind='stable').replace([np.inf,-np.inf],np.nan).dropna(subset=FEATURES+['gross'])

def split(p,start,end,origin,h):
    lower=max(origin+pd.Timedelta(days=WARM),start-pd.Timedelta(days=TRAIN))
    # One nonoverlapping training label per asset per horizon; anchor to fold training start at midnight.
    anchor=lower.ceil('D'); step=pd.Timedelta(hours=h)
    train=p[(p.index>=anchor)&(p.index+step<start)&((p.index-anchor)%step==pd.Timedelta(0))]
    test=p[(p.index>=start)&(p.index+step<=end)&(p.index.hour==0)]
    return train,test

def forecast(tr,te,model):
    if len(tr)<30: raise ValueError('Insufficient training examples')
    if model=='Ridge': estimator=make_pipeline(StandardScaler(),Ridge(alpha=100))
    else: estimator=LGBMRegressor(n_estimators=60,learning_rate=.04,num_leaves=7,max_depth=3,min_child_samples=15,reg_lambda=5,verbosity=-1,random_state=42,n_jobs=2,deterministic=True,force_col_wise=True)
    estimator.fit(tr[FEATURES],tr.gross)
    return estimator.predict(te[FEATURES])

def choose(te,pred,h):
    # Select on predicted net return with fixed cushion. No use of realized outcomes.
    p=te[['asset']].copy(); p['forecast']=pred; p['predicted_net']=net(np.asarray(pred)); p['eligible']=p.predicted_net>BUFFER; p['selected']=False
    for a in ASSETS:
        available=None
        for t,row in p[p.asset==a].iterrows():
            if row.eligible and (available is None or t>=available):
                p.loc[(p.index==t)&(p.asset==a),'selected']=True; available=t+pd.Timedelta(hours=h)
    return p

def simulate(data,entries,start,end,h,multiple=1):
    ix=pd.date_range(start,end,freq='h'); total=np.zeros(len(ix)); trades=[]
    f=FEE*multiple; s=SLIP*multiple
    for a in ASSETS:
        prices=data[a].loc[ix,'open'].to_numpy(); sleeve=np.empty(len(ix)); cash=1/len(ASSETS); qty=0.; exit_i=-1
        selected=entries[(entries.asset==a)&entries.selected] if len(entries) else entries
        times=set(selected.index); entry_i=None; invested=0.
        for i,t in enumerate(ix):
            if qty and i==exit_i:
                proceeds=qty*prices[i]*(1-s)*(1-f); cash+=proceeds
                trades.append(dict(asset=a,entry=str(ix[entry_i]),exit=str(t),entry_open=float(prices[entry_i]),exit_open=float(prices[i]),net_trade=float(proceeds/invested-1),allocation=float(invested),pnl=float(proceeds-invested)))
                qty=0.
            if t in times:
                if qty or i+h>=len(ix): raise AssertionError('Overlap or trade beyond fold')
                invested=cash*CAP; cash-=invested; qty=invested/(prices[i]*(1+s)*(1+f)); exit_i=i+h; entry_i=i
            sleeve[i]=cash+qty*prices[i]*(1-s)*(1-f)
        if qty: raise AssertionError('Open trade at end')
        total+=sleeve
    return total,trades

def basket(data,start,end,multiple):
    ix=pd.date_range(start,end,freq='h'); eq=1-CAP+CAP*np.mean([1+net(data[a].loc[ix,'open'].to_numpy()/data[a].loc[start,'open']-1,multiple) for a in ASSETS],axis=0); return eq

def stats(eq,stress,zero,trades):
    eq=np.r_[1.,eq]; return {'net':float(eq[-1]-1),'stress':float(stress[-1]-1),'zero_cost':float(zero[-1]-1),'drawdown':float(np.min(eq/np.maximum.accumulate(eq)-1)),'trades':int(trades)}

def chain(arrays):
    if not arrays: raise ValueError('No folds')
    out=[]; base=1.
    for a in arrays: out.append(base*a); base*=a[-1]
    return np.concatenate(out)

def run(paths,out,tag):
    began=time.perf_counter(); out.mkdir(parents=True,exist_ok=True)
    data={a:load(paths[a]) for a in ASSETS}; names=[f'{m} {h}h' for m in MODELS for h in HORIZONS]+['Cash','20% static basket']; arrays={k:[[],[],[]] for k in names}; counts={k:0 for k in names}; folds=[]; coverage=[]; trades=[]; predictions=[]; hourly=[]
    for segment in segments(data):
        idx=segment[ASSETS[0]].index; origin=idx[0]; first=(origin+pd.Timedelta(days=WARM+TRAIN)).ceil('D'); last=idx[-1]; num=0
        if first+pd.Timedelta(days=TEST)>last:
            coverage.append(dict(start=str(origin),end=str(last),hours=len(idx),folds=0)); continue
        panels={h:panel(segment,h) for h in HORIZONS}; start=first
        while start+pd.Timedelta(days=TEST)<=last:
            end=start+pd.Timedelta(days=TEST); n=len(folds)+1; fold=dict(fold=n,start=str(start),end=str(end),models={}); num+=1
            for h in HORIZONS:
                tr,te=split(panels[h],start,end,origin,h)
                assert tr.index.max()+pd.Timedelta(hours=h)<start
                if te.empty: raise ValueError('Empty evaluation')
                for m in MODELS:
                    name=f'{m} {h}h'; pred=forecast(tr,te,m); decisions=choose(te,pred,h)
                    eq,ledger=simulate(segment,decisions,start,end,h,1); stress,_=simulate(segment,decisions,start,end,h,2); zero,_=simulate(segment,decisions,start,end,h,0)
                    r=stats(eq,stress,zero,len(ledger)); r['train_rows']=len(tr); fold['models'][name]=r
                    for j,v in enumerate((eq,stress,zero)): arrays[name][j].append(v)
                    counts[name]+=len(ledger); trades.extend(dict(fold=n,method=name,**x) for x in ledger)
                    predictions.append(decisions.assign(fold=n,method=name,actual_gross=te.gross.to_numpy()))
                    hourly.append(pd.DataFrame({'fold':n,'method':name,'equity':eq,'stress_equity':stress,'zero_cost_equity':zero},index=pd.date_range(start,end,freq='h')))
            for name in names[-2:]:
                eqs=[np.ones(24*TEST+1)]*3 if name=='Cash' else [basket(segment,start,end,i) for i in (1,2,0)]
                fold['models'][name]=stats(*eqs,0)
                for j,v in enumerate(eqs): arrays[name][j].append(v)
            folds.append(fold); print(f'Fold {n} {start.date()} — {end.date()} complete',flush=True); start=end
        coverage.append(dict(start=str(origin),end=str(last),hours=len(idx),folds=num))
    if not folds: raise ValueError('No complete evaluation window; need at least 225 consecutive days after alignment.')
    overall={}
    for name in names:
        r=stats(*(chain(x) for x in arrays[name]),counts[name]); r['positive_folds']=sum(f['models'][name]['net']>0 for f in folds); r['ending_equity']=1000*(1+r['net']); overall[name]=r
    for name in names[:-2]:
        r=overall[name]; r['screen_pass']=bool(r['net']>max(0,overall[names[-1]]['net']) and r['stress']>0 and r['positive_folds']>=max(3,int(np.ceil(.75*len(folds)))) and r['trades']>=30 and r['drawdown']>=-.12)
    report=dict(tag=tag,source={a:{'file':Path(paths[a]).name,'rows':len(data[a]),'sha256':hashlib.sha256(Path(paths[a]).read_bytes()).hexdigest()} for a in ASSETS},coverage=coverage,folds=folds,overall=overall,runtime=time.perf_counter()-began)
    (out/'v8_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); pd.DataFrame(trades,columns=['fold','method','asset','entry','exit','entry_open','exit_open','net_trade','allocation','pnl']).to_csv(out/'v8_trades.csv',index=False); pd.concat(predictions).to_csv(out/'v8_predictions.csv',index_label='utc'); pd.concat(hourly).to_csv(out/'v8_hourly_equity.csv',index_label='utc')
    render(report,out/'v8_report.html'); print('Report:',out/'v8_report.html'); return report

def render(r,path):
    def table(headers,rows): return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
    pct=lambda x:f'{x:+.2%}'
    rows=[[m,pct(v['net']),pct(v['stress']),pct(v['zero_cost']),pct(v['drawdown']),v['trades'] if m!='20% static basket' else '—',f"{v['positive_folds']}/{len(r['folds'])}",f"${v['ending_equity']:,.2f}",'PASS' if v.get('screen_pass') else ('FAIL' if 'screen_pass' in v else 'Benchmark')] for m,v in r['overall'].items()]
    names=list(r['overall']); folds=[[f['fold'],f['start'][:10],f['end'][:10]]+[pct(f['models'][m]['net']) for m in names] for f in r['folds']]
    coverage=[[x['start'],x['end'],x['hours'],x['folds']] for x in r['coverage']]
    status='At least one exploratory screen passed' if any(x.get('screen_pass') for x in r['overall'].values()) else 'No model passed the exploratory screen'
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><title>V8 horizon research</title><style>body{background:#0d1420;color:#e5edf8;font:15px system-ui;max-width:1180px;margin:40px auto;padding:0 20px}h1{font-size:30px}.note{padding:16px;background:#282722;border:1px solid #625840;border-radius:8px;color:#ffdc91}table{border-collapse:collapse;width:100%;margin:16px 0}td,th{text-align:left;padding:10px;border-bottom:1px solid #344256;white-space:nowrap}th{background:#1b283b}p{line-height:1.55}.scroll{overflow:auto}</style><h1>V8 — Return forecasting and holding horizons</h1>'''
    page+=f'<p>{html.escape(r["tag"])} · BTC / ETH / SOL · {r["runtime"]:.2f} seconds compute</p><div class="note">{status}. Paper-only. Retrospective research, not a proof of profit. No live orders or leverage.</div><h2>Chained evaluation</h2>'+table(['Method','Net','2× costs','Zero costs','Hourly open drawdown','Closed trades','Positive folds','End $1,000','Screen'],rows)
    page+='<h2>Evaluation windows (UTC; end is liquidation time)</h2>'+table(['Fold','Start','End']+names,folds)+'<h2>Continuous aligned data coverage</h2>'+table(['Start','End','Hours','Folds'],coverage)
    page+='<h2>Method and limitations</h2><p>Fixed eight variants (LightGBM and Ridge, 24/48/72/168-hour holding). 60-day warmup, 120-day rolling training, 45-day nonoverlapping evaluations. Training labels are nonoverlapping per asset and end strictly before evaluation. Features use only completed hourly candles. Direct gross return forecasts; expected net after 0.25% fees and 0.10% slippage per side must exceed an additional 0.25 percentage point cushion. Test entries at UTC midnight, no overlapping positions in an asset sleeve. 20% of each equal sleeve, no leverage. Hourly open-price net-liquidation marks omit within-hour drawdown. No stops; fixed holding period. Same decisions used in doubled- and zero-cost tests. Cash and 20% static basket benchmarks. Each fold starts from cash and equal sleeves; chained outcomes are not continuous trading across skipped periods. Gaps split aligned data without fabrication. Screen requires net above cash and basket, positive stressed return, at least 75% positive folds (minimum three), 30 trades and no worse than 12% drawdown. These are engineering thresholds. Variants are evaluated together, not a final untouched holdout. Older history (if run) is retrospective, and correlated assets are not independent. V7 differs in label sampling, model and portfolio accounting, so the 24h control here is not an exact reproduction.</p></html>'
    path.write_text(page,encoding='utf-8')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--older',action='store_true'); a=p.parse_args()
    if a.older:
        paths={s:ROOT/'data'/f'{s}_older_730d.csv' for s in ASSETS}; out=ROOT/'results'/'older'; tag='Earlier two-year history; not a prospective holdout'
    else:
        paths={s:ROOT/'data'/f for s,f in FILES.items()}; out=ROOT/'results'; tag='Previously inspected 365-day data'
    run(paths,out,tag)
if __name__=='__main__': main()
