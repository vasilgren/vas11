"""V10: fixed retrospective experiments. Paper simulation only; no order submission."""
from pathlib import Path
import hashlib, time, webbrowser, argparse
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
import v9, v8
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
FEATURES=v9.BASE+v9.REL+v9.DER
EXTRA=['funding_z','oi_price_interaction','vol_ratio','breadth','funding_relative','oi_relative']
# predeclared experiments; do not pick a winner as if these were untouched tests
VARIANTS=[('V9 derivatives dynamic',3,3,False,False,2),('Daily training',1,3,False,False,2),('Daily training + shrinkage',1,1,True,False,2),('Regime features + daily shrinkage',1,1,True,True,2),('V9 delayed archive (26h)',3,3,False,False,26),('Regime delayed archive (26h)',1,1,True,True,26)]

def sample(p,lo,hi,days):
    anchor=lo.ceil('D'); return p[(p.index>=anchor)&(p.index+v9.STEP<hi)&((p.index-anchor)%pd.Timedelta(days=days)==pd.Timedelta(0))]

def derivative_panel(data,lag):
    p=v9.panel(data,False)
    for a in v9.ASSETS:
        raw=pd.read_csv(ROOT/'data'/'derivatives'/f'{a}.csv')
        if list(raw.columns)!=['timestamp','funding_rate','open_interest']: raise ValueError('Bad derivative schema')
        raw.index=pd.to_datetime(raw.pop('timestamp'),utc=True,format='mixed',errors='raise')
        if not raw.index.is_unique: raise ValueError('Duplicate derivative timestamps')
        for c in raw:
            raw[c]=pd.to_numeric(raw[c],errors='raise')
            if not np.isfinite(raw[c].dropna()).all(): raise ValueError('Nonfinite derivatives')
        if (raw.open_interest.dropna()<=0).any(): raise ValueError('Invalid open interest')
        ix=data[a].index
        f=v9.asof_series(raw.funding_rate.dropna(),ix,f'{lag}h','12h')
        oi=v9.asof_series(raw.open_interest.dropna(),ix,f'{lag}h','30h')
        d=pd.DataFrame({'funding':f,'funding7d':f.rolling(168,min_periods=144).mean(),'oi24':oi/oi.shift(24)-1,'oi168':oi/oi.shift(168)-1},index=ix)
        sd=f.rolling(168,min_periods=144).std().replace(0,np.nan)
        d['funding_z']=(f-d.funding7d)/sd
        mask=p.asset==a; p.loc[mask,v9.DER+['funding_z']]=d.reindex(p.index[mask]).to_numpy()
    p['oi_price_interaction']=p.oi24*p.r24
    p['vol_ratio']=p.vol24/p.vol168.replace(0,np.nan)
    p['breadth']=(p.r168>0).groupby(level=0).transform('mean').where(p.groupby(level=0).asset.transform('size')==3)
    p['funding_relative']=p.funding-p.funding.groupby(level=0).transform('mean')
    p['oi_relative']=p.oi24-p.oi24.groupby(level=0).transform('mean')
    # Relative comparisons require all three contemporaneous inputs.
    for col,src in [('funding_relative','funding'),('oi_relative','oi24')]:
        p.loc[p[src].groupby(level=0).transform('count')!=3,col]=np.nan
    return p.replace([np.inf,-np.inf],np.nan)

def forecast(tr,cal,te,features,shrink):
    if len(tr)<100 or len(cal)<30 or te.empty: return np.full(len(te),np.nan),0.
    model=LGBMRegressor(n_estimators=40,learning_rate=.04,num_leaves=3,max_depth=2,min_child_samples=max(30,int(.1*len(tr))),reg_lambda=20,verbosity=-1,random_state=42,n_jobs=2,deterministic=True,force_col_wise=True)
    model.fit(tr[features],tr.gross)
    cp=model.predict(cal[features]); slope,intercept=v9.calibration(cp,cal.gross)
    if shrink: slope*=.5; intercept*=.5 # fixed shrinkage toward a zero-return forecast, not fit to tests
    return slope*model.predict(te[features])+intercept,slope

def run():
    t0=time.perf_counter(); OUT.mkdir(exist_ok=True); data=v9.data_load(); ix=data[v9.ASSETS[0]].index
    panels={lag:derivative_panel(data,lag) for lag in (2,26)}
    # ensure two-hour implementation reproduces V9 features
    control=v9.panel(data,True)
    pd.testing.assert_frame_equal(panels[2][FEATURES],control[FEATURES])
    start=(ix[0]+pd.Timedelta(days=425)).ceil('D'); last=ix[-1]; k=0
    names=[v[0] for v in VARIANTS]+['Cash','20% static basket']; arrays={n:[[],[],[]] for n in names}; rows=[]; trades=[]; predictions=[]
    while start+pd.Timedelta(days=45)<=last:
        end=start+pd.Timedelta(days=45); bound=start-pd.Timedelta(days=60); k+=1
        for name,td,cd,shrink,extra,lag in VARIANTS:
            p=panels[lag]; fs=FEATURES+(EXTRA if extra else [])
            tr=sample(p,start-pd.Timedelta(days=365),bound,td).dropna(subset=fs)
            cal=sample(p,bound,start,cd).dropna(subset=fs)
            te0=p[(p.index>=start)&(p.index+v9.STEP<=end)&(p.index.hour==0)]
            te=te0.dropna(subset=fs)
            assert tr.empty or tr.index.max()+v9.STEP<bound
            assert cal.empty or cal.index.max()+v9.STEP<start
            pred,slope=forecast(tr,cal,te,fs,shrink)
            schedule=v9.dynamic_schedule(te,pred,slope,start,end)
            eq,ledger=v9.simulate(data,schedule,start,end); stress,_=v9.simulate(data,schedule,start,end,2); zero,_=v9.simulate(data,schedule,start,end,0)
            for i,a in enumerate((eq,stress,zero)): arrays[name][i].append(a)
            pp=te[['asset','gross']].assign(fold=k,method=name,forecast=pred); predictions.append(pp)
            rows.append(dict(fold=k,start=str(start),end=str(end),method=name,net=eq[-1]-1,stress=stress[-1]-1,zero=zero[-1]-1,trades=len(ledger),slope=slope,train_rows=len(tr),calibration_rows=len(cal),decision_coverage=np.isfinite(pred).sum()/len(te0),correlation=pp.forecast.corr(pp.gross) if pp.forecast.std()>1e-12 else np.nan,mae=(pp.forecast-pp.gross).abs().mean()))
            trades.extend(dict(fold=k,method=name,**x) for x in ledger)
        for name in names[-2:]:
            es=[np.ones(45*24+1)]*3 if name=='Cash' else [v8.basket(data,start,end,i) for i in (1,2,0)]
            for i,a in enumerate(es): arrays[name][i].append(a)
            rows.append(dict(fold=k,start=str(start),end=str(end),method=name,net=es[0][-1]-1,stress=es[1][-1]-1,zero=es[2][-1]-1,trades=0))
        print(f'Fold {k} complete',flush=True); start=end
    folds=pd.DataFrame(rows); preds=pd.concat(predictions); summary=[]
    for n in names:
        d=folds[folds.method==n]; pp=preds[preds.method==n]; r=v8.stats(*(v8.chain(v) for v in arrays[n]),int(d.trades.sum()))
        # return excluding best fold as a concentration diagnostic
        minus_best=float(np.prod(1+d.net.drop(d.net.idxmax()))-1)
        r.update(method=n,positive_folds=int((d.net>0).sum()),active_folds=int((d.trades>0).sum()),folds=k,coverage=d.decision_coverage.mean(),correlation=pp.forecast.corr(pp.gross) if pp.forecast.std()>1e-12 else np.nan,mean_fold_corr=d.correlation.mean(),mae=(pp.forecast-pp.gross).abs().mean(),without_best_fold=minus_best)
        summary.append(r)
    report=pd.DataFrame(summary); benchmark=report.loc[report.method=='20% static basket','net'].iloc[0]
    report['screen']=['Benchmark' if r.method in names[-2:] else ('PASS' if r.net>max(0,benchmark) and r.stress>0 and r.positive_folds>=int(np.ceil(.75*k)) and r.trades>=30 and r.drawdown>=-.12 and r.coverage>=.95 else 'FAIL') for r in report.itertuples()]
    report.to_csv(OUT/'comparison.csv',index=False); folds.to_csv(OUT/'folds.csv',index=False); preds.to_csv(OUT/'predictions.csv',index_label='utc'); pd.DataFrame(trades).to_csv(OUT/'trades.csv',index=False)
    pd.DataFrame([{'file':str(x.relative_to(ROOT)),'sha256':hashlib.sha256(x.read_bytes()).hexdigest()} for x in sorted((ROOT/'data').rglob('*.csv'))]).to_csv(OUT/'input_hashes.csv',index=False)
    elapsed=time.perf_counter()-t0
    fmt=report.copy()
    for c in ['net','stress','zero_cost','drawdown','coverage','mae','without_best_fold']: fmt[c]=fmt[c].map(lambda x:f'{x:+.2%}' if pd.notna(x) else '—')
    for c in ['correlation','mean_fold_corr']: fmt[c]=fmt[c].map(lambda x:f'{x:.4f}' if pd.notna(x) else '—')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><title>V10 research</title><style>body{background:#0d1420;color:#e5edf8;font:15px system-ui;max-width:1450px;margin:40px auto;padding:0 20px}table{border-collapse:collapse;width:100%;margin:16px 0}td,th{padding:10px;text-align:left;border-bottom:1px solid #344256}th{background:#1b283b}.note{background:#292822;padding:16px;border:1px solid #675537;color:#ffe1a0}p{line-height:1.55}.scroll{overflow:auto}</style><h1>V10 — Calibration, data density and timing stress</h1>'''
    page+=f'<p>BTC, ETH, SOL | {k} folds | {elapsed:.2f} seconds compute</p><div class="note">Paper-only retrospective research. No independent holdout. No live orders, leverage or profit guarantee. Archive publication timing unverified. Do not select a model for live trading from this report.</div><h2>Chained evaluation</h2><div class="scroll">'+fmt.to_html(index=False,escape=True)+'</div><h2>Fold returns</h2><div class="scroll">'+folds.pivot(index=['fold','start','end'],columns='method',values='net').map(lambda x:f'{x:+.2%}').to_html()+'</div>'
    page+='<h2>Method and limitations</h2><p>V9 control preserved: 72h target, 305-day training, 60-day calibration, 45-day folds, 20% each equal sleeve, dynamic 24–168h exits, 0.25% fee and 0.10% slippage per side. Daily sampling triples nominal rows but labels overlap; the effective sample size is smaller. All labels end strictly before the next block. Shrinkage halves slope and intercept toward zero; slope must be positive to enter. Regime features include funding z-score, OI/price interaction, volatility ratio, breadth and relative funding/OI. Delayed archive variants add 24h to the assumed 2h lag; age limits unchanged relative to delayed availability. Timing stress does not prove actual publication times. Costs stressed on identical trades. Fold resets and forced liquidation affect results. Hourly marks omit intrahour risk. No intraday stops. The screen is unchanged from V9, not a significance test. All variants were tested on previously used dates. No final independent holdout. Excluding best fold is a descriptive sensitivity check. No real trading.</p></html>'
    (OUT/'v10_report.html').write_text(page,encoding='utf-8'); print(report.to_string(index=False)); print(f'Compute: {elapsed:.2f}s\nReport: {OUT / "v10_report.html"}'); return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--open',action='store_true'); a=p.parse_args(); run()
    if a.open: webbrowser.open((OUT/'v10_report.html').as_uri())
