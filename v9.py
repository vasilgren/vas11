"""V9 paper-only research. No exchange orders, credentials, or deployment."""
from pathlib import Path
import argparse, html, hashlib, time, webbrowser
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
import v8
ROOT=Path(__file__).resolve().parent
H=72; STEP=pd.Timedelta(hours=H); ASSETS=v8.ASSETS
BASE=v8.FEATURES
REL=['relative24','relative168','relative504','rank168','basket168','btc_regime']
DER=['funding','funding7d','oi24','oi168']

def data_load():
    data={a:pd.concat([v8.load(ROOT/'data'/f'{a}_older_730d.csv'),v8.load(ROOT/'data'/v8.FILES[a])]) for a in ASSETS}
    ix=data[ASSETS[0]].index
    for a,d in data.items():
        if not d.index.equals(ix) or not d.index.is_unique or not (d.index.to_series().diff().dropna()==pd.Timedelta(hours=1)).all():
            raise ValueError(f'Unaligned or missing hourly price data: {a}')
    return data

def asof_series(values, index, lag, age):
    s=values.sort_index().copy(); s.index=s.index+pd.Timedelta(lag)
    if not s.index.is_unique: raise ValueError('Duplicate derivative timestamps')
    return s.reindex(index,method='ffill',tolerance=pd.Timedelta(age))

def load_der(a,ix):
    path=ROOT/'data'/'derivatives'/f'{a}.csv'
    raw=pd.read_csv(path)
    if list(raw.columns)!=['timestamp','funding_rate','open_interest']: raise ValueError(f'Bad derivative schema: {path}')
    raw.index=pd.to_datetime(raw.pop('timestamp'),utc=True,format='mixed',errors='raise')
    if not raw.index.is_unique: raise ValueError(f'Duplicate timestamps: {path}')
    for c in raw:
        raw[c]=pd.to_numeric(raw[c],errors='raise')
        if not np.isfinite(raw[c].dropna()).all(): raise ValueError(f'Nonfinite {c}')
    if (raw.open_interest.dropna()<=0).any(): raise ValueError('Open interest must be positive')
    funding=asof_series(raw.funding_rate.dropna(),ix,'2h','12h')
    oi=asof_series(raw.open_interest.dropna(),ix,'2h','30h')
    return pd.DataFrame({'funding':funding,'funding7d':funding.rolling(168,min_periods=144).mean(),'oi24':oi/oi.shift(24)-1,'oi168':oi/oi.shift(168)-1},index=ix)

def panel(data,derivatives=False):
    p=v8.panel(data,H)
    for k in (24,168,504):
        r=pd.DataFrame({a:d.close.shift(1).pct_change(k) for a,d in data.items()}); avg=r.mean(axis=1)
        for a in ASSETS:
            mask=p.asset==a; idx=p.index[mask]; p.loc[mask,f'relative{k}']=(r[a]-avg).reindex(idx).to_numpy()
            if k==168:
                p.loc[mask,'rank168']=r.rank(axis=1,pct=True)[a].reindex(idx).to_numpy()
                p.loc[mask,'basket168']=avg.reindex(idx).to_numpy()
    btc=v8.features(data['BTC-USD']); p['btc_regime']=btc.ema30.reindex(p.index).to_numpy()
    if derivatives:
        for a in ASSETS:
            d=load_der(a,data[a].index); mask=p.asset==a
            p.loc[mask,DER]=d.reindex(p.index[mask])[DER].to_numpy()
    return p.replace([np.inf,-np.inf],np.nan)

def sample(p,lo,hi):
    anchor=lo.ceil('D'); return p[(p.index>=anchor)&(p.index+STEP<hi)&((p.index-anchor)%STEP==pd.Timedelta(0))]

def calibration(pred,y):
    pred=np.asarray(pred); y=np.asarray(y); var=np.var(pred)
    slope=float(np.clip(np.mean((pred-pred.mean())*(y-y.mean()))/var,0,1)) if var>1e-14 else 0.
    return slope,float(y.mean()-slope*pred.mean())

def forecast(tr,cal,te,features):
    # Match the diagnostic's smaller model, fit only on training, calibrate only on subsequent past observations.
    model=LGBMRegressor(n_estimators=40,learning_rate=.04,num_leaves=3,max_depth=2,min_child_samples=max(30,int(.1*len(tr))),reg_lambda=20,verbosity=-1,random_state=42,n_jobs=2,deterministic=True,force_col_wise=True)
    if len(tr)<100 or len(cal)<30: return np.full(len(te),np.nan),0.
    model.fit(tr[features],tr.gross)
    slope,intercept=calibration(model.predict(cal[features]),cal.gross)
    return slope*model.predict(te[features])+intercept,slope

def dynamic_schedule(te,pred,slope,start,end):
    """Fixed heuristic: daily review; minimum 24h, maximum 168h; no exit/re-entry same day."""
    pairs=[]
    for a in ASSETS:
        scores=pd.Series(pred[te.asset.to_numpy()==a],index=te.index[te.asset==a]); opened=None
        for t in pd.date_range(start,end,freq='D'):
            score=scores.get(t,np.nan)
            if opened is not None:
                age=(t-opened)/pd.Timedelta(hours=1)
                if t==end or age>=168 or (age>=24 and (not np.isfinite(score) or score<=0 or (age>=72 and v8.net(score)<=v8.BUFFER))):
                    pairs.append((a,opened,t)); opened=None; continue
            if opened is None and t<end and t+pd.Timedelta(hours=24)<=end and slope>0 and np.isfinite(score) and v8.net(score)>v8.BUFFER:
                opened=t
        assert opened is None
    return pairs

def fixed_schedule(te,pred,slope):
    if slope<=0: return []
    entries=v8.choose(te,pred,H); return [(r.asset,t,t+STEP) for t,r in entries[entries.selected].iterrows()]

def simulate(data,schedule,start,end,mult=1):
    ix=pd.date_range(start,end,freq='h'); total=np.zeros(len(ix)); trades=[]; fee=v8.FEE*mult; slip=v8.SLIP*mult
    for a in ASSETS:
        prices=data[a].loc[ix,'open'].to_numpy(); cash=1/len(ASSETS); q=0.; invested=0.; opened=None; exit_at=None
        pairs={t:e for asset,t,e in schedule if asset==a}; sleeve=[]
        for i,t in enumerate(ix):
            if q and t==exit_at:
                proceeds=q*prices[i]*(1-slip)*(1-fee); cash+=proceeds
                trades.append(dict(asset=a,entry=str(opened),exit=str(t),net_trade=proceeds/invested-1,allocation=invested,pnl=proceeds-invested)); q=0.
            if t in pairs:
                if q or pairs[t]>end or pairs[t]<=t: raise ValueError('Invalid overlapping trade')
                invested=cash*v8.CAP; cash-=invested; q=invested/(prices[i]*(1+slip)*(1+fee)); opened=t; exit_at=pairs[t]
            sleeve.append(cash+q*prices[i]*(1-slip)*(1-fee))
        if q: raise ValueError('Position remains open at fold end')
        total+=sleeve
    return total,trades

def run(derivatives=False):
    began=time.perf_counter(); data=data_load(); p=panel(data,derivatives); ix=data[ASSETS[0]].index
    start=(ix[0]+pd.Timedelta(days=425)).ceil('D'); last=ix[-1]; out=ROOT/'results'/('derivatives' if derivatives else 'price_only'); out.mkdir(parents=True,exist_ok=True)
    variants=[('Calibrated 72h control',BASE,False,False),('Relative strength 72h',BASE+REL,False,False),('Relative strength dynamic',BASE+REL,True,False)]
    if derivatives: variants += [('Matched price control 72h',BASE+REL,False,True),('Funding + OI 72h',BASE+REL+DER,False,True),('Funding + OI dynamic',BASE+REL+DER,True,True)]
    methods=[x[0] for x in variants]+['Cash','20% static basket']; arrays={m:[[],[],[]] for m in methods}; rows=[]; ledgers=[]; predictions=[]; k=0
    while start+pd.Timedelta(days=45)<=last:
        end=start+pd.Timedelta(days=45); k+=1; bound=start-pd.Timedelta(days=60)
        # Last possible 72h label ends before training/validation boundaries; test labels are not used in fitting.
        tr0=sample(p,start-pd.Timedelta(days=365),bound); cal0=sample(p,bound,start)
        te0=p[(p.index>=start)&(p.index+STEP<=end)&(p.index.hour==0)]
        assert tr0.index.max()+STEP<bound and cal0.index.max()+STEP<start
        for name,features,dynamic,matched in variants:
            cols=features+(['funding','funding7d','oi24','oi168'] if matched and not set(DER)<=set(features) else [])
            tr=tr0.dropna(subset=cols); cal=cal0.dropna(subset=cols); te=te0.dropna(subset=cols)
            # Missing derivatives: no decision on that asset/time. Matched control uses identical availability.
            if te.empty: pred=np.array([]); slope=0.
            else: pred,slope=forecast(tr,cal,te,features)
            schedule=dynamic_schedule(te,pred,slope,start,end) if dynamic else fixed_schedule(te,pred,slope)
            eq,ledger=simulate(data,schedule,start,end); stress,_=simulate(data,schedule,start,end,2); zero,_=simulate(data,schedule,start,end,0)
            for i,v in enumerate((eq,stress,zero)): arrays[name][i].append(v)
            rows.append(dict(fold=k,start=str(start),end=str(end),method=name,net=eq[-1]-1,stress=stress[-1]-1,zero=zero[-1]-1,trades=len(ledger),slope=slope,train_rows=len(tr),calibration_rows=len(cal),decision_coverage=len(te)/len(te0)))
            ledgers.extend(dict(fold=k,method=name,**x) for x in ledger)
            predictions.append(te[['asset','gross']].assign(fold=k,method=name,forecast=pred))
        for name in methods[-2:]:
            eqs=[np.ones(45*24+1)]*3 if name=='Cash' else [v8.basket(data,start,end,i) for i in (1,2,0)]
            for i,v in enumerate(eqs): arrays[name][i].append(v)
            rows.append(dict(fold=k,start=str(start),end=str(end),method=name,net=eqs[0][-1]-1,stress=eqs[1][-1]-1,zero=eqs[2][-1]-1,trades=0))
        print(f'Fold {k}: {start.date()} to {end.date()} completed',flush=True); start=end
    folds=pd.DataFrame(rows); preds=pd.concat(predictions); summary=[]
    for name in methods:
        d=folds[folds.method==name]; pp=preds[preds.method==name]; r=v8.stats(*(v8.chain(v) for v in arrays[name]),int(d.trades.sum()))
        r.update(method=name,positive_folds=int((d.net>0).sum()),folds=k,coverage=d.decision_coverage.mean(),correlation=pp.forecast.corr(pp.gross) if len(pp)>1 and pp.forecast.std()>1e-12 else np.nan,mae=(pp.forecast-pp.gross).abs().mean())
        summary.append(r)
    report=pd.DataFrame(summary); benchmark=report.loc[report.method=='20% static basket','net'].iloc[0]
    report['screen']=['Benchmark' if m in methods[-2:] else ('PASS' if r.net>max(0,benchmark) and r.stress>0 and r.positive_folds>=int(np.ceil(.75*k)) and r.trades>=30 and r.drawdown>=-.12 and r.coverage>=.95 else 'FAIL') for m,r in zip(report.method,report.itertuples())]
    report.to_csv(out/'comparison.csv',index=False); folds.to_csv(out/'folds.csv',index=False); preds.to_csv(out/'predictions.csv',index_label='utc'); pd.DataFrame(ledgers).to_csv(out/'trades.csv',index=False)
    pd.DataFrame([{'file':str(x.relative_to(ROOT)),'sha256':hashlib.sha256(x.read_bytes()).hexdigest()} for x in sorted((ROOT/'data').rglob('*.csv'))]).to_csv(out/'input_hashes.csv',index=False)
    formatted=report.copy()
    for c in ['net','stress','zero_cost','drawdown','coverage','mae']: formatted[c]=formatted[c].map(lambda x:f'{x:+.2%}' if pd.notna(x) else '—')
    formatted['correlation']=formatted.correlation.map(lambda x:f'{x:.4f}' if pd.notna(x) else '—'); formatted['ending $1000']=report.net.map(lambda x:f'${1000*(1+x):,.2f}')
    elapsed=time.perf_counter()-began
    warning='Derivative archive inputs included; historical publication timing assumed, not independently verified.' if derivatives else 'PRICE ONLY — no funding/open-interest data used.'
    page='''<!doctype html><meta charset="utf-8"><title>V9 research</title><style>body{background:#0d1420;color:#e5edf8;font:15px system-ui;max-width:1250px;margin:40px auto;padding:0 20px}table{border-collapse:collapse;width:100%;margin:16px 0}td,th{padding:10px;text-align:left;border-bottom:1px solid #344256}th{background:#1b283b}.note{background:#292822;padding:16px;border:1px solid #675537;color:#ffe1a0}p{line-height:1.55}.scroll{overflow:auto}</style><h1>V9 — Calibrated LightGBM research</h1>'''
    page+=f'<p>{html.escape(warning)} | {k} folds | {elapsed:.2f} seconds compute</p><div class="note">Paper-only, exploratory retrospective research on previously inspected data. No live orders, leverage or profit guarantee. No final independent holdout. A passing screen would not prove a durable edge.</div><h2>Chained evaluation results</h2><div class="scroll">'+formatted.to_html(index=False,escape=True)+'</div><h2>Fold-by-fold returns</h2><div class="scroll">'+folds.pivot(index=['fold','start','end'],columns='method',values='net').map(lambda x:f'{x:+.2%}').to_html()+'</div>'
    page+='<h2>Method</h2><p>72h target; 305 days training plus 60 days separate calibration, 45-day folds. Slope clipped to [0,1]; no trades if slope is nonpositive. Completed spot candles only. Relative strength compares assets against equal basket; BTC regime uses distance from 30-day EMA. Entry: modeled net forecast above 0.25% cushion. Dynamic variant reviews daily, holds 24–168 hours, exits on nonpositive or unavailable forecast, or after 72h when forecast fails entry threshold; no same-day reentry following dynamic exit. No intraday stops; 20% each equal sleeve, no leverage. Fold resets to cash. Fee 0.25% plus 0.10% slippage each side; same trades at 2x/zero costs. Hourly open marks omit intrahour risk. Derivative features use only timestamped observations lagged two hours, bounded age, no zeros substituted; matched price control uses same availability. Binance USDT perpetual metrics are predictors of Coinbase USD spot, not executed futures. Archive revisions/publication delays can bias historical research. Missing inputs reduce coverage; no new entry without available features. Evaluation requires above cash and basket, positive 2x costs, at least 75% positive folds, 30 trades, drawdown no worse than 12% and at least 95% decision coverage. Thresholds are engineering choices. All variants remain exploratory.</p>'
    (out/'v9_report.html').write_text(page,encoding='utf-8'); print(report.to_string(index=False),flush=True); print(f'Report: {out / "v9_report.html"}\nCompute: {elapsed:.2f}s',flush=True); return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--derivatives',action='store_true'); parser.add_argument('--open',action='store_true'); args=parser.parse_args(); run(args.derivatives)
    if args.open: webbrowser.open((ROOT/'results'/('derivatives' if args.derivatives else 'price_only')/'v9_report.html').as_uri())
