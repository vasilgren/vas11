"""V11 forward paper lab. Public GET data only; no accounts, keys or exchange orders."""
from __future__ import annotations
import os, sys, time, json, sqlite3, hashlib, math, argparse, threading, html, base64, hmac
from contextlib import closing
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode, urlsplit
from urllib.error import HTTPError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import pandas as pd
import v8, v9, v10
from lightgbm import LGBMRegressor, Booster
ROOT=Path(__file__).resolve().parent
ASSETS=v8.ASSETS; H=3600; DAY=24*H; HORIZON=72*H
FEE=.0025; SLIP=.001; CAP=.2; BUFFER=.0025
VARIANTS={'V9 funding + OI':(2,False),'V10 delayed regime':(26,True),'Price-only control':(None,False)}
POLICY='v11.1-coinmetrics-2026-12-04'; MIN_FORWARD=90*DAY
NOW=lambda:int(time.time())

def ts(t): return pd.Timestamp(t,unit='s',tz='UTC')
def epoch(t): return int(pd.Timestamp(t).timestamp())
def utc(t): return ts(t).strftime('%Y-%m-%d %H:%M:%S UTC') if t else '—'
def day(t): return t//DAY*DAY

def connect(path):
    c=sqlite3.connect(path,timeout=20); c.row_factory=sqlite3.Row; c.execute('PRAGMA journal_mode=WAL'); c.execute('PRAGMA synchronous=FULL'); return c

def initialize(path, mode='FORWARD'):
    with closing(connect(path)) as c, c:
        c.executescript('''CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS spot(asset TEXT,t INTEGER,o REAL,h REAL,l REAL,c REAL,v REAL,PRIMARY KEY(asset,t));
        CREATE TABLE IF NOT EXISTS der(asset TEXT,t INTEGER,kind TEXT,value REAL,seen INTEGER,PRIMARY KEY(asset,t,kind));
        CREATE TABLE IF NOT EXISTS accounts(name TEXT,asset TEXT,cash REAL,qty REAL,entered INTEGER,invested REAL,PRIMARY KEY(name,asset));
        CREATE TABLE IF NOT EXISTS decisions(t INTEGER,model TEXT,asset TEXT,created INTEGER,score REAL,slope REAL,reference REAL,reason TEXT,features TEXT,anchor INTEGER,PRIMARY KEY(t,model,asset));
        CREATE TABLE IF NOT EXISTS outcomes(t INTEGER,model TEXT,asset TEXT,observed INTEGER,actual REAL,PRIMARY KEY(t,model,asset));
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,t INTEGER,model TEXT,asset TEXT,side TEXT,reason TEXT,price REAL,qty REAL,pnl REAL,fee REAL);
        CREATE TABLE IF NOT EXISTS marks(t INTEGER,model TEXT,equity REAL,PRIMARY KEY(t,model));
        CREATE TABLE IF NOT EXISTS status(k TEXT PRIMARY KEY,v TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS models(name TEXT,anchor INTEGER,fitted INTEGER,model_text TEXT,slope REAL,intercept REAL,train_rows INTEGER,cal_rows INTEGER,feature_names TEXT,sha256 TEXT,PRIMARY KEY(name,anchor));''')
        c.execute('BEGIN IMMEDIATE')
        existing=c.execute('SELECT v FROM meta WHERE k="policy"').fetchone()
        if existing:
            if json.loads(existing[0])!=POLICY or getmeta(c,'mode')!=mode or getmeta(c,'code_hash')!=code_hash(): raise RuntimeError('Database policy/mode mismatch; use a separate data directory.')
            c.commit(); return
        manifest={}
        for a in ASSETS:
            frames=[]
            for f in (ROOT/'seed'/f'{a}_older_730d.csv',ROOT/'seed'/v8.FILES[a]):
                manifest[str(f.relative_to(ROOT))]=hashlib.sha256(f.read_bytes()).hexdigest(); frames.append(v8.load(f))
            d=pd.concat(frames); assert d.index.is_unique and d.index.is_monotonic_increasing
            c.executemany('INSERT INTO spot VALUES(?,?,?,?,?,?,?)',((a,epoch(t),*map(float,r)) for t,r in zip(d.index,d[v8.COLUMNS[1:]].to_numpy())))
            f=ROOT/'seed'/'derivatives'/f'{a}.csv'; manifest[str(f.relative_to(ROOT))]=hashlib.sha256(f.read_bytes()).hexdigest()
            d=pd.read_csv(f); d['timestamp']=pd.to_datetime(d.timestamp,utc=True,format='mixed')
            for col in ('funding_rate','open_interest'):
                c.executemany('INSERT INTO der VALUES(?,?,?,?,?)',((a,float(t.timestamp()),col,float(val),0) for t,val in zip(d.timestamp,d[col]) if pd.notna(val)))
        for model in list(VARIANTS)+['Cash','Static basket']:
            for name in ([model,model+' / 2x'] if model in VARIANTS else [model]):
                c.executemany('INSERT INTO accounts VALUES(?,?,?,0,0,0)',((name,a,1000/3) for a in ASSETS))
        for k,v in {'policy':POLICY,'mode':mode,'code_hash':code_hash(),'manifest':manifest,'first_tick':0,'anchor':0,'last_decision':0,'basket_started':False}.items(): setmeta(c,k,v)

def code_hash():
    h=hashlib.sha256()
    for f in ('lab.py','v8.py','v9.py','v10.py','requirements.txt'): h.update((ROOT/f).read_bytes())
    return h.hexdigest()

def getmeta(c,k): return json.loads(c.execute('SELECT v FROM meta WHERE k=?',(k,)).fetchone()[0])
def setmeta(c,k,v): c.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',(k,json.dumps(v,allow_nan=False)))
def status(c,k,v): c.execute('INSERT OR REPLACE INTO status VALUES(?,?)',(k,json.dumps(v,allow_nan=False)))

def get_json(host,route,params=None):
    # No credentials or private endpoints. Do not retry access denials or evade region restrictions.
    url=host+route+('?' + urlencode(params) if params else '')
    for i in range(3):
        try:
            with urlopen(Request(url,headers={'User-Agent':'V11-paper-lab/1.0','Accept':'application/json'}),timeout=12) as r:
                b=r.read(8_000_001)
                if len(b)>8_000_000: raise ValueError('oversize response')
                return json.loads(b)
        except HTTPError as e:
            if e.code not in (429,500,502,503,504): raise RuntimeError(f'{urlsplit(host).hostname} HTTP {e.code}; no bypass') from None
            err=e
        except (OSError,TimeoutError) as e: err=e
        time.sleep(2**i)
    raise RuntimeError(f'{urlsplit(host).hostname}: {type(err).__name__}')

COIN='https://api.exchange.coinbase.com'; CM='https://community-api.coinmetrics.io'
def fetch_spot(c,a,now,get=get_json):
    last=c.execute('SELECT max(t) FROM spot WHERE asset=?',(a,)).fetchone()[0]; stop=now//H*H; start=last+H
    # Bound catch-up to 30 days per cycle. Missing candles are not inserted/fabricated.
    stop=min(stop,start+30*DAY)
    while start<stop:
        end=min(start+250*H,stop); raw=get(COIN,f'/products/{a}/candles',{'start':ts(start).isoformat(),'end':ts(end).isoformat(),'granularity':H}); rows={}
        for r in raw:
            t,lo,hi,o,cl,v=r; t=int(t); o,hi,lo,cl,v=map(float,(o,hi,lo,cl,v))
            if start<=t<end:
                if t%H or not all(math.isfinite(x) for x in (o,hi,lo,cl,v)) or not (0<lo<=min(o,cl)<=max(o,cl)<=hi and v>=0): raise ValueError('Invalid candle')
                if t in rows and rows[t]!=(a,t,o,hi,lo,cl,v): raise ValueError('Conflicting candles')
                rows[t]=(a,t,o,hi,lo,cl,v)
        # Targeted recovery from four complete 15-minute bars; no interpolation.
        expected=list(range(start,end,H))
        missing=[t for t in expected if t not in rows]
        if len(missing)<=8:
            for t in missing:
                sub=get(COIN,f'/products/{a}/candles',{'start':ts(t).isoformat(),'end':ts(t+H).isoformat(),'granularity':900})
                parts={}
                for rr in sub:
                    u,lo,hi,o,cl,v=rr; u=int(u); o,hi,lo,cl,v=map(float,(o,hi,lo,cl,v))
                    if t<=u<t+H and u%900==0 and all(math.isfinite(x) for x in (o,hi,lo,cl,v)) and 0<lo<=min(o,cl)<=max(o,cl)<=hi and v>=0:
                        if u in parts and parts[u]!=(o,hi,lo,cl,v): raise ValueError('Conflicting quarter-hour candles')
                        parts[u]=(o,hi,lo,cl,v)
                if set(parts)==set(range(t,t+H,900)):
                    q=[parts[u] for u in sorted(parts)]; rows[t]=(a,t,q[0][0],max(x[1] for x in q),min(x[2] for x in q),q[-1][3],sum(x[4] for x in q))
        # Stop on first unrecoverable gap; retry next poll rather than skipping.
        with c:
            for t in expected:
                if t not in rows: break
                c.execute('INSERT OR IGNORE INTO spot VALUES(?,?,?,?,?,?,?)',rows[t])
        if any(t not in rows for t in expected): raise ValueError(f'{a}: missing completed hourly candle; retry next poll')
        start=end
        if start<stop: time.sleep(.15)

def cm_rows(a,kind,now,get=get_json):
    """Independent vendor's documented public research feed; no exchange API or proxy."""
    market='binance-'+a.split('-')[0]+'USDT-future'
    route='/v4/timeseries/'+('market-funding-rates' if kind=='funding_rate' else 'market-openinterest')
    # Community data is documented as the most recent 24h only. Poll an overlapping 23h.
    start=now-23*H
    params={'markets':market,'start_time':ts(start).isoformat(),'end_time':ts(now).isoformat(),'page_size':1000,'format':'json'}
    raw=get(CM,route,params); seen=NOW()
    if not isinstance(raw,dict) or not isinstance(raw.get('data'),list) or raw.get('next_page_token') or raw.get('next_page_url'):
        raise ValueError('Coin Metrics response invalid or unexpectedly paginated')
    rows={}
    for r in raw['data']:
        if r.get('market')!=market: raise ValueError('Unexpected derivatives market')
        stamp=pd.Timestamp(r['time'])
        if stamp.tzinfo is None: raise ValueError('Naive derivatives timestamp')
        t=stamp.timestamp(); val=float(r['rate' if kind=='funding_rate' else 'contract_count'])
        if not math.isfinite(val) or (kind=='open_interest' and val<=0): raise ValueError('Invalid derivatives value')
        if not start<=t<=now: continue
        # Keep the same daily sampling policy as the archived OI data. Do not substitute USD notional.
        if kind=='open_interest' and t%DAY!=22*H: continue
        row=(a,t,kind,val,seen)
        if t in rows and rows[t][3]!=val: raise ValueError('Conflicting vendor records')
        rows[t]=row
    return list(rows.values())

def fetch_der(c,a,now,get=get_json):
    if os.getenv('ACCEPT_COINMETRICS_TERMS')!='yes':
        raise RuntimeError('Coin Metrics research feed disabled until its terms are accepted')
    errors=[]
    for kind in ('funding_rate','open_interest'):
        try:
            rows=cm_rows(a,kind,now,get)
            with c: c.executemany('INSERT OR IGNORE INTO der VALUES(?,?,?,?,?)',rows)
            # A request can succeed and return empty or stale data: never present that as healthy.
            latest=c.execute('SELECT max(t) FROM der WHERE asset=? AND kind=? AND seen>0',(a,kind)).fetchone()[0]
            age=12*H if kind=='funding_rate' else 30*H
            if latest is None or now-latest>age: raise ValueError(f'{kind}: no recent vendor observation')
        except Exception as e: errors.append(f'{kind}: {type(e).__name__}: {str(e)[:100]}')
    if errors: raise RuntimeError('; '.join(errors))

def live_der_ready(c,a,t,lag,observed):
    # Do not let the source transition contaminate OI ratios or rolling funding features.
    # Require eight daily OI snapshots and complete funding coverage over the feature window.
    cutoff=t-lag*H; ix=pd.date_range(ts(cutoff-168*H),ts(cutoff),freq='h')
    r=pd.read_sql_query('SELECT t,kind,value FROM der WHERE asset=? AND seen>0 AND seen<=? AND t<=? AND t>=? ORDER BY t',c,params=(a,observed,cutoff,cutoff-200*H))
    for kind,age in [('funding_rate','12h'),('open_interest','30h')]:
        q=r[r.kind==kind]
        if q.empty: return False
        x=pd.Series(q.value.to_numpy(),index=pd.to_datetime(q.t,unit='s',utc=True).round('ms'))
        if not x.index.is_unique or v9.asof_series(x,ix,'0h',age).isna().any(): return False
        if kind=='open_interest':
            last=(cutoff-22*H)//DAY*DAY+22*H
            expected={last-i*DAY for i in range(8)}
            if not expected.issubset(set(q.t)): return False
    return True

def quote(a,get=get_json,clock=NOW):
    r=get(COIN,f'/products/{a}/ticker'); observed=clock(); bid,ask=float(r['bid']),float(r['ask']); traded=epoch(pd.to_datetime(r['time'],utc=True))
    if not (math.isfinite(bid) and math.isfinite(ask) and 0<bid<=ask and observed-120<=traded<=observed+5): raise ValueError(f'{a}: stale/invalid quote')
    return {'bid':bid,'ask':ask,'observed':observed,'mid':(bid+ask)/2}

def price_data(c,t,anchor=None):
    # Append an empty row at decision timestamp so shift(1) uses last completed candle. Never used as a fill or label.
    start=(anchor if anchor is not None else t)-425*DAY
    d={}; idx=pd.date_range(ts(start),ts(t),freq='h')
    for a in ASSETS:
        raw=pd.read_sql_query('SELECT t,o,h,l,c,v FROM spot WHERE asset=? AND t>=? AND t<? ORDER BY t',c,params=(a,start,t))
        raw.index=pd.to_datetime(raw.pop('t'),unit='s',utc=True); raw.columns=v8.COLUMNS[1:]; d[a]=raw.reindex(idx)
        if d[a].iloc[:-1].isna().any().any(): raise ValueError(f'{a}: incomplete required price window; no new model decisions')
    return d

def derivative_series(c,a,ix,lag,observed):
    r=pd.read_sql_query('SELECT t,kind,value FROM der WHERE asset=? AND t<=? AND (seen=0 OR seen<=?) ORDER BY t',c,params=(a,epoch(ix[-1]),observed))
    def series(kind,age):
        q=r[r.kind==kind]; s=pd.Series(q.value.to_numpy(),index=pd.to_datetime(q.t,unit='s',utc=True).round('ms')); return v9.asof_series(s,ix,f'{lag}h',age)
    f=series('funding_rate','12h'); oi=series('open_interest','30h'); avg=f.rolling(168,min_periods=144).mean()
    return pd.DataFrame({'funding':f,'funding7d':avg,'oi24':oi/oi.shift(24)-1,'oi168':oi/oi.shift(168)-1,'funding_z':(f-avg)/f.rolling(168,min_periods=144).std().replace(0,np.nan)},index=ix)

def build_panel(c,t,lag,observed,anchor=None):
    data=price_data(c,t,anchor); ff={a:v8.features(d) for a,d in data.items()}; ix=data[ASSETS[0]].index
    returns={k:pd.DataFrame({a:d.close.shift(1).pct_change(k,fill_method=None) for a,d in data.items()}) for k in (24,168,504)}
    for a,f in ff.items():
        f['btc24']=ff['BTC-USD'].r24; f['btc168']=ff['BTC-USD'].r168; f['btc_regime']=ff['BTC-USD'].ema30; f['asset']=a
        f['gross']=data[a].open.shift(-72)/data[a].open-1
        for k,r in returns.items(): f[f'relative{k}']=r[a]-r.mean(axis=1)
        f['rank168']=returns[168].rank(axis=1,pct=True)[a]; f['basket168']=returns[168].mean(axis=1)
        if lag is not None: f[v9.DER+['funding_z']]=derivative_series(c,a,ix,lag,observed)
    p=pd.concat(ff.values()).sort_index(kind='stable')
    if lag is not None:
        p['oi_price_interaction']=p.oi24*p.r24; p['vol_ratio']=p.vol24/p.vol168.replace(0,np.nan)
        p['breadth']=(p.r168>0).groupby(level=0).transform('mean')
        for col,src in [('funding_relative','funding'),('oi_relative','oi24')]: p[col]=(p[src]-p[src].groupby(level=0).transform('mean')).where(p[src].groupby(level=0).transform('count')==3)
    return p.replace([np.inf,-np.inf],np.nan)

def predictions(c,t,anchor,observed):
    results={}
    for name,(lag,extra) in VARIANTS.items():
        try:
            p=build_panel(c,t,lag,observed,anchor); fs=v9.BASE+v9.REL+(v9.DER if lag is not None else [])+(v10.EXTRA if extra else [])
            s=ts(anchor); b=s-pd.Timedelta(days=60); lo=s-pd.Timedelta(days=365)
            tr=v10.sample(p,lo,b,1 if extra else 3).dropna(subset=fs+['gross']); cal=v10.sample(p,b,s,1 if extra else 3).dropna(subset=fs+['gross']); te=p[p.index==ts(t)].dropna(subset=fs)
            assert tr.empty or tr.index.max()+v9.STEP<b; assert cal.empty or cal.index.max()+v9.STEP<s
            saved=c.execute('SELECT * FROM models WHERE name=? AND anchor=?',(name,anchor)).fetchone()
            if saved is None and len(tr)>=100 and len(cal)>=30:
                model=LGBMRegressor(n_estimators=40,learning_rate=.04,num_leaves=3,max_depth=2,min_child_samples=max(30,int(.1*len(tr))),reg_lambda=20,verbosity=-1,random_state=42,n_jobs=2,deterministic=True,force_col_wise=True)
                model.fit(tr[fs],tr.gross); slope,intercept=v9.calibration(model.predict(cal[fs]),cal.gross)
                if extra: slope*=.5; intercept*=.5
                blob=model.booster_.model_to_string(); digest=hashlib.sha256(blob.encode()).hexdigest()
                with c: c.execute('INSERT OR IGNORE INTO models VALUES(?,?,?,?,?,?,?,?,?,?)',(name,anchor,observed,blob,slope,intercept,len(tr),len(cal),json.dumps(fs),digest))
                saved=c.execute('SELECT * FROM models WHERE name=? AND anchor=?',(name,anchor)).fetchone()
            if saved is None: scores=np.full(len(te),np.nan); slope=0.
            else:
                assert json.loads(saved['feature_names'])==fs and hashlib.sha256(saved['model_text'].encode()).hexdigest()==saved['sha256']
                slope=saved['slope']; scores=slope*Booster(model_str=saved['model_text']).predict(te[fs],num_threads=2)+saved['intercept'] if len(te) else np.array([])
            for a in ASSETS:
                q=te[te.asset==a]; score=scores[te.asset.to_numpy()==a]
                results[name,a]={'score':float(score[0]) if len(score) and np.isfinite(score[0]) else None,'slope':float(slope),'features':{k:float(q.iloc[0][k]) for k in fs} if len(q) else {},'reason':'forecast' if len(score) and np.isfinite(score[0]) else 'missing features or training data'}
        except Exception as e:
            for a in ASSETS: results[name,a]={'score':None,'slope':0.,'features':{},'reason':f'paused: {type(e).__name__}: {str(e)[:160]}'}
    return results

def account(c,name,a): return c.execute('SELECT * FROM accounts WHERE name=? AND asset=?',(name,a)).fetchone()
def trade(c,name,a,side,reason,q,t):
    r=account(c,name,a); mult=2 if name.endswith(' / 2x') else 1; fee=FEE*mult; slip=SLIP*mult
    if side=='BUY':
        if r['qty']>0: raise ValueError('duplicate buy')
        amount=r['cash']*CAP; price=q['ask']*(1+slip); units=amount/(price*(1+fee)); fees=units*price*fee
        c.execute('UPDATE accounts SET cash=?,qty=?,entered=?,invested=? WHERE name=? AND asset=?',(r['cash']-amount,units,t,amount,name,a)); pnl=None
    else:
        if r['qty']<=0: raise ValueError('no position')
        units=r['qty']; price=q['bid']*(1-slip); fees=units*price*fee; proceeds=units*price-fees; pnl=proceeds-r['invested']
        c.execute('UPDATE accounts SET cash=?,qty=0,entered=0,invested=0 WHERE name=? AND asset=?',(r['cash']+proceeds,name,a))
    c.execute('INSERT INTO events(t,model,asset,side,reason,price,qty,pnl,fee) VALUES(?,?,?,?,?,?,?,?,?)',(t,name,a,side,reason,price,units,pnl,fees))

def action(r,score,slope,t,entry_ok):
    if r['qty']>0:
        age=t-r['entered']
        if age>=168*H: return 'SELL','maximum 168h hold'
        if age>=24*H and (score is None or score<=0 or (age>=72*H and v8.net(score)<=BUFFER)): return 'SELL','forecast weakened or unavailable'
        return None,'holding'
    if entry_ok and score is not None and slope>0 and v8.net(score)>BUFFER: return 'BUY','calibrated forecast exceeds cost cushion'
    return None,'no qualifying signal'

def tick(c,t,quotes,predict=predictions,clock=NOW):
    """One atomic paper update. No backdated trades. Test clock may be injected only in isolated replay."""
    if set(quotes)!=set(ASSETS): raise ValueError('Incomplete quotes; no fills')
    now=clock();
    if any(not (0<q['bid']<=q['ask'] and now-120<=q['observed']<=now+5) for q in quotes.values()): raise ValueError('stale quotes; no fills')
    d=day(now); entry_ok=0<=now-d<=30*60
    # Only one daily decision, no retroactive fill after a missed entry window.
    should=entry_ok and getmeta(c,'last_decision')<d
    anchor=getmeta(c,'anchor') or d
    if should and d>=anchor+45*DAY: anchor+=((d-anchor)//(45*DAY))*45*DAY
    signals=predict(c,d,anchor,now) if should else {}
    if should and set(signals)!={(m,a) for m in VARIANTS for a in ASSETS}: raise ValueError('incomplete prediction set')
    now=clock()
    if any(now-q['observed']>120 for q in quotes.values()): raise ValueError('quotes aged during training; retry next poll')
    if should and now-d>30*60: raise ValueError('decision window ended; no backdating')
    c.execute('BEGIN IMMEDIATE')
    try:
        if not getmeta(c,'first_tick'): setmeta(c,'first_tick',now)
        if not getmeta(c,'basket_started'):
            for a,q in quotes.items(): trade(c,'Static basket',a,'BUY','initial 20% basket benchmark',q,now)
            setmeta(c,'basket_started',True)
        # Observe matured targets at actual future quotes, never using a quote from before target.
        for r in c.execute('SELECT d.* FROM decisions d LEFT JOIN outcomes o USING(t,model,asset) WHERE o.t IS NULL AND d.score IS NOT NULL AND d.created+?<=?',(HORIZON,now)).fetchall():
            age=now-r['created']-HORIZON; actual=quotes[r['asset']]['mid']/r['reference']-1 if age<=1800 else None
            c.execute('INSERT OR IGNORE INTO outcomes VALUES(?,?,?,?,?)',(r['t'],r['model'],r['asset'],now,actual))
        if should and getmeta(c,'last_decision')<d:
            for (model,a),s in signals.items():
                q=quotes[a]; normal=account(c,model,a); side,reason=action(normal,s['score'],s['slope'],now,True)
                c.execute('INSERT INTO decisions VALUES(?,?,?,?,?,?,?,?,?,?)',(d,model,a,now,s['score'],s['slope'],q['mid'],reason+' | '+s['reason'],json.dumps(s['features'],allow_nan=False),anchor))
                if side:
                    for n in (model,model+' / 2x'): trade(c,n,a,side,reason,q,now)
            setmeta(c,'last_decision',d); setmeta(c,'anchor',anchor)
        else:
            # After outages, enforce maximum hold at first fresh observable quote, not an imaginary past price.
            for model in VARIANTS:
                for a,q in quotes.items():
                    r=account(c,model,a)
                    if r['qty']>0 and now-r['entered']>=168*H:
                        for n in (model,model+' / 2x'): trade(c,n,a,'SELL','maximum hold / catch-up at current quote',q,now)
        marktime=now//300*300
        for name in [r[0] for r in c.execute('SELECT DISTINCT name FROM accounts')]:
            mult=2 if name.endswith(' / 2x') else 1
            equity=sum(r['cash']+r['qty']*quotes[r['asset']]['bid']*(1-SLIP*mult)*(1-FEE*mult) for r in c.execute('SELECT * FROM accounts WHERE name=?',(name,)))
            c.execute('INSERT OR IGNORE INTO marks VALUES(?,?,?)',(marktime,name,equity))
        status(c,'last_quote',now); status(c,'quotes',quotes); status(c,'last_tick','paper marks recorded'); c.commit()
    except BaseException: c.rollback(); raise

def worker(path,poll=300):
    c=connect(path)
    while True:
        try:
            now=NOW(); errors=[]
            for a in ASSETS:
                for fn in (fetch_spot,fetch_der):
                    try: fn(c,a,now)
                    except Exception as e: errors.append(f'{a} {fn.__name__}: {str(e)[:180]}')
            with c: status(c,'data_errors',errors); status(c,'heartbeat',NOW())
            # An unavailable derivatives feed cannot cause new derivative trades using stale snapshots.
            def safe_predict(conn,t,anchor,observed):
                result=predictions(conn,t,anchor,observed)
                for (m,a),v in result.items():
                    lag=VARIANTS[m][0]
                    if lag is None: continue
                    if any('fetch_der' in e for e in errors):
                        v.update(score=None,slope=0.,reason='derivatives feed unavailable; no entry')
                    elif not live_der_ready(conn,a,t,lag,observed):
                        v.update(score=None,slope=0.,reason='collecting complete vendor funding/OI lookback; no entry')
                return result
            qs={a:quote(a) for a in ASSETS}; tick(c,NOW(),qs,safe_predict)
            print(f'{utc(NOW())} paper tick; data errors={len(errors)}',flush=True)
        except Exception as e:
            c.rollback()
            with c: status(c,'last_tick',f'PAUSED: {type(e).__name__}: {str(e)[:180]}'); status(c,'heartbeat',NOW())
            print(f'PAUSED: {type(e).__name__}: {str(e)[:180]}',flush=True)
        time.sleep(poll)

def summary(c):
    m={k:json.loads(v) for k,v in c.execute('SELECT k,v FROM meta')}; st={k:json.loads(v) for k,v in c.execute('SELECT k,v FROM status')}
    accounts=[]
    for (name,) in c.execute('SELECT DISTINCT name FROM accounts ORDER BY name'):
        marks=c.execute('SELECT t,equity FROM marks WHERE model=? ORDER BY t',(name,)).fetchall(); values=np.array([1000.]+[r['equity'] for r in marks]); sales=c.execute('SELECT pnl FROM events WHERE model=? AND side="SELL"',(name,)).fetchall(); pnl=[r[0] for r in sales]; closed=len(pnl); wins=sum(x>0 for x in pnl); losses=-sum(x for x in pnl if x<0)
        account_rows=[dict(r) for r in c.execute('SELECT * FROM accounts WHERE name=? ORDER BY asset',(name,))]
        pp=c.execute('SELECT d.score,o.actual FROM decisions d JOIN outcomes o USING(t,model,asset) WHERE d.model=? AND o.actual IS NOT NULL',(name,)).fetchall(); correlation=None; mae=None
        if pp:
            x=np.array([r[0] for r in pp]); y=np.array([r[1] for r in pp]); mae=float(np.mean(abs(x-y)))
            if len(x)>2 and np.std(x)>1e-12 and np.std(y)>1e-12: correlation=float(np.corrcoef(x,y)[0,1])
        accounts.append(dict(name=name,equity=float(values[-1]),drawdown=float(np.min(values/np.maximum.accumulate(values)-1)),closed=closed,wins=wins,profit_factor=sum(x for x in pnl if x>0)/losses if losses else None,fees=c.execute('SELECT coalesce(sum(fee),0) FROM events WHERE model=?',(name,)).fetchone()[0],positions=account_rows,forecasts_scored=len(pp),correlation=correlation,mae=mae,points=[[r['t'],r['equity']] for r in marks[::max(1,len(marks)//300)]]+([[marks[-1]['t'],marks[-1]['equity']]] if marks else [])))
    fresh=st.get('last_quote',0) and NOW()-st['last_quote']<=900
    return {'policy':m['policy'],'mode':m['mode'],'first_tick':m['first_tick'],'last_decision':m['last_decision'],'anchor':m['anchor'],'fresh':bool(fresh),'status':st,'accounts':accounts,'recent_decisions':[dict(x) for x in c.execute('SELECT t,model,asset,created,score,slope,reason FROM decisions ORDER BY t DESC,model,asset LIMIT 27')],'recent_events':[dict(x) for x in c.execute('SELECT * FROM events ORDER BY id DESC LIMIT 50')], 'coverage':[dict(x) for x in c.execute('SELECT asset,max(t) AS latest, count(*) AS bars FROM spot GROUP BY asset')], 'derivative_coverage':[dict(x) for x in c.execute('SELECT asset,kind,max(t) AS latest,max(seen) AS observed,count(*) AS records FROM der GROUP BY asset,kind')], 'manifest':m['manifest'],'code_hash':m['code_hash'],'model_fits':[dict(r) for r in c.execute('SELECT name,anchor,fitted,slope,intercept,train_rows,cal_rows,sha256 FROM models ORDER BY anchor DESC,name')], 'decision_days':c.execute('SELECT count(DISTINCT t) FROM decisions').fetchone()[0]}

def render(s):
    esc=lambda x:html.escape(str(x)); pct=lambda x:'—' if x is None else f'{x:+.2%}'
    def table(headers,rows): return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
    st=s['status']; accounts=s['accounts']; elapsed=max(0,(NOW()-s['first_tick'])/DAY) if s['first_tick'] else 0
    rows=[[a['name'],f"${a['equity']:,.2f}",pct(a['equity']/1000-1),pct(a['drawdown']),a['closed'],f"{a['wins']}/{a['closed']}",f"${a['fees']:.2f}",a['forecasts_scored'],'—' if a['correlation'] is None else f"{a['correlation']:.3f}",pct(a['mae'])] for a in accounts]
    page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="refresh" content="60"><title>V11.1 Forward lab</title><style>body{background:#0b111a;color:#e5edf8;font:15px system-ui;max-width:1250px;margin:32px auto;padding:0 20px}h1{font-size:30px;margin-bottom:4px}h2{font-size:20px;margin-top:30px}.muted{color:#9baac0}.notice{background:#25241e;border:1px solid #6d5935;padding:16px;border-radius:10px;color:#ffe1a0}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;margin:20px 0}.card{background:#161f2b;border:1px solid #2c394d;border-radius:10px;padding:14px}.card small{display:block;color:#a6b5c8;margin-bottom:8px}.card b{font-size:22px}table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:9px;border-bottom:1px solid #2b3747;white-space:nowrap}th{background:#1b2839}a{color:#96c5ff}.scroll{overflow:auto}svg{width:100%;height:auto;background:#111b29;border-radius:9px}p{line-height:1.55}</style></head><body><h1>V11.1 — Forward-testing laboratory</h1>'''
    page+=f'<p class="muted">{esc(s["policy"])} | {esc(s["mode"])} | Last quote: {esc(utc(st.get("last_quote")))}</p><div class="notice">PAPER ONLY. No exchange orders, leverage or real money. {"REPLAY — historical simulation, not forward evidence." if s["mode"]!="FORWARD" else "Fresh observations only after launch; no backfilled trades."} No strategy has proven profitability. Quote-based marks miss unobserved intrapoll movements.</div>'
    page+=f'<div class="cards"><div class="card"><small>Feed status</small><b>{"Fresh quotes" if s["fresh"] else "Stale / waiting"}</b></div><div class="card"><small>Elapsed calendar days</small><b>{elapsed:.1f}</b></div><div class="card"><small>Last daily decision (UTC)</small><b>{esc(utc(s["last_decision"]))}</b></div></div><p>{esc(st.get("last_tick","Starting — no marks yet"))}</p>'
    if st.get('data_errors'): page+='<div class="notice">Data warnings: '+esc(' | '.join(st['data_errors']))+'</div>'
    page+='<p class="muted">Derivatives source: Coin Metrics community research API (Binance perpetual market observations). New experiment; old V11 database retained. Derivative decisions require a complete vendor-only lookback, so initial warmup can take about 8–9 days.</p>'
    page+='<h2>Independent $1,000 virtual portfolios</h2>'+table(['Portfolio','Equity','Return','Observed drawdown','Closed trades','Wins','Fees','Scored forecasts','Correlation','MAE'],rows)
    pts=[a for a in accounts if a['points']]; colors=['#8ebcff','#65d7ad','#e3b574','#bda2f2','#e38d8d','#b6c1cc','#76d6df','#c4d878']
    if pts:
        xx=[p[0] for a in pts for p in a['points']]; yy=[p[1] for a in pts for p in a['points']]+[1000]; x0=min(xx); dx=max(1,max(xx)-x0); y0=min(yy); dy=max(1,max(yy)-y0)
        page+='<h2>Observed equity since launch</h2><svg viewBox="0 0 1000 260" role="img" aria-label="Paper equity comparison">'
        for i,a in enumerate(pts):
            points=' '.join(f'{30+940*(t-x0)/dx:.1f},{220-190*(v-y0)/dy:.1f}' for t,v in a['points']); page+=f'<polyline points="{points}" fill="none" stroke="{colors[i%len(colors)]}" stroke-width="2"/>'
        page+='</svg><p class="muted">'+ ' · '.join(f'<span style="color:{colors[i%len(colors)]}">{esc(a["name"])}</span>' for i,a in enumerate(pts))+'</p>'
    page+='<h2>Open virtual positions</h2>'+table(['Portfolio','Asset','Units','Initial allocation','Entry UTC'],[[a['name'],r['asset'],f"{r['qty']:.8f}",f"${r['invested']:.2f}",utc(r['entered'])] for a in accounts for r in a['positions'] if r['qty']>0])
    page+='<h2>Latest recorded predictions and decisions</h2>'+table(['Decision UTC','Model','Asset','72h gross forecast','Calibration slope','Reason'],[[utc(r['created']),r['model'],r['asset'],pct(r['score']),f"{r['slope']:.3f}",r['reason']] for r in s['recent_decisions']])
    page+='<h2>Latest simulated transactions</h2>'+table(['Observed UTC','Portfolio','Asset','Side','Fill USD','P&L USD','Reason'],[[utc(r['t']),r['model'],r['asset'],r['side'],f"{r['price']:.4f}",'—' if r['pnl'] is None else f"{r['pnl']:+.2f}",r['reason']] for r in s['recent_events']])
    page+='<h2>Model fit audit</h2>'+table(['Model','Anchor UTC','Fitted UTC','Training rows','Calibration rows','Slope','Model hash'],[[r['name'],utc(r['anchor']),utc(r['fitted']),r['train_rows'],r['cal_rows'],f"{r['slope']:.3f}",r['sha256'][:12]] for r in s['model_fits'][:12]])+f'<p>Recorded decision days: {s["decision_days"]}. Code SHA-256: {esc(s["code_hash"])}</p>'
    page+='<h2>Data coverage</h2>'+table(['Asset','Completed spot bar start','Bars'],[[r['asset'],utc(r['latest']),r['bars']] for r in s['coverage']])+table(['Asset','Derivative','Latest event UTC','Latest live retrieval UTC','Records'],[[r['asset'],r['kind'],utc(r['latest']),utc(r['observed']),r['records']] for r in s['derivative_coverage']])
    page+='<h2>Research rules</h2><p>Freeze model policies for at least 90 calendar days of prospective collection; this is a minimum review milestone, not proof. Track coverage and missing days, 72h forecast quality, costs, closed trades and drawdown; require fresh evidence before changing the rules. Models use 305 days training and 60 days calibration, model weights frozen for each 45-day retraining anchor, daily reviews, dynamic 24–168h hold, 20% each sleeve. No intraday stops. Model training uses archived event time assumptions; live decisions require actually received data. Simulated spread plus 0.25% fee and 0.10% slippage per side; stress doubles fee/slippage, not the observed spread. Not identical to historical next-open fills. No backdated execution or transfer of old positions.</p><p><a href="/export/decisions.csv">All predictions</a> · <a href="/export/outcomes.csv">Matured forecast outcomes</a> · <a href="/export/events.csv">Trade ledger</a> · <a href="/export/marks.csv">Equity marks</a> · <a href="/api/status">Status JSON</a></p></body></html>'
    return page.encode()

def handler(path,password):
    expected='Basic '+base64.b64encode(('viewer:'+password).encode()).decode(); exports={'decisions','outcomes','events','marks'}
    class Handler(BaseHTTPRequestHandler):
        def reply(self,code,body,ctype='text/plain; charset=utf-8',extra=None):
            self.send_response(code); self.send_header('Content-Type',ctype); self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff'); self.send_header('X-Frame-Options','DENY'); self.send_header('Content-Length',str(len(body)))
            for k,v in (extra or {}).items(): self.send_header(k,v)
            self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            route=urlsplit(self.path).path
            if route=='/health': return self.reply(200,b'process ready; inspect authenticated dashboard for data status')
            if not hmac.compare_digest(self.headers.get('Authorization',''),expected): return self.reply(401,b'Authentication required',extra={'WWW-Authenticate':'Basic realm="V11 paper lab"'})
            c=connect(path)
            try:
                c.execute('BEGIN')
                if route=='/': return self.reply(200,render(summary(c)),'text/html; charset=utf-8')
                if route=='/api/status': return self.reply(200,json.dumps(summary(c),allow_nan=False).encode(),'application/json')
                if route.startswith('/export/') and route.endswith('.csv') and route[8:-4] in exports:
                    tab=route[8:-4]; body=pd.read_sql_query(f'SELECT * FROM {tab}',c).to_csv(index=False).encode(); return self.reply(200,body,'text/csv; charset=utf-8',{'Content-Disposition':f'attachment; filename="{tab}.csv"'})
                return self.reply(404,b'Not found')
            finally: c.close()
        def log_message(self,*args): pass
    return Handler

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',default=os.getenv('LAB_DATA_DIR',str(ROOT/'local_state'))); p.add_argument('--port',type=int,default=int(os.getenv('PORT','8080'))); p.add_argument('--local',action='store_true'); a=p.parse_args()
    password=os.getenv('DASHBOARD_PASSWORD','')
    if len(password)<12: raise SystemExit('Set DASHBOARD_PASSWORD to a unique password of at least 12 characters.')
    if os.getenv('ACCEPT_RESEARCH_TERMS')!='yes': raise SystemExit('Review Coinbase/Binance data terms; set ACCEPT_RESEARCH_TERMS=yes for permitted non-commercial research.')
    directory=Path(a.data_dir); directory.mkdir(parents=True,exist_ok=True)
    if os.getenv('RAILWAY_PROJECT_ID') and (not os.getenv('RAILWAY_VOLUME_MOUNT_PATH') or Path(os.getenv('RAILWAY_VOLUME_MOUNT_PATH')).resolve()!=directory.resolve()): raise SystemExit('Attach Railway volume at /data; LAB_DATA_DIR must match the volume mount.')
    path=directory/'v11_1_coinmetrics.sqlite3'; initialize(path)
    # Single worker lock survives restarts; OS releases it on exit.
    lock=open(directory/'worker.lock','a+b'); lock.write(b'0'); lock.flush(); lock.seek(0)
    if os.name=='nt':
        import msvcrt; msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl; fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    server=ThreadingHTTPServer(('127.0.0.1' if a.local else '0.0.0.0',a.port),handler(path,password)); threading.Thread(target=worker,args=(path,),daemon=True).start()
    print(f'V11 PAPER ONLY — dashboard port {a.port}, database {path}',flush=True)
    try: server.serve_forever()
    finally: server.server_close(); lock.close()

if __name__=='__main__': main()
