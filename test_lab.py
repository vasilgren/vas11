import json, tempfile, threading, unittest
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.error import HTTPError
import base64
import numpy as np
import lab

T=lab.epoch('2026-11-30T00:00:00Z')
def qs(t,p=100.): return {a:dict(bid=p,ask=p+.01,mid=p+.005,observed=t) for a in lab.ASSETS}
def signals(score=.03,slope=.6):
    return lambda *_:{(m,a):dict(score=score,slope=slope,features={'test':1.},reason='test fixture') for m in lab.VARIANTS for a in lab.ASSETS}

class Lab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.seed=Path(cls.tmp.name)/'seed.db'; lab.initialize(cls.seed,'REPLAY')
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def setUp(self):
        self.tmp2=tempfile.TemporaryDirectory(); self.path=Path(self.tmp2.name)/'state.db'; self.c=lab.connect(self.path)
        src=lab.connect(self.seed); src.backup(self.c); src.close()
    def tearDown(self): self.c.close(); self.tmp2.cleanup()
    def tick(self,t,score=.03,slope=.6,price=100.): lab.tick(self.c,t,qs(t,price),signals(score,slope),lambda:t)
    def count(self,table): return self.c.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
    def test_seed(self):
        self.assertEqual(self.count('spot'),78840); self.assertEqual(self.count('accounts'),24); self.assertEqual(self.count('events'),0)
    def test_restart_no_reset(self):
        self.tick(T+10); before=self.count('events'); lab.initialize(self.path,'REPLAY'); self.assertEqual(self.count('events'),before)
    def test_replay_not_forward(self):
        with self.assertRaises(RuntimeError): lab.initialize(self.path,'FORWARD')
    def test_decisions_once(self):
        self.tick(T+10); self.tick(T+300); self.assertEqual(self.count('decisions'),9); self.assertEqual(self.count('events'),21)
    def test_virtual_sizing_and_fees(self):
        self.tick(T+10); normal=lab.account(self.c,'V9 funding + OI','BTC-USD'); stress=lab.account(self.c,'V9 funding + OI / 2x','BTC-USD'); self.assertAlmostEqual(normal['cash'],1000/3*.8); self.assertLess(stress['qty'],normal['qty']); self.assertGreater(normal['qty'],0)
    def test_no_late_entries(self):
        self.tick(T+3600); self.assertEqual(self.count('decisions'),0); self.assertEqual(self.count('events'),3)
    def test_stale_quotes(self):
        with self.assertRaises(ValueError): lab.tick(self.c,T+300,qs(T),signals(),lambda:T+300)
        self.assertEqual(self.count('events'),0)
    def test_zero_slope_no_entry(self): self.tick(T+10,slope=0); self.assertEqual(self.count('events'),3)
    def test_missing_forecast_no_entry(self): self.tick(T+10,score=None); self.assertEqual(self.count('events'),3)
    def test_exit_and_no_same_day_reentry(self):
        self.tick(T+10); self.tick(T+lab.DAY+10,score=-.01,price=105); before=self.count('events'); self.tick(T+lab.DAY+300); self.assertEqual(self.count('events'),before); self.assertEqual(lab.account(self.c,'V9 funding + OI','BTC-USD')['qty'],0)
    def test_overdue_max_hold(self):
        self.tick(T+10); self.tick(T+8*lab.DAY+3600,price=110); self.assertEqual(lab.account(self.c,'V9 funding + OI','BTC-USD')['qty'],0); self.assertEqual(self.c.execute('SELECT max(t) FROM events').fetchone()[0],T+8*lab.DAY+3600)
    def test_outcomes_not_early(self):
        self.tick(T+10); self.tick(T+lab.HORIZON-10); self.assertEqual(self.count('outcomes'),0); self.tick(T+lab.HORIZON+10,price=105); self.assertEqual(self.count('outcomes'),9)
    def test_missing_future_quote_unscored(self):
        self.tick(T+10); self.tick(T+lab.HORIZON+3600); self.assertEqual(self.count('outcomes'),9); self.assertEqual(self.c.execute('SELECT count(actual) FROM outcomes').fetchone()[0],0)
    def test_partial_signals_no_fill(self):
        with self.assertRaises(ValueError): lab.tick(self.c,T+10,qs(T+10),lambda *_:{},lambda:T+10)
        self.assertEqual(self.count('events'),0)
    def test_real_seed_features_and_model_freeze(self):
        x=lab.predictions(self.c,T,T,T+10); self.assertEqual(len(x),9); self.assertTrue(all(v['score'] is not None for v in x.values())); self.assertEqual(self.count('models'),3)
        y=lab.predictions(self.c,T,T,T+20); self.assertEqual(self.count('models'),3); self.assertAlmostEqual(x['V9 funding + OI','BTC-USD']['score'],y['V9 funding + OI','BTC-USD']['score'],places=12)
    def test_future_candle_not_used(self):
        x=lab.build_panel(self.c,T,None,T+10); self.c.execute('UPDATE spot SET c=c*5 WHERE t>=?',(T,)); y=lab.build_panel(self.c,T,None,T+10); np.testing.assert_array_equal(x.loc[lab.ts(T),lab.v9.BASE].to_numpy(),y.loc[lab.ts(T),lab.v9.BASE].to_numpy())
    def test_derivative_observed_after_decision(self):
        ix=lab.pd.date_range(lab.ts(T-2*lab.DAY),lab.ts(T),freq='h'); before=lab.derivative_series(self.c,'BTC-USD',ix,2,T+10); self.c.execute('INSERT INTO der VALUES(?,?,?,?,?)',('BTC-USD',T-3*lab.H,'funding_rate',.02,T+60)); after=lab.derivative_series(self.c,'BTC-USD',ix,2,T+10); lab.pd.testing.assert_frame_equal(before,after)
    def test_spot_gap_fails_closed(self):
        self.c.execute('DELETE FROM spot WHERE asset=? AND t=?',('BTC-USD',T-lab.H)); x=lab.predictions(self.c,T,T,T+10); self.assertTrue(all(v['score'] is None for v in x.values()))
    def test_spot_download_completed_only(self):
        last=self.c.execute('SELECT max(t) FROM spot WHERE asset="BTC-USD"').fetchone()[0]; n=last+3*lab.H
        def get(host,route,params): return [[x,99,102,100,101,10] for x in (last+lab.H,last+2*lab.H,n)]
        lab.fetch_spot(self.c,'BTC-USD',n,get); self.assertEqual(self.c.execute('SELECT max(t) FROM spot WHERE asset="BTC-USD"').fetchone()[0],n-lab.H)
    def test_gap_not_skipped(self):
        last=self.c.execute('SELECT max(t) FROM spot WHERE asset="BTC-USD"').fetchone()[0]; n=last+3*lab.H
        with self.assertRaises(ValueError): lab.fetch_spot(self.c,'BTC-USD',n,lambda *_:[[last+2*lab.H,99,102,100,101,10]])
        self.assertEqual(self.c.execute('SELECT max(t) FROM spot WHERE asset="BTC-USD"').fetchone()[0],last)
    def test_gap_recovered_from_quarters(self):
        last=self.c.execute('SELECT max(t) FROM spot WHERE asset="BTC-USD"').fetchone()[0]; t=last+lab.H; n=t+lab.H
        def get(host,route,params):
            if params['granularity']==lab.H: return []
            return [[u,99,102,100,101,2] for u in range(t,t+lab.H,900)]
        lab.fetch_spot(self.c,'BTC-USD',n,get)
        row=self.c.execute('SELECT * FROM spot WHERE asset="BTC-USD" AND t=?',(t,)).fetchone(); self.assertEqual(row['v'],8); self.assertEqual(row['c'],101)
    def test_http_auth_and_exports(self):
        self.tick(T+10); server=lab.ThreadingHTTPServer(('127.0.0.1',0),lab.handler(self.path,'test-only-password')); th=threading.Thread(target=server.serve_forever,daemon=True); th.start(); url='http://127.0.0.1:'+str(server.server_port)
        try:
            with self.assertRaises(HTTPError) as e: urlopen(url+'/')
            self.assertEqual(e.exception.code,401)
            self.assertEqual(urlopen(url+'/health').status,200)
            auth={'Authorization':'Basic '+base64.b64encode(b'viewer:test-only-password').decode()}
            data=json.load(urlopen(Request(url+'/api/status',headers=auth))); self.assertEqual(len(data['accounts']),8)
            self.assertIn(b'PAPER ONLY',urlopen(Request(url+'/',headers=auth)).read()); self.assertIn(b'score',urlopen(Request(url+'/export/decisions.csv',headers=auth)).read())
        finally: server.shutdown(); server.server_close(); th.join()

if __name__=='__main__': unittest.main(verbosity=2)
