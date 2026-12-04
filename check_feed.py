"""Read-only Coin Metrics connectivity diagnostic. No credentials or trading."""
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode

BASE = 'https://community-api.coinmetrics.io/v4/timeseries/'
for endpoint in ('market-funding-rates', 'market-openinterest'):
    url = BASE + endpoint + '?' + urlencode({'markets': 'binance-BTCUSDT-future', 'limit_per_market': 1})
    print('\nTEST:', endpoint, flush=True)
    try:
        with urlopen(Request(url, headers={'Accept': 'application/json'}), timeout=15) as response:
            print(response.status, response.read(1500).decode('utf-8', errors='replace'), flush=True)
    except HTTPError as exc:
        print(exc.code, exc.read(1500).decode('utf-8', errors='replace'), flush=True)
    except (URLError, OSError) as exc:
        print(type(exc).__name__, str(exc), flush=True)
