"""
データの読み込み・追加取得（スイング/デイトレ用）。

株価:
  - data_jq/prices/prices_YYYYMM.parquet  … 既存の月ごとファイル（週次ワークフローが更新）
  - swing/data/prices_daily/YYYYMMDD.parquet … このシステムが毎日追加する1日分のファイル
    （月ファイルを毎日書き換えると git の履歴が膨らむため、1日1ファイルにしている）
  両方を読み、同じ (code, date) は後から読んだ方を優先する。
  調整後株価 = 調整前株価 × その日より後の AdjFactor の累積積（読み込むたびに計算）
決算: data_jq/fin_summary.parquet + swing/data/fin_daily/YYYYMMDD.parquet
信用残: data_jq/margin.parquet + swing/data/margin_daily/YYYYMMDD.parquet
銘柄一覧: data_jq/master.parquet（プライム 0111 / スタンダード 0112）
"""
import glob
import json
import os
import time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JQ = os.path.join(ROOT, 'data_jq')
SD = os.path.join(ROOT, 'swing', 'data')
PRICE_COLS = {'Date': 'date', 'Code': 'code', 'O': 'Open', 'H': 'High', 'L': 'Low', 'C': 'Close',
              'Vo': 'Volume', 'Va': 'Value', 'AdjFactor': 'AdjFactor'}
MARKET_INDEX_CODE = '13060'   # TOPIX連動ETF（市場全体の地合いの代わりに使う）


def today_jst():
    return pd.Timestamp.now(tz='Asia/Tokyo').tz_localize(None).normalize()


# ---------------- 読み込み ----------------
def load_raw_prices(start=None):
    files = sorted(glob.glob(os.path.join(JQ, 'prices', 'prices_*.parquet')))
    if start is not None:
        files = [f for f in files if os.path.basename(f)[7:13] >= pd.Timestamp(start).strftime('%Y%m')]
    files += sorted(glob.glob(os.path.join(SD, 'prices_hist', '*.parquet')))
    daily = sorted(glob.glob(os.path.join(SD, 'prices_daily', '*.parquet')))
    files += [f for f in daily if f.endswith('_yf.parquet')]       # Yahooの代用データは先に読み、
    files += [f for f in daily if not f.endswith('_yf.parquet')]   # J-Quantsのデータがあればそちらで上書き
    parts = []
    for f in files:
        x = pd.read_parquet(f)
        x['date'] = pd.to_datetime(x['date'])
        x['code'] = x['code'].astype(str)
        parts.append(x[['date', 'code', 'Open', 'High', 'Low', 'Close', 'Volume', 'Value', 'AdjFactor']])
    df = pd.concat(parts, ignore_index=True)
    if start is not None:
        df = df[df['date'] >= pd.Timestamp(start)]
    df = df.drop_duplicates(['code', 'date'], keep='last').dropna(subset=['Close'])
    return df.sort_values(['code', 'date']).reset_index(drop=True)


def adjust(df):
    df = df.copy()
    df['AdjFactor'] = df['AdjFactor'].fillna(1.0)
    rev = df.iloc[::-1]
    mult = rev.groupby('code')['AdjFactor'].cumprod().iloc[::-1]
    df['mult'] = mult.groupby(df['code']).shift(-1).fillna(1.0)
    for c in ['Open', 'High', 'Low', 'Close']:
        df[c] = df[c] * df['mult']
    df['Volume'] = df['Volume'] / df['mult']
    return df


def load_panels(start=None, codes=None):
    """{'Open': 日付×銘柄の表, ..., 'raw_close': 調整前終値} を返す"""
    df = adjust(load_raw_prices(start))
    if codes is not None:
        df = df[df['code'].isin(set(codes) | {MARKET_INDEX_CODE})]
    P = {}
    for c in ['Open', 'High', 'Low', 'Close', 'Volume', 'Value']:
        P[c] = df.pivot(index='date', columns='code', values=c).sort_index()
    raw = df.assign(rc=df['Close'] / df['mult']).pivot(index='date', columns='code', values='rc')
    P['raw_close'] = raw.reindex(index=P['Close'].index, columns=P['Close'].columns)
    return P


def load_master():
    m = pd.read_parquet(os.path.join(JQ, 'master.parquet'))
    m['Code'] = m['Code'].astype(str)
    return m


def universe_codes(markets=('0111', '0112')):
    m = load_master()
    return m.loc[m['Mkt'].isin(markets), 'Code'].tolist()


def load_fin():
    parts = [pd.read_parquet(os.path.join(JQ, 'fin_summary.parquet'))]
    parts += [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(SD, 'fin_daily', '*.parquet')))]
    f = pd.concat(parts, ignore_index=True)
    f['Code'] = f['Code'].astype(str)
    f['DiscDate'] = pd.to_datetime(f['DiscDate'])
    return f.drop_duplicates(['Code', 'DiscNo'] if 'DiscNo' in f else None, keep='last')


def load_margin():
    parts = [pd.read_parquet(os.path.join(JQ, 'margin.parquet'))]
    parts += [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(SD, 'margin_daily', '*.parquet')))]
    g = pd.concat(parts, ignore_index=True)
    g['Code'] = g['Code'].astype(str)
    for c in ['Date', 'PubDate']:
        if c in g:
            g[c] = pd.to_datetime(g[c], errors='coerce')
    return g.drop_duplicates(['Code', 'Date'], keep='last')


# ---------------- 追加取得（GitHub Actions で実行） ----------------
def _have_price_dates():
    have = set()
    p = os.path.join(JQ, 'prices', 'done.json')
    if os.path.exists(p):
        have |= set(json.load(open(p)))
    for d in ('prices_daily', 'prices_hist'):
        p = os.path.join(SD, d, 'done.json')
        if os.path.exists(p):
            have |= set(json.load(open(p)))
    return have


def jq_client():
    key = os.environ.get('JQUANTS_API_KEY', '').strip()
    if not key:
        print("⚠ JQUANTS_API_KEY が未設定です")
        return None
    from jquantsapi import ClientV2
    return ClientV2(api_key=key)


def update_prices(cli, lookback_days=20, wait=1.1):
    """直近 lookback_days 日のうち未取得の営業日を、1日1ファイルで保存"""
    out = os.path.join(SD, 'prices_daily')
    os.makedirs(out, exist_ok=True)
    done_p = os.path.join(out, 'done.json')
    mine = set(json.load(open(done_p))) if os.path.exists(done_p) else set()
    have = _have_price_dates() | mine
    today = today_jst()
    todo = [d for d in pd.bdate_range(today - pd.Timedelta(days=lookback_days), today)
            if d.strftime('%Y%m%d') not in have]
    got = []
    for d in todo:
        ds = d.strftime('%Y%m%d')
        try:
            x = cli.get_eq_bars_daily(date_yyyymmdd=ds)
        except Exception as e:
            print(f"⚠ 株価 {ds}: {str(e)[:150]}")
            time.sleep(wait)
            continue
        time.sleep(wait)
        if x is None or not len(x):
            if d < today:
                mine.add(ds)   # 休日
            continue
        x = x[[c for c in PRICE_COLS if c in x]].rename(columns=PRICE_COLS)
        x['date'] = pd.to_datetime(x['date'])
        x['code'] = x['code'].astype(str)
        for c in ['Open', 'High', 'Low', 'Close', 'Volume', 'Value', 'AdjFactor']:
            x[c] = pd.to_numeric(x[c], errors='coerce').astype('float64')
        x.to_parquet(os.path.join(out, f'{ds}.parquet'), index=False, compression='zstd')
        mine.add(ds)
        got.append(ds)
    json.dump(sorted(mine), open(done_p, 'w'))
    print(f"J-Quants株価: 新しく取得 {got}")
    log_status('prices', {'got': got})
    return got


def backfill_prices(cli, years=5, max_days=200, wait=1.1):
    """Lightプランで取れる過去 years 年分のうち、まだ無い古い日を max_days 日ずつ取得（月ごとに保存）"""
    out = os.path.join(SD, 'prices_hist')
    os.makedirs(out, exist_ok=True)
    done_p = os.path.join(out, 'done.json')
    mine = set(json.load(open(done_p))) if os.path.exists(done_p) else set()
    have = _have_price_dates() | mine
    today = today_jst()
    dates = pd.bdate_range(today - pd.DateOffset(years=years) + pd.Timedelta(days=7), today - pd.Timedelta(days=30))
    todo = [d for d in dates if d.strftime('%Y%m%d') not in have][::-1][:max_days]
    buf = {}
    for d in todo:
        ds = d.strftime('%Y%m%d')
        try:
            x = cli.get_eq_bars_daily(date_yyyymmdd=ds)
        except Exception as e:
            msg = str(e)
            print(f"⚠ 過去株価 {ds}: {msg[:150]}")
            if any(s in msg for s in ('400', 'subscription', 'Subscription')):
                mine.add(ds)   # プランの範囲外
            time.sleep(wait)
            continue
        time.sleep(wait)
        mine.add(ds)
        if x is None or not len(x):
            continue
        x = x[[c for c in PRICE_COLS if c in x]].rename(columns=PRICE_COLS)
        buf.setdefault(d.strftime('%Y%m'), []).append(x)
    for ym, parts in buf.items():
        p = os.path.join(out, f'{ym}.parquet')
        new = pd.concat(parts, ignore_index=True)
        if os.path.exists(p):
            new = pd.concat([pd.read_parquet(p), new], ignore_index=True)
        new['date'] = pd.to_datetime(new['date'])
        new['code'] = new['code'].astype(str)
        for c in ['Open', 'High', 'Low', 'Close', 'Volume', 'Value', 'AdjFactor']:
            new[c] = pd.to_numeric(new[c], errors='coerce').astype('float64')
        new.drop_duplicates(['code', 'date'], keep='last').sort_values(['code', 'date']).to_parquet(
            p, index=False, compression='zstd')
    json.dump(sorted(mine), open(done_p, 'w'))
    print(f"J-Quants過去株価: {len(todo)} 日を処理（残りは次回）")


def update_fin(cli, lookback_days=10, wait=1.1):
    out = os.path.join(SD, 'fin_daily')
    os.makedirs(out, exist_ok=True)
    have = set()
    p = os.path.join(JQ, 'fin_done.json')
    if os.path.exists(p):
        have |= set(json.load(open(p)))
    done_p = os.path.join(out, 'done.json')
    mine = set(json.load(open(done_p))) if os.path.exists(done_p) else set()
    today = today_jst()
    for d in pd.bdate_range(today - pd.Timedelta(days=lookback_days), today):
        ds = d.strftime('%Y%m%d')
        if ds in have or ds in mine:
            continue
        try:
            x = cli.get_fin_summary(date_yyyymmdd=ds)
        except Exception as e:
            print(f"⚠ 決算 {ds}: {str(e)[:150]}")
            time.sleep(wait)
            continue
        time.sleep(wait)
        if x is not None and len(x):
            x = x.astype({c: 'string' for c in x.columns if x[c].dtype == object})
            x.to_parquet(os.path.join(out, f'{ds}.parquet'), index=False)
        if d < today:
            mine.add(ds)
    json.dump(sorted(mine), open(done_p, 'w'))


def update_margin(cli, lookback_days=70, wait=1.1):
    """信用取引残高。J-Quants は申込日（以前は毎週金曜、最近は営業日ごとの日付もある）ごとに出るので、
    直近 lookback_days の全営業日を確認し、データがあった日だけ保存する（無かった日は次回また確認）"""
    out = os.path.join(SD, 'margin_daily')
    os.makedirs(out, exist_ok=True)
    have = set(json.load(open(os.path.join(JQ, 'done.json'))).get('margin', [])) if os.path.exists(
        os.path.join(JQ, 'done.json')) else set()
    done_p = os.path.join(out, 'done.json')
    mine = set(json.load(open(done_p))) if os.path.exists(done_p) else set()
    today = today_jst()
    got, errs, last_err, empty = [], 0, '', 0
    for d in pd.bdate_range(today - pd.Timedelta(days=lookback_days), today - pd.Timedelta(days=1)):
        ds = d.strftime('%Y%m%d')
        if ds in have or ds in mine:
            continue
        try:
            x = cli.get_mkt_margin_interest(date_yyyymmdd=ds)
        except Exception as e:
            errs += 1
            last_err = f"{ds}: {type(e).__name__}: {e}"
            if errs <= 3:
                print(f"⚠ 信用残 {ds}: {str(e)[:150]}")
            if 'not available on your subscription' in str(e):
                last_err += '（契約プラン外のため取得を中止）'
                break   # 今の J-Quants 契約では信用残 API が使えない。全日分叩いても無駄なので止める
            time.sleep(wait)
            continue
        time.sleep(wait)
        if x is not None and len(x):
            x = x.astype({c: 'string' for c in x.columns if x[c].dtype == object})
            x.to_parquet(os.path.join(out, f'{ds}.parquet'), index=False)
            mine.add(ds)
            got.append(ds)
        else:
            empty += 1
    json.dump(sorted(mine), open(done_p, 'w'))
    print(f"J-Quants信用残: 新しく取得 {got}（エラー {errs} 日）")
    log_status('margin', {'got': got, 'errors': errs, 'last_error': last_err[:300], 'empty_days': empty})


def yf_fallback(codes, have_dates):
    """J-Quants で今日の株価が取れなかったときに、Yahoo Finance で代用（翌日以降 J-Quants が取れたら置き換わる）"""
    today = today_jst()
    ds = today.strftime('%Y%m%d')
    out = os.path.join(SD, 'prices_daily')
    if ds in have_dates or os.path.exists(os.path.join(out, f'{ds}.parquet')) or today.weekday() >= 5:
        return False
    if os.environ.get('SWING_NO_YF') or pd.Timestamp.now(tz='Asia/Tokyo').hour < 16:
        return False   # 大引け前は当日データが確定していない
    try:
        import yfinance as yf
    except ImportError:
        return False
    tick = {c[:4] + '.T': c for c in codes}
    parts = []
    names = list(tick)
    for i in range(0, len(names), 200):
        try:
            raw = yf.download(names[i:i + 200], period='5d', interval='1d', group_by='ticker', auto_adjust=False,
                              threads=True, progress=False)
        except Exception as e:
            print(f"⚠ Yahoo: {e}")
            continue
        for t in names[i:i + 200]:
            try:
                d = raw[t].dropna(how='all')
            except KeyError:
                continue
            if len(d) == 0 or pd.Timestamp(d.index[-1]).tz_localize(None).normalize() != today:
                continue
            r = d.iloc[-1]
            parts.append({'date': today, 'code': tick[t], 'Open': r['Open'], 'High': r['High'], 'Low': r['Low'],
                          'Close': r['Close'], 'Volume': r['Volume'], 'Value': r['Close'] * r['Volume'], 'AdjFactor': 1.0})
    if len(parts) < len(codes) * 0.5:
        print(f"⚠ Yahooでも今日の株価が十分に取れませんでした（{len(parts)} 銘柄）")
        return False
    pd.DataFrame(parts).to_parquet(os.path.join(out, f'{ds}_yf.parquet'), index=False)
    print(f"Yahooで今日の株価を代用: {len(parts)} 銘柄")
    return True


def cleanup_yf():
    for f in glob.glob(os.path.join(SD, 'prices_daily', '*_yf.parquet')):
        if os.path.exists(f.replace('_yf.parquet', '.parquet')):
            os.remove(f)


def log_status(name, info):
    """取得の状況を swing/reports/fetch_status.json に残す（Claude の週次分析で原因を調べるため）"""
    p = os.path.join(ROOT, 'swing', 'reports', 'fetch_status.json')
    st = json.load(open(p)) if os.path.exists(p) else {}
    st[name] = {'at': pd.Timestamp.now(tz='Asia/Tokyo').strftime('%Y-%m-%d %H:%M'), **info}
    json.dump(st, open(p, 'w'), ensure_ascii=False, indent=1)
