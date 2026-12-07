"""
特徴量（テクニカル・ICT・ファンダメンタル・需給・地合い）と、検証用の先の値動き（ターゲット）を作る。

すべて「その日の大引け後（夕方〜翌朝7時）に分かっている情報」だけで計算する。
ターゲット（翌日以降の値動き）は列名が y_ で始まる。
"""
import numpy as np
import pandas as pd

import data


def _rsi(close, n):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def technical(P):
    O, H, L, C, V, VA = P['Open'], P['High'], P['Low'], P['Close'], P['Volume'], P['Value']
    pc = C.shift(1)
    tr = pd.concat([(H - L).stack(), (H - pc).abs().stack(), (L - pc).abs().stack()], axis=1).max(axis=1).unstack()
    tr = tr.reindex_like(C)
    atr = tr.rolling(14, min_periods=10).mean()
    F = {}
    F['atr_pct'] = atr / C
    for n in (1, 3, 5, 10, 20, 60, 120):
        F[f'r{n}'] = C / C.shift(n) - 1
    F['gap'] = O / pc - 1
    F['body'] = (C - O) / O
    rng = (H - L).replace(0, np.nan)
    F['clv'] = (C - L) / rng                       # 終値が当日の値幅のどこにあるか（1=高値引け）
    F['upper_wick'] = (H - np.maximum(O, C)) / rng
    F['lower_wick'] = (np.minimum(O, C) - L) / rng
    F['range_atr'] = (H - L) / atr
    F['rsi2'] = _rsi(C, 2)
    F['rsi14'] = _rsi(C, 14)
    for n in (5, 25, 75):
        ma = C.rolling(n, min_periods=n).mean()
        F[f'dma{n}'] = C / ma - 1
    ma25 = C.rolling(25).mean()
    F['ma25_slope'] = ma25 / ma25.shift(5) - 1
    ma200 = C.rolling(200, min_periods=150).mean()
    F['dma200'] = C / ma200 - 1
    sd20 = C.rolling(20).std()
    F['bb_z'] = (C - C.rolling(20).mean()) / sd20
    v20 = V.rolling(20, min_periods=10).mean()
    F['vol_ratio'] = V / v20.shift(1)
    F['vol_ratio5'] = V.rolling(5).mean() / v20.shift(5)
    F['value20'] = VA.rolling(20, min_periods=10).mean()
    F['hi20'] = C / H.rolling(20).max().shift(1) - 1      # >0 なら20日高値ブレイク
    F['lo20'] = C / L.rolling(20).min().shift(1) - 1
    F['hi250'] = C / H.rolling(250, min_periods=120).max() - 1
    F['nr7'] = ((H - L) <= (H - L).rolling(7).min()).astype(float)
    dn = (C < pc).astype(float)
    F['down_streak'] = dn.groupby((dn == 0).cumsum()).cumsum() if False else _streak(C < pc)
    F['up_streak'] = _streak(C > pc)
    F['vola20'] = np.log(C).diff().rolling(20).std()

    # ---- ICT（日足に当てはめたもの） ----
    a = atr
    # 強気FVG: 2本前の高値 < 当日の安値（間の窓＝買いの勢いの痕跡）
    bull_fvg = L > H.shift(2)
    bear_fvg = H < L.shift(2)
    F['fvg_bull_new'] = ((L - H.shift(2)) / a).where(bull_fvg, 0.0)
    F['fvg_bear_new'] = ((L.shift(2) - H) / a).where(bear_fvg, 0.0)
    # 直近10日に出来た強気FVGの帯（下限=2本前高値, 上限=当日安値）に、今日の安値が戻ってきて、帯の下限より上で引けた
    retest = pd.DataFrame(False, index=C.index, columns=C.columns)
    for k in range(3, 11):
        lo_z = H.shift(2 + k)
        hi_z = L.shift(k)
        made = bull_fvg.shift(k, fill_value=False)
        # 作られた後に帯の下限を割っていない（帯が未消化）
        unfilled = L.rolling(k, min_periods=1).min().shift(1) > lo_z
        retest |= made & unfilled & (L <= hi_z) & (C >= lo_z)
    F['fvg_bull_retest'] = retest.astype(float)
    # 売り方の流動性スイープ: 20日安値を一時的に割り込んだ後、その安値より上で引けた（ストップ狩り→反転）
    low20 = L.rolling(20).min().shift(1)
    high20 = H.rolling(20).max().shift(1)
    F['ssl_sweep'] = ((L < low20) & (C > low20)).astype(float)
    for n in (10, 40, 60):
        lown = L.rolling(n).min().shift(1)
        F[f'ssl_sweep{n}'] = ((L < lown) & (C > lown)).astype(float)
    F['sweep_depth'] = ((low20 - L) / a).where(F['ssl_sweep'] > 0, 0.0)   # どれだけ深く割り込んだか（ATR単位）
    F['bsl_sweep'] = ((H > high20) & (C < high20)).astype(float)
    # 市場構造の転換(MSS): 直近5日以内に20日安値を付けた後、直近5日の高値を終値で上抜け
    recent_low = (L <= L.rolling(20).min()).rolling(5).max() > 0
    F['mss_bull'] = (recent_low & (C > H.rolling(5).max().shift(1))).astype(float)
    # ディスカウントゾーン: 直近60日レンジの中での位置（0.5未満が割安ゾーン）
    hi60, lo60 = H.rolling(60).max(), L.rolling(60).min()
    F['pd_zone'] = (C - lo60) / (hi60 - lo60).replace(0, np.nan)
    return F, atr


def _streak(cond):
    c = cond.astype(int)
    grp = (c == 0).cumsum()
    return c.groupby(grp).cumsum().astype(float) if isinstance(c, pd.Series) else c.apply(
        lambda s: s.groupby((s == 0).cumsum()).cumsum()).astype(float)


def market(P, F):
    C = P['Close']
    idx = C[data.MARKET_INDEX_CODE] if data.MARKET_INDEX_CODE in C else C.median(axis=1)
    M = pd.DataFrame(index=C.index)
    M['mkt_r1'] = idx.pct_change()
    M['mkt_r5'] = idx.pct_change(5)
    M['mkt_r20'] = idx.pct_change(20)
    M['mkt_dma25'] = idx / idx.rolling(25).mean() - 1
    M['breadth25'] = (F['dma25'] > 0).sum(axis=1) / F['dma25'].notna().sum(axis=1)
    M['adv_ratio'] = (F['r1'] > 0).sum(axis=1) / F['r1'].notna().sum(axis=1)
    M['mkt_vola20'] = np.log(idx).diff().rolling(20).std()
    return M


def fundamentals(P, fin):
    """日付×銘柄の表で、PER・PBR・会社予想の伸び・予想修正・決算発表からの日数を返す"""
    C = P['raw_close']
    f = fin.copy()
    f = f[f['Code'].isin(C.columns)]
    num = lambda s: pd.to_numeric(s, errors='coerce')
    f['fop'] = num(f['FOP']).fillna(num(f['NxFOP']))
    f['feps'] = num(f['FEPS']).fillna(num(f['NxFEPS']))
    f['target_fy'] = pd.to_datetime(f['CurFYEn'], errors='coerce').where(num(f['FOP']).notna(),
                                                                        pd.to_datetime(f['NxtFYEn'], errors='coerce'))
    f['op'] = num(f['OP']).where(f['CurPerType'].astype(str) == 'FY')
    f['bps'] = num(f['BPS'])
    f['is_earn'] = f['DocType'].astype(str).str.contains('FinancialStatements')
    f = f.sort_values(['Code', 'DiscDate', 'DiscTime'])
    f['last_fy_op'] = f.groupby('Code')['op'].ffill()
    f['op_growth'] = f['fop'] / f['last_fy_op'].abs() - 1
    prev = f.groupby(['Code', 'target_fy'])['fop'].shift(1)
    f['op_rev'] = (f['fop'] - prev) / prev.abs()
    prev_eps = f.groupby(['Code', 'target_fy'])['feps'].shift(1)
    f['eps_rev'] = (f['feps'] - prev_eps) / prev_eps.abs()
    f = f.drop_duplicates(['Code', 'DiscDate'], keep='last')

    dates = C.index
    out = {}
    for col in ['feps', 'bps', 'op_growth']:
        w = f.pivot(index='DiscDate', columns='Code', values=col)
        w = w.reindex(dates.union(w.index)).ffill(limit=400).reindex(dates)
        out[col] = w.reindex(columns=C.columns)
    for col in ['op_rev', 'eps_rev']:
        w = f.pivot(index='DiscDate', columns='Code', values=col)
        w = w.reindex(dates.union(w.index)).ffill(limit=30).reindex(dates)   # 直近の修正だけ有効（約30営業日）
        out[col] = w.reindex(columns=C.columns)
    ev = f[f['is_earn']].assign(one=1.0).pivot(index='DiscDate', columns='Code', values='one')
    ev = ev.reindex(dates.union(ev.index)).reindex(columns=C.columns)
    # 決算発表からの営業日数（0=今日発表）
    cnt = pd.DataFrame(np.arange(len(ev))[:, None].repeat(ev.shape[1], 1), index=ev.index, columns=ev.columns, dtype=float)
    last = cnt.where(ev.notna()).ffill()
    days = (cnt - last).reindex(dates)
    # 休日に発表されたものは次の営業日を0日目にする誤差あり（許容）
    out['days_since_earn'] = days
    F = {}
    F['per'] = (C / out['feps']).where(out['feps'] > 0)
    F['pbr'] = (C / out['bps']).where(out['bps'] > 0)
    F['op_growth'] = out['op_growth'].clip(-1, 3)
    F['op_rev'] = out['op_rev'].clip(-1, 3)
    F['eps_rev'] = out['eps_rev'].clip(-1, 3)
    F['days_since_earn'] = out['days_since_earn'].clip(upper=90)
    return F


def margin_feats(P, mar):
    C = P['Close']
    g = mar[mar['Code'].isin(C.columns)].copy()
    g['avail'] = g['PubDate'].fillna(g['Date'] + pd.Timedelta(days=4))
    g = g.sort_values('avail').drop_duplicates(['Code', 'avail'], keep='last')
    dates = C.index
    res = {}
    for col in ['LongVol', 'ShrtVol']:
        w = g.pivot(index='avail', columns='Code', values=col)
        w = w.reindex(dates.union(w.index)).ffill(limit=15).reindex(dates).reindex(columns=C.columns)
        res[col] = w
    v20 = (P['Volume'] * P['raw_close'] / P['Close']).rolling(20, min_periods=10).mean()   # 調整前の株数ベース
    F = {}
    F['margin_ratio'] = (res['LongVol'] / res['ShrtVol'].replace(0, np.nan)).clip(upper=100)
    F['long_days'] = (res['LongVol'] / v20).clip(upper=100)     # 買い残が何日分の出来高か（重さ）
    F['short_days'] = (res['ShrtVol'] / v20).clip(upper=100)
    F['long_chg'] = (res['LongVol'] / res['LongVol'].shift(5) - 1).clip(-1, 5)
    return F


def targets(P):
    O, H, L, C = P['Open'], P['High'], P['Low'], P['Close']
    Y = {}
    O1 = O.shift(-1)
    Y['y_on'] = O1 / C - 1                        # 当日終値→翌日寄り
    Y['y_day'] = C.shift(-1) / O1 - 1              # 翌日 寄り成行買い→大引売り
    for h in (2, 3, 5, 10):
        Y[f'y_s{h}'] = C.shift(-h) / O1 - 1        # 翌日寄りで買い、h日目の大引で売り
    return Y


def build(start=None, markets=('0111', '0112'), with_targets=True):
    codes = data.universe_codes(markets)
    P = data.load_panels(start, codes)
    T, atr = technical(P)
    M = market(P, T)
    m = data.load_master().set_index('Code')
    feats = dict(T)
    try:
        feats.update(fundamentals(P, data.load_fin()))
    except Exception as e:
        print(f"⚠ 決算の特徴量を作れませんでした: {e}")
    try:
        feats.update(margin_feats(P, data.load_margin()))
    except Exception as e:
        print(f"⚠ 信用残の特徴量を作れませんでした: {e}")
    if with_targets:
        feats.update(targets(P))
    feats['close'] = P['Close']
    feats['raw_close'] = P['raw_close']
    feats['atr'] = atr
    # 翌日の値動き検証に使う生の値（指値・逆指値のシミュレーション用）
    if with_targets:
        for k in ('Open', 'High', 'Low', 'Close'):
            for h in range(1, 11):
                feats[f'n{h}_{k[0].lower()}'] = P[k].shift(-h) / P['Close'] - 1
    cols = [c for c in P['Close'].columns if c in set(codes)]
    long = pd.concat({k: v[cols].stack(future_stack=True) for k, v in feats.items()}, axis=1)
    long.index.names = ['date', 'code']
    long = long.reset_index()
    long = long.merge(M, left_on='date', right_index=True, how='left')
    long['rel_r20'] = long['r20'] - long['mkt_r20']
    long['sector'] = long['code'].map(m['S33Nm']).astype('category')
    long['market'] = long['code'].map(m['MktNm'])
    long['name'] = long['code'].map(m['CoName'])
    # 業種内の相対強さ
    long['sec_r20'] = long.groupby(['date', 'sector'], observed=True)['r20'].transform('median')
    long['rel_sec_r20'] = long['r20'] - long['sec_r20']
    long = long[long['close'].notna()]
    fl = long.select_dtypes('float64').columns
    long[fl] = long[fl].astype('float32')
    return long, P
