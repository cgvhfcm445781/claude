"""
バックテスト: ルール型の戦略を、いくつもの売買方法（出口）で検証する。

前提（実際の売買手順に合わせる）
- シグナルはその日の大引け後に計算し、翌営業日の朝（7時前）までに注文を出す
- エントリー: 翌日の寄り成行（または指値）
- 出口: 当日大引売り（デイトレ）／h日目の大引売り／逆指値（2日目以降）／利確の指値（2日目以降）
  ※同じ日に逆指値と利確の両方に届いた場合は、逆指値（損失側）が先に約定したと見なす（保守的）
- 毎日スコア上位 N 銘柄を同じ金額ずつ買う
- コスト: 往復 COST（スリッページ等。手数料0円のネット証券を想定）
"""
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

COST = 0.001
TOP_N = 5


def tradable(df, min_value=3e8, min_price=300, max_price=None):
    m = (df['value20'] >= min_value) & (df['raw_close'] >= min_price) & df['n1_o'].notna()
    if max_price:
        m &= df['raw_close'] <= max_price
    # 翌日がストップ高・ストップ安付近で寄り付く（買えない／売れない）可能性が高い銘柄は除く
    return m


# ---------------- 出口（1トレードの損益） ----------------
def exit_returns(df, mode, h=1, stop=None, tp=None, limit=None):
    """
    mode: 'day'   … 翌日寄りで買い、当日大引で売る
          'hold'  … 翌日寄りで買い、h日目の大引で売る（2日目以降、stop/tp で途中決済）
    stop/tp: 買値からの比率（例 stop=0.05 → -5%で逆指値）。'atr1.5' のように書けば ATR の倍数
    limit: 前日終値からの下落率で指値買い（例 0.02 → 前日終値の-2%）。約定しなければ取引なし(NaN)
    戻り値: 1トレードの損益率（コスト控除後）。取引なしは NaN
    """
    o1 = 1 + df['n1_o']
    if limit is not None:
        lim = 1 - _lvl(df, limit)
        filled = (1 + df['n1_l']) <= lim
        entry = np.where(o1 <= lim, o1, lim)
        entry = pd.Series(entry, index=df.index).where(filled)
    else:
        entry = o1
    if mode == 'day':
        return (1 + df['n1_c']) / entry - 1 - COST
    ret = pd.Series(np.nan, index=df.index)
    open_ = entry.notna().copy()
    st = entry * (1 - _lvl(df, stop)) if stop is not None else None
    tg = entry * (1 + _lvl(df, tp)) if tp is not None else None
    for j in range(2, h + 1):
        o, hi, lo = 1 + df[f'n{j}_o'], 1 + df[f'n{j}_h'], 1 + df[f'n{j}_l']
        if st is not None:
            hit = open_ & (lo <= st)
            px = np.minimum(o, st)
            ret[hit] = (px / entry - 1)[hit]
            open_ &= ~hit
        if tg is not None:
            hit = open_ & (hi >= tg)
            px = np.maximum(o, tg)
            ret[hit] = (px / entry - 1)[hit]
            open_ &= ~hit
    final = (1 + df[f'n{h}_c']) / entry - 1
    ret[open_] = final[open_]
    return ret - COST


def _lvl(df, x):
    if isinstance(x, str) and x.startswith('atr'):
        return float(x[3:]) * df['atr_pct']
    return x


EXITS = {
    'day': dict(mode='day'),
    'day_lim1': dict(mode='day', limit=0.01),
    'day_limatr0.5': dict(mode='day', limit='atr0.5'),
    'h2': dict(mode='hold', h=2),
    'h3': dict(mode='hold', h=3),
    'h5': dict(mode='hold', h=5),
    'h3_sl_atr1.5': dict(mode='hold', h=3, stop='atr1.5'),
    'h5_sl_atr2': dict(mode='hold', h=5, stop='atr2'),
    'h5_sl_atr3': dict(mode='hold', h=5, stop='atr3'),
    'h5_sl_atr2_tp_atr3': dict(mode='hold', h=5, stop='atr2', tp='atr3'),
    'h5_sl5_tp10': dict(mode='hold', h=5, stop=0.05, tp=0.10),
    'h7_sl_atr3': dict(mode='hold', h=7, stop='atr3'),
    'h10': dict(mode='hold', h=10),
    'h10_sl_atr3': dict(mode='hold', h=10, stop='atr3'),
    'h5_lim1_sl_atr2': dict(mode='hold', h=5, stop='atr2', limit=0.01),
}
HOLD_DAYS = {k: (v.get('h', 1)) for k, v in EXITS.items()}


# ---------------- ルール型の戦略（条件 → スコアが高い順に TOP_N） ----------------
def S(cond, score):
    return (cond, score)


STRATEGIES = {
    # --- 逆張り（短期の売られすぎ）---
    'rsi2_oversold_uptrend': lambda d: S((d.rsi2 < 10) & (d.dma200 > 0), -d.rsi2),
    'rsi2_oversold_any': lambda d: S(d.rsi2 < 5, -d.r3),
    'bb_lower_uptrend': lambda d: S((d.bb_z < -2) & (d.dma75 > 0), -d.bb_z),
    'down_streak4': lambda d: S(d.down_streak >= 4, -d.r5),
    'big_drop_r1': lambda d: S(d.r1 < -0.07, -d.r1),
    'mkt_panic_buy_losers': lambda d: S((d.mkt_r5 < -0.04) & (d.dma200 > -0.1), -d.r5),
    # --- 順張り（ブレイク・勢い）---
    'breakout20_vol': lambda d: S((d.hi20 > 0) & (d.vol_ratio > 2), d.vol_ratio),
    'high250_breakout': lambda d: S((d.hi250 >= -0.001) & (d.vol_ratio > 1.5), d.r20),
    'momentum_r60': lambda d: S(d.dma25 > 0, d.r60),
    'strong_close_vol': lambda d: S((d.clv > 0.9) & (d.vol_ratio > 2) & (d.r1 > 0.03), d.r1),
    'nr7_uptrend': lambda d: S((d.nr7 > 0) & (d.dma25 > 0) & (d.ma25_slope > 0), d.r20),
    'pullback_ma25_uptrend': lambda d: S((d.dma75 > 0.03) & (d.dma25.abs() < 0.01) & (d.ma25_slope > 0), d.r60),
    'rel_sector_strength': lambda d: S(d.dma25 > 0, d.rel_sec_r20),
    # --- ICT ---
    'ict_ssl_sweep': lambda d: S(d.ssl_sweep > 0, d.clv),
    'ict_ssl_sweep_uptrend': lambda d: S((d.ssl_sweep > 0) & (d.dma200 > 0), d.clv),
    # v2 採用（2026-12-07, 5年データで再検証）: 割安(PER12倍未満) × 流動性スイープ × 200日線より上
    'v2_value_sweep': lambda d: S((d.per > 0) & (d.per < 12) & (d.ssl_sweep > 0) & (d.dma200 > 0), d.clv),
    'v2_value15_sweep': lambda d: S((d.per > 0) & (d.per < 15) & (d.ssl_sweep > 0) & (d.dma200 > 0), d.clv),
    'value_sweep_light_margin': lambda d: S((d.per > 0) & (d.per < 12) & (d.ssl_sweep > 0) & (d.dma200 > 0)
                                            & (d.long_days < 5), d.clv),
    # 旧 v1 候補: 流動性スイープを最優先、なければ短期の売られすぎ（いずれも200日線より上）
    'v1_sweep_then_oversold': lambda d: S(((d.ssl_sweep > 0) | (d.rsi2 < 10) | (d.bb_z < -2)) & (d.dma200 > 0),
                                          d.ssl_sweep * 10 + d.clv),
    'ict_fvg_retest': lambda d: S((d.fvg_bull_retest > 0) & (d.dma25 > 0), d.clv),
    'ict_fvg_new_big': lambda d: S(d.fvg_bull_new > 1, d.fvg_bull_new),
    'ict_mss_bull': lambda d: S(d.mss_bull > 0, d.vol_ratio),
    'ict_mss_discount': lambda d: S((d.mss_bull > 0) & (d.pd_zone < 0.5), d.vol_ratio),
    'ict_bsl_sweep_fade_SHORTONLY': lambda d: S(d.bsl_sweep > 0, -d.clv),
    # --- ファンダメンタル・イベント ---
    'pead_gapup': lambda d: S((d.days_since_earn == 0) & (d.op_growth > 0.1), d.r1),
    'earn_day_strong': lambda d: S((d.days_since_earn <= 1) & (d.r1 > 0.03) & (d.vol_ratio > 2), d.r1),
    'op_upward_revision': lambda d: S((d.op_rev > 0.05) & (d.days_since_earn <= 3), d.op_rev),
    'value_low_per_uptrend': lambda d: S((d.per < 12) & (d.per > 0) & (d.dma25 > 0), -d.per),
    'short_squeeze': lambda d: S((d.short_days > 1) & (d.hi20 > 0), d.short_days),
    'light_margin_breakout': lambda d: S((d.long_days < 2) & (d.hi20 > 0) & (d.vol_ratio > 1.5), d.vol_ratio),
}


def pick(df, cond, score, n=TOP_N):
    x = df.loc[cond.fillna(False), ['date']].assign(score=score[cond.fillna(False)])
    x = x.dropna(subset=['score'])
    x['rk'] = x.groupby('date')['score'].rank(ascending=False, method='first')
    return x[x['rk'] <= n].index


def summarize(rets, dates, hold):
    t = pd.DataFrame({'r': rets, 'date': dates}).dropna()
    if len(t) == 0:
        return {}
    daily = t.groupby('date')['r'].mean()
    mid = daily.index[0] + (daily.index[-1] - daily.index[0]) / 2
    gw = t.loc[t.r > 0, 'r'].sum()
    gl = -t.loc[t.r < 0, 'r'].sum()
    # 資金を hold 本に分けて毎日1本ずつ使うと考えた、資金全体の1日あたり損益
    eq = (daily.reindex(pd.bdate_range(daily.index[0], daily.index[-1])).fillna(0) / hold)
    curve = (1 + eq).cumprod()
    return {
        'trades': len(t), 'days': len(daily), 'avg%': t.r.mean() * 100, 'win%': (t.r > 0).mean() * 100,
        'PF': gw / gl if gl > 0 else np.nan,
        'avg_1st%': daily[daily.index < mid].mean() * 100, 'avg_2nd%': daily[daily.index >= mid].mean() * 100,
        'ann%': (curve.iloc[-1] ** (250 / len(curve)) - 1) * 100,
        'maxDD%': ((curve / curve.cummax()) - 1).min() * 100,
        'sharpe': eq.mean() / eq.std() * np.sqrt(250) if eq.std() > 0 else np.nan,
    }


def run_rules(df, exits=None, strategies=None, min_value=3e8):
    exits = exits or list(EXITS)
    strategies = strategies or list(STRATEGIES)
    base = df[tradable(df, min_value)].copy()
    R = {e: exit_returns(base, **EXITS[e]) for e in exits}
    rows = []
    for s in strategies:
        cond, score = STRATEGIES[s](base)
        idx = pick(base, cond, score)
        for e in exits:
            m = summarize(R[e].loc[idx], base.loc[idx, 'date'], HOLD_DAYS[e])
            if m:
                rows.append({'strategy': s, 'exit': e, **m})
    # 基準: 条件なしでランダムに買った場合（全銘柄平均）
    for e in exits:
        m = summarize(R[e], base['date'], HOLD_DAYS[e])
        m['trades'] = m['trades'] / base.groupby('date').size().mean() * TOP_N
        rows.append({'strategy': '_benchmark_all', 'exit': e, **m})
    return pd.DataFrame(rows)


def yearly(df, strategy, exit_name, min_value=3e8, n=TOP_N):
    base = df[tradable(df, min_value)]
    cond, score = STRATEGIES[strategy](base)
    idx = pick(base, cond, score, n)
    r = exit_returns(base.loc[idx], **EXITS[exit_name])
    return r.groupby(base.loc[idx, 'date'].dt.year).agg(['count', 'mean'])



if __name__ == '__main__':
    import features
    path = sys.argv[1] if len(sys.argv) > 1 else None
    df = pd.read_parquet(path) if path else features.build()[0]
    res = run_rules(df)
    os.makedirs(os.path.join(os.path.dirname(__file__), 'reports'), exist_ok=True)
    res.to_csv(os.path.join(os.path.dirname(__file__), 'reports', 'rule_backtest.csv'), index=False)
    pd.set_option('display.width', 250)
    print(res.sort_values('sharpe', ascending=False).round(3).head(60).to_string(index=False))
