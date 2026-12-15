"""
毎日の銘柄選定と通知（GitHub Actions の swing_daily.yml から、平日の夕方に実行）

1. J-Quants から足りない日の株価・決算・信用残を取得（取れなければ保存済みデータで計算）
2. 特徴量を作り、config.json の戦略でスコアを付けて上位5銘柄を選ぶ
3. 注文の目安（寄り成行で買い・逆指値・売る日）を Discord に通知
4. picks_log.csv に記録し、過去の推奨の実際の結果を results.csv に記録（Claude の改善分析に使う）
"""
import json
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data
import features
import backtest as bt
import notify

CONFIG = os.path.join(HERE, 'config.json')
LOG = os.path.join(HERE, 'data', 'picks_log.csv')
RESULTS = os.path.join(HERE, 'data', 'results.csv')
CAL = os.path.join(HERE, 'data', 'calendar.json')


def load_config():
    return json.load(open(CONFIG, encoding='utf-8'))


# ---------------- 営業日 ----------------
def trading_days(cli=None):
    if cli is not None:
        try:
            t = data.today_jst()
            cal = cli.get_mkt_calendar(from_yyyymmdd=(t - pd.Timedelta(days=30)).strftime('%Y%m%d'),
                                       to_yyyymmdd=(t + pd.Timedelta(days=60)).strftime('%Y%m%d'))
            col = 'HolDiv' if 'HolDiv' in cal else [c for c in cal.columns if 'Div' in c][0]
            dcol = 'Date' if 'Date' in cal else cal.columns[0]
            days = sorted(pd.to_datetime(cal.loc[cal[col].astype(str).isin(['1', '2']), dcol]).dt.strftime('%Y-%m-%d'))
            json.dump(days, open(CAL, 'w'))
        except Exception as e:
            print(f"⚠ 取引カレンダーを取得できませんでした: {str(e)[:150]}")
    if os.path.exists(CAL):
        return pd.to_datetime(json.load(open(CAL)))
    return pd.bdate_range(data.today_jst() - pd.Timedelta(days=30), periods=80)


def nth_trading_day_after(d, n, days):
    fut = [x for x in days if x > d]
    if len(fut) >= n:
        return fut[n - 1]
    return pd.bdate_range(d, periods=n + 1)[-1]


def tick_round(p, up=False):
    t = 1 if p <= 3000 else 5 if p <= 5000 else 10 if p <= 30000 else 50 if p <= 50000 else 100
    return float((np.ceil if up else np.floor)(p / t) * t)


# ---------------- 戦略でスコアを付ける ----------------
def score_today(df, cfg):
    st = cfg['strategy']
    latest = df['date'].max()
    if st['type'] == 'rule':
        today = df[df['date'] == latest]
        today = today[bt.tradable(today.assign(n1_o=0.0), cfg['min_value'], cfg['min_price'], cfg.get('max_price'))]
        cond, score = bt.STRATEGIES[st['name']](today)
        # 先にスコアを付けてから絞り込む（候補が0件のときに空の表へ代入すると行がずれるため）
        today = today.assign(score=score)
        return today[cond.fillna(False)].sort_values('score', ascending=False), latest
    # 機械学習: 保存済みの全期間で学習し、今日の銘柄を予測
    import ml
    hist = ml.prep(df[bt.tradable(df.assign(n1_o=df['n1_o'].fillna(0.0)), cfg['min_value'], cfg['min_price'])])
    train = hist[hist[st['target']].notna()]
    if st.get('train_window_days'):
        ds = np.sort(train['date'].unique())
        train = train[train['date'] >= ds[max(0, len(ds) - st['train_window_days'])]]
    model, cols = ml.train(train, st['target'], st.get('rounds', 300), st.get('params'))
    today = hist[hist['date'] == latest].copy()
    if cfg.get('max_price'):
        today = today[today['raw_close'] <= cfg['max_price']]
    today['score'] = model.predict(today[cols])
    imp = ml.importance(model, cols, 15)
    imp.to_csv(os.path.join(HERE, 'reports', 'feature_importance_latest.csv'))
    if st.get('filter'):
        today = today[today.eval(st['filter'])]
    return today.sort_values('score', ascending=False), latest


def regime_ok(df, cfg):
    rule = cfg.get('regime_filter')
    if not rule:
        return True, ''
    m = df[df['date'] == df['date'].max()].iloc[0]
    ok = bool(pd.eval(rule, local_dict={k: m[k] for k in ['mkt_r1', 'mkt_r5', 'mkt_r20', 'mkt_dma25', 'breadth25', 'mkt_vola20']}))
    return ok, rule


# ---------------- 過去の推奨の結果 ----------------
def evaluate_past(P, cfg):
    if not os.path.exists(LOG):
        return pd.DataFrame()
    log = pd.read_csv(LOG, dtype={'code': str}, parse_dates=['date'])
    C = P['Close']
    dates = C.index
    rows = []
    for _, r in log.iterrows():
        if r['code'] not in C.columns or r['date'] not in dates:
            continue
        i = dates.get_loc(r['date'])
        ex = json.loads(r['exit_rule'])
        h = ex.get('h', 1)
        if i + h >= len(dates):
            continue   # まだ結果が出ていない
        c0 = C[r['code']].iloc[i]
        rec = {'atr_pct': r['atr_pct']}
        for j in range(1, 11):
            k = min(i + j, len(dates) - 1)
            for f, col in (('o', 'Open'), ('h', 'High'), ('l', 'Low'), ('c', 'Close')):
                rec[f'n{j}_{f}'] = P[col][r['code']].iloc[k] / c0 - 1 if i + j < len(dates) else np.nan
        one = pd.DataFrame([rec])
        ret = bt.exit_returns(one, **ex).iloc[0]
        mfe = max(rec[f'n{j}_h'] for j in range(1, h + 1)) - rec['n1_o']
        mae = min(rec[f'n{j}_l'] for j in range(1, h + 1)) - rec['n1_o']
        rows.append({**r.to_dict(), 'ret': ret, 'max_up': mfe, 'max_down': mae,
                     'mkt_ret': (P['Close'][data.MARKET_INDEX_CODE].iloc[i + h] / P['Open'][data.MARKET_INDEX_CODE].iloc[i + 1] - 1)
                     if data.MARKET_INDEX_CODE in C else np.nan})
    res = pd.DataFrame(rows)
    if len(res):
        res.to_csv(RESULTS, index=False)
    return res


def perf_text(res):
    if res is None or not len(res):
        return "（まだ結果の出た推奨はありません）"
    res = res.sort_values('date')
    lines = []
    for label, sub in (('直近20件', res.tail(20)), ('全期間', res)):
        lines.append(f"{label}: {len(sub)}件 平均 {sub['ret'].mean() * 100:+.2f}% / 勝率 {(sub['ret'] > 0).mean() * 100:.0f}%"
                     f" / 同期間のTOPIX {sub['mkt_ret'].mean() * 100:+.2f}%")
    last = res[res['date'] == res['date'].max()]
    lines.append(f"直近確定分（{last['date'].iloc[0]:%m/%d} 推奨）: " +
                 ", ".join(f"{n}{x * 100:+.1f}%" for n, x in zip(last['name'].str[:6], last['ret'])))
    return '\n'.join(lines)


def latest_journal():
    p = os.path.join(HERE, 'JOURNAL.md')
    if not os.path.exists(p):
        return ''
    for ln in open(p, encoding='utf-8'):
        if ln.startswith('## '):
            return ln[3:].strip()
    return ''


def main():
    cfg = load_config()
    cli = data.jq_client()
    if cli is not None:
        try:
            data.update_prices(cli)
            data.update_fin(cli)
            data.update_margin(cli)
            if cfg.get('backfill_days_per_run'):
                data.backfill_prices(cli, years=cfg.get('backfill_years', 5), max_days=cfg['backfill_days_per_run'])
        except Exception as e:
            print(f"⚠ J-Quantsの取得でエラー: {e}")
    data.cleanup_yf()
    data.yf_fallback(data.universe_codes(tuple(cfg['markets'])), data._have_price_dates())
    days = trading_days(cli)
    start = data.today_jst() - pd.DateOffset(years=cfg.get('history_years', 5))
    df, P = features.build(start=start, markets=tuple(cfg['markets']))
    latest = df['date'].max()
    stale = (data.today_jst() - latest).days
    res = evaluate_past(P, cfg)

    # 同じ日の推奨はすでに通知済みなら何もしない（GitHub の定時実行が遅れることがあるので、1日に何回か起動している）
    notified_p = os.path.join(HERE, 'data', 'notified.json')
    notified = set(json.load(open(notified_p))) if os.path.exists(notified_p) else set()
    if latest.strftime('%Y-%m-%d') in notified and not os.environ.get('SWING_FORCE'):
        print(f"{latest:%Y-%m-%d} の推奨は通知済みのため終了します（再通知は SWING_FORCE=1）")
        return

    ok, rule = regime_ok(df, cfg)
    ranked, latest = score_today(df, cfg)
    top = ranked.head(cfg['top_n']).copy()
    ex = bt.EXITS[cfg['strategy']['exit']]
    h = ex.get('h', 1)
    entry_day = nth_trading_day_after(latest, 1, days)
    exit_day = nth_trading_day_after(latest, h, days)

    lines = [f"📈 **スイング推奨 {latest:%Y-%m-%d} 大引け時点**（買い: {entry_day:%m/%d} 寄り成行）"]
    now = pd.Timestamp.now(tz='Asia/Tokyo').tz_localize(None)
    past_days = [d for d in days if d <= now.normalize() - (pd.Timedelta(0) if now.hour >= 17 else pd.Timedelta(days=1))]
    expected = max(past_days) if len(past_days) else latest
    if latest < expected:
        lines.append(f"⚠ {expected:%m/%d} の株価がまだ取得できていないため、{latest:%m/%d} 時点の推奨です（少し時間をおいて再実行してください）")
    if not ok:
        lines.append(f"⛔ 地合いフィルター（{rule}）に該当しないため、今日は**見送り推奨**です。参考として上位を表示します。")
    if len(top) == 0:
        lines.append("今日は条件に合う銘柄がありません（見送り）。")
    elif len(top) < cfg['top_n']:
        lines.append(f"条件に合う銘柄は {len(top)} 銘柄だけです（無理に5銘柄にしません）。")
    prev_log = pd.read_csv(LOG, dtype={'code': str}, parse_dates=['date']) if os.path.exists(LOG) else pd.DataFrame(
        columns=['date', 'code', 'exit_day'])
    stop_txt = ex.get('stop')
    for i, (_, r) in enumerate(top.iterrows(), 1):
        c = float(r['raw_close'])
        s = f"{i}. **{r['code'][:4]} {r['name']}**（{r['market']}・{r['sector']}）終値 {c:,.0f}円"
        if stop_txt:
            lvl = bt._lvl(pd.DataFrame([r]), stop_txt)
            lvl = float(lvl.iloc[0]) if hasattr(lvl, 'iloc') else float(lvl)
            s += (f"\n　逆指値(売) 約定値−{c * lvl:,.0f}円（終値で買えた場合 {tick_round(c * (1 - lvl)):,.0f}円・"
                  f"-{lvl * 100:.1f}%）を {entry_day:%m/%d} の夜に設定")
        if ex.get('tp'):
            lvl = bt._lvl(pd.DataFrame([r]), ex['tp'])
            lvl = float(lvl.iloc[0]) if hasattr(lvl, 'iloc') else float(lvl)
            s += f" / 利確指値 +{lvl * 100:.1f}%"
        s += f"\n　売り: {exit_day:%m/%d} 大引売り（{h}営業日目）"
        held = prev_log[(prev_log['code'] == r['code']) & (pd.to_datetime(prev_log['exit_day'], format='mixed') >= entry_day)
                        & (prev_log['date'] < latest)] if len(prev_log) else prev_log
        if len(held):
            h0 = held.iloc[-1]
            s += (f"\n　🔁 {pd.Timestamp(h0['date']):%m/%d}の推奨と同じ銘柄（売る日 {pd.Timestamp(h0['exit_day']):%m/%d}）。"
                  f"保有中なら買い増しせず、そのまま持つ")
        if r.get('days_since_earn', 99) <= 1:
            s += " ・決算発表直後"
        lines.append(s)
    lines.append(f"\n戦略: {cfg['strategy'].get('label', cfg['strategy'])}（{cfg.get('version', '')}）")
    lines.append("📊 これまでの成績\n" + perf_text(res))
    memo = latest_journal()
    if memo:
        lines.append(f"🧠 Claudeの最新の改善メモ: {memo}")
    notify.send('\n'.join(lines))
    notified.add(latest.strftime('%Y-%m-%d'))
    json.dump(sorted(notified), open(notified_p, 'w'))

    # 記録（同じ日に再実行したら上書き）
    top_rec = pd.DataFrame({
        'date': latest, 'rank': range(1, len(top) + 1), 'code': top['code'].values, 'name': top['name'].values,
        'score': top['score'].values, 'close': top['raw_close'].values, 'atr_pct': top['atr_pct'].values,
        'regime_ok': ok, 'strategy': cfg.get('version', ''), 'exit_rule': json.dumps(ex),
        'entry_day': entry_day, 'exit_day': exit_day,
    })
    if os.path.exists(LOG):
        old = pd.read_csv(LOG, dtype={'code': str}, parse_dates=['date'])
        top_rec = pd.concat([old[old['date'] != latest], top_rec], ignore_index=True)
    top_rec.to_csv(LOG, index=False)
    # その日の全候補の上位30も保存（分析用）
    keep = ['date', 'code', 'name', 'score', 'raw_close', 'r1', 'r5', 'r20', 'rsi2', 'dma25', 'vol_ratio', 'ssl_sweep',
            'fvg_bull_retest', 'per', 'days_since_earn']
    ranked.head(30)[[k for k in keep if k in ranked]].to_csv(os.path.join(HERE, 'reports', 'candidates_latest.csv'), index=False)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        # 計算が止まったことが分かるように、エラーの要点を Discord にも送る（GitHub Actions は失敗扱いのまま）
        try:
            notify.send(f"⚠ スイング推奨の計算でエラーが起きました（今日の推奨は出ていません）\n{type(e).__name__}: {str(e)[:300]}")
        except BaseException:
            pass
        raise
