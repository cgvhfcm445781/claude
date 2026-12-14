"""
研究用: すべてのルール戦略 × 出口のバックテストと、採用中の戦略の詳しい成績を reports/ に書き出す。
  python swing/research.py              … ルール戦略のみ（数分）
  python swing/research.py --ml         … 機械学習のウォークフォワードも実行（+5〜10分）
  python swing/research.py --backfill N … 先に J-Quants から過去の株価を N 日分追加取得（5年分まで）
"""
import argparse
import json
import os
import sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data
import features
import backtest as bt

REP = os.path.join(HERE, 'reports')


def live_summary():
    p = os.path.join(HERE, 'data', 'results.csv')
    if not os.path.exists(p):
        return "実運用の結果はまだありません。"
    r = pd.read_csv(p, parse_dates=['date'])
    g = r.groupby('strategy')['ret'].agg(['count', 'mean', lambda x: (x > 0).mean()])
    g.columns = ['件数', '平均', '勝率']
    try:
        return g.to_markdown()
    except ImportError:   # tabulate が無い環境でも止まらないように
        return g.to_string()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ml', action='store_true')
    ap.add_argument('--backfill', type=int, default=0)
    ap.add_argument('--features', default=None, help='保存済みの特徴量 parquet（省略時は作り直す）')
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, 'config.json'), encoding='utf-8'))
    if a.backfill:
        cli = data.jq_client()
        if cli is not None:
            data.backfill_prices(cli, years=5, max_days=a.backfill)
    if a.features and os.path.exists(a.features):
        df = pd.read_parquet(a.features)
    else:
        df, _ = features.build(markets=tuple(cfg['markets']))
    os.makedirs(REP, exist_ok=True)
    res = bt.run_rules(df, min_value=cfg['min_value'])
    res.to_csv(os.path.join(REP, 'rule_backtest.csv'), index=False)

    # 採用中の戦略: 月別成績
    st = cfg['strategy']
    base = df[bt.tradable(df, cfg['min_value'], cfg['min_price'], cfg.get('max_price'))]
    lines = [f"# スイング戦略 バックテスト要約（{pd.Timestamp.now(tz='Asia/Tokyo'):%Y-%m-%d %H:%M} JST）", '',
             f"データ期間: {df['date'].min():%Y-%m-%d} 〜 {df['date'].max():%Y-%m-%d}（{df['date'].nunique()} 営業日）", '',
             f"## 採用中: {cfg['version']} / {st.get('label', st)}"]
    if st['type'] == 'rule':
        c, s = bt.STRATEGIES[st['name']](base)
        idx = bt.pick(base, c, s, cfg['top_n'])
        r = bt.exit_returns(base.loc[idx], **bt.EXITS[st['exit']])
        m = bt.summarize(r, base.loc[idx, 'date'], bt.HOLD_DAYS[st['exit']])
        lines.append(' / '.join(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}" for k, v in m.items()))
        t = pd.DataFrame({'r': r, 'm': base.loc[idx, 'date'].dt.to_period('M')}).dropna()
        mon = t.groupby('m')['r'].agg(['count', 'mean'])
        yr = t.assign(y=t['m'].dt.year).groupby('y')['r'].agg(['count', 'mean'])
        lines += ['', '| 年 | 件数 | 平均% |', '|---|---|---|']
        lines += [f"| {k} | {int(v['count'])} | {v['mean'] * 100:+.2f} |" for k, v in yr.iterrows()]
        lines += ['', '| 月 | 件数 | 平均% |', '|---|---|---|']
        lines += [f"| {k} | {int(v['count'])} | {v['mean'] * 100:+.2f} |" for k, v in mon.iterrows()]
    lines += ['', '## ルール戦略ランキング（Sharpe上位25、取引100件以上）', '',
              res[res['trades'] >= 100].sort_values('sharpe', ascending=False).head(25).round(3).to_string(index=False)]
    if a.ml:
        import ml
        target, h = 'y_s5', 5
        pred, d = ml.walk_forward(df, target, h, min_value=cfg['min_value'])
        d = d.loc[pred.index].assign(pred=pred)
        out = []
        for e in ('h5', 'h5_sl_atr3', 'h5_lim1_sl_atr2'):
            rr = bt.exit_returns(d, **bt.EXITS[e])
            for nm, cond in (('ml_all', pd.Series(True, index=d.index)), ('ml_lowvol', d['atr_pct'] < 0.03)):
                idx = bt.pick(d, cond, d['pred'], cfg['top_n'])
                out.append({'model': nm, 'exit': e, **bt.summarize(rr.loc[idx], d.loc[idx, 'date'], bt.HOLD_DAYS[e])})
        lines += ['', '## 機械学習（ウォークフォワード、毎月再学習）', '', pd.DataFrame(out).round(3).to_string(index=False)]
    lines += ['', '## 実運用（推奨の実際の結果）', '', live_summary()]
    open(os.path.join(REP, 'summary.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
