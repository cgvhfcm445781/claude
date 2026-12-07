"""
機械学習（LightGBM）で「翌日寄りで買って h 日後に売ったときの値上がりの大きさ」を銘柄間で順位付けする。

ウォークフォワード検証: 毎月、それより前のデータだけで学習し、その月を予測する（未来の情報は使わない）。
学習データと予測期間の間には、ターゲットの期間分（h日）の空白を入れる（情報の漏れを防ぐ）。
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest import tradable

EXCLUDE_PREFIX = ('y_',) + tuple(f'n{i}_' for i in range(1, 11))
EXCLUDE = {'date', 'code', 'close', 'raw_close', 'atr', 'name', 'market', 'value20', 'sec_r20'}
PARAMS = dict(objective='regression', learning_rate=0.03, num_leaves=31, min_child_samples=200,
              feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1, n_jobs=4)


def feature_cols(df):
    return [c for c in df.columns if c not in EXCLUDE and not c.startswith(EXCLUDE_PREFIX)]


def prep(df):
    df = df.copy()
    df['log_value20'] = np.log10(df['value20'].clip(lower=1))
    df['log_price'] = np.log10(df['raw_close'].clip(lower=1))
    return df


def make_label(df, target):
    y = df[target].clip(-0.3, 0.3)
    return y - df.groupby('date')[target].transform('median')   # その日の全体の動きを除いた「相対的な強さ」


def train(df, target, rounds=300, params=None):
    import lightgbm as lgb
    cols = feature_cols(df)
    d = df.dropna(subset=[target])
    ds = lgb.Dataset(d[cols], make_label(d, target), categorical_feature=['sector'], free_raw_data=False)
    model = lgb.train({**PARAMS, **(params or {})}, ds, num_boost_round=rounds)
    return model, cols


def walk_forward(df, target='y_s5', horizon=5, min_train_days=180, rounds=300, params=None, min_value=1e8,
                 train_window_days=None):
    df = prep(df[tradable(df, min_value)])
    dates = np.sort(df['date'].unique())
    months = pd.Series(pd.to_datetime(dates)).dt.to_period('M').unique()
    preds = []
    for mth in months:
        test_mask = df['date'].dt.to_period('M') == mth
        test_dates = np.sort(df.loc[test_mask, 'date'].unique())
        if len(test_dates) == 0:
            continue
        first = test_dates[0]
        past = dates[dates < first]
        if len(past) < min_train_days + horizon:
            continue
        cutoff = past[-(horizon + 1)]
        tr = df[df['date'] <= cutoff]
        if train_window_days:
            tr = tr[tr['date'] > past[-(horizon + 1 + train_window_days)]] if len(past) > horizon + 1 + train_window_days else tr
        model, cols = train(tr, target, rounds, params)
        te = df[test_mask]
        preds.append(pd.Series(model.predict(te[cols]), index=te.index))
        print(f"  {mth}: 学習 {tr['date'].nunique()} 日 → 予測 {len(test_dates)} 日")
    return pd.concat(preds).rename('pred'), df


def importance(model, cols, top=30):
    imp = pd.Series(model.feature_importance('gain'), index=cols).sort_values(ascending=False)
    return (imp / imp.sum() * 100).head(top)
