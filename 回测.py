# -*- coding: utf-8 -*-
"""
换手率稳定性因子 —— 修正 20 日换手率因子(Turn20)的回测脚本

题目背景：
    Turn20(20日平均换手率)在 A 股有效，但最高换手分组内未来收益方差极大
    (暴涨/暴跌混杂)，对这部分股票区分能力不足。
    本脚本从"日频换手率稳定性"角度构造修正因子：
        CV20 = std20(turn) / mean20(turn)        # 换手率变异系数(相对波动)
    并系统对比新旧因子，复现"最高换手组内方差大"的现象、验证 CV 的区分能力。

数据：脚本同目录下的 不复权日线_每日更新/YYYY-MM/daily_YYYY-MM-DD.csv
      字段含 换手率(%)、涨跌幅(%)。
区间：2018-01 ~ 2026-06
无交易成本(题目说明)；回测框架自写。

依赖：pip install pandas numpy scipy matplotlib
运行：python 回测.py
"""
import os
import glob
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings('ignore')
plt.rcParams.update({
    'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'],
    'axes.unicode_minus': False, 'figure.dpi': 120,
    'axes.grid': True, 'grid.alpha': 0.3, 'grid.linestyle': '--',
})
PALETTE = dict(long='#E74C3C', short='#3498DB', excess='#9B59B6',
               bm='#2ECC71', neutral='#95A5A6', ls='#E74C3C', cv='#F39C12')

# ── 全局参数 ──────────────────────────────────────────────────────────────
_SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
DAILY_DIR      = os.path.join(_SCRIPT_DIR, '不复权日线_每日更新')   # 数据放脚本同目录下
OUT_DIR        = _SCRIPT_DIR                                        # 图表/csv 输出到同目录
START_YM       = '2018-01'
END_YM         = '2026-06'
WIN            = 20
N_GROUP        = 10
HOLD_PERIOD    = 20
EPS            = 1e-12
MIN_PRICE_DAYS = 60


# ── 1. 数据加载 ───────────────────────────────────────────────────────────
def load_daily_turnover(start_ym: str, end_ym: str) -> pd.DataFrame:
    """
    从本地 不复权日线_每日更新 加载日频换手率与涨跌幅。

    Returns: DataFrame[date(Timestamp), stock(str), turnover(float%), ret(float小数)]
      stock 格式：'600000.SH' / '000001.SZ'
    """
    start_m = pd.to_datetime(start_ym + '-01')
    end_m   = pd.to_datetime(end_ym   + '-01')
    frames  = []
    for ym_dir in sorted(os.listdir(DAILY_DIR)):
        ym_path = os.path.join(DAILY_DIR, ym_dir)
        if not os.path.isdir(ym_path):
            continue
        try:
            ym = pd.to_datetime(ym_dir + '-01')
        except Exception:
            continue
        if ym < start_m or ym > end_m:
            continue
        for csv_file in sorted(glob.glob(os.path.join(ym_path, 'daily_*.csv'))):
            try:
                df = pd.read_csv(csv_file, encoding='utf-8-sig',
                                 usecols=['日期', '股票代码', '涨跌幅', '换手率'])
            except Exception:
                continue
            df.columns = ['date', 'code', 'ret', 'turnover']
            df['turnover'] = pd.to_numeric(df['turnover'], errors='coerce')
            df['ret']      = pd.to_numeric(df['ret'],      errors='coerce') / 100.0
            df['ret']      = df['ret'].clip(-0.21, 0.21)
            df['code']     = df['code'].astype(str).str.strip()
            df = df[df['code'].str.match(r'^\d+$')]
            df = df[df['turnover'] > 0].dropna(subset=['turnover', 'ret'])
            if df.empty:
                continue
            df['code']  = df['code'].astype(int).astype(str).str.zfill(6)
            df['stock'] = np.where(df['code'].str[0].isin(['6', '9']),
                                   df['code'] + '.SH', df['code'] + '.SZ')
            df['date']  = pd.to_datetime(df['date'])
            frames.append(df[['date', 'stock', 'turnover', 'ret']])
    if not frames:
        raise RuntimeError(f'未在 {DAILY_DIR} 找到 {start_ym}~{end_ym} 的数据，'
                           f'请确认 不复权日线_每日更新 文件夹已放在脚本同目录下')
    return (pd.concat(frames, ignore_index=True)
              .sort_values(['stock', 'date'])
              .reset_index(drop=True))


# ── 2. 因子构造 ───────────────────────────────────────────────────────────
def build_factors(daily: pd.DataFrame, win: int = WIN) -> pd.DataFrame:
    g = daily.groupby('stock')['turnover']
    daily['turn20'] = g.transform(lambda x: x.rolling(win, min_periods=win).mean())
    daily['std20']  = g.transform(lambda x: x.rolling(win, min_periods=win).std())
    daily['cv20']   = daily['std20'] / (daily['turn20'] + EPS)
    daily['n_obs']  = daily.groupby('stock').cumcount() + 1
    daily = daily[daily['n_obs'] >= max(win, MIN_PRICE_DAYS)]
    return daily.dropna(subset=['turn20', 'cv20']).reset_index(drop=True)


def mad_zscore(s: pd.Series) -> pd.Series:
    m   = s.median()
    mad = (s - m).abs().median()
    s2  = s.clip(m - 3 * mad, m + 3 * mad)
    mu, sigma = s2.mean(), s2.std()
    return (s2 - mu) / (sigma + EPS) if sigma > EPS else s2 * 0.0


# ── 3. 回测引擎(自写) ──────────────────────────────────────────────────────
def compute_ic(fac_wide, ret_wide, hold_period, n_group):
    all_t = sorted(ret_wide.index)
    fdts  = sorted(fac_wide.index)
    rebal = all_t[::hold_period]
    ics = {}
    for i, rd in enumerate(rebal[:-1]):
        past = [d for d in fdts if d <= rd]
        if not past:
            continue
        frow = fac_wide.loc[past[-1]].dropna()
        if len(frow) < n_group * 5:
            continue
        nxt = rebal[i + 1]
        pdays = [d for d in all_t if rd < d <= nxt]
        if not pdays:
            continue
        fwd = (1 + ret_wide.loc[pdays].fillna(0)).prod() - 1
        common = frow.index.intersection(fwd.index)
        if len(common) < 20:
            continue
        ic, _ = stats.spearmanr(frow[common].values, fwd[common].values)
        ics[rd] = ic
    ric = pd.Series(ics, name='RankIC').sort_index()
    return dict(ric=ric, ic_mean=ric.mean(), ic_std=ric.std(),
                icir=ric.mean() / (ric.std() + EPS), ic_pos=(ric > 0).mean(),
                n=len(ric))


def run_group_backtest(fac_wide, ret_wide, n_group, hold_period, long_k, short_k):
    all_t = sorted(ret_wide.index)
    fdts  = sorted(fac_wide.index)
    rebal = all_t[::hold_period]
    grp_rets = {g: [] for g in range(1, n_group + 1)}
    idx = []
    for i, rd in enumerate(rebal[:-1]):
        past = [d for d in fdts if d <= rd]
        if not past:
            continue
        frow = fac_wide.loc[past[-1]].dropna()
        if len(frow) < n_group * 3:
            continue
        ranks = frow.rank(method='first', pct=True)
        nxt = rebal[i + 1]
        pdays = [d for d in all_t if rd < d <= nxt]
        if not pdays:
            continue
        pret = ret_wide.loc[pdays]
        for g in range(1, n_group + 1):
            lo, hi = (g - 1) / n_group, g / n_group
            sel = ranks[(ranks > lo) & (ranks <= hi)].index
            sel = [s for s in sel if s in pret.columns]
            grp_rets[g].append((1 + pret[sel].fillna(0)).prod(axis=0).mean() - 1
                               if sel else np.nan)
        idx.append(rd)
    grp_df  = pd.DataFrame(grp_rets, index=pd.to_datetime(idx))
    ls_ret  = grp_df[long_k] - grp_df[short_k]
    ls_nav  = (1 + ls_ret.fillna(0)).cumprod()
    grp_nav = (1 + grp_df.fillna(0)).cumprod()
    ppy = 252 / hold_period
    ann = ls_ret.mean() * ppy
    vol = ls_ret.std() * np.sqrt(ppy)
    return dict(grp_df=grp_df, grp_nav=grp_nav, ls_ret=ls_ret, ls_nav=ls_nav,
                ann_ret=ann, ann_vol=vol, sharpe=ann / (vol + EPS),
                mdd=((ls_nav / ls_nav.cummax()) - 1).min(),
                win_rate=(ls_ret > 0).mean())


# ── 4. 专项分析：最高换手组内 CV 区分能力 ─────────────────────────────────
def conditional_analysis(turn_wide, cv_wide, ret_wide, hold_period, top_q=0.2):
    all_t = sorted(ret_wide.index)
    tdts  = sorted(turn_wide.index)
    rebal = all_t[::hold_period]
    rec = []
    for i, rd in enumerate(rebal[:-1]):
        past = [d for d in tdts if d <= rd]
        if not past:
            continue
        t_row  = turn_wide.loc[past[-1]].dropna()
        cv_row = cv_wide.loc[past[-1]].dropna()
        common = t_row.index.intersection(cv_row.index)
        if len(common) < 50:
            continue
        t_row, cv_row = t_row[common], cv_row[common]
        nxt = rebal[i + 1]
        pdays = [d for d in all_t if rd < d <= nxt]
        if not pdays:
            continue
        fwd = (1 + ret_wide.loc[pdays].fillna(0)).prod() - 1
        thr = t_row.quantile(1 - top_q)
        top = fwd.index.intersection(t_row[t_row >= thr].index)
        if len(top) < 20:
            continue
        fwd_top = fwd[top]
        cv_top  = cv_row[top]
        cv_med  = cv_top.median()
        lo_cv = fwd_top[cv_top <= cv_med]
        hi_cv = fwd_top[cv_top >  cv_med]
        if len(lo_cv) < 5 or len(hi_cv) < 5:
            continue
        rec.append(dict(date=rd, std_top=fwd_top.std(), mean_top=fwd_top.mean(),
                        mean_loCV=lo_cv.mean(), mean_hiCV=hi_cv.mean(),
                        std_loCV=lo_cv.std(), std_hiCV=hi_cv.std(),
                        spread=lo_cv.mean() - hi_cv.mean()))
    return pd.DataFrame(rec).set_index('date')


# ── 5. 主流程 ─────────────────────────────────────────────────────────────
def main():
    print('=' * 68)
    print('  换手率稳定性因子 — 修正 Turn20  (真实日线数据回测)')
    print('=' * 68)

    print('\n[1/5] 加载日频换手率数据...')
    daily = load_daily_turnover(START_YM, END_YM)
    print(f'      记录 {len(daily):,} 行  股票 {daily["stock"].nunique()} 只  '
          f'日期 {daily["date"].min().date()} ~ {daily["date"].max().date()}')

    print('\n[2/5] 构造因子 Turn20 / CV20 ...')
    daily = build_factors(daily)
    print(f'      有效因子样本 {len(daily):,} 行')
    print(daily[['turn20', 'std20', 'cv20']].describe().round(4).to_string())

    daily['f_turn']     = daily.groupby('date')['turn20'].transform(mad_zscore)
    daily['f_cv']       = daily.groupby('date')['cv20'].transform(mad_zscore)
    daily['f_turn_neg'] = -daily['f_turn']
    daily['f_cv_neg']   = -daily['f_cv']
    daily['f_comp'] = daily.groupby('date').apply(
        lambda g: mad_zscore(0.5 * g['f_turn_neg'] + 0.5 * g['f_cv_neg'])
    ).reset_index(level=0, drop=True)

    print('\n[3/5] 转宽表...')
    def to_wide(col):
        w = daily.pivot_table(index='date', columns='stock', values=col, aggfunc='last')
        w.index = pd.to_datetime(w.index)
        return w.sort_index()
    turn_wide = to_wide('turn20')
    cv_wide   = to_wide('cv20')
    ret_wide  = to_wide('ret')
    fac_turn  = to_wide('f_turn_neg')
    fac_cv    = to_wide('f_cv_neg')
    fac_comp  = to_wide('f_comp')
    print(f'      宽表 {ret_wide.shape}')

    print('\n[4/5] IC 与分组回测...')
    results = {}
    for name, fw in [('Turn20(旧)', fac_turn), ('CV20(稳定性)', fac_cv),
                     ('复合(修正)', fac_comp)]:
        ic = compute_ic(fw, ret_wide, HOLD_PERIOD, N_GROUP)
        bt = run_group_backtest(fw, ret_wide, N_GROUP, HOLD_PERIOD,
                                long_k=N_GROUP, short_k=1)
        results[name] = dict(ic=ic, bt=bt)
        print(f'  {name:<14} RankIC={ic["ic_mean"]:+.4f}  ICIR={ic["icir"]:+.3f}  '
              f'IC>0={ic["ic_pos"]:.0%}  多空年化={bt["ann_ret"]*100:+.2f}%  '
              f'夏普={bt["sharpe"]:+.2f}  胜率={bt["win_rate"]:.0%}')

    print('\n[5/5] 专项：最高换手组内 CV 区分能力...')
    cond = conditional_analysis(turn_wide, cv_wide, ret_wide, HOLD_PERIOD, top_q=0.2)
    t = cond['spread'].mean() / (cond['spread'].std() / np.sqrt(len(cond)) + EPS)
    print(f'      样本期数 {len(cond)}')
    print(f'      低CV-高CV 收益差(月均): {cond["spread"].mean()*100:+.2f}%  (t={t:.2f})')

    _plot_ic(results)
    _plot_group_nav(results)
    _plot_conditional(cond)
    _save_summary(results, cond)
    print(f'\n完成。输出至 {OUT_DIR}')


def _plot_ic(results):
    fig, ax = plt.subplots(figsize=(13, 5))
    for name, color in [('Turn20(旧)', PALETTE['short']),
                        ('CV20(稳定性)', PALETTE['cv']),
                        ('复合(修正)', PALETTE['long'])]:
        ric = results[name]['ic']['ric']
        ric.cumsum().plot(ax=ax, lw=2, color=color,
                          label=f'{name}  IC均值={results[name]["ic"]["ic_mean"]:+.3f}'
                                f'  ICIR={results[name]["ic"]["icir"]:+.2f}')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_title('新旧换手率因子 累积 Rank IC 对比(月频)', fontsize=13)
    ax.set_ylabel('累积 Rank IC'); ax.legend(fontsize=9)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'ic_compare.png'), dpi=150, bbox_inches='tight')
    plt.close()


def _plot_group_nav(results):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for ax, name in zip(axes, ['Turn20(旧)', 'CV20(稳定性)', '复合(修正)']):
        bt = results[name]['bt']
        colors = plt.cm.RdYlGn(np.linspace(0.05, 0.95, N_GROUP))
        for g in range(1, N_GROUP + 1):
            lw  = 2.2 if g in (1, N_GROUP) else 0.7
            lbl = 'G10(做多)' if g == N_GROUP else ('G1(做空)' if g == 1 else '_')
            bt['grp_nav'][g].plot(ax=ax, color=colors[g - 1], lw=lw, label=lbl)
        ax.set_title(f'{name}\n多空年化={bt["ann_ret"]*100:+.1f}%  夏普={bt["sharpe"]:+.2f}',
                     fontsize=11)
        ax.set_ylabel('累积净值'); ax.legend(fontsize=8)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%y'))
    plt.suptitle('新旧换手率因子 10 分组净值对比(月频, 无成本)', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'group_nav_compare.png'), dpi=150, bbox_inches='tight')
    plt.close()


def _plot_conditional(cond):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    ax = axes[0]
    (1 + cond['mean_loCV']).cumprod().plot(ax=ax, color=PALETTE['long'], lw=2,
                                           label='低CV(换手稳定)子组')
    (1 + cond['mean_hiCV']).cumprod().plot(ax=ax, color=PALETTE['short'], lw=2,
                                           label='高CV(换手不稳)子组')
    ax.axhline(1, color='k', lw=0.6)
    ax.set_title('最高换手组内：按 CV 二分的累计收益\n'
                 f'低CV-高CV 月均价差={cond["spread"].mean()*100:+.2f}%', fontsize=11)
    ax.set_ylabel('累计净值'); ax.legend(fontsize=9)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax = axes[1]
    ax.plot(cond.index, cond['std_top'],  color=PALETTE['neutral'], lw=1.5, label='最高换手组整体 std')
    ax.plot(cond.index, cond['std_loCV'], color=PALETTE['long'],    lw=1.2, label='低CV子组 std')
    ax.plot(cond.index, cond['std_hiCV'], color=PALETTE['short'],   lw=1.2, label='高CV子组 std')
    ax.set_title('最高换手组内 未来收益横截面标准差\n'
                 f'整体={cond["std_top"].mean():.3f}  '
                 f'低CV={cond["std_loCV"].mean():.3f}  高CV={cond["std_hiCV"].mean():.3f}',
                 fontsize=11)
    ax.set_ylabel('横截面收益 std'); ax.legend(fontsize=9)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.suptitle('专项验证：CV 对"最高换手组内暴涨暴跌"的区分能力', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'conditional_cv.png'), dpi=150, bbox_inches='tight')
    plt.close()


def _save_summary(results, cond):
    rows = []
    for name in ['Turn20(旧)', 'CV20(稳定性)', '复合(修正)']:
        ic = results[name]['ic']; bt = results[name]['bt']
        rows.append(dict(因子=name,
                         RankIC=round(ic['ic_mean'], 4), ICIR=round(ic['icir'], 3),
                         IC正比例=f"{ic['ic_pos']:.0%}",
                         多空年化=f"{bt['ann_ret']*100:.2f}%",
                         夏普=round(bt['sharpe'], 3),
                         多空胜率=f"{bt['win_rate']:.0%}",
                         多空最大回撤=f"{bt['mdd']*100:.2f}%"))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(OUT_DIR, 'factor_summary.csv'),
                index=False, encoding='utf-8-sig')
    cond.to_csv(os.path.join(OUT_DIR, 'conditional_detail.csv'), encoding='utf-8-sig')
    print('\n' + summ.to_string(index=False))


if __name__ == '__main__':
    main()
