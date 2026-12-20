"""Figures for the paper (300 dpi PNG)."""
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from ecu_analytics.alarm_rationalisation import episodes

plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6})
W, DPI = 2.95, 300
BLUE, DARK, RED, GREY, ORANGE = '#5b8bc9', '#33507a', '#b5533c', '#9a9a9a', '#e0a040'


def fig_pipeline(out):
    fig, ax = plt.subplots(figsize=(W, 2.6)); ax.axis('off')
    steps = ['ECM exports\nCat ET status reports, MineStar Health', 'Parsers\ncodes, events, haul cycles to CSV',
             'Normalisation and classification\nrate per 1000 h, six categories',
             'Episode-based alarm rationalisation\nsource keys, gaps, escalation, chatter tags',
             'Fuel model and anomaly detection\ngradient boosting, robust residual score',
             'Maintenance work-order list']
    for i, s in enumerate(steps):
        y = 0.93 - i * 0.17
        ax.add_patch(FancyBboxPatch((0.06, y - 0.065), 0.88, 0.125, boxstyle='round,pad=0.01',
                                    fc='#e8eef6' if i % 2 == 0 else '#f3f3f3', ec=DARK, lw=0.7))
        ax.text(0.5, y - 0.003, s, ha='center', va='center', fontsize=7.2)
        if i < 5:
            ax.annotate('', xy=(0.5, y - 0.105), xytext=(0.5, y - 0.07), arrowprops=dict(arrowstyle='->', lw=0.7, color=DARK))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.savefig(out + '/fig1.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)


def fig_categories(codes, out):
    OP = {'E2126(1)', 'E2126(2)', 'E237(2)', 'E047(1)', 'E049(1)', 'E049(2)', 'E362(1)', 'E108(2)', 'E663(1)', 'E642(1)', 'E1217(2)', 'E098(1)'}
    FL = {'E1223(1)', 'E390(1)', 'E171(3)', 'E531(2)', 'E334(2)', 'E234(2)', 'E119(2)'}
    TEL = {'4682', '1888', '5242'}

    def cat(code, kind):
        if kind == 'E':
            return 'Operational events' if code in OP else 'Fluids and filters' if code in FL else \
                'Telematics' if code == 'E1587(1)' else 'Temperature and pressure'
        cid, fmi = code.split('-')
        if cid in TEL: return 'Telematics'
        return 'Data link' if int(fmi) in (9, 12) or cid == '248' else 'Sensor circuits'
    codes = codes.assign(category=[cat(c, k) for c, k in zip(codes.code, codes.kind)])
    # rate of each code uses its own module clock, as in Eq. 1: lambda_i = 1000 n_i / T_module
    codes['rate'] = 1000 * codes['occurrences'] / codes['clock_h']
    order = ['7W802691', 'KDZ00463', 'A4M00102', 'FDB02067']
    lab = {'7W802691': 'CAT 777\n7W802691', 'KDZ00463': 'CAT 777E\nKDZ00463', 'A4M00102': 'CAT 793\nA4M00102', 'FDB02067': 'CAT 793D\nFDB02067'}
    cats = ['Operational events', 'Fluids and filters', 'Temperature and pressure', 'Sensor circuits', 'Data link', 'Telematics']
    cols = [DARK, BLUE, ORANGE, RED, '#7a7a7a', '#bdbdbd']
    piv = codes.pivot_table(index='truck', columns='category', values='rate', aggfunc='sum').reindex(order).fillna(0)
    fig, ax = plt.subplots(figsize=(W, 2.2)); b = np.zeros(4); x = np.arange(4)
    for c, cl in zip(cats, cols):
        v = piv[c].values if c in piv else np.zeros(4)
        ax.bar(x, v, bottom=b, color=cl, label=c, width=0.6); b += v
    ax.set_xticks(x, [lab[t] for t in order], fontsize=7); ax.set_ylabel('Occurrences per 1000 h')
    ax.legend(fontsize=6, frameon=False, loc='upper left')
    fig.savefig(out + '/fig2.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
    return piv


def fig_alarms(ev, out):
    e2, _ = episodes(ev)
    days = pd.date_range(ev.time.min().normalize(), ev.time.max().normalize(), freq='D')
    raw = ev.groupby(ev.time.dt.normalize()).size().reindex(days, fill_value=0)
    shown = e2[e2.shown].groupby(e2[e2.shown].time.dt.normalize()).size().reindex(days, fill_value=0)
    fig, ax = plt.subplots(figsize=(W, 1.9)); xi = np.arange(len(days))
    ax.bar(xi - 0.2, raw.values, 0.4, color=GREY, label='Raw events')
    ax.bar(xi + 0.2, shown.values, 0.4, color=RED, label='Shown after rationalisation')
    ax.set_yscale('symlog', linthresh=10); ax.set_yticks([0, 5, 10, 100, 1000], ['0', '5', '10', '100', '1000'])
    ax.set_xticks(xi[::4], [d.strftime('%d.%m') for d in days[::4]]); ax.set_ylabel('Events per day'); ax.set_xlabel('Date, 2024')
    ax.legend(fontsize=6, frameon=False, loc='upper left')
    fig.savefig(out + '/fig3.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)


def fig_model(an, inj, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 1.8))
    ok = ~an.flag_residual
    a1.scatter(an.pred_l[ok], an.fuel_l[ok], s=2, color=DARK, alpha=0.5, lw=0)
    a1.scatter(an.pred_l[~ok], an.fuel_l[~ok], s=5, color=RED, lw=0)
    lim = [0, max(an.fuel_l.max(), an.pred_l.max()) * 1.03]; a1.plot(lim, lim, color=GREY, lw=0.6)
    a1.set_xlabel('Predicted fuel, L'); a1.set_ylabel('Measured fuel, L'); a1.text(0.03, 0.97, '(a)', transform=a1.transAxes, va='top')
    sty = {'Boosting residual': (RED, 'o'), 'Random forest residual': ('#8c6bb1', 'D'), 'Linear residual': (DARK, 's'),
           'Specific fuel rule': (ORANGE, '^'), 'Isolation forest': (GREY, 'v')}
    inj = inj[inj.protocol == 'chrono']
    off = {'Boosting residual': -0.9, 'Random forest residual': -0.3, 'Linear residual': 0.3, 'Specific fuel rule': 0.9, 'Isolation forest': 0}
    for name, g in inj.groupby('detector'):
        c, m = sty[name]
        a2.errorbar(g.delta * 100 + off[name], g.f1_mean, yerr=g.f1_std, marker=m, ms=2.5, color=c, lw=0.8,
                    elinewidth=0.5, capsize=1.2, label=name.replace(' residual', ''))
    a2.set_xlabel('Injected excess fuel, %'); a2.set_ylabel('F1 score'); a2.set_ylim(0, 1.7); a2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a2.legend(fontsize=5.2, frameon=False, loc='upper left', bbox_to_anchor=(0.0, 1.04)); a2.text(0.9, 0.97, '(b)', transform=a2.transAxes, va='top')
    fig.tight_layout(w_pad=0.8); fig.savefig(out + '/fig4.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    res = sys.argv[1]
    fig_pipeline(res)
    fig_categories(pd.read_csv(res + '/codes.csv'), res)
    fig_alarms(pd.read_csv(res + '/events.csv', parse_dates=['time']), res)
    fig_model(pd.read_csv(res + '/fuel_anomalies.csv'), pd.read_csv(res + '/injection_summary.csv'), res)
    print('figures written to', res)
