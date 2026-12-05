"""
Presentation-ready figures for the results section of the slide deck
(R1 / R3 / R4 -- R2, the mean-field-recovery trajectory plot, comes from a
live estimator run in test.ipynb, not from these summary CSVs, so it is not
regenerated here). Only the two observation regimes currently being reported
are used: X only ('x') and the aggregate minor control ('u_bar'); 'u'
(per-agent control observed) is loaded by compare_methods.py but is not part
of this deck.

    R1  fig_r1_accuracy_x_only.png
        Detection accuracy vs. G_true, X only, one line per progressive-
        relaxation stage (G / G,a / G,a,q / G,a,q,c). Annotated to frame the
        low accuracy at small G as a model property (G -> 0: major becomes
        statistically indistinguishable from a minor bank), not a detector
        failure.

    R3  fig_r3_identifiability.png
        X only, config G|a|q. Left: G_fit vs. G_true -- G is identifiable.
        Right: (a_fit, q_fit) scatter -- NOT identifiable individually, only
        along the ridge a + q = a_true + q_true (closed-loop drift only sees
        the sum). RMSE(a+q) vs. RMSE(a), RMSE(q) quantifies the contrast.

    R4  fig_r4_ubar_breaks_ridge.png
        q_fit vs. G_true, X only vs. u_bar observed, config G|a|q. u_bar's
        control law is linear in q, which pins q directly and collapses the
        ridge -- shown as a two-panel spread comparison against the true q.

Usage (run from inside result_7_31/, same convention as compare_methods.py):
    python deck_figures.py
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt

from compare_methods import (
    CONFIG_COLORS, CONFIG_LABELS, METHOD_COLORS, METHOD_LABELS,
    load_method, summarize, _fit_title_fontsize,
)

R1_CONFIGS = ['G', 'G|a', 'G|a|q', 'G|a|q|c']


def _style_axis(ax):
    ax.tick_params(axis='both', labelsize=12)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')
    ax.grid(True, alpha=0.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)


def make_r1_accuracy_x_only(df_x, out_path):
    summary = summarize(df_x[df_x['method'] == 'x'])
    configs = [c for c in R1_CONFIGS if c in summary['unknown_params'].unique()]

    fig, ax = plt.subplots(figsize=(10, 6.2))
    for cfg in configs:
        s = summary[summary['unknown_params'] == cfg].sort_values('G_true')
        ax.errorbar(s['G_true'], s['accuracy'], yerr=s['accuracy_se'],
                     color=CONFIG_COLORS[cfg], linewidth=3, marker='o', markersize=10,
                     capsize=4, elinewidth=1.5, label=CONFIG_LABELS[cfg], zorder=3)

    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel('G (true)', fontsize=17, fontweight='bold')
    ax.set_ylabel('Detection accuracy', fontsize=17, fontweight='bold')
    ax.set_title('Detection Accuracy -- States Only (X)', fontsize=20, fontweight='bold', pad=16)
    _style_axis(ax)

    legend = ax.legend(title='Unknown parameters', loc='lower right',
                        fontsize=13, title_fontsize=13, frameon=True, framealpha=0.92, edgecolor='0.75')
    legend.get_title().set_fontweight('bold')
    for t in legend.get_texts():
        t.set_fontweight('bold')

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"saved {out_path}")


def make_r3_identifiability(df_x, out_path, config='G|a|q'):
    sub = df_x[(df_x['method'] == 'x') & (df_x['unknown_params'] == config)]
    if sub.empty:
        raise SystemExit(f"no X-only rows for config {config}")

    a_true = float(sub['a_true'].iloc[0])
    q_true = float(sub['q_true'].iloc[0])
    s_target = a_true + q_true

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 6.4))

    rng = np.random.default_rng(0)
    g_vals = sorted(sub['G_true'].unique())
    jitter = rng.uniform(-0.012, 0.012, size=len(sub))
    axL.scatter(sub['G_true'] + jitter, sub['G_fit'], s=20, alpha=0.4,
                color=METHOD_COLORS['x'], linewidths=0, zorder=2)
    axL.plot(g_vals, g_vals, color='#52514e', linewidth=2, linestyle=':', zorder=1, label='true G')
    axL.set_xlabel('G (true)', fontsize=15, fontweight='bold')
    axL.set_ylabel('G (fitted)', fontsize=15, fontweight='bold')
    axL.set_title('G is identifiable', fontsize=17, fontweight='bold')
    axL.legend(fontsize=11.5, frameon=True, framealpha=0.9, loc='upper left')
    _style_axis(axL)

    axR.scatter(sub['a_fit'], sub['q_fit'], s=20, alpha=0.3,
                color=METHOD_COLORS['x'], linewidths=0, zorder=2, label='fitted (a, q)')
    pad_a = 0.08 * (sub['a_fit'].max() - sub['a_fit'].min() + 1e-9)
    pad_q = 0.08 * (sub['q_fit'].max() - sub['q_fit'].min() + 1e-9)
    xlim = (min(sub['a_fit'].min(), a_true) - pad_a, max(sub['a_fit'].max(), a_true) + pad_a)
    ylim = (min(sub['q_fit'].min(), q_true) - pad_q, max(sub['q_fit'].max(), q_true) + pad_q)
    a_line = np.linspace(xlim[0], xlim[1], 100)
    axR.plot(a_line, s_target - a_line, color='#52514e', linewidth=2.2, linestyle='--', zorder=1,
              label=f'a + q = {s_target:.0f}')
    axR.scatter([a_true], [q_true], marker='*', s=280, color='#c0392b', zorder=4,
                edgecolors='white', linewidths=0.8, label='true (a, q)')
    axR.set_xlim(*xlim)
    axR.set_ylim(*ylim)
    axR.set_xlabel('a (fitted)', fontsize=15, fontweight='bold')
    axR.set_ylabel('q (fitted)', fontsize=15, fontweight='bold')
    axR.set_title('(a, q) is NOT identifiable --\na ridge along a + q = const', fontsize=17, fontweight='bold')
    axR.legend(fontsize=11.5, frameon=True, framealpha=0.9, loc='best')
    _style_axis(axR)

    rmse_sum = float(np.sqrt(np.mean((sub['a_fit'] + sub['q_fit'] - s_target) ** 2)))
    rmse_a = float(np.sqrt(np.mean((sub['a_fit'] - a_true) ** 2)))
    rmse_q = float(np.sqrt(np.mean((sub['q_fit'] - q_true) ** 2)))
    axR.text(0.03, 0.03,
             f"RMSE(a+q) = {rmse_sum:.2f}\nRMSE(a) = {rmse_a:.2f}   RMSE(q) = {rmse_q:.2f}",
             transform=axR.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left',
             bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='0.7', alpha=0.92))

    # title = 'Identifiability Under X-only Observation'
    # fig.suptitle(title, fontsize=_fit_title_fontsize(title, 14), fontweight='bold', y=0.99)
    # fig.text(0.5, 0.915,
    #          "Not a bug -- a property of the model: closed-loop drift only sees  a + q − φₜ",
    #          ha='center', fontsize=13.5, fontweight='bold', style='italic', color='#3a3a3a')

    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"saved {out_path}")


def make_r4_ubar_breaks_ridge(df_x, df_ubar, out_path, config='G|a|q'):
    sub_x = df_x[(df_x['method'] == 'x') & (df_x['unknown_params'] == config)]
    sub_u = df_ubar[(df_ubar['method'] == 'u_bar') & (df_ubar['unknown_params'] == config)]
    if sub_x.empty or sub_u.empty:
        raise SystemExit(f"missing rows for config {config} (x empty={sub_x.empty}, u_bar empty={sub_u.empty})")
    q_true = float(sub_x['q_true'].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, sub, key in zip(axes, [sub_x, sub_u], ['x', 'u_bar']):
        jitter = rng.uniform(-0.015, 0.015, size=len(sub))
        ax.scatter(sub['G_true'] + jitter, sub['q_fit'], s=22, alpha=0.35,
                   color=METHOD_COLORS[key], linewidths=0, zorder=2)
        ax.axhline(q_true, color='#52514e', linewidth=2, linestyle=':', zorder=1)
        sd = float(sub['q_fit'].std())
        ax.text(0.03, 0.96, f"SD(q̂) = {sd:.2f}", transform=ax.transAxes,
                fontsize=12.5, fontweight='bold', va='top', ha='left',
                bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='0.7', alpha=0.92))
        ax.set_title(METHOD_LABELS[key], fontsize=17, fontweight='bold', color=METHOD_COLORS[key])
        ax.set_xlabel('G (true)', fontsize=14, fontweight='bold')
        _style_axis(ax)
    axes[0].set_ylabel('q (fitted)', fontsize=15, fontweight='bold')

    # title = 'u_bar Breaks the Ridge -- Recovering q'
    # fig.suptitle(title, fontsize=_fit_title_fontsize(title, 13), fontweight='bold', y=0.985)
    # fig.text(0.5, 0.875,
    #          r"$\bar{u}_t$ = aggregate minor control (one scalar sequence, no per-bank data needed) -- "
    #          "its control law is linear in q,\nwhich pins q directly and collapses the a+q ridge.",
    #          ha='center', fontsize=12, fontweight='bold', style='italic', color='#3a3a3a')

    fig.tight_layout(rect=(0, 0, 1, 0.78))
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', default='.',
                         help="directory containing results_stage*.csv "
                              "(default: current directory, i.e. run this from inside result_7_31/)")
    parser.add_argument('--out-dir', default='ppt_figures',
                         help="subdirectory (under --results-dir) to write the figures into")
    parser.add_argument('--ridge-config', default='G|a|q',
                         help="unknown-params config used for R3/R4 (default: G|a|q, the "
                              "smallest stage where both a and q are simultaneously unknown)")
    args = parser.parse_args()

    out_dir = os.path.join(args.results_dir, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    df_x = load_method(args.results_dir, 'x')
    df_ubar = load_method(args.results_dir, 'u_bar')

    make_r1_accuracy_x_only(df_x, os.path.join(out_dir, 'fig_r1_accuracy_x_only.png'))
    make_r3_identifiability(df_x, os.path.join(out_dir, 'fig_r3_identifiability.png'), config=args.ridge_config)
    make_r4_ubar_breaks_ridge(df_x, df_ubar, os.path.join(out_dir, 'fig_r4_ubar_breaks_ridge.png'),
                               config=args.ridge_config)

    print(f"\nAll figures written to {out_dir}/")


if __name__ == "__main__":
    main()
