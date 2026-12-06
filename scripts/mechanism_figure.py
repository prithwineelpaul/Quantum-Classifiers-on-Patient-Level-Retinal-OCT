#!/usr/bin/env python
"""Fig. B2 and the noise table of Appendix B (Table B3) from the outputs of notebook 04.

    python scripts/mechanism_figure.py [results/run_B] [output folder]

Inputs (written by notebook 04): mech_angle_hist.npz (Cell M2: histogram of the encoded angles a/pi of every variant,
pooled over all validation images, channels and runs) and mech_noise.csv (Cell M5: macro-F1 of every trained variant
under uniform depolarising noise, per fold, seed and noise level).
Prints: mean +- SD of the change in macro-F1 relative to p = 0 (paired by run), the number of runs in which every image
was assigned to one class, run-by-run comparisons with the baseline, and the share of encoded angles near +-pi.
Writes mech_noise_summary.csv, mech_noise_vs_baseline.csv and mechanisms_angles_noise.pdf (Fig. B2).
CPU only, a few seconds. Needs numpy, pandas and matplotlib.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results' / 'run_B'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RES
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option('display.width', 220)

# ---- noise ----
NZ = pd.read_csv(RES / 'mech_noise.csv')
key = ['head', 'fold', 'seed']
NZ = NZ.merge(NZ[NZ.p == 0][key + ['f1']].rename(columns={'f1': 'f1_p0'}), on=key, how='left')
NZ['d_pp'] = 100 * (NZ.f1 - NZ.f1_p0)
NZ['one_class'] = np.isclose(NZ.bacc, 0.25)           # balanced accuracy at chance level: every image given the same class
S5 = (NZ.groupby(['head', 'p']).agg(d_mean=('d_pp', 'mean'), d_sd=('d_pp', 'std'), d_min=('d_pp', 'min'), d_max=('d_pp', 'max'),
                                    f1_mean=('f1', lambda x: 100 * x.mean()), f1_sd=('f1', lambda x: 100 * x.std()),
                                    one_class=('one_class', 'sum'), n=('f1', 'size')).reset_index())
for p in (0.01, 0.02, 0.05):
    print(f'--- p = {p}'); print(S5[S5.p == p].drop(columns='p').round(2).to_string(index=False))
B = NZ[NZ['head'] == 'base_vqc'].set_index(['fold', 'seed', 'p']).d_pp
rows = []
for h in sorted(set(NZ['head']) - {'base_vqc'}):
    D = NZ[NZ['head'] == h].set_index(['fold', 'seed', 'p']).d_pp
    for p in (0.01, 0.02, 0.05):
        diff = D.xs(p, level='p') - B.xs(p, level='p')
        rows.append(dict(head=h, p=p, mean_diff_vs_base=diff.mean(), less_loss_runs=int((diff > 0).sum()), more_loss_runs=int((diff < 0).sum())))
PAIR = pd.DataFrame(rows); print(PAIR.round(2).to_string(index=False))
S5.to_csv(OUT / 'mech_noise_summary.csv', index=False); PAIR.to_csv(OUT / 'mech_noise_vs_baseline.csv', index=False)

# ---- encoded angles ----
H = np.load(RES / 'mech_angle_hist.npz')
edges = H['edges_over_pi']; lo_edge = edges[:-1]
for h in [f for f in H.files if f != 'edges_over_pi']:
    c = H[h].astype(float); tot = c.sum()
    print(f'{h:18s} share |a| >= 0.95 pi: {c[np.abs((lo_edge + edges[1:]) / 2) >= 0.95].sum() / tot:.4f}'
          f' | >= 0.975 pi: {c[(lo_edge >= 0.975 - 1e-9) | (lo_edge < -0.975 + 1e-9)].sum() / tot:.4f}')


def density_05(h):
    c = H[h].astype(float).copy()
    if h != 'angle_linear':                        # pi*tanh(z) saturates to exactly +pi in float32; that value lands in the bin starting at +1
        i = np.where(np.isclose(lo_edge, 1.0))[0][0]; c[i - 1] += c[i]; c[i] = 0
    c2 = c.reshape(-1, 2).sum(1); e2 = edges[::2]
    return (e2[:-1] + e2[1:]) / 2, c2 / c2.sum() / 0.05


# ---- Fig. B2 ----
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'dejavuserif', 'font.size': 9, 'axes.titlesize': 9,
                     'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'xtick.direction': 'out', 'ytick.direction': 'out',
                     'axes.titlelocation': 'left', 'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.dpi': 400})
C_BASE, C_LIN, C_NONE, C_DEEP = '#2f6fb3', '#0f766e', '#c2410c', '0.25'
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.15, 2.75), gridspec_kw={'wspace': 0.42})
for h, c in (('angle_linear', C_LIN), ('base_vqc', C_BASE)):
    x, d = density_05(h); a1.step(x, d, where='mid', color=c, lw=1.3)
for v in (-1, 1):
    a1.axvline(v, color='0.45', lw=0.8, ls=':', zorder=0)
a1.set_xlim(-2.05, 2.05); a1.set_ylim(0, 5.9); a1.set_xticks([-2, -1, 0, 1, 2])
a1.text(1.09, 5.0, 'bounded', color=C_BASE, fontsize=8, ha='left', va='center')
a1.text(0.0, 1.2, 'linear', color=C_LIN, fontsize=8, ha='center', va='bottom')
a1.set_xlabel(r'Encoded angle $a/\pi$'); a1.set_ylabel('Density')
a1.set_title('The bounded map piles the\nangles up at $\\pm\\pi$')
Pn = [0.001, 0.005, 0.01, 0.02, 0.05]; S = S5[S5.p.isin(Pn)]
for h in ['readout_Z', 'readout_X', 'encoding_RX', 'angle_linear', 'entangle_nn', 'reupload_L3_fixed']:
    g = S[S['head'] == h].sort_values('p'); a2.plot(g.p, g.d_mean, color='0.78', lw=0.8, zorder=1)
for h, c, ls, lab in [('entangle_none', C_NONE, '-', 'No entanglement'), ('base_vqc', C_BASE, '-', 'Baseline'),
                      ('depth_L4', C_DEEP, '-', 'Depth $L=4$'), ('reupload_L3', C_DEEP, '--', 'Re-upload $L=3$')]:
    g = S[S['head'] == h].sort_values('p')
    a2.fill_between(g.p, g.d_mean - g.d_sd, np.minimum(g.d_mean + g.d_sd, 0), color=c, alpha=0.15, lw=0, zorder=2)
    a2.plot(g.p, g.d_mean, ls, color=c, lw=1.8 if h == 'entangle_none' else 1.4, marker='o', ms=3, zorder=3, label=lab)
a2.axhline(0, color='0.2', lw=0.8, zorder=0)
a2.set_xscale('log'); a2.set_xlim(0.0008, 0.065); a2.set_ylim(-95, 6)
a2.xaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.05])); a2.set_xticklabels(['0.001', '0.01', '0.05'])
a2.xaxis.set_minor_locator(FixedLocator([0.005, 0.02])); a2.xaxis.set_minor_formatter(NullFormatter())
a2.set_xlabel('Depolarising probability $p$ per gate'); a2.set_ylabel('Change in macro-F1 (pp)')
a2.set_title('Only the unentangled circuit\nresists strong noise')
a2.legend(loc='lower left', fontsize=8, handlelength=1.8, borderaxespad=0.2)
for ax, letter in ((a1, 'a'), (a2, 'b')):
    ax.text(-0.30, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')
fig.savefig(OUT / 'mechanisms_angles_noise.pdf'); plt.close(fig)
print('wrote', OUT / 'mech_noise_summary.csv', OUT / 'mech_noise_vs_baseline.csv', OUT / 'mechanisms_angles_noise.pdf')
