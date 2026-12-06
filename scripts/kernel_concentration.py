#!/usr/bin/env python
"""Kernel concentration analysis of the kernel ablation of notebook 03 (paper: Appendix B.2, Fig. B1, Section 6.7).

    python scripts/kernel_concentration.py [results/run_B/ablation_kernels.csv] [output folder]

Input: ablation_kernels.csv from notebook 03 (Cell A7): untuned IQP fidelity-kernel and RBF SVMs (C = 1) on 4-12
standardised PCA inputs, 5 patient-grouped CV folds of run B, with the mean off-diagonal value of every training Gram matrix.
Prints: the small-bandwidth law (mean kernel value = exp(-c n b^2)), the decay with qubit count at fixed bandwidth, and how
the mean kernel value relates to the macro-F1 difference to the RBF kernel; checks the small-bandwidth expansion of the IQP
kernel on synthetic standard-normal inputs. Writes kernel_concentration_summary.csv, kernel_concentration_decay.csv and
kernel_concentration.pdf (Fig. B1) to the output folder (default: the folder of the input file). CPU only, a few seconds.
Needs numpy, pandas, scipy and matplotlib.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import hadamard
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results' / 'run_B' / 'ablation_kernels.csv'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else CSV.parent
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option('display.width', 200)

KA = pd.read_csv(CSV)
F = KA[KA.kernel == 'fidelity'].copy()
R = KA[KA.kernel == 'rbf'][['fold', 'qubits', 'f1']].rename(columns={'f1': 'f1_rbf'})
F = F.merge(R, on=['fold', 'qubits'], validate='many_to_one')
F['d_pp'] = 100 * (F.f1 - F.f1_rbf)          # paired per fold: fidelity kernel minus RBF at the same qubit count
S = (F.groupby(['qubits', 'bandwidth'])
       .agg(offdiag=('offdiag_mean', 'mean'), offdiag_sd=('offdiag_mean', 'std'),
            f1=('f1', lambda x: 100 * x.mean()), f1_rbf=('f1_rbf', lambda x: 100 * x.mean()),
            d_pp=('d_pp', 'mean'), d_sd=('d_pp', 'std'), better=('d_pp', lambda x: int((x > 0).sum())), n_folds=('fold', 'nunique'))
       .reset_index())
S['haar'] = 2.0 ** -S.qubits
S['ratio_haar'] = S.offdiag / S.haar
print(S.round(4).to_string(index=False))


def fit_c(df):                               # -ln(mean kernel value) = c * n * b^2, least squares through the origin
    x = df.qubits * df.bandwidth ** 2; y = -np.log(df.offdiag_mean)
    c = float((x * y).sum() / (x * x).sum())
    return c, float(1 - ((y - c * x) ** 2).sum() / ((y - y.mean()) ** 2).sum())


for bmax in (0.1, 0.2, 0.4):
    c, r2 = fit_c(F[F.bandwidth <= bmax]); print(f'small-bandwidth law, b <= {bmax}: c = {c:.3f}, R2 = {r2:.4f}')
cf = [fit_c(F[(F.bandwidth <= 0.1) & (F.fold == k)])[0] for k in sorted(F.fold.unique())]
print('per-fold c (b <= 0.1):', np.round(cf, 4), '| SD', round(float(np.std(cf, ddof=1)), 5))

rows = []
for b, g in S.groupby('bandwidth'):
    lr = stats.linregress(g.qubits, np.log(g.offdiag))
    rows.append(dict(bandwidth=b, per_qubit_factor=np.exp(lr.slope), r2=lr.rvalue ** 2, k4=g.offdiag.iloc[0],
                     k12=g.offdiag.iloc[-1], ratio_12_over_4=g.offdiag.iloc[-1] / g.offdiag.iloc[0]))
DEC = pd.DataFrame(rows); print(DEC.round(4).to_string(index=False))

hi, lo = S[S.offdiag >= 0.2], S[S.offdiag < 0.2]
print('settings with mean kernel value >= 0.2:', len(hi), '| macro-F1 difference to RBF', round(hi.d_pp.min(), 2), 'to', round(hi.d_pp.max(), 2), 'pp')
print('settings with mean kernel value < 0.2:'); print(lo[['qubits', 'bandwidth', 'offdiag', 'd_pp']].round(3).to_string(index=False))
rho, p = stats.spearmanr(S.offdiag, S.d_pp); print(f'Spearman(mean kernel value, difference to RBF) over {len(S)} settings: rho = {rho:.3f}, p = {p:.2g}')
S.to_csv(OUT / 'kernel_concentration_summary.csv', index=False)
DEC.to_csv(OUT / 'kernel_concentration_decay.csv', index=False)


# small-bandwidth expansion: the IQP state of notebook 03 (|psi(x)> = D(x) H D(x) H |0>) against exp(-b^2 |x - x'|^2)
def iqp_states(X, b):
    N, n = X.shape; d = 2 ** n
    W = hadamard(d) / np.sqrt(d)
    Sp = 1 - 2 * ((np.arange(d)[:, None] >> (n - 1 - np.arange(n))[None]) & 1)
    lin = X @ Sp.T
    phase = b * lin + 0.5 * b * b * (lin ** 2 - (X ** 2).sum(1, keepdims=True))
    D = np.exp(-1j * phase)
    return ((D / np.sqrt(d)) @ W) * D


rng = np.random.default_rng(0)
print(' n     b   mean K_IQP   exp(-2nb^2)   mean exp(-b^2|dx|^2)   max|K_IQP - exp(-b^2|dx|^2)|')
for n in (4, 8, 12):
    X = rng.standard_normal((300, n))
    for b in (0.05, 0.1, 0.2, 0.4):
        P = iqp_states(X, b); K = np.abs(P @ P.conj().T) ** 2
        G = np.exp(-b * b * ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)); off = ~np.eye(len(X), dtype=bool)
        print(f'{n:2d}  {b:4.2f}   {K[off].mean():.4f}       {np.exp(-2 * n * b * b):.4f}        {G[off].mean():.4f}               {np.abs(K - G)[off].max():.4f}')

# Fig. B1
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'dejavuserif', 'font.size': 9, 'axes.titlesize': 9,
                     'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'xtick.direction': 'out', 'ytick.direction': 'out',
                     'axes.titlelocation': 'left', 'legend.frameon': False, 'pdf.fonttype': 42,
                     'savefig.bbox': 'tight', 'savefig.dpi': 400})
BW, QB = [0.05, 0.1, 0.2, 0.4, 0.8], [4, 6, 8, 10, 12]
cmap = plt.get_cmap('Blues'); col = {b: cmap(0.38 + 0.62 * i / (len(BW) - 1)) for i, b in enumerate(BW)}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.15, 2.75), gridspec_kw={'wspace': 0.45})
for b in BW:
    g = S[S.bandwidth == b].sort_values('qubits'); a1.plot(g.qubits, g.offdiag, 'o-', color=col[b], ms=3.5, lw=1.3, zorder=3)
q = np.array(QB, float); a1.plot(q, 2.0 ** -q, '--', color='0.45', lw=1, zorder=2)
a1.set_yscale('log'); a1.set_xticks(QB); a1.set_ylim(1.2e-4, 1.6); a1.set_xlim(3.4, 12.6)
a1.set_xlabel('Qubits $n$'); a1.set_ylabel('Mean off-diagonal kernel value')
a1.set_title('Kernel values fall with\nqubits and bandwidth')
for n_ in QB:
    g = S[S.qubits == n_].sort_values('bandwidth'); a2.plot(g.offdiag, g.d_pp, '-', color='0.75', lw=0.8, zorder=1)
for b in BW:
    g = S[S.bandwidth == b]
    a2.errorbar(g.offdiag, g.d_pp, yerr=g.d_sd, fmt='o', color=col[b], ms=3.5, elinewidth=0.8, capsize=0, zorder=3)
a2.axhline(0, color='0.2', lw=0.8, zorder=0); a2.axvline(0.2, color='0.45', lw=0.8, ls=':', zorder=0)
a2.set_xscale('log'); a2.set_xlim(0.011, 1.4); a2.set_ylim(-37, 4)
lab = {4: (1.25, -1.6, 'left'), 6: (0.80, -2.6, 'right'), 8: (0.78, 0.0, 'right'), 10: (1.3, -2.6, 'left'), 12: (1.3, -2.6, 'left')}
for n_ in QB:
    r = S[(S.qubits == n_) & (S.bandwidth == 0.8)].iloc[0]; dx, dy, ha = lab[n_]
    a2.text(r.offdiag * dx, r.d_pp + dy, f'$n={n_}$', ha=ha, va='center', fontsize=8)
a2.text(0.0125, 0.9, 'untuned RBF', ha='left', va='bottom', fontsize=8, color='0.2')
a2.text(0.215, 1.0, '0.2', ha='left', va='bottom', fontsize=8, color='0.35')
a2.set_xlabel('Mean off-diagonal kernel value'); a2.set_ylabel('Macro-F1, IQP $-$ RBF (pp)')
a2.set_title('Accuracy falls once the mean\nkernel value drops below 0.2')
handles = [Line2D([], [], color=col[b], marker='o', ms=3.5, lw=1.3) for b in BW] + [Line2D([], [], color='0.45', ls='--', lw=1)]
fig.legend(handles, [f'$b={b}$' for b in BW] + ['Haar $2^{-n}$'], loc='lower center', ncol=6, bbox_to_anchor=(0.5, 0.985),
           handlelength=1.6, columnspacing=1.0, handletextpad=0.4, fontsize=8)
for ax, letter in ((a1, 'a'), (a2, 'b')):
    ax.text(-0.30, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')
fig.savefig(OUT / 'kernel_concentration.pdf'); plt.close(fig)
print('wrote', OUT / 'kernel_concentration_summary.csv', OUT / 'kernel_concentration_decay.csv', OUT / 'kernel_concentration.pdf')
