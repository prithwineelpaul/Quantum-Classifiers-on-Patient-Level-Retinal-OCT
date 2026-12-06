#!/usr/bin/env python
"""Expressibility and entangling capability (Sim et al. 2019) of the circuits of the design-choice ablation
(paper: Appendix B.1, Table B1, Section 6.7).

    python scripts/circuit_descriptors.py [results/run_B] [output folder]

One 5-qubit block of each circuit is simulated exactly in numpy, with the gate order and conventions of notebook 03
(Cell A2). Weights are drawn from U[0, 2pi) (the initialisation) and encoded angles from U(-pi, pi); re-uploading scales are 1.
Expressibility: Kullback-Leibler divergence between the fidelity histogram of 5,000 independently sampled state pairs and
the Haar distribution P(F) = (D-1)(1-F)^(D-2), 75 bins, five repetitions. Entangling capability: mean Meyer-Wallach
Q = 2 (1 - mean_k tr rho_k^2). If notebook 03's ablation_cv.csv is in the results folder, the descriptors are related to
each variant's CV macro-F1 (Spearman). If PennyLane is installed, the simulator is first checked against it.
CPU only, about half a minute. Needs numpy, pandas and scipy.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results' / 'run_B'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RES
OUT.mkdir(parents=True, exist_ok=True)
NQ = 5


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(complex)


def _rx(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.stack([np.stack([c + 0j, -1j * s], -1), np.stack([-1j * s, c + 0j], -1)], -2)


def _rz(t):
    e = np.exp(-0.5j * t); z = np.zeros_like(e)
    return np.stack([np.stack([e, z], -1), np.stack([z, e.conj()], -1)], -2)


def _rot(w):                      # Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi)
    return _rz(w[..., 2]) @ _ry(w[..., 1]) @ _rz(w[..., 0])


def _apply_1q(psi, U, w):         # psi (B, 2, ..., 2); U (B, 2, 2)
    t = np.moveaxis(psi, 1 + w, -1)
    return np.moveaxis(np.einsum('bij,b...j->b...i', U, t), -1, 1 + w)


def _cnot(psi, c, t):
    p = np.moveaxis(psi, (1 + c, 1 + t), (-2, -1)).copy()
    p[..., 1, :] = p[..., 1, ::-1].copy()
    return np.moveaxis(p, (-2, -1), (1 + c, 1 + t))


SPEC = {   # notebook 03, Cell A3 (ABL_Q); readout and angle map do not change the set of states
    'base_vqc':      dict(enc='ry', ent='sel',  L=2, reupload=False),
    'encoding_RX':   dict(enc='rx', ent='sel',  L=2, reupload=False),
    'entangle_none': dict(enc='ry', ent='none', L=2, reupload=False),
    'entangle_nn':   dict(enc='ry', ent='nn',   L=2, reupload=False),
    'depth_L4':      dict(enc='ry', ent='sel',  L=4, reupload=False),
    'reupload_L3':   dict(enc='ry', ent='sel',  L=3, reupload=True),
}
CIRCUIT_OF = {'base_vqc': 'base_vqc', 'readout_Z': 'base_vqc', 'readout_X': 'base_vqc', 'angle_linear': 'base_vqc',
              'encoding_RX': 'encoding_RX', 'entangle_none': 'entangle_none', 'entangle_nn': 'entangle_nn',
              'depth_L4': 'depth_L4', 'reupload_L3': 'reupload_L3', 'reupload_L3_fixed': 'reupload_L3'}


def block_states(a, w, enc='ry', ent='sel', L=2, reupload=False):
    B = a.shape[0]
    ranges = [(l % (NQ - 1)) + 1 for l in range(L)] if ent == 'sel' else ([1] * L if ent == 'nn' else None)
    gate = _ry if enc == 'ry' else _rx
    psi = np.zeros((B,) + (2,) * NQ, complex); psi[(slice(None),) + (0,) * NQ] = 1
    R = _rot(w)
    for l in range(L):
        if l == 0 or reupload:
            E = gate(a)
            for q in range(NQ):
                psi = _apply_1q(psi, E[:, q], q)
        for q in range(NQ):
            psi = _apply_1q(psi, R[:, l, q], q)
        if ranges is not None:
            for q in range(NQ):
                psi = _cnot(psi, q, (q + ranges[l]) % NQ)
    return psi.reshape(B, -1)


try:                                   # optional check against PennyLane
    import pennylane as qml
    devq = qml.device('default.qubit', wires=NQ)

    def pl_state(a, w, enc, ent, L, reupload):
        rg = [(l % (NQ - 1)) + 1 for l in range(L)] if ent == 'sel' else [1] * L
        G = qml.RY if enc == 'ry' else qml.RX
        @qml.qnode(devq)
        def circ():
            for l in range(L):
                if l == 0 or reupload:
                    for i in range(NQ):
                        G(a[i], wires=i)
                for i in range(NQ):
                    qml.Rot(w[l, i, 0], w[l, i, 1], w[l, i, 2], wires=i)
                if ent != 'none':
                    for i in range(NQ):
                        qml.CNOT(wires=[i, (i + rg[l]) % NQ])
            return qml.state()
        return np.asarray(circ())
    rng = np.random.default_rng(1); worst = 0.0
    for sp in SPEC.values():
        for _ in range(3):
            a = rng.uniform(-np.pi, np.pi, NQ); w = rng.uniform(0, 2 * np.pi, (sp['L'], NQ, 3))
            worst = max(worst, abs(1 - abs(np.vdot(pl_state(a, w, **sp), block_states(a[None], w[None], **sp)[0]))))
    print(f'PennyLane check: max |1 - |<ref|ours>|| = {worst:.1e}'); assert worst < 1e-10
except ImportError:
    print('PennyLane not installed: simulator check skipped')

D = 2 ** NQ; BINS = 75; edges = np.linspace(0, 1, BINS + 1)
haar_p = (1 - edges[:-1]) ** (D - 1) - (1 - edges[1:]) ** (D - 1)


def kl_to_haar(F):
    p = np.histogram(F, bins=edges)[0] / len(F); m = p > 0
    return float((p[m] * np.log(p[m] / haar_p[m])).sum())


def meyer_wallach(psi):
    t = psi.reshape((-1,) + (2,) * NQ); pur = 0.0
    for q in range(NQ):
        m = np.moveaxis(t, 1 + q, -1).reshape(len(t), -1, 2)
        pur = pur + (np.abs(np.einsum('bri,brj->bij', m, m.conj())) ** 2).sum((1, 2))
    return 2 * (1 - pur / NQ)


def sample(sp, n, rng, data=True):
    a = rng.uniform(-np.pi, np.pi, (n, NQ)) if data else np.zeros((n, NQ))
    return block_states(a, rng.uniform(0, 2 * np.pi, (n, sp['L'], NQ, 3)), **sp)


N_PAIRS, REPS = 5000, 5
rows = []
for name, sp in SPEC.items():
    for data in (True, False):
        for r in range(REPS):
            rg = np.random.default_rng(1000 * r + 7)
            s1, s2 = sample(sp, N_PAIRS, rg, data), sample(sp, N_PAIRS, rg, data)
            F = np.abs(np.einsum('bi,bi->b', s1.conj(), s2)) ** 2
            rows.append(dict(circuit=name, sampled='weights+inputs' if data else 'weights only', rep=r,
                             expressibility=kl_to_haar(F), ent_capability=float(meyer_wallach(s1).mean())))
for r in range(REPS):
    rg = np.random.default_rng(1000 * r + 7)
    def haar(n):
        z = rg.standard_normal((n, D)) + 1j * rg.standard_normal((n, D)); return z / np.linalg.norm(z, axis=1, keepdims=True)
    h1, h2 = haar(N_PAIRS), haar(N_PAIRS)
    rows.append(dict(circuit='Haar random', sampled='-', rep=r, expressibility=kl_to_haar(np.abs(np.einsum('bi,bi->b', h1.conj(), h2)) ** 2),
                     ent_capability=float(meyer_wallach(h1).mean())))
DESC = pd.DataFrame(rows)
DSUM = DESC.groupby(['circuit', 'sampled']).agg(expr=('expressibility', 'mean'), expr_sd=('expressibility', 'std'),
                                                 ent=('ent_capability', 'mean'), ent_sd=('ent_capability', 'std')).reset_index()
print(DSUM.round(4).to_string(index=False))
print('Haar Meyer-Wallach expectation (2^n - 2)/(2^n + 1) =', round((D - 2) / (D + 1), 4))
DESC.to_csv(OUT / 'circuit_descriptors_runs.csv', index=False)
DSUM.to_csv(OUT / 'circuit_descriptors_summary.csv', index=False)

cv = RES / 'ablation_cv.csv'
if cv.exists():
    f1 = pd.read_csv(cv).groupby('head').f1.agg(['mean', 'std']) * 100
    J = DSUM[DSUM.sampled == 'weights+inputs'].set_index('circuit')
    T = pd.DataFrame([dict(variant=v, circuit=c, f1=f1.loc[v, 'mean'], f1_sd=f1.loc[v, 'std'], expr=J.loc[c, 'expr'], ent=J.loc[c, 'ent'])
                      for v, c in CIRCUIT_OF.items()])
    print(T.round(4).to_string(index=False))
    for k in ('expr', 'ent'):
        rho, p = stats.spearmanr(T[k], T.f1); print(f'Spearman(CV macro-F1, {k}) over the 10 variants: rho = {rho:.2f}, p = {p:.2f}')
    T.to_csv(OUT / 'circuit_descriptors_vs_f1.csv', index=False)
else:
    print(cv, 'not found: descriptors not related to accuracy')
