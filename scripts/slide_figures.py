"""Figures for slides 2-5 -> slides/images/.   python scripts/slide_figures.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, 'slides', 'images')
import csv, numpy as np, torch
from grok.metrics import freq_energy, project_out, k_frac
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
BLUE, ORANGE, GRAY, INK, MUTED = '#2F6DB5', '#B45F1E', '#9AA6B8', '#14213D', '#5A6577'
plt.rcParams.update({'font.size': 15, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#C5CCD6', 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.titlesize': 17, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlecolor': INK})

# --- slide 2: grokking curve + what k90 counts
r = list(csv.DictReader(open('runs/stablemax_wd0_seed1/metrics.csv')))
ep = np.array([int(x['epoch']) for x in r]); tr = np.array([float(x['train_acc']) for x in r]); te = np.array([float(x['test_acc']) for x in r])
m = ep >= 100
fig, ax = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw={'wspace': 0.32})
a = ax[0]
a.plot(ep[m], tr[m] * 100, color=GRAY, lw=2.5); a.plot(ep[m], te[m] * 100, color=BLUE, lw=2.5)
a.set_xscale('log'); a.set_ylim(-3, 105); a.set_xlim(100, 80000)
a.set_xlabel('training epoch (log scale)'); a.set_ylabel('accuracy (%)')
a.text(130, 92, 'train: memorized by epoch 200', color=MUTED, fontsize=14)
a.text(1000, 45, 'test: climbs much later', color=BLUE, fontsize=14, fontweight='bold')
a.set_title('Grokking, no weight decay (StableMax, seed 1)')
a.grid(axis='y', color='#E6E9EE', lw=1)

b = ax[1]
def spec(run, ep_):
    W = torch.load(f'runs/{run}/checkpoints/epoch_{ep_:06d}.pt')['layers.0.weight'].numpy()
    W0 = torch.load(f'runs/{run}/checkpoints/epoch_000000.pt')['layers.0.weight'].numpy()
    e = freq_energy(project_out(W, W0)); return e / e.sum()
e_tr = spec('stablemax_wd2_seed1', 80000)
W0 = torch.load('runs/stablemax_wd2_seed1/checkpoints/epoch_000000.pt')['layers.0.weight'].numpy()
e_in = freq_energy(W0); e_in = e_in / e_in.sum()
f = np.arange(1, 57)
b.bar(f - 0.2, e_in * 100, width=0.4, color=GRAY, label=f'random init (k90 = {k_frac(e_in, .9)})')
b.bar(f + 0.2, e_tr * 100, width=0.4, color=BLUE, label=f'separate run, with weight decay, at 80k (k90 = {k_frac(e_tr, .9)})')
b.set_xlabel('Fourier frequency'); b.set_ylabel('share of first-layer energy (%)')
b.set_xlim(0, 57); b.set_ylim(0, 13); b.legend(frameon=False, fontsize=14, loc='upper left', ncol=1)
b.set_title('What k90 counts: frequencies holding 90% of energy')
b.grid(axis='y', color='#E6E9EE', lw=1)
fig.savefig(f'{OUT}/slide2_grok_k90.png', dpi=150, bbox_inches='tight', facecolor='white'); plt.close(fig)

# --- slide 3: sketch of the two predictions
rng = np.random.default_rng(3)
base = np.zeros(56); key = [4, 13, 22, 31, 41, 48]
base[key] = [9, 8, 7, 6.5, 5, 4.5]
noise = rng.uniform(0.6, 1.6, 56); noise[key] = 0
fig, ax = plt.subplots(1, 3, figsize=(16, 3.9), sharey=True, gridspec_kw={'wspace': 0.12})
floor = 0.2 * noise  # a low floor: Prieto's Fig. 12 shows peaks over a nonzero background, not zeros
panels = [('With weight decay', base + floor, BLUE), ('No weight decay: Prieto’s account', base + floor, BLUE),
          ('No weight decay: Nanda’s account', base + noise, BLUE)]
for a, (t, v, c) in zip(ax, panels):
    a.bar(f, v, width=0.75, color=c); a.set_title(t, fontsize=15); a.set_xticks([]); a.set_yticks([])
    a.set_xlim(0, 57)
ax[0].set_ylabel('energy')
for a, lab in zip(ax, ['a few strong frequencies', 'a similar few frequencies', 'same + many extra weak ones']): a.set_xlabel(lab, color=MUTED)
fig.text(0.995, -0.04, 'sketch of our extrapolation from each paper, not data', ha='right', color=INK, fontsize=17, style='italic')
fig.savefig(f'{OUT}/slide3_predictions.png', dpi=150, bbox_inches='tight', facecolor='white'); plt.close(fig)

from grok.data import make_split
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
BLUE, GRAY, INK, MUTED = '#2F6DB5', '#D9DEE6', '#14213D', '#5A6577'
plt.rcParams.update({'font.size': 15, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#C5CCD6', 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.titlesize': 17, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlecolor': INK})
p = 113; d = make_split(seed=0)
M = np.zeros((p, p)); pr = d['pairs'][d['train_idx']]; M[pr[:, 0], pr[:, 1]] = 1
A, B = np.meshgrid(np.arange(p), np.arange(p), indexing='ij'); L = (A + B) % p

fig, ax = plt.subplots(1, 2, figsize=(15, 6.6), gridspec_kw={'wspace': 0.22})
a = ax[0]
a.imshow(M, origin='lower', cmap=ListedColormap([GRAY, BLUE]), interpolation='nearest')
a.set_xlabel('b'); a.set_ylabel('a'); a.set_title('Which pairs are training (seed 0)')
a.legend(handles=[Patch(color=BLUE, label='train  5,107'), Patch(color=GRAY, label='test  7,662')],
         loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=15)
b = ax[1]
im = b.imshow(L, origin='lower', cmap='Blues', interpolation='nearest')
b.set_xlabel('b'); b.set_ylabel('a'); b.set_title('Label y = (a + b) mod 113')
cb = fig.colorbar(im, ax=b, fraction=0.046, pad=0.03); cb.set_label('label y', color=INK); cb.outline.set_visible(False)
b.annotate('wraps back to 0\nwhen a + b = 113', xy=(70, 43), xytext=(60, 92), color=INK, fontsize=14,
           arrowprops=dict(arrowstyle='->', color=INK), bbox=dict(boxstyle='round', fc='white', ec='none', alpha=0.85))
fig.savefig(f'{OUT}/slide4_split_labels.png', dpi=150, bbox_inches='tight', facecolor='white'); plt.close(fig)

cnt = np.bincount(d['y_train'].numpy(), minlength=p)
fig, a = plt.subplots(figsize=(11, 5.2))
a.bar(np.arange(p), cnt, width=0.75, color=BLUE)
a.axhline(cnt.mean(), color=INK, lw=1.5, ls='--')
a.text(p + 1, cnt.mean(), f'average {cnt.mean():.1f}', va='center', color=INK, fontsize=14)
a.set_xlim(-1, p); a.set_ylim(0, 62); a.set_xlabel('label y (113 classes)'); a.set_ylabel('training pairs')
a.set_title(f'Training examples per class: {cnt.min()} to {cnt.max()}')
a.grid(axis='y', color='#E6E9EE', lw=1); a.set_axisbelow(True)
fig.savefig(f'{OUT}/slide5_label_counts.png', dpi=150, bbox_inches='tight', facecolor='white'); plt.close(fig)
print(cnt.min(), cnt.max(), cnt.mean())

# --- slide 7: k90 endpoints (same toy as data_figures.py)
torch.manual_seed(0)
specs = []
for s in range(5):
    torch.manual_seed(s)
    specs.append(freq_energy(torch.nn.Linear(226, 200, bias=False).weight.detach().numpy().astype(np.float64)))
init_k = sorted({k_frac(e, .9) for e in specs})
e_init = np.mean([e / e.sum() for e in specs], 0)
rng = np.random.RandomState(0)
cols = [np.cos(2 * np.pi * fq * np.arange(p) / p + rng.uniform(0, 2 * np.pi)) for fq in [14, 35, 41, 42, 52] for _ in range(40)]
e_toy = freq_energy(np.concatenate([np.array(cols), np.array(cols)], axis=1))
assert init_k == [50] and k_frac(e_toy, .9) == 5
fig, a = plt.subplots(figsize=(8.6, 4))
fr = np.arange(1, 57)
a.bar(fr, e_init * 100, width=0.72, color='#9AA6B8', label='random init, 5 seeds (k90 = 50)')
a.bar(fr, e_toy / e_toy.sum() * 100, width=0.72, color='#2F6DB5', label='toy built from 5 frequencies (k90 = 5)')
a.set_xlim(0, 57); a.set_ylim(0, 30); a.set_xlabel('Fourier frequency'); a.set_ylabel('share of energy (%)')
a.legend(frameon=False, fontsize=14, loc='upper left'); a.grid(axis='y', color='#E6E9EE', lw=1); a.set_axisbelow(True)
a.set_title('Sanity check: k90 separates dense from sparse')
fig.savefig(f'{OUT}/slide7_k90_check.png', dpi=150, bbox_inches='tight', facecolor='white'); plt.close(fig)

# --- slide 8: seed 0 curves, all five setups (palette passes scripts/validate_palette.js from the dataviz method)
ARMS8 = [('softmax_wd2', 'Softmax + WD', '#2F6DB5', '-'), ('stablemax_wd0', 'StableMax, λ = 0', '#C2571A', '-'),
         ('stablemax_wd2', 'StableMax + WD', '#3F9E6B', '-'), ('ortho_softmax', '⊥AdamW', '#8A5CB8', '-'),
         ('softmax_wd0', 'Softmax, λ = 0 (control)', '#7F8A9B', '--')]
fig, ax = plt.subplots(1, 2, figsize=(11.2, 3.75), gridspec_kw={'wspace': 0.2})
for key, lab, c, ls in ARMS8:
    rr = list(csv.DictReader(open(f'runs/{key}_seed0/metrics.csv')))[1:]
    x = [int(q['epoch']) for q in rr]
    ax[0].plot(x, [float(q['test_acc']) * 100 for q in rr], color=c, ls=ls, lw=2, label=lab)
    ax[1].plot(x, [float(q['k90']) for q in rr], color=c, ls=ls, lw=2)
ax[0].set_title('Test accuracy (%), seed 0'); ax[0].set_ylim(-3, 105)
ax[1].set_title('k90, seed 0 (lower = sparser)'); ax[1].set_ylim(0, 57)
for a in ax:
    a.set_xscale('log'); a.set_xlim(100, 80000); a.set_xlabel('training epoch (log scale)'); a.grid(axis='y', color='#E6E9EE', lw=1)
fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 1.13), ncol=5, frameon=False, fontsize=12.5, columnspacing=1.2, handlelength=1.6)
fig.savefig(f'{OUT}/slide8_curves.png', dpi=150, bbox_inches='tight', facecolor='white'); plt.close(fig)
