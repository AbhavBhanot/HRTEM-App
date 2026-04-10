"""
HRTEM / SAED Bravais Lattice Classifier
Streamlit Cloud deployment — full pipeline (data gen → SSL → fine-tune → inference)
"""

import os
import io
import glob
import json
import time
import random
import warnings
import itertools
import functools
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader, random_split, ConcatDataset
from scipy.ndimage import gaussian_filter
from skimage.feature import blob_log
from skimage.filters import gaussian
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.manifold import TSNE
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HRTEM / SAED Bravais Lattice Classifier",
    page_icon="🔬",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
# Global constants
# ─────────────────────────────────────────────────────────────────────────────
BRAVAIS_LABELS = {
    'cP':  0, 'cI':  1, 'cF':  2,
    'tP':  3, 'tI':  4,
    'oP':  5, 'oI':  6, 'oF':  7, 'oC':  8,
    'hP':  9, 'hR': 10,
    'mP': 11, 'mC': 12,
    'aP': 13,
}
LABEL_TO_BRAVAIS = {v: k for k, v in BRAVAIS_LABELS.items()}
N_CLASSES   = len(BRAVAIS_LABELS)
TOP_N       = 8
N_PAIRS     = TOP_N * (TOP_N - 1) // 2
PHYS_DIM    = 128
IMG_SIZE    = 128
FEAT_DIM    = 512
PROJ_DIM    = 128
SSL_TEMP    = 0.07
BATCH_SIZE  = 32
FOLD_TO_IDX = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4}

_CUBIC_ALLOWED = np.array([1,2,3,4,5,6,8,9,10,11,12,13,14,16], dtype=np.float32)
_TETRAG_H2K2   = np.array([1,1,2,4,1,2,5,4,2,5], dtype=np.float32)
_TETRAG_L2     = np.array([0,1,0,0,1,1,0,1,4,1], dtype=np.float32)
_HEX_HHK       = np.array([1,3,4,7,9,12,13], dtype=np.float32)
_ORTHO_RATIOS  = np.array([1.0,1.22,1.41,1.63,1.73,2.0,2.24,2.45,2.65,2.83], dtype=np.float32)
_MONO_RATIOS   = np.array([1.0,1.15,1.41,1.52,1.73,2.0,2.08,2.31,2.45,2.65], dtype=np.float32)
_TRIC_RATIOS   = np.array([1.0,1.10,1.25,1.40,1.58,1.78,2.0,2.24,2.50,2.80], dtype=np.float32)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Persistent data/model directories (survive between reruns on same session)
DATA_ROOT     = Path("hrtem_data")
LABELED_DIR   = DATA_ROOT / "labeled"
UNLABELED_DIR = DATA_ROOT / "unlabeled"
MODEL_DIR     = DATA_ROOT / "models"
for d in [LABELED_DIR, UNLABELED_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SSL_ENCODER_PATH = str(MODEL_DIR / "encoder_ssl.pt")
CLF_PATH         = str(MODEL_DIR / "best_clf.pt")

# ─────────────────────────────────────────────────────────────────────────────
# Physics helpers
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_saed(image):
    img = image.astype(np.float32)
    if img.ndim == 3:
        img = img.mean(axis=2)
    img = gaussian(img, sigma=1.0, preserve_range=True)
    img = np.log(img + 1e-6)
    mn, mx = img.min(), img.max()
    return (img - mn) / (mx - mn + 1e-6)

def detect_spots(img_pp, min_sigma=1.5, max_sigma=5.0,
                 num_sigma=8, threshold=0.08, exclude_centre_r=8):
    H, W = img_pp.shape
    cy, cx = H / 2, W / 2
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        blobs = blob_log(img_pp, min_sigma=min_sigma, max_sigma=max_sigma,
                         num_sigma=num_sigma, threshold=threshold)
    if len(blobs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    dist  = np.sqrt((blobs[:, 0] - cy)**2 + (blobs[:, 1] - cx)**2)
    blobs = blobs[dist > exclude_centre_r]
    if len(blobs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    intensities = np.array([img_pp[int(b[0]), int(b[1])] for b in blobs])
    return blobs[np.argsort(intensities)[::-1]].astype(np.float32)

def compute_geometry(spots, image_size=IMG_SIZE):
    if len(spots) == 0:
        return {'R': np.array([]), 'positions': np.array([]), 'ratios': np.array([])}
    cy = cx = image_size / 2
    rows, cols = spots[:, 0], spots[:, 1]
    R_norm    = np.sqrt((rows - cy)**2 + (cols - cx)**2) / (image_size / 2)
    positions = np.stack([(rows - cy) / (image_size / 2),
                          (cols - cx) / (image_size / 2)], axis=1)
    ratios = [
        max(R_norm[i], R_norm[j]) / min(R_norm[i], R_norm[j])
        for i in range(len(R_norm))
        for j in range(i + 1, len(R_norm))
        if R_norm[i] > 1e-6 and R_norm[j] > 1e-6
    ]
    return {
        'R': R_norm.astype(np.float32),
        'positions': positions.astype(np.float32),
        'ratios': np.array(ratios, dtype=np.float32)
    }

def compute_angles(positions):
    if len(positions) < 2:
        return np.array([], dtype=np.float32)
    angles = []
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            g1, g2 = positions[i], positions[j]
            n1, n2 = np.linalg.norm(g1), np.linalg.norm(g2)
            if n1 > 1e-6 and n2 > 1e-6:
                cos_t = np.clip(np.dot(g1, g2) / (n1 * n2), -1.0, 1.0)
                angles.append(np.degrees(np.arccos(cos_t)))
    return np.array(angles, dtype=np.float32)

def detect_fold(angles_deg, tolerance=8.0):
    if len(angles_deg) == 0:
        return 1
    canonical = {6: 60.0, 4: 90.0, 3: 120.0, 2: 180.0}
    votes = {f: 0 for f in canonical}
    for angle in angles_deg:
        for fold, base in canonical.items():
            rem = angle % base
            if rem < tolerance or (base - rem) < tolerance:
                votes[fold] += 1
    best = max(votes, key=votes.get)
    return best if votes[best] > 0 else 1

def compute_system_residuals(ratios):
    if len(ratios) == 0:
        return np.ones(7, dtype=np.float32)
    obs = np.sort(ratios)

    def _res(theo):
        theo = np.sort(theo)
        return np.mean([np.abs(theo - r).min() for r in obs])

    cub = np.sqrt(_CUBIC_ALLOWED[:, None] / _CUBIC_ALLOWED[None, :])
    cub = cub[cub > 1.0].flatten()
    ca = 1.5
    td2 = _TETRAG_H2K2 + _TETRAG_L2 / (ca**2)
    tet = np.sqrt(td2[:, None] / td2[None, :])
    tet = tet[tet > 1.0].flatten()
    ca_h = 1.633
    hd2 = (4/3) * _HEX_HHK + np.array([0,0,1,0,0,0,1], dtype=np.float32) / (ca_h**2)
    hex_ = np.sqrt(hd2[:, None] / hd2[None, :])
    hex_ = hex_[hex_ > 1.0].flatten()
    tri6 = np.array([1, 3, 4, 7, 9, 12], dtype=np.float32)
    tri  = np.sqrt(tri6[:, None] / tri6[None, :])
    tri  = tri[tri > 1.0].flatten()

    res = np.array([
        _res(cub), _res(tet), _res(hex_), _res(_ORTHO_RATIOS),
        _res(tri),  _res(_MONO_RATIOS),   _res(_TRIC_RATIOS)
    ], dtype=np.float32)
    mx = res.max()
    return res / mx if mx > 1e-6 else res

def extract_physics_features(image, image_size=IMG_SIZE, top_n=TOP_N):
    img_pp  = preprocess_saed(image)
    spots   = detect_spots(img_pp, exclude_centre_r=int(image_size * 0.06))[:top_n]
    n_spots = len(spots)
    geom    = compute_geometry(spots, image_size)
    R, positions, ratios = geom['R'], geom['positions'], geom['ratios']
    angles_deg = compute_angles(positions)
    fold       = detect_fold(angles_deg)
    residuals  = compute_system_residuals(ratios)

    def _pad(arr, n):
        arr = arr[:n] if len(arr) >= n else np.concatenate(
            [arr, np.zeros(n - len(arr), dtype=np.float32)])
        return arr

    gx = positions[:, 1] if len(positions) > 0 else np.array([], dtype=np.float32)
    gy = positions[:, 0] if len(positions) > 0 else np.array([], dtype=np.float32)
    fold_oh = np.zeros(5, dtype=np.float32)
    fold_oh[FOLD_TO_IDX.get(fold, 0)] = 1.0
    stats = np.array([
        n_spots / top_n,
        R.mean()          if len(R) > 0      else 0.0,
        R.std()           if len(R) > 1      else 0.0,
        ratios.mean()     if len(ratios) > 0 else 0.0,
        ratios.std()      if len(ratios) > 1 else 0.0,
        angles_deg.mean() / 180.0 if len(angles_deg) > 0 else 0.0,
    ], dtype=np.float32)
    raw  = np.concatenate([
        _pad(R, top_n), _pad(gx, top_n), _pad(gy, top_n),
        _pad(ratios, N_PAIRS), _pad(angles_deg / 180.0, N_PAIRS),
        fold_oh, residuals, stats
    ])
    feat = np.zeros(PHYS_DIM, dtype=np.float32)
    feat[:len(raw)] = raw
    return feat

# ─────────────────────────────────────────────────────────────────────────────
# SAED simulator
# ─────────────────────────────────────────────────────────────────────────────
@functools.lru_cache(maxsize=16)
def _gauss_kernel(sigma, size=IMG_SIZE):
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return k / k.sum()

def _allowed_reflections(lattice_type, hkl_range=4):
    all_hkl = list(itertools.product(range(-hkl_range, hkl_range+1), repeat=3))
    all_hkl = [t for t in all_hkl if any(v != 0 for v in t)]
    rules = {
        'cP': lambda h,k,l: True,
        'cI': lambda h,k,l: (h+k+l) % 2 == 0,
        'cF': lambda h,k,l: len({h%2, k%2, l%2}) == 1,
        'tP': lambda h,k,l: True,
        'tI': lambda h,k,l: (h+k+l) % 2 == 0,
        'oP': lambda h,k,l: True,
        'oI': lambda h,k,l: (h+k+l) % 2 == 0,
        'oF': lambda h,k,l: len({h%2, k%2, l%2}) == 1,
        'oC': lambda h,k,l: (h+k) % 2 == 0,
        'hP': lambda h,k,l: not (-h-k == l and h != 0),
        'hR': lambda h,k,l: (-h+k+l) % 3 == 0,
        'mP': lambda h,k,l: True,
        'mC': lambda h,k,l: (h+k) % 2 == 0,
        'aP': lambda h,k,l: True,
    }
    rule = rules[lattice_type]
    return [(h,k,l) for h,k,l in all_hkl if rule(h,k,l)]

_ALLOWED_CACHE = {lt: np.array(_allowed_reflections(lt), dtype=np.float32)
                  for lt in BRAVAIS_LABELS}

def _lattice_params(lattice_type, rng):
    if lattice_type.startswith('c'):
        a = rng.uniform(3.5, 5.5); return a, a, a, 90., 90., 90.
    elif lattice_type.startswith('t'):
        a = rng.uniform(3.5, 5.5); c = rng.uniform(4.0, 8.0); return a, a, c, 90., 90., 90.
    elif lattice_type.startswith('o'):
        a = rng.uniform(3.5, 5.5); b = rng.uniform(4.0, 7.0); c = rng.uniform(5.0, 9.0)
        return a, b, c, 90., 90., 90.
    elif lattice_type == 'hP':
        a = rng.uniform(3.0, 5.0); c = rng.uniform(4.0, 8.0); return a, a, c, 90., 90., 120.
    elif lattice_type == 'hR':
        a = rng.uniform(3.5, 6.0); alpha = rng.uniform(55., 80.); return a, a, a, alpha, alpha, alpha
    elif lattice_type.startswith('m'):
        a = rng.uniform(3.5, 6.0); b = rng.uniform(4.0, 7.0)
        c = rng.uniform(5.0, 9.0); beta = rng.uniform(95., 125.); return a, b, c, 90., beta, 90.
    else:
        a = rng.uniform(3.5, 6.0); b = rng.uniform(4.0, 7.0); c = rng.uniform(5.0, 9.0)
        al = rng.uniform(70., 110.); be = rng.uniform(75., 115.); ga = rng.uniform(70., 110.)
        return a, b, c, al, be, ga

def _metric_tensor(a, b, c, alpha, beta, gamma):
    al = np.radians(alpha); be = np.radians(beta); ga = np.radians(gamma)
    return np.array([
        [a*a,             a*b*np.cos(ga), a*c*np.cos(be)],
        [a*b*np.cos(ga),  b*b,            b*c*np.cos(al)],
        [a*c*np.cos(be),  b*c*np.cos(al), c*c]
    ], dtype=np.float64)

def simulate_saed(lattice_type, rng=None, image_size=IMG_SIZE, noise_level=0.04, psf_sigma=2.0):
    if rng is None:
        rng = np.random.default_rng()
    a, b, c, al, be, ga = _lattice_params(lattice_type, rng)
    G = _metric_tensor(a, b, c, al, be, ga)
    G_inv = np.linalg.inv(G)
    rot = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    if np.linalg.det(rot) < 0: rot[:, 0] *= -1
    e1, e2 = rot[0], rot[1]
    hkl    = _ALLOWED_CACHE[lattice_type]
    g_frac = hkl @ G_inv.T
    xs = g_frac @ e1; ys = g_frac @ e2
    d_inv_sq = np.einsum('ni,ij,nj->n', hkl, G_inv, hkl)
    d_vals   = 1.0 / np.sqrt(np.maximum(d_inv_sq, 1e-12))
    half  = image_size // 2
    max_r = np.sqrt(xs**2 + ys**2).max()
    if max_r < 1e-8: max_r = 1.0
    scale = half * 0.72 / max_r
    all_xs = np.concatenate([xs, -xs]) * scale + half
    all_ys = np.concatenate([ys, -ys]) * scale + half
    intens = np.concatenate([d_vals, d_vals]) ** 2
    intens *= rng.uniform(0.6, 1.0, size=intens.shape)
    pxi = np.round(all_xs).astype(int); pyi = np.round(all_ys).astype(int)
    mask = (pxi >= 0) & (pxi < image_size) & (pyi >= 0) & (pyi < image_size)
    pxi, pyi, intens = pxi[mask], pyi[mask], intens[mask]
    img = np.zeros((image_size, image_size), dtype=np.float32)
    np.add.at(img, (pyi, pxi), intens)
    img[half, half] += intens.max() * 3.0
    sig = psf_sigma + rng.uniform(-0.3, 0.3)
    img = gaussian_filter(img, sigma=sig)
    img += rng.normal(0, noise_level * (img.max() + 1e-6), img.shape).astype(np.float32)
    img  = np.clip(img, 0, None)
    mn, mx = img.min(), img.max()
    img = (img - mn) / (mx - mn + 1e-8)
    d_sorted = sorted(d_vals.tolist(), reverse=True)[:20]
    valid_xy = np.stack([xs[mask[:len(xs)]], ys[mask[:len(xs)]]], axis=1)
    alpha_angles = []
    if len(valid_xy) >= 2:
        norms = np.linalg.norm(valid_xy, axis=1, keepdims=True) + 1e-8
        vn    = valid_xy / norms
        for i in range(min(len(vn), 8)):
            for j in range(i+1, min(len(vn), 8)):
                cos_a = np.clip(vn[i] @ vn[j], -1, 1)
                alpha_angles.append(float(np.degrees(np.arccos(cos_a))))
    return {'image': img.astype(np.float32), 'label': BRAVAIS_LABELS[lattice_type],
            'lattice': lattice_type, 'd_spacings': d_sorted, 'alpha_angles': alpha_angles}

# ─────────────────────────────────────────────────────────────────────────────
# FFT helper
# ─────────────────────────────────────────────────────────────────────────────
def add_fft_channel(img_tensor):
    fft_mag = torch.log(torch.abs(torch.fft.fftshift(torch.fft.fft2(img_tensor))) + 1e-6)
    fft_mag = (fft_mag - fft_mag.min()) / (fft_mag.max() - fft_mag.min() + 1e-6)
    return torch.cat([img_tensor, fft_mag], dim=0)

# ─────────────────────────────────────────────────────────────────────────────
# Augmentation
# ─────────────────────────────────────────────────────────────────────────────
class SAEDAugment:
    def __init__(self, strong=False):
        self.strong = strong
    def __call__(self, img):
        t = torch.from_numpy(img).unsqueeze(0).float()
        angle = random.uniform(0, 360)
        t = TF.rotate(t, angle)
        if random.random() > 0.5: t = TF.hflip(t)
        if random.random() > 0.5: t = TF.vflip(t)
        if self.strong:
            t = (t + 0.02 * torch.randn_like(t)).clamp(0, 1)
            t = TF.adjust_brightness(t, 1.0 + random.uniform(-0.2, 0.2))
            t = TF.adjust_contrast(t, 1.0 + random.uniform(-0.2, 0.2)).clamp(0, 1)
        return add_fft_channel(t)

# ─────────────────────────────────────────────────────────────────────────────
# Datasets
# ─────────────────────────────────────────────────────────────────────────────
class LabeledSAEDDataset(Dataset):
    def __init__(self, directory, augment=True):
        self.files = sorted(glob.glob(os.path.join(str(directory), '*.pt')))
        self.aug   = SAEDAugment(strong=augment)
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        d     = torch.load(self.files[idx], weights_only=False)
        img   = d['image']
        label = int(d['label'])
        phys  = extract_physics_features(img)
        x     = self.aug(img)
        return x, torch.from_numpy(phys), torch.tensor(label, dtype=torch.long)

class UnlabeledSAEDDataset(Dataset):
    def __init__(self, directory, n_per_class=80):
        all_files = sorted(glob.glob(os.path.join(str(directory), '*.pt')))
        groups = defaultdict(list)
        for f in all_files:
            prefix = os.path.basename(f)[:2]
            groups[prefix].append(f)
        sampled = []
        rng = np.random.default_rng(0)
        for prefix, flist in groups.items():
            chosen = rng.choice(flist, size=min(n_per_class, len(flist)), replace=False)
            sampled.extend(chosen)
        self.files = sampled
        self.aug   = SAEDAugment(strong=True)
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        d    = torch.load(self.files[idx], weights_only=False)
        img  = d['image']
        phys = extract_physics_features(img)
        return self.aug(img), self.aug(img), torch.from_numpy(phys)

class CombinedForSSL(Dataset):
    def __init__(self, lab_ds):
        self.lab_ds = lab_ds
        self.aug    = SAEDAugment(strong=True)
    def __len__(self): return len(self.lab_ds)
    def __getitem__(self, idx):
        d    = torch.load(self.lab_ds.files[idx], weights_only=False)
        img  = d['image']
        phys = extract_physics_features(img)
        return self.aug(img), self.aug(img), torch.from_numpy(phys)

class NoAugWrapper(Dataset):
    def __init__(self, subset):
        self.subset = subset
        self.aug    = SAEDAugment(strong=False)
    def __len__(self): return len(self.subset)
    def __getitem__(self, idx):
        return self.subset[idx]

# ─────────────────────────────────────────────────────────────────────────────
# Model architecture
# ─────────────────────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch),
        )
        self.act = nn.GELU()
    def forward(self, x): return self.act(x + self.block(x))

class Encoder(nn.Module):
    def __init__(self, in_channels=2, feat_dim=FEAT_DIM):
        super().__init__()
        self.stem   = nn.Sequential(nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False),
                                    nn.BatchNorm2d(64), nn.GELU(), nn.MaxPool2d(2))
        self.layer1 = nn.Sequential(ResBlock(64),  ResBlock(64))
        self.down1  = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
                                    nn.BatchNorm2d(128), nn.GELU())
        self.layer2 = nn.Sequential(ResBlock(128), ResBlock(128))
        self.down2  = nn.Sequential(nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
                                    nn.BatchNorm2d(256), nn.GELU())
        self.layer3 = nn.Sequential(ResBlock(256), ResBlock(256))
        self.down3  = nn.Sequential(nn.Conv2d(256, feat_dim, 3, stride=2, padding=1, bias=False),
                                    nn.BatchNorm2d(feat_dim), nn.GELU())
        self.pool     = nn.AdaptiveAvgPool2d(1)
        self.feat_dim = feat_dim
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.down1(x)
        x = self.layer2(x); x = self.down2(x)
        x = self.layer3(x); x = self.down3(x)
        return self.pool(x).view(x.size(0), -1)

class ProjectionHead(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, proj_dim=PROJ_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.BatchNorm1d(feat_dim), nn.GELU(),
                                 nn.Linear(feat_dim, proj_dim))
    def forward(self, x): return F.normalize(self.net(x), dim=1)

class Classifier(nn.Module):
    def __init__(self, encoder, phys_dim=PHYS_DIM, n_classes=N_CLASSES):
        super().__init__()
        self.encoder  = encoder
        self.phys_net = nn.Sequential(nn.Linear(phys_dim, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.3),
                                      nn.Linear(256, 128), nn.GELU())
        fused_dim = encoder.feat_dim + 128
        self.head = nn.Sequential(nn.Linear(fused_dim, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.4),
                                  nn.Linear(512, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.3),
                                  nn.Linear(256, n_classes))
    def forward(self, x, phys):
        return self.head(torch.cat([self.encoder(x), self.phys_net(phys)], dim=1))

class NTXentLoss(nn.Module):
    def __init__(self, temperature=SSL_TEMP):
        super().__init__()
        self.T = temperature
    def forward(self, z1, z2):
        B = z1.size(0)
        z = torch.cat([z1, z2], dim=0)
        sim = torch.mm(z, z.T) / self.T
        mask = torch.eye(2*B, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask, -1e9)
        targets = torch.arange(B, device=z.device)
        targets = torch.cat([targets + B, targets])
        return F.cross_entropy(sim, targets)

# ─────────────────────────────────────────────────────────────────────────────
# Inference helper
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_classifier():
    if not os.path.exists(CLF_PATH):
        return None, None
    encoder = Encoder(in_channels=2, feat_dim=FEAT_DIM).to(DEVICE)
    clf     = Classifier(encoder, phys_dim=PHYS_DIM, n_classes=N_CLASSES).to(DEVICE)
    clf.load_state_dict(torch.load(CLF_PATH, map_location=DEVICE))
    clf.eval()
    return clf, encoder

def predict_image(img_array, clf, encoder):
    """img_array: numpy (H,W) float32 [0,1]"""
    phys     = extract_physics_features(img_array)
    pp_img   = preprocess_saed(img_array)
    spots    = detect_spots(pp_img)[:TOP_N]
    geom     = compute_geometry(spots)
    angles   = compute_angles(geom['positions'])
    residuals= compute_system_residuals(geom['ratios'])
    fold     = detect_fold(angles)

    x_t = add_fft_channel(torch.from_numpy(img_array).unsqueeze(0).float()).unsqueeze(0).to(DEVICE)
    p_t = torch.from_numpy(phys).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = clf(x_t, p_t)
        probs  = F.softmax(logits, dim=1).squeeze().cpu().numpy()
    pred_idx   = probs.argmax()
    pred_name  = LABEL_TO_BRAVAIS[int(pred_idx)]
    confidence = float(probs[pred_idx])
    top3 = sorted(enumerate(probs), key=lambda t: t[1], reverse=True)[:3]

    return {
        'pred_name': pred_name, 'confidence': confidence, 'probs': probs,
        'top3': top3, 'spots': spots, 'fold': fold, 'angles': angles,
        'ratios': geom['ratios'], 'residuals': residuals, 'phys': phys,
    }

# ─────────────────────────────────────────────────────────────────────────────
# Streamlit UI
# ─────────────────────────────────────────────────────────────────────────────
st.title("🔬 HRTEM / SAED Bravais Lattice Classifier")
st.markdown(
    "**AI-based recognition of SAED patterns for all 14 Bravais lattices** — "
    "SimCLR self-supervised pre-training + physics-fused fine-tuning."
)

tabs = st.tabs(["🧪 Predict", "⚙️ Train Model", "📊 Evaluate", "ℹ️ About"])

# ─── Tab 1: Predict ───────────────────────────────────────────────────────────
with tabs[0]:
    st.header("Classify a SAED / HRTEM Image")

    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.subheader("Input")
        mode = st.radio("Source", ["Upload image", "Generate simulated pattern"])

        img_array = None

        if mode == "Upload image":
            uploaded = st.file_uploader("PNG / JPG / TIFF", type=["png","jpg","jpeg","tif","tiff"])
            if uploaded:
                raw = np.array(Image.open(uploaded).convert('L').resize((IMG_SIZE, IMG_SIZE)),
                               dtype=np.float32)
                mn, mx = raw.min(), raw.max()
                img_array = (raw - mn) / (mx - mn + 1e-8)
                st.image(img_array, caption="Input (grayscale, 128×128)", use_column_width=True)
        else:
            lattice_choice = st.selectbox("Lattice type", list(BRAVAIS_LABELS.keys()))
            noise = st.slider("Noise level", 0.01, 0.15, 0.04)
            if st.button("Generate pattern"):
                with st.spinner("Simulating SAED pattern…"):
                    rng = np.random.default_rng()
                    sample = simulate_saed(lattice_choice, rng=rng, noise_level=noise)
                    img_array = sample['image']
                    st.session_state['sim_sample'] = sample
            if 'sim_sample' in st.session_state:
                img_array = st.session_state['sim_sample']['image']
                st.image(img_array, caption=f"Simulated {st.session_state['sim_sample']['lattice']}",
                         use_column_width=True)

    with col_right:
        st.subheader("Results")
        if img_array is not None:
            clf, encoder = load_classifier()
            if clf is None:
                st.warning("⚠️ No trained model found. Please train the model first in the **Train Model** tab.")
            else:
                with st.spinner("Running inference…"):
                    result = predict_image(img_array, clf, encoder)

                pred   = result['pred_name']
                conf   = result['confidence']
                probs  = result['probs']
                spots  = result['spots']
                fold   = result['fold']
                angles = result['angles']
                ratios = result['ratios']
                residuals = result['residuals']

                # Top result
                col_a, col_b = st.columns(2)
                col_a.metric("Predicted Lattice", pred)
                col_b.metric("Confidence", f"{conf:.1%}")

                # Top-3
                st.markdown("**Top-3 predictions:**")
                for rank, (idx, prob) in enumerate(result['top3'], 1):
                    st.write(f"{rank}. **{LABEL_TO_BRAVAIS[int(idx)]}** — {prob:.4f}")

                # Physics summary
                with st.expander("Physics features"):
                    st.write(f"**Detected fold symmetry:** {fold}-fold")
                    if len(ratios) > 0:
                        st.write(f"**d-spacing ratios (top-5):** {[f'{r:.3f}' for r in ratios[:5]]}")
                    if len(angles) > 0:
                        st.write(f"**α angles (top-5, °):** {[f'{a:.1f}' for a in angles[:5]]}")

                # Plots
                fig, axes = plt.subplots(1, 3, figsize=(14, 4))

                # 1. SAED with spots
                axes[0].imshow(img_array, cmap='gray')
                axes[0].set_title("Input SAED")
                axes[0].axis('off')
                if len(spots) > 0:
                    half = IMG_SIZE / 2
                    axes[0].scatter(spots[:,1], spots[:,0], s=60,
                                    edgecolors='lime', facecolors='none', linewidths=1.5)
                    axes[0].plot(half, half, 'r+', markersize=12, markeredgewidth=2)

                # 2. Class probs
                names  = list(BRAVAIS_LABELS.keys())
                colors = ['#F44336' if n == pred else '#2196F3' for n in names]
                axes[1].barh(names, probs, color=colors)
                axes[1].axvline(0.5, color='gray', linestyle='--', lw=1)
                axes[1].set_xlabel("Probability")
                axes[1].set_title("Class Probabilities")
                axes[1].set_xlim(0, 1)

                # 3. Crystal system residuals
                sys_names = ['Cubic','Tetrag','Hexag','Ortho','Trigon','Mono','Tri']
                axes[2].bar(sys_names, residuals, color='#9C27B0', alpha=0.7)
                axes[2].set_title("System Residuals\n(lower = better match)")
                axes[2].set_ylabel("Normalised residual")
                axes[2].tick_params(axis='x', rotation=45)

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                # log-FFT visualisation
                fft_vis = torch.log(torch.abs(torch.fft.fftshift(
                    torch.fft.fft2(torch.from_numpy(img_array).unsqueeze(0)))) + 1e-6).squeeze().numpy()
                fig2, ax2 = plt.subplots(figsize=(4, 4))
                ax2.imshow(fft_vis, cmap='hot')
                ax2.set_title("log-FFT Magnitude"); ax2.axis('off')
                st.pyplot(fig2)
                plt.close(fig2)
        else:
            st.info("Upload an image or generate a simulated pattern to get started.")

# ─── Tab 2: Train ─────────────────────────────────────────────────────────────
with tabs[1]:
    st.header("Train the Classifier")
    st.markdown(
        "This tab runs the full pipeline: **data generation → SSL pre-training → supervised fine-tuning**. "
        "Training can take several minutes on CPU — run on GPU for best performance."
    )

    with st.expander("Hyperparameters", expanded=True):
        col1, col2, col3 = st.columns(3)
        n_labeled   = col1.number_input("Labeled per class",   min_value=10,  max_value=200, value=40)
        n_unlabeled = col2.number_input("Unlabeled per class", min_value=20,  max_value=500, value=80)
        ssl_epochs  = col3.number_input("SSL epochs",          min_value=5,   max_value=100, value=20)
        col4, col5, col6 = st.columns(3)
        ft_epochs   = col4.number_input("Fine-tune epochs",    min_value=5,   max_value=150, value=30)
        batch_size  = col5.number_input("Batch size",          min_value=8,   max_value=128, value=32)
        regen       = col6.checkbox("Force re-generate data",  value=False)

    run_btn = st.button("🚀 Start Training", type="primary")

    if run_btn:
        import torch.optim as optim

        log_area  = st.empty()
        prog_bar  = st.progress(0)
        log_lines = []

        def log(msg):
            log_lines.append(msg)
            log_area.text("\n".join(log_lines[-30:]))

        # ── Step 1: Generate data ──
        log("=== Step 1/3: Generating SAED patterns ===")
        total_labeled   = N_CLASSES * n_labeled
        total_unlabeled = N_CLASSES * n_unlabeled
        have_labeled    = len(glob.glob(str(LABELED_DIR / "*.pt")))
        have_unlabeled  = len(glob.glob(str(UNLABELED_DIR / "*.pt")))

        tasks = []
        if regen or have_labeled < total_labeled or have_unlabeled < total_unlabeled:
            if regen:
                import shutil
                shutil.rmtree(str(LABELED_DIR),   ignore_errors=True); LABELED_DIR.mkdir()
                shutil.rmtree(str(UNLABELED_DIR), ignore_errors=True); UNLABELED_DIR.mkdir()
            base_seed = 10000
            for split, n_per_class, directory in [
                ('labeled',   n_labeled,   LABELED_DIR),
                ('unlabeled', n_unlabeled, UNLABELED_DIR),
            ]:
                for lt in BRAVAIS_LABELS:
                    for idx in range(1, n_per_class + 1):
                        fname = directory / f"{lt}_{idx:04d}.pt"
                        if not fname.exists():
                            seed = base_seed + hash((split, lt, idx)) % (2**31)
                            tasks.append((lt, idx, split, seed, directory))
                        base_seed += 1

        if tasks:
            log(f"Generating {len(tasks)} patterns…")
            for i, (lt, idx, split, seed, directory) in enumerate(tasks):
                rng_    = np.random.default_rng(seed)
                sample  = simulate_saed(lt, rng=rng_)
                if split == 'unlabeled':
                    sample.pop('label', None); sample.pop('lattice', None)
                torch.save(sample, str(directory / f"{lt}_{idx:04d}.pt"))
                if (i+1) % 50 == 0:
                    log(f"  {i+1}/{len(tasks)} patterns generated")
                    prog_bar.progress(int(30 * (i+1) / len(tasks)))
        else:
            log("✓ Data already present — skipping generation.")

        prog_bar.progress(30)
        log(f"✓ Data ready: {len(glob.glob(str(LABELED_DIR/'*.pt')))} labeled, "
            f"{len(glob.glob(str(UNLABELED_DIR/'*.pt')))} unlabeled")

        # ── Step 2: SSL pre-training ──
        log("\n=== Step 2/3: SSL Pre-training (SimCLR) ===")
        ssl_loader_ds  = UnlabeledSAEDDataset(UNLABELED_DIR, n_per_class=n_labeled)
        ssl_lab_ds     = UnlabeledSAEDDataset(LABELED_DIR,   n_per_class=n_labeled)

        # wrap labeled as unlabeled for SSL
        class _WrapSSL(Dataset):
            def __init__(self, ds):
                self.ds  = ds
                self.aug = SAEDAugment(strong=True)
            def __len__(self): return len(self.ds)
            def __getitem__(self, idx):
                d   = torch.load(self.ds.files[idx], weights_only=False)
                img = d['image']
                phys = extract_physics_features(img)
                return self.aug(img), self.aug(img), torch.from_numpy(phys)

        ssl_combined = ConcatDataset([ssl_loader_ds, _WrapSSL(
            type('_DS', (), {'files': ssl_lab_ds.files})()
        )])
        # Rebuild properly
        all_ssl_files = ssl_loader_ds.files + ssl_lab_ds.files

        class _AllSSL(Dataset):
            def __init__(self, files):
                self.files = files
                self.aug   = SAEDAugment(strong=True)
            def __len__(self): return len(self.files)
            def __getitem__(self, idx):
                d   = torch.load(self.files[idx], weights_only=False)
                img = d['image']
                phys = extract_physics_features(img)
                return self.aug(img), self.aug(img), torch.from_numpy(phys)

        ssl_ds     = _AllSSL(all_ssl_files)
        ssl_loader = DataLoader(ssl_ds, batch_size=min(batch_size, len(ssl_ds)),
                                shuffle=True, num_workers=0, drop_last=True)

        encoder   = Encoder(in_channels=2, feat_dim=FEAT_DIM).to(DEVICE)
        proj_head = ProjectionHead(FEAT_DIM, PROJ_DIM).to(DEVICE)
        ssl_loss  = NTXentLoss(SSL_TEMP).to(DEVICE)
        ssl_params = list(encoder.parameters()) + list(proj_head.parameters())
        ssl_opt   = optim.AdamW(ssl_params, lr=3e-4, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(ssl_opt, T_max=ssl_epochs)

        best_ssl_loss = float('inf')
        for epoch in range(1, ssl_epochs + 1):
            encoder.train(); proj_head.train()
            epoch_loss = 0.0
            for v1, v2, _ in ssl_loader:
                v1, v2 = v1.to(DEVICE), v2.to(DEVICE)
                z1 = proj_head(encoder(v1)); z2 = proj_head(encoder(v2))
                loss = ssl_loss(z1, z2)
                ssl_opt.zero_grad(); loss.backward(); ssl_opt.step()
                epoch_loss += loss.item()
            scheduler.step()
            avg = epoch_loss / max(len(ssl_loader), 1)
            if avg < best_ssl_loss:
                best_ssl_loss = avg
                torch.save(encoder.state_dict(), SSL_ENCODER_PATH)
            if epoch % 5 == 0 or epoch == 1:
                log(f"  SSL Epoch {epoch:3d}/{ssl_epochs}  NT-Xent: {avg:.4f}")
            prog_bar.progress(30 + int(30 * epoch / ssl_epochs))

        log(f"✓ SSL done. Best loss: {best_ssl_loss:.4f}  → {SSL_ENCODER_PATH}")

        # ── Step 3: Fine-tuning ──
        log("\n=== Step 3/3: Supervised Fine-tuning ===")
        labeled_ds = LabeledSAEDDataset(LABELED_DIR, augment=True)
        n_total    = len(labeled_ds)
        n_val      = max(int(0.15 * n_total), N_CLASSES)
        n_train    = n_total - n_val
        train_ds, val_ds = random_split(labeled_ds, [n_train, n_val],
                                         generator=torch.Generator().manual_seed(42))
        val_ds_na = NoAugWrapper(val_ds)
        bs = min(batch_size, n_train)
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0, drop_last=True)
        val_loader   = DataLoader(val_ds_na, batch_size=bs, shuffle=False, num_workers=0)

        encoder.load_state_dict(torch.load(SSL_ENCODER_PATH, map_location=DEVICE))
        clf = Classifier(encoder, phys_dim=PHYS_DIM, n_classes=N_CLASSES).to(DEVICE)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = optim.AdamW(clf.parameters(), lr=1e-4, weight_decay=1e-4)

        def lr_lambda(step):
            warmup = 5
            if step < warmup: return (step + 1) / warmup
            progress = (step - warmup) / (ft_epochs - warmup)
            return 0.5 * (1 + np.cos(np.pi * progress))
        ft_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        best_val_acc = 0.0
        train_losses, val_accs = [], []
        for epoch in range(1, ft_epochs + 1):
            clf.train(); epoch_loss = 0.0
            for x, phys, y in train_loader:
                x, phys, y = x.to(DEVICE), phys.to(DEVICE), y.to(DEVICE)
                loss = criterion(clf(x, phys), y)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                epoch_loss += loss.item()
            ft_scheduler.step()

            clf.eval(); correct = total = 0
            with torch.no_grad():
                for x, phys, y in val_loader:
                    x, phys, y = x.to(DEVICE), phys.to(DEVICE), y.to(DEVICE)
                    preds = clf(x, phys).argmax(1)
                    correct += (preds == y).sum().item(); total += y.size(0)
            val_acc = correct / total
            val_accs.append(val_acc)
            train_losses.append(epoch_loss / max(len(train_loader), 1))

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(clf.state_dict(), CLF_PATH)
            if epoch % 5 == 0 or epoch == 1:
                log(f"  FT Epoch {epoch:3d}/{ft_epochs}  Loss: {epoch_loss/max(len(train_loader),1):.4f}  Val Acc: {val_acc:.3f}")
            prog_bar.progress(60 + int(40 * epoch / ft_epochs))

        log(f"\n✓ Fine-tuning done. Best val accuracy: {best_val_acc:.3%}")
        log(f"  Classifier saved → {CLF_PATH}")
        prog_bar.progress(100)

        # Invalidate cached model
        load_classifier.clear()

        # Training curves
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(train_losses, color='steelblue'); ax1.set_title("Training Loss"); ax1.set_xlabel("Epoch"); ax1.grid(alpha=0.3)
        ax2.plot(val_accs,     color='darkorange'); ax2.set_title("Val Accuracy");  ax2.set_xlabel("Epoch"); ax2.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)
        st.success(f"✅ Training complete! Best validation accuracy: **{best_val_acc:.3%}**")

# ─── Tab 3: Evaluate ──────────────────────────────────────────────────────────
with tabs[2]:
    st.header("Model Evaluation")
    clf, encoder = load_classifier()
    if clf is None:
        st.warning("No trained model found. Train the model first.")
    else:
        labeled_files = glob.glob(str(LABELED_DIR / "*.pt"))
        if not labeled_files:
            st.warning("No labeled data found. Run training to generate data first.")
        else:
            if st.button("Run evaluation on validation split"):
                labeled_ds = LabeledSAEDDataset(LABELED_DIR, augment=False)
                n_total = len(labeled_ds)
                n_val   = max(int(0.15 * n_total), N_CLASSES)
                n_train = n_total - n_val
                _, val_ds = random_split(labeled_ds, [n_train, n_val],
                                          generator=torch.Generator().manual_seed(42))
                val_loader = DataLoader(NoAugWrapper(val_ds), batch_size=32,
                                        shuffle=False, num_workers=0)

                all_preds, all_labels_ev = [], []
                clf.eval()
                with torch.no_grad():
                    for x, phys, y in val_loader:
                        x, phys = x.to(DEVICE), phys.to(DEVICE)
                        preds = clf(x, phys).argmax(1)
                        all_preds.extend(preds.cpu().tolist())
                        all_labels_ev.extend(y.tolist())

                names = list(BRAVAIS_LABELS.keys())
                report = classification_report(all_labels_ev, all_preds, target_names=names, zero_division=0)
                st.text("Classification Report:")
                st.code(report)

                cm_arr = confusion_matrix(all_labels_ev, all_preds, labels=list(range(N_CLASSES)))
                fig, ax = plt.subplots(figsize=(14, 12))
                sns.heatmap(cm_arr, annot=True, fmt='d', xticklabels=names, yticklabels=names,
                            cmap='Blues', linewidths=0.5, ax=ax)
                ax.set_xlabel("Predicted"); ax.set_ylabel("True")
                ax.set_title("Confusion Matrix — Bravais Lattice Classifier")
                plt.tight_layout()
                st.pyplot(fig); plt.close(fig)

            if st.button("t-SNE embedding visualisation"):
                labeled_ds = LabeledSAEDDataset(LABELED_DIR, augment=False)
                n_total = len(labeled_ds)
                n_val   = max(int(0.15 * n_total), N_CLASSES)
                n_train = n_total - n_val
                _, val_ds = random_split(labeled_ds, [n_train, n_val],
                                          generator=torch.Generator().manual_seed(42))
                val_loader = DataLoader(NoAugWrapper(val_ds), batch_size=32, shuffle=False, num_workers=0)

                all_embs, all_ys = [], []
                clf.eval(); encoder.eval()
                with torch.no_grad():
                    for x, phys, y in val_loader:
                        emb = encoder(x.to(DEVICE)).cpu().numpy()
                        all_embs.append(emb); all_ys.extend(y.tolist())
                all_embs = np.concatenate(all_embs, axis=0)
                all_ys   = np.array(all_ys)

                with st.spinner("Computing t-SNE…"):
                    tsne  = TSNE(n_components=2, perplexity=min(30, len(all_embs)-1), n_iter=1000, random_state=42)
                    emb2d = tsne.fit_transform(all_embs)

                cmap_t = cm.get_cmap('tab20', N_CLASSES)
                fig, ax = plt.subplots(figsize=(12, 10))
                for cls_idx in range(N_CLASSES):
                    mask = all_ys == cls_idx
                    if mask.sum() == 0: continue
                    ax.scatter(emb2d[mask, 0], emb2d[mask, 1], color=cmap_t(cls_idx),
                               label=LABEL_TO_BRAVAIS[cls_idx], alpha=0.7, s=30, edgecolors='none')
                ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9, title='Bravais Lattice')
                ax.set_title("t-SNE of Encoder Embeddings"); ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
                plt.tight_layout()
                st.pyplot(fig); plt.close(fig)

# ─── Tab 4: About ────────────────────────────────────────────────────────────
with tabs[3]:
    st.header("About")
    st.markdown("""
### HRTEM / SAED Bravais Lattice Classifier

**Architecture:**
- **Encoder:** ResNet-style dual-channel network (raw SAED + log-FFT)
- **SSL pre-training:** SimCLR contrastive learning (NT-Xent loss)
- **Physics features:** d-spacing ratios, inter-spot α angles, fold symmetry, crystallographic residuals
- **Classifier:** Encoder + Physics MLP fused → 14-class head (all Bravais lattices)

**14 Bravais Lattices (Pearson notation):**

| Symbol | Description |
|--------|-------------|
| cP | Cubic Primitive |
| cI | Cubic Body-Centred |
| cF | Cubic Face-Centred |
| tP | Tetragonal Primitive |
| tI | Tetragonal Body-Centred |
| oP | Orthorhombic Primitive |
| oI | Orthorhombic Body-Centred |
| oF | Orthorhombic Face-Centred |
| oC | Orthorhombic C-centred |
| hP | Hexagonal Primitive |
| hR | Rhombohedral (Trigonal) |
| mP | Monoclinic Primitive |
| mC | Monoclinic C-centred |
| aP | Triclinic (Anorthic) Primitive |

**Training pipeline:** Data generation → SSL pre-training → supervised fine-tuning  
**Target application:** Rare-Earth Orthoferrites and related materials
    """)
    st.markdown("---")
    st.markdown("Model checkpoint files are stored in `hrtem_data/models/` and persist within a session.")
