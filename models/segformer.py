#!/usr/bin/env python
# coding: utf-8

# # SegFormer Training — v4 (fully aligned to UNet v15)
# 
# ## Alignment changelog (vs v3)
# 
# | # | What changed | Why |
# |---|---|---|
# | 1 | Split mechanism: `sklearn.train_test_split` → `np.random.permutation(N)` with seed=42 | Matches UNet's exact split cell byte-for-byte |
# | 2 | Split ratios: 80/20 → **70 / 15 / 15** (train / val / test) | UNet uses 70/15/15 despite config comment; must match |
# | 3 | SegFormer now uses **val patients** (15%) for early stopping, **test patients** (15%) for final report | Mirrors UNet: val loader drives patience, test is held-out |
# | 4 | `test_patient_ids.json` now saves **all three** split ID lists | Fusion notebook reconstructs all three sets from one file |
# | 5 | `unet_predict_slice` in fusion updated to pass GT seg mask for liver ROI | UNet's `predict_slice()` never used YOLO — it always used GT liver mask |
# 

# ## 0 · GPU sanity check

# In[1]:


import torch, torch.nn as nn
print("PyTorch:", torch.__version__)
if not torch.cuda.is_available():
    raise RuntimeError("No GPU — re-queue the session.")
print(f"GPU: {torch.cuda.get_device_name(0)}")
_c = nn.Conv2d(3, 8, 3, padding=1).cuda()
_x = torch.randn(2, 3, 64, 64).cuda()
_ = _c(_x); del _c, _x; torch.cuda.empty_cache()
print("✓ GPU check passed")


# ## 1 · Dependencies

# In[2]:


get_ipython().system('pip install -q nibabel transformers albumentations scipy')


# ## 2 · Imports

# In[3]:


import os, json, glob, random
from collections import defaultdict

import numpy as np
import nibabel as nib
from scipy.ndimage import zoom as scipy_zoom

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint
import torch.optim as optim

from transformers import SegformerForSemanticSegmentation
import albumentations as A
from albumentations.pytorch import ToTensorV2
import concurrent.futures

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')


# ## 3 · Constants

# In[4]:


# ── Preprocessing (must match fusion notebook) ────────────────────────────────
HU_MIN      =  -50
HU_MAX      =  250
TARGET_Z_MM =   1.0
PATCH_SIZE  =  448
GT_MARGIN   =  0.10
MIN_CROP    =  32

# ── Split (must be IDENTICAL to UNet v15 split cell) ─────────────────────────
SPLIT_SEED  = 42
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO  = remainder (≈0.15)

# ── Training ──────────────────────────────────────────────────────────────────
NUM_EPOCHS  = 70
PATIENCE    = 15
CHUNK_SIZE  = 4
LR          = 6e-5

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATHS = [
    '/kaggle/input/datasets/andrewmvd/liver-tumor-segmentation',
    '/kaggle/input/datasets/andrewmvd/liver-tumor-segmentation-part-2',
]
CACHE_INPUT_PATH = '/kaggle/input/datasets/bachir2615/segformer-dataset/slice_cache_gtcrop_v3'
CACHE_DIR        = '/kaggle/working/slice_cache_gtcrop_v3'
HF_CACHE         = '/kaggle/working/hf_cache'
SPLIT_SAVE_PATH  = '/kaggle/working/test_patient_ids.json'
SAVE_PATH        = '/kaggle/working/best_model_v4_gtcrop.pth'
BEST_CKPT        = '/kaggle/working/best_model_v4_gtcrop_best_checkpoint.pth'
RESUME_PATH      = '/kaggle/input/datasets/bachir2615/best-model-segformer/best_model_v4_gtcrop_best_checkpoint.pth'

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(HF_CACHE, exist_ok=True)


# ## 4 · Canonical patient list + 70/15/15 split
# 
# > **Alignment contract**
# > This cell is the single source of truth for the patient split.
# > It uses the **exact same mechanism** as the UNet v15 notebook:
# > `np.random.seed(42)` → `np.random.permutation(N)` → slice at 70 / 85 / 100%.
# > The resulting three ID lists are saved to `test_patient_ids.json`.
# > The fusion notebook loads that file and never recomputes the split.
# 

# In[5]:


# ── CANONICAL file scanning (identical ID extraction to UNet v15) ─────────────
seg_files: dict = {}
vol_files: list = []

for base in DATA_PATHS:
    for root, _, files in os.walk(base):
        for fname in sorted(files):
            if not fname.endswith(('.nii', '.nii.gz')):
                continue
            fpath = os.path.join(root, fname)
            idx   = fname.split('-')[1].split('.')[0]
            if fname.startswith('segmentation'): seg_files[idx] = fpath
            elif fname.startswith('volume'):     vol_files.append(fpath)

all_patients = []
for vp in sorted(vol_files):
    vid = os.path.basename(vp).split('-')[1].split('.')[0]
    if vid in seg_files:
        all_patients.append({'vid': vid, 'vol': vp, 'seg': seg_files[vid]})

print(f'[data] {len(all_patients)} patients with matched volume + segmentation')
assert len(all_patients) >= 10, 'Need ≥ 10 patients'

# ── CANONICAL SPLIT — byte-for-byte identical to UNet v15 split cell ──────────
np.random.seed(SPLIT_SEED)
idxs    = np.random.permutation(len(all_patients))
n_total = len(all_patients)
n_train = int(TRAIN_RATIO * n_total)
n_val   = int(VAL_RATIO   * n_total)
# test gets the remainder so train+val+test == n_total exactly

train_patients = [all_patients[i] for i in idxs[:n_train]]
val_patients   = [all_patients[i] for i in idxs[n_train:n_train + n_val]]
test_patients  = [all_patients[i] for i in idxs[n_train + n_val:]]

train_ids = {p['vid'] for p in train_patients}
val_ids   = {p['vid'] for p in val_patients}
test_ids  = {p['vid'] for p in test_patients}

# Integrity assertions
assert not (train_ids & val_ids),  f'LEAKAGE train∩val:  {train_ids & val_ids}'
assert not (train_ids & test_ids), f'LEAKAGE train∩test: {train_ids & test_ids}'
assert not (val_ids   & test_ids), f'LEAKAGE val∩test:   {val_ids & test_ids}'
assert len(train_patients) + len(val_patients) + len(test_patients) == n_total

print(f'[split] Train: {len(train_patients)} | Val: {len(val_patients)} | Test: {len(test_patients)}')
print('✓ Zero patient-ID overlap across all three splits')

# ── Save all three ID lists so fusion notebook never has to recompute ─────────
with open(SPLIT_SAVE_PATH, 'w') as f:
    json.dump({
        'split_seed':        SPLIT_SEED,
        'train_ratio':       TRAIN_RATIO,
        'val_ratio':         VAL_RATIO,
        'total_patients':    n_total,
        'train_patient_ids': sorted(train_ids, key=int),
        'val_patient_ids':   sorted(val_ids,   key=int),
        'test_patient_ids':  sorted(test_ids,  key=int),
    }, f, indent=2)
print(f'✓ Split saved → {SPLIT_SAVE_PATH}')
print(f'  Test IDs (first 10): {sorted(test_ids, key=int)[:10]}')


# ## 5 · Slice cache

# In[6]:


def window(s):
    return ((np.clip(s, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)).astype(np.float32)

def resample_z(vol_arr, seg_arr, voxel_spacing):
    dz = voxel_spacing[2]
    if abs(dz - TARGET_Z_MM) < 0.05:
        return vol_arr, seg_arr
    zoom_z = dz / TARGET_Z_MM
    vol_r  = scipy_zoom(vol_arr,                  [1.0, 1.0, zoom_z], order=1)
    seg_r  = scipy_zoom(seg_arr.astype(np.float32), [1.0, 1.0, zoom_z], order=0)
    return vol_r, seg_r.astype(np.uint8)

def get_liver_box(seg_slice, h, w, margin=GT_MARGIN):
    mask = seg_slice >= 1
    if not np.any(mask):
        return 0, 0, w, h, False
    rows, cols = np.any(mask, axis=1), np.any(mask, axis=0)
    y1, y2 = int(np.where(rows)[0][0]), int(np.where(rows)[0][-1])
    x1, x2 = int(np.where(cols)[0][0]), int(np.where(cols)[0][-1])
    bh, bw  = max(y2-y1, 1), max(x2-x1, 1)
    my, mx  = int(bh*margin), int(bw*margin)
    x1, y1  = max(0,x1-mx), max(0,y1-my)
    x2, y2  = min(w,x2+mx), min(h,y2+my)
    x2, y2  = max(x2,x1+1), max(y2,y1+1)
    return x1, y1, x2, y2, True

def cache_volume(vol_path, seg_path):
    vol_name      = os.path.basename(vol_path).replace('.nii','').replace('.gz','')
    nii           = nib.load(vol_path)
    voxel_spacing = nii.header.get_zooms()
    vol_arr       = nii.get_fdata().astype(np.float32)
    seg_arr       = nib.load(seg_path).get_fdata().astype(np.uint8)
    vol_arr, seg_arr = resample_z(vol_arr, seg_arr, voxel_spacing)
    h, w, n = vol_arr.shape
    saved = []
    for i in range(n):
        if not np.any(seg_arr[:,:,i] >= 1):
            continue
        cache_path = os.path.join(CACHE_DIR, f'{vol_name}_s{i:04d}.npz')
        if not os.path.exists(cache_path):
            p2, n2  = max(i-2,0), min(i+2,n-1)
            image   = np.stack([window(vol_arr[:,:,p2]),
                                window(vol_arr[:,:,i]),
                                window(vol_arr[:,:,n2])], axis=-1)
            x1,y1,x2,y2,ok = get_liver_box(seg_arr[:,:,i], h, w)
            crop_img  = image[y1:y2, x1:x2, :]
            crop_mask = seg_arr[y1:y2, x1:x2, i]
            if crop_img.shape[0] < MIN_CROP or crop_img.shape[1] < MIN_CROP:
                continue
            np.savez_compressed(cache_path, image=crop_img, mask=crop_mask)
        saved.append(cache_path)
    del vol_arr, seg_arr
    return saved

# ── Populate cache ────────────────────────────────────────────────────────────
if os.path.isdir(CACHE_INPUT_PATH):
    _existing = glob.glob(os.path.join(CACHE_INPUT_PATH, '*.npz'))
    print(f'Pre-built cache: {len(_existing)} files — symlinking...')
    for _f in _existing:
        _dst = os.path.join(CACHE_DIR, os.path.basename(_f))
        if not os.path.exists(_dst): os.symlink(_f, _dst)
    print('Done.')
else:
    print('Building cache from scratch...')
    for idx, p in enumerate(train_patients + val_patients + test_patients):
        paths = cache_volume(p['vol'], p['seg'])
        split = 'TRAIN' if p in train_patients else 'VAL' if p in val_patients else 'TEST'
        print(f'  [{split}] {idx+1}: {os.path.basename(p["vol"])} → {len(paths)} slices')

# ── Split cached files by patient set ────────────────────────────────────────
def get_cache_for_patients(patients):
    names = {os.path.basename(p['vol']).replace('.nii','').replace('.gz','')
             for p in patients}
    return sorted([f for f in glob.glob(os.path.join(CACHE_DIR,'*.npz'))
                   if os.path.basename(f).rsplit('_s',1)[0] in names])

train_cache = get_cache_for_patients(train_patients)
val_cache   = get_cache_for_patients(val_patients)
test_cache  = get_cache_for_patients(test_patients)

assert len(train_cache) > 0, 'Train cache empty — check CACHE_DIR'
assert len(val_cache)   > 0, 'Val cache empty'
assert len(test_cache)  > 0, 'Test cache empty'

# Verify no cross-contamination between cache splits
train_fnames = {os.path.basename(f).rsplit('_s',1)[0] for f in train_cache}
val_fnames   = {os.path.basename(f).rsplit('_s',1)[0] for f in val_cache}
test_fnames  = {os.path.basename(f).rsplit('_s',1)[0] for f in test_cache}
assert not (train_fnames & val_fnames),  'Cache overlap train∩val'
assert not (train_fnames & test_fnames), 'Cache overlap train∩test'
assert not (val_fnames   & test_fnames), 'Cache overlap val∩test'
print(f'Cache: train={len(train_cache)} | val={len(val_cache)} | test={len(test_cache)} slices')
print('✓ No patient overlap in cache files')


# ## 6 · Compute normalization stats from training cache
# 
# > Computed from all training slices (not a random sample, not ImageNet).
# > Embedded in the checkpoint so the fusion notebook uses identical stats.
# 

# In[7]:


print('Computing norm stats from ALL training cache slices...')
_sum_mean = _sum_std = 0.0
for _p in train_cache:
    _d  = np.load(_p)
    _ch = _d['image'][:, :, 1].astype(np.float32)  # centre channel
    _sum_mean += float(_ch.mean())
    _sum_std  += float(_ch.std())

NORM_MEAN = _sum_mean / len(train_cache)
NORM_STD  = max(_sum_std  / len(train_cache), 0.05)

print(f'  Training slices : {len(train_cache)}')
print(f'  NORM_MEAN       : {NORM_MEAN:.6f}')
print(f'  NORM_STD        : {NORM_STD:.6f}')
print(f'  (ImageNet ref   : mean=0.4650, std=0.1310)')
print(f'  Δ from ImageNet : Δmean={NORM_MEAN-0.465:+.4f}  Δstd={NORM_STD-0.131:+.4f}')
print('✓ Stats will be saved in checkpoint — fusion notebook loads them directly')
del _sum_mean, _sum_std, _p, _d, _ch


# ## 7 · Dataset & DataLoader

# In[8]:


train_transform = A.Compose([
    A.Resize(PATCH_SIZE, PATCH_SIZE),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.RandomRotate90(p=0.3),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.3),
    A.ElasticTransform(alpha=120, sigma=6, p=0.3),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
    A.GaussianBlur(blur_limit=(3, 7), p=0.2),
    A.CoarseDropout(num_holes_range=(1, 8),
                    hole_height_range=(8, 32),
                    hole_width_range=(8, 32), p=0.3),
    A.Normalize(mean=(NORM_MEAN,)*3, std=(NORM_STD,)*3, max_pixel_value=1.0),
    ToTensorV2(),
])
val_transform = A.Compose([
    A.Resize(PATCH_SIZE, PATCH_SIZE),
    A.Normalize(mean=(NORM_MEAN,)*3, std=(NORM_STD,)*3, max_pixel_value=1.0),
    ToTensorV2(),
])

def group_by_patient(cache_paths):
    grp = defaultdict(list)
    for p in cache_paths:
        grp[os.path.basename(p).rsplit('_s',1)[0]].append(p)
    return [sorted(v) for v in grp.values()]

class VolumetricDataset(Dataset):
    def __init__(self, patient_paths, transform):
        self.transform = transform
        self.patients  = []
        for pp in patient_paths:
            valid = []
            for path in pp:
                try:
                    d = np.load(path)
                    if d['image'].shape[0] >= MIN_CROP and d['image'].shape[1] >= MIN_CROP:
                        valid.append(path)
                except Exception:
                    pass
            if valid:
                self.patients.append(valid)

    def __len__(self): return len(self.patients)

    def __getitem__(self, idx):
        images, masks = [], []
        for path in self.patients[idx]:
            data = np.load(path)
            aug  = self.transform(image=data['image'], mask=data['mask'].astype(np.int64))
            images.append(aug['image'])
            masks.append(aug['mask'].long())
        return torch.stack(images), torch.stack(masks)

train_ds     = VolumetricDataset(group_by_patient(train_cache), train_transform)
val_ds       = VolumetricDataset(group_by_patient(val_cache),   val_transform)
train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False, num_workers=0)

print(f'Train: {len(train_ds)} patients ({len(train_cache)} slices)')
print(f'Val:   {len(val_ds)}   patients ({len(val_cache)}   slices)')

# Quick batch check
_imgs, _msks = next(iter(train_loader))
_imgs = _imgs.squeeze(0)
print(f'Sample batch — imgs: {_imgs.shape}  masks: {_msks.shape}')
print(f'Pixel range: [{_imgs.min():.3f}, {_imgs.max():.3f}]  '
      f'mean: {_imgs.mean():.3f}  std: {_imgs.std():.3f}')
assert not torch.isnan(_imgs).any(), 'NaN in first training batch!'
print('✓ DataLoader check passed')
del _imgs, _msks


# ## 8 · Model + resume

# In[9]:


os.environ['TRANSFORMERS_CACHE'] = HF_CACHE
os.environ['HF_HOME']            = HF_CACHE

MODEL_KWARGS = dict(
    num_labels=3,
    id2label={0:'background', 1:'liver', 2:'tumor'},
    label2id={'background':0, 'liver':1, 'tumor':2},
    ignore_mismatched_sizes=True,
    cache_dir=HF_CACHE,
)

def _load_model():
    try:
        return SegformerForSemanticSegmentation.from_pretrained(
            'nvidia/mit-b2', local_files_only=True, **MODEL_KWARGS)
    except Exception:
        return SegformerForSemanticSegmentation.from_pretrained(
            'nvidia/mit-b2', **MODEL_KWARGS)

print('Loading SegFormer mit-b2...')
with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
    model = ex.submit(_load_model).result(timeout=120)
model = model.to(device)
print(f'✓ SegFormer | Params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M')

best_val_dice, epochs_no_improve, start_epoch = 0.0, 0, 0
history = {'train_loss':[], 'train_liver':[], 'train_tumor':[], 'val_liver':[], 'val_tumor':[]}

if os.path.exists(RESUME_PATH):
    print(f'Resuming from {RESUME_PATH}')
    ckpt = torch.load(RESUME_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'] if 'model_state' in ckpt else ckpt)
    if 'model_state' in ckpt:
        best_val_dice     = ckpt.get('best_val_dice', 0.0)
        epochs_no_improve = ckpt.get('epochs_no_improve', 0)
        start_epoch       = ckpt.get('epoch', 0) + 1
        history           = ckpt.get('history', history)
        s_mean = ckpt.get('norm_mean', None)
        if s_mean and abs(s_mean - NORM_MEAN) > 0.02:
            print(f'  ⚠ Checkpoint norm_mean={s_mean:.4f} differs from computed {NORM_MEAN:.4f}')
    print(f'  Resuming epoch {start_epoch} | best val dice: {best_val_dice:.4f}')
else:
    print('No checkpoint — training from scratch.')


# ## 9 · Loss & optimizer

# In[10]:


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma
    def forward(self, logits, targets):
        w   = torch.tensor([1.0, 2.0, 10.0]).to(logits.device)
        ce  = nn.functional.cross_entropy(logits, targets, weight=w, reduction='none')
        pt  = torch.exp(-ce)
        return (((1-pt)**self.gamma)*ce).mean()

def vol_dice_loss(probs, masks, num_classes=3, smooth=1e-6):
    loss = 0.0
    for c in range(num_classes):
        p = probs[:,c].reshape(-1); t = (masks==c).float().reshape(-1)
        loss += 1 - (2*(p*t).sum()+smooth)/(p.sum()+t.sum()+smooth)
    return loss / num_classes

def vol_dice_score(pred, true, c, smooth=1e-6):
    p = (pred==c).float().reshape(-1); t = (true==c).float().reshape(-1)
    return ((2*(p*t).sum()+smooth)/(p.sum()+t.sum()+smooth)).item()

def multiscale_focal(logits, masks, focal_fn, half_w=0.4):
    loss_full = focal_fn(logits, masks)
    H, W = logits.shape[2:]
    lg2 = nn.functional.interpolate(logits, size=(H//2,W//2), mode='bilinear', align_corners=False)
    m2  = nn.functional.interpolate(masks.float().unsqueeze(1), size=(H//2,W//2), mode='nearest').squeeze(1).long()
    return loss_full + half_w * focal_fn(lg2, m2)

focal_fn  = FocalLoss(gamma=2.0)
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=5e-4)
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=1, eta_min=1e-6)

if os.path.exists(RESUME_PATH):
    ckpt = torch.load(RESUME_PATH, map_location=device, weights_only=False)
    if 'optimizer_state' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer_state'])
        scheduler.load_state_dict(ckpt['scheduler_state'])
        print(f'Optimizer restored | LR: {optimizer.param_groups[0]["lr"]:.2e}')
print('Loss, optimizer, scheduler ready.')


# ## 10 · Training loop

# In[11]:


def train_one_epoch(model, loader, optimizer, device, epoch):
    model.train()
    total_loss, livers, tumors = 0.0, [], []
    for pat_idx, (images, masks) in enumerate(loader):
        images = images.squeeze(0); masks = masks.squeeze(0); N = images.shape[0]
        optimizer.zero_grad()
        acc_probs, acc_focal = [], []
        for s in range(0, N, CHUNK_SIZE):
            imgs = images[s:s+CHUNK_SIZE].to(device)
            msks = masks[s:s+CHUNK_SIZE].to(device)
            def run(x): return model(pixel_values=x).logits
            logits = checkpoint(run, imgs, use_reentrant=False)
            logits = nn.functional.interpolate(logits, (PATCH_SIZE,PATCH_SIZE),
                                               mode='bilinear', align_corners=False)
            acc_focal.append(multiscale_focal(logits, msks, focal_fn))
            acc_probs.append(torch.softmax(logits, dim=1))
        all_probs = torch.cat(acc_probs, dim=0)
        loss = 0.5*torch.stack(acc_focal).mean() + 0.5*vol_dice_loss(all_probs, masks.to(device))
        assert not torch.isnan(loss), f'NaN loss epoch {epoch} patient {pat_idx}'
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        with torch.no_grad():
            pv = all_probs.argmax(dim=1).cpu()
            livers.append(vol_dice_score(pv, masks, c=1))
            tumors.append(vol_dice_score(pv, masks, c=2))
        del all_probs, acc_probs, acc_focal
        torch.cuda.empty_cache()
        if (pat_idx+1) % 10 == 0:
            print(f'  pat {pat_idx+1}/{len(loader)} loss={loss.item():.4f} '
                  f'liver={np.mean(livers):.3f} tumor={np.mean(tumors):.3f}')
    return total_loss/len(loader), np.mean(livers), np.mean(tumors)


def validate(model, loader, device):
    model.eval()
    livers, tumors = [], []
    with torch.no_grad():
        for images, masks in loader:
            images = images.squeeze(0); N = images.shape[0]
            all_probs = []
            for s in range(0, N, CHUNK_SIZE):
                imgs = images[s:s+CHUNK_SIZE].to(device)
                avg  = None
                for fd in [None, [3], [2], [2,3]]:
                    x = torch.flip(imgs, dims=fd) if fd else imgs
                    lg = model(pixel_values=x).logits
                    lg = nn.functional.interpolate(lg, (PATCH_SIZE,PATCH_SIZE),
                                                   mode='bilinear', align_corners=False)
                    p  = torch.softmax(lg, dim=1)
                    if fd: p = torch.flip(p, dims=fd)
                    avg = p if avg is None else avg + p
                all_probs.append((avg/4.0).cpu())
            all_probs = torch.cat(all_probs, dim=0)
            pv        = all_probs.argmax(dim=1)
            masks     = masks.squeeze(0)
            livers.append(vol_dice_score(pv, masks, c=1))
            tumors.append(vol_dice_score(pv, masks, c=2))
    return np.mean(livers), np.mean(tumors)


print(f'Training for up to {NUM_EPOCHS} epochs (patience={PATIENCE})')
print(f'  Train: {len(train_ds)} patients | Val: {len(val_ds)} patients')
print(f'  Early stopping monitored on: val tumor dice')

for epoch in range(start_epoch, NUM_EPOCHS):
    print(f'\nEpoch {epoch+1}/{NUM_EPOCHS}  LR={optimizer.param_groups[0]["lr"]:.2e}')
    print('-' * 55)

    tr_loss, tr_liver, tr_tumor = train_one_epoch(model, train_loader, optimizer, device, epoch)
    val_liver, val_tumor        = validate(model, val_loader, device)
    scheduler.step()

    print(f'  Train : loss={tr_loss:.4f}  liver={tr_liver:.4f}  tumor={tr_tumor:.4f}')
    print(f'  Val   : liver={val_liver:.4f}  tumor={val_tumor:.4f}  (best={best_val_dice:.4f})')

    if val_tumor > best_val_dice:
        best_val_dice     = val_tumor
        epochs_no_improve = 0
        torch.save(model.state_dict(), SAVE_PATH)
        torch.save({
            'epoch':             epoch,
            'model_state':       model.state_dict(),
            'optimizer_state':   optimizer.state_dict(),
            'scheduler_state':   scheduler.state_dict(),
            'best_val_dice':     best_val_dice,
            'epochs_no_improve': epochs_no_improve,
            'history':           history,
            # ── alignment fields loaded by fusion notebook ─────────
            'norm_mean':         NORM_MEAN,
            'norm_std':          NORM_STD,
            'hu_min':            HU_MIN,
            'hu_max':            HU_MAX,
            'patch_size':        PATCH_SIZE,
            'target_z_mm':       TARGET_Z_MM,
        }, BEST_CKPT)
        print(f'  ✓ Saved checkpoint (norm_mean={NORM_MEAN:.4f}, norm_std={NORM_STD:.4f})')
    else:
        epochs_no_improve += 1
        print(f'  No improvement ({epochs_no_improve}/{PATIENCE})')
        if epochs_no_improve >= PATIENCE:
            print(f'Early stopping at epoch {epoch+1}.')
            break

    history['train_loss'].append(tr_loss)
    history['train_liver'].append(tr_liver); history['train_tumor'].append(tr_tumor)
    history['val_liver'].append(val_liver);  history['val_tumor'].append(val_tumor)

print(f'\nDone. Best Val Tumor Dice: {best_val_dice:.4f}')
print(f'Add to Kaggle dataset: {BEST_CKPT}  {SAVE_PATH}  {SPLIT_SAVE_PATH}')

