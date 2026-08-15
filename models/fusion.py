#!/usr/bin/env python
# coding: utf-8

# ## 1 · Dependencies

# In[1]:


get_ipython().system('pip install -q nibabel transformers albumentations scipy opencv-python-headless pandas')


# In[2]:


import subprocess
subprocess.run(["pip", "install", "-q", "segmentation-models-pytorch", "timm"], check=True)
import segmentation_models_pytorch as smp
print(f'✓ smp {smp.__version__}')


# ## 2 · Imports

# In[3]:


import os, cv2, json
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
from transformers import SegformerForSemanticSegmentation
import albumentations as A
from albumentations.pytorch import ToTensorV2
from scipy.ndimage import (binary_fill_holes, binary_opening,
                           generate_binary_structure, label as ndlabel,
                           zoom as scipy_zoom)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')


# ## 3 · Paths

# In[4]:


DATA_PATHS = [
    '/kaggle/input/datasets/andrewmvd/liver-tumor-segmentation',
    '/kaggle/input/datasets/andrewmvd/liver-tumor-segmentation-part-2',
]
# Full checkpoint (contains norm_mean, norm_std, hu_min, hu_max, patch_size, target_z_mm)
SEGFORMER_CKPT = '/kaggle/input/datasets/bachir2615/best-model-segformer/best_model_v4_gtcrop_best_checkpoint.pth'
UNET_CKPT      = '/kaggle/input/datasets/bachir2615/unet-v16-best/unet_v16/unet_v16_best.pth'
HF_CACHE       = '/kaggle/working/hf_cache'

# Single source of truth for the split — saved by SegFormer v4 training notebook
SPLIT_JSON     = '/kaggle/input/datasets/bachir2615/best-model-segformer/test_patient_ids.json'
os.makedirs(HF_CACHE, exist_ok=True)


# ## 4 · Reconstruct patient lists from split JSON
# 
# > Never re-derives the split. Loads the JSON saved during SegFormer training,
# > which uses the **exact same** `np.random.seed(42)` + `permutation` as UNet v15.
# 

# In[5]:


# ── Canonical file scanning ───────────────────────────────────────────────────
seg_files: dict = {}
vol_files: list = []
for base in DATA_PATHS:
    for root, _, files in os.walk(base):
        for fname in sorted(files):
            if not fname.endswith(('.nii', '.nii.gz')): continue
            # FIX: guard against filenames without the expected '-' separator
            parts = fname.split('-')
            if len(parts) < 2:
                print(f'  ⚠ Skipping unexpected filename: {fname}')
                continue
            idx = parts[1].split('.')[0]
            p   = os.path.join(root, fname)
            if fname.startswith('segmentation'): seg_files[idx] = p
            elif fname.startswith('volume'):     vol_files.append(p)

id_to_paths = {}
for vp in sorted(vol_files):
    base_fname = os.path.basename(vp)
    parts = base_fname.split('-')
    if len(parts) < 2:
        print(f'  ⚠ Skipping unexpected volume filename: {base_fname}')
        continue
    vid = parts[1].split('.')[0]
    if vid in seg_files:
        id_to_paths[vid] = (vp, seg_files[vid])

print(f'Total patients available: {len(id_to_paths)}')

# ── Load split ────────────────────────────────────────────────────────────────
assert os.path.exists(SPLIT_JSON), (
    f'Split file not found: {SPLIT_JSON}\n'
    'Run segformer_training_v4.ipynb first and add the JSON to your dataset.'
)
with open(SPLIT_JSON) as f:
    split = json.load(f)

print(f"Split: seed={split['split_seed']}  "
      f"train={len(split['train_patient_ids'])}  "
      f"val={len(split['val_patient_ids'])}  "
      f"test={len(split['test_patient_ids'])}")

def ids_to_patients(ids):
    ps = []
    for pid in ids:
        if pid in id_to_paths:
            vp, sp = id_to_paths[pid]
            ps.append({'vid': pid, 'vol': vp, 'seg': sp})
        else:
            print(f'  ⚠ Patient {pid} in split JSON not found on disk — skipping')
    return ps

train_patients = ids_to_patients(split['train_patient_ids'])
val_patients   = ids_to_patients(split['val_patient_ids'])
test_patients  = ids_to_patients(split['test_patient_ids'])

# Integrity assertions
train_ids = {p['vid'] for p in train_patients}
val_ids   = {p['vid'] for p in val_patients}
test_ids  = {p['vid'] for p in test_patients}
assert not (train_ids & test_ids), f'LEAKAGE train∩test: {train_ids & test_ids}'
assert not (val_ids   & test_ids), f'LEAKAGE val∩test:   {val_ids & test_ids}'
# FIX: also assert train/val don't overlap
assert not (train_ids & val_ids),  f'LEAKAGE train∩val:  {train_ids & val_ids}'
print(f'✓ Test patients: {len(test_patients)} | No overlap with train or val')


# ## 5 · Load SegFormer + extract alignment params from checkpoint

# In[6]:


print(f'Loading SegFormer: {SEGFORMER_CKPT}')
assert os.path.exists(SEGFORMER_CKPT), f'Not found: {SEGFORMER_CKPT}'

try:
    sf_ckpt = torch.load(SEGFORMER_CKPT, map_location=device, weights_only=True)
except Exception:
    # Fallback: checkpoint contains non-tensor metadata (norm stats, patch_size…)
    sf_ckpt = torch.load(SEGFORMER_CKPT, map_location=device, weights_only=False)
state   = sf_ckpt['model_state'] if 'model_state' in sf_ckpt else sf_ckpt

# These MUST come from the checkpoint — never hardcode or re-sample
for key in ('norm_mean', 'norm_std', 'hu_min', 'hu_max', 'patch_size', 'target_z_mm'):
    assert key in sf_ckpt, (
        f'Checkpoint missing "{key}". '
        'This checkpoint was saved by the OLD training notebook. '
        'Retrain with segformer_training_v4.ipynb.'
    )

SF_NORM_MEAN  = sf_ckpt['norm_mean']
SF_NORM_STD   = sf_ckpt['norm_std']
SF_HU_MIN     = sf_ckpt['hu_min']
SF_HU_MAX     = sf_ckpt['hu_max']
SF_PATCH      = sf_ckpt['patch_size']
TARGET_Z_MM   = sf_ckpt['target_z_mm']

print(f'  norm_mean  = {SF_NORM_MEAN:.6f}')
print(f'  norm_std   = {SF_NORM_STD:.6f}')
print(f'  hu_min/max = {SF_HU_MIN} / {SF_HU_MAX}')
print(f'  patch_size = {SF_PATCH}')
print(f'  target_z   = {TARGET_Z_MM} mm')

os.environ['TRANSFORMERS_CACHE'] = HF_CACHE
os.environ['HF_HOME']            = HF_CACHE

segformer = SegformerForSemanticSegmentation.from_pretrained(
    'nvidia/mit-b2',
    num_labels=3,
    id2label={0:'background', 1:'liver', 2:'tumor'},
    label2id={'background':0, 'liver':1, 'tumor':2},
    ignore_mismatched_sizes=True,
    cache_dir=HF_CACHE,
)
segformer.load_state_dict(state)
segformer = segformer.to(device).eval()
print('✓ SegFormer loaded')

sf_transform = A.Compose([
    A.Resize(SF_PATCH, SF_PATCH),
    A.Normalize(mean=(SF_NORM_MEAN,)*3, std=(SF_NORM_STD,)*3, max_pixel_value=1.0),
    ToTensorV2(),
])
def sf_window(s):
    return ((np.clip(s, SF_HU_MIN, SF_HU_MAX) - SF_HU_MIN) / (SF_HU_MAX - SF_HU_MIN)).astype(np.float32)

del sf_ckpt, state
print('✓ sf_transform built with checkpoint norm stats')


# ## 6 · Shared preprocessing helpers

# In[7]:


# ── Window + box helpers (identical to both training notebooks) ───────────────
UNET_PATCH     = 448          # v16 matches SegFormer patch size
UNET_HU_MIN    = -50          # v16 reuses SegFormer HU window
UNET_HU_MAX    = 250

def unet_window(s):
    # v16: float32 output [0,1], not uint8 — matches training exactly
    return ((np.clip(s, UNET_HU_MIN, UNET_HU_MAX) - UNET_HU_MIN) / (UNET_HU_MAX - UNET_HU_MIN)).astype(np.float32)
def resample_z(vol_arr, seg_arr, voxel_spacing, target_z=TARGET_Z_MM):
    """Identical to training notebook cache_volume() → resample_z()."""
    dz = voxel_spacing[2]
    if abs(dz - target_z) < 0.05:
        return vol_arr, seg_arr
    zoom_z = dz / target_z
    vol_r  = scipy_zoom(vol_arr,                    [1.0, 1.0, zoom_z], order=1)
    seg_r  = scipy_zoom(seg_arr.astype(np.float32), [1.0, 1.0, zoom_z], order=0)
    return vol_r, seg_r.astype(np.uint8)

def get_liver_box(seg_slice, h, w, margin=0.10):
    """Identical to training notebook get_liver_box()."""
    mask = seg_slice >= 1
    if not np.any(mask):
        return 0, 0, w, h
    rows, cols = np.any(mask, axis=1), np.any(mask, axis=0)
    y1, y2 = int(np.where(rows)[0][0]), int(np.where(rows)[0][-1])
    x1, x2 = int(np.where(cols)[0][0]), int(np.where(cols)[0][-1])
    bh, bw  = max(y2-y1, 1), max(x2-x1, 1)
    my, mx  = int(bh*margin), int(bw*margin)
    x1, y1  = max(0,x1-mx), max(0,y1-my)
    x2, y2  = min(w,x2+mx), min(h,y2+my)
    x2, y2  = max(x2,x1+1), max(y2,y1+1)
    return x1, y1, x2, y2

def expand_box(x1, y1, x2, y2, H, W, margin=0.15):
    """Identical to UNet v15 expand_box()."""
    bw, bh = x2-x1, y2-y1
    mx, my = int(bw*margin), int(bh*margin)
    return max(0,x1-mx), max(0,y1-my), min(W,x2+mx), min(H,y2+my)


# ## 7 · UNet model + load

# In[8]:


# ── UNet v16: SMP UNet++ with EfficientNet-B4 encoder, 3-class softmax ────────
model = smp.UnetPlusPlus(
    encoder_name          = 'efficientnet-b4',
    encoder_weights       = None,
    in_channels           = 3,
    classes               = 3,
    activation            = None,
    decoder_attention_type = 'scse',   # ← this was missing
).to(device)

try:
    un_ckpt = torch.load(UNET_CKPT, map_location=device, weights_only=True)
except Exception:
    un_ckpt = torch.load(UNET_CKPT, map_location=device, weights_only=False)

model.load_state_dict(un_ckpt['model_state'], strict=True)

UNET_NORM_MEAN = float(un_ckpt['norm_mean'])
UNET_NORM_STD  = float(un_ckpt['norm_std'])
print(f'  UNet norm mean={UNET_NORM_MEAN:.4f}  std={UNET_NORM_STD:.4f}')

unet = model   # alias so the rest of the notebook stays unchanged
unet.eval()
del un_ckpt
print(f'✓ UNet v16 loaded from {UNET_CKPT}')


# ## 8 · Inference functions

# In[9]:


def tta_unet(unet_model, crop_3ch_f32, infer_device=None):
    """
    TTA on a float32 [H,W,3] crop (2.5D: prev/curr/next, already HU-windowed to [0,1])
    → tumor prob map at original size.
    Now uses dataset-level norm stats from checkpoint (not per-crop), matching v16 training.
    """
    if infer_device is None: infer_device = device
    h, w = crop_3ch_f32.shape[:2]
    patch = cv2.resize(crop_3ch_f32, (UNET_PATCH, UNET_PATCH), interpolation=cv2.INTER_LINEAR)
    # Normalise with checkpoint stats — identical to v16 A.Normalize(max_pixel_value=1.0)
    patch_norm = (patch - UNET_NORM_MEAN) / (UNET_NORM_STD + 1e-6)  # [H,W,3] float32
    probs = []
    with torch.no_grad():
        for flip in [None, 0, 1, -1]:
            p = cv2.flip(patch_norm, flip) if flip is not None else patch_norm.copy()
            # [H,W,3] → [1,3,H,W]
            t = torch.from_numpy(p.transpose(2, 0, 1)).unsqueeze(0).to(infer_device)
            logits = unet_model(t)                          # [1, 3, H, W]
            pred   = torch.softmax(logits, dim=1)           # [1, 3, H, W]
            pred   = pred[0, 2].cpu().numpy()               # channel 2 = tumor
            if flip is not None: pred = cv2.flip(pred, flip)
            probs.append(pred)
    return cv2.resize(np.mean(probs, axis=0), (w, h), interpolation=cv2.INTER_LINEAR)

def unet_predict_volume(vol_arr, seg_arr, unet_model, infer_device=None):
    """
    v16: builds 2.5D float32 [H,W,3] crops (prev/curr/next), matching training exactly.
    """
    if infer_device is None: infer_device = device
    import cv2 as _cv2
    h, w, n = vol_arr.shape
    prob_vol = np.zeros((h, w, n), dtype=np.float32)
    for z in range(n):
        seg_slice  = seg_arr[:, :, z]
        liver_mask = (seg_slice >= 1).astype(np.uint8)
        if liver_mask.sum() == 0: continue
        # 2.5D context: prev / curr / next (clamp at boundaries)
        p2 = max(z - 1, 0)
        n2 = min(z + 1, n - 1)
        crop_3ch = np.stack([
            unet_window(vol_arr[:, :, p2]),
            unet_window(vol_arr[:, :, z]),
            unet_window(vol_arr[:, :, n2]),
        ], axis=-1)  # [H, W, 3] float32 in [0,1]
        cnts, _ = _cv2.findContours(liver_mask, _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: continue
        x, y, bw, bh = _cv2.boundingRect(np.concatenate(cnts))
        x1e, y1e, x2e, y2e = expand_box(x, y, x+bw, y+bh, h, w, margin=0.15)
        crop = crop_3ch[y1e:y2e, x1e:x2e, :]   # [crop_h, crop_w, 3]
        if crop.size == 0: continue
        prob_crop = tta_unet(unet_model, crop, infer_device)
        prob_vol[y1e:y2e, x1e:x2e, z] = prob_crop
    return prob_vol

def segformer_predict_volume(vol_arr, seg_arr, voxel_spacing):
    """
    Matches SegFormer v4 training cache_volume() exactly:
      - resample_z() to TARGET_Z_MM
      - 2.5D context window (prev / curr / next)
      - get_liver_box() with GT_MARGIN=0.10
      - Output resized back to original D
    """
    h_orig, w_orig, d_orig = vol_arr.shape
    vol_r, seg_r  = resample_z(vol_arr, seg_arr, voxel_spacing)
    h, w, n       = vol_r.shape
    prob_r        = np.zeros((h, w, n), dtype=np.float32)

    with torch.no_grad():
        for i in range(n):
            seg_slice = seg_r[:, :, i]
            if not np.any(seg_slice >= 1): continue
            p2, n2 = max(i-2,0), min(i+2,n-1)
            image  = np.stack([sf_window(vol_r[:,:,p2]),
                               sf_window(vol_r[:,:,i]),
                               sf_window(vol_r[:,:,n2])], axis=-1)
            x1, y1, x2, y2 = get_liver_box(seg_slice, h, w)
            crop = image[y1:y2, x1:x2, :]
            if crop.shape[0] < 32 or crop.shape[1] < 32: continue
            inp  = sf_transform(image=crop, mask=np.zeros(crop.shape[:2],np.uint8))['image']
            inp  = inp.unsqueeze(0).to(device)
            avg  = None
            for fd in [None, [3], [2], [2,3]]:
                x   = torch.flip(inp, dims=fd) if fd else inp
                out = segformer(pixel_values=x)
                lg  = F_nn.interpolate(out.logits, (SF_PATCH,SF_PATCH),
                                       mode='bilinear', align_corners=False)
                p   = torch.softmax(lg, dim=1)
                if fd: p = torch.flip(p, dims=fd)
                avg = p if avg is None else avg + p
            tumor_prob = (avg/4.0).squeeze(0).cpu().numpy()[2]  # class 2 = tumor
            ch, cw = y2-y1, x2-x1
            prob_r[y1:y2, x1:x2, i] = cv2.resize(tumor_prob, (cw,ch), interpolation=cv2.INTER_LINEAR)

    # Resize Z back to original depth
    if n != d_orig:
        prob_vol = np.clip(scipy_zoom(prob_r, [1.0, 1.0, d_orig/n], order=1), 0.0, 1.0)
    else:
        prob_vol = prob_r
    assert prob_vol.shape == (h_orig, w_orig, d_orig)
    return prob_vol


# ## 9 · Post-processing

# In[10]:


# Thresholds are stubs — overwritten by the val-set tuning cell below.
# DO NOT hardcode different values here; use the tuning cell instead.
SF_THRESH_OPT    = 0.5   # overwritten by tuning cell
UN_THRESH_OPT    = 0.5   # overwritten by tuning cell
FUSED_THRESH_OPT = 0.5   # overwritten by tuning cell

MIN_BLOB = 500

def _refine_thresh(prob, raw, t):
    """Binarise at threshold t then apply geometric post-processing."""
    vol = (prob > t).astype(np.uint8)
    vol = vol * ((raw > -50) & (raw < 200)).astype(np.uint8)
    vol = binary_fill_holes(vol).astype(np.uint8)
    vol = binary_opening(vol, generate_binary_structure(3, 1)).astype(np.uint8)
    labels, n = ndlabel(vol)
    if n == 0:
        return vol
    out = np.zeros_like(vol)
    for i in range(1, n + 1):
        blob = (labels == i)
        sz   = blob.sum()
        if sz < MIN_BLOB:
            continue
        c = np.argwhere(blob)
        if sz / np.prod(c.max(0) - c.min(0) + 1) > 0.10:
            out[blob] = 1
    return out

# Stub wrappers — replaced by tuning cell with val-optimal thresholds
def refine_sf(p, r):    return _refine_thresh(p, r, SF_THRESH_OPT)
def refine_unet(p, r):  return _refine_thresh(p, r, UN_THRESH_OPT)
def refine_fused(p, r): return _refine_thresh(p, r, FUSED_THRESH_OPT)

def vol_dice(pred, gt, smooth=1e-6):
    p, t = pred.ravel().astype(float), gt.ravel().astype(float)
    return float((2*(p*t).sum()+smooth)/(p.sum()+t.sum()+smooth))

print('Post-processing helpers defined.')
print('Threshold stubs: SF=UN=FUSED=0.5  (will be overwritten by tuning cell)')


# In[11]:


# ── Cell 2: Generate & cache val prob volumes ─────────────────────────────────
import os, json
import numpy as np
import nibabel as nib
import torch

PROB_CACHE = '/kaggle/working/val_prob_cache'
os.makedirs(PROB_CACHE, exist_ok=True)

for patient in val_patients:
    pid   = patient['vid']
    fpath = f'{PROB_CACHE}/{pid}.npz'

    if os.path.exists(fpath):
        print(f'  {pid}  ← cached, skipping')
        continue

    nii     = nib.load(patient['vol'])
    spacing = nii.header.get_zooms()
    vol_arr = nii.get_fdata().astype(np.float32)
    seg_arr = nib.load(patient['seg']).get_fdata().astype(np.uint8)

    prob_sf = segformer_predict_volume(vol_arr, seg_arr, spacing)
    prob_un = unet_predict_volume(vol_arr, seg_arr, unet, device)
    gt      = (seg_arr == 2).astype(np.uint8)

    np.savez_compressed(fpath, prob_sf=prob_sf, prob_un=prob_un, gt=gt)
    print(f'  {pid}  ✓ saved  ({prob_sf.shape})')
    del vol_arr, seg_arr, prob_sf, prob_un, gt
    torch.cuda.empty_cache()

print(f'\nAll val probs cached → {PROB_CACHE}')


# In[12]:


# ── Cell 3: Build dataset from cached probs ───────────────────────────────────
import cv2
from torch.utils.data import Dataset, DataLoader

FUSION_PATCH = 256
# Store (sfv, unv, gtv, z) so __getitem__ can grab z-1/z/z+1 neighbours
samples = []

for patient in val_patients:
    pid   = patient['vid']
    cache = np.load(f'{PROB_CACHE}/{pid}.npz')
    sfv   = cache['prob_sf']   # [H, W, D]
    unv   = cache['prob_un']
    gtv   = cache['gt']
    D     = sfv.shape[2]

    for z in range(D):
        if not np.any(gtv[:, :, z]):
            continue
        samples.append((sfv, unv, gtv, z))   # keep full volumes in memory

print(f'Training slices with tumour content: {len(samples)}')

class SliceDataset(Dataset):
    def __init__(self, samples, patch=FUSION_PATCH):
        self.samples = samples
        self.patch   = patch

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sfv, unv, gtv, z = self.samples[idx]
        D  = sfv.shape[2]
        zp = max(z - 1, 0)
        zn = min(z + 1, D - 1)

        channels = []
        for zi in (zp, z, zn):
            channels.append(cv2.resize(sfv[:, :, zi],
                                       (self.patch, self.patch),
                                       interpolation=cv2.INTER_LINEAR))
        for zi in (zp, z, zn):
            channels.append(cv2.resize(unv[:, :, zi],
                                       (self.patch, self.patch),
                                       interpolation=cv2.INTER_LINEAR))

        x  = torch.from_numpy(np.stack(channels, axis=0)).float()   # [6, P, P]
        gt = cv2.resize(gtv[:, :, z].astype(np.float32),
                        (self.patch, self.patch),
                        interpolation=cv2.INTER_NEAREST)
        y  = torch.from_numpy(gt).float().unsqueeze(0)               # [1, P, P]
        return x, y

train_loader = DataLoader(SliceDataset(samples), batch_size=32, shuffle=True)
# batch_size 32 not 64 — each sample is now 6 channels instead of 2


# In[13]:


# ── Cell 4: Define & train the head ──────────────────────────────────────────
import torch.nn as nn
import torch.optim as optim

class FusionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=3, padding=1),  # 6 = SF(z-1,z,z+1) + UN(z-1,z,z+1)
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )
    def forward(self, x):   # x: [B, 6, H, W]
        return self.net(x)
EPOCHS     = 200
PATIENCE   = 15   # stop if val loss doesn't improve for 10 epochs

fusion_model = FusionHead().to(device)
optimizer    = optim.Adam(fusion_model.parameters(), lr=1e-3)
criterion    = nn.BCELoss()

best_loss  = float('inf')
wait       = 0

for epoch in range(1, EPOCHS + 1):
    fusion_model.train()
    total = 0
    for x, gt in train_loader:
        x, gt = x.to(device), gt.to(device)
        optimizer.zero_grad()
        pred = fusion_model(x)
        # BCE + Dice: handles class imbalance (tumour pixels are ~1-5% of total)
        bce  = criterion(pred, gt)
        p    = pred.view(-1);  t = gt.view(-1)
        dice_loss = 1.0 - (2*(p*t).sum() + 1e-6) / (p.sum() + t.sum() + 1e-6)
        loss = 0.5 * bce + 0.5 * dice_loss
        loss.backward()
        optimizer.step()
        total += loss.item()
    avg = total / len(train_loader)
    print(f'Epoch {epoch:3d} | Loss = {avg:.5f}')

    if avg < best_loss - 1e-4:
        best_loss = avg
        wait = 0
        torch.save(fusion_model.state_dict(), '/kaggle/working/fusion_head_best.pth')
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f'Early stop at epoch {epoch}  (best loss {best_loss:.5f})')
            break

print(f'\nBest weights saved → fusion_head_best.pth')


# In[14]:


# ── Cell 5: Save config so the inference notebook knows what it's loading ─────
config = {
    'fusion_patch':    FUSION_PATCH,
    'architecture':    'conv3x3_16_conv1x1_2.5d',  # change if you use 1×1 only
    'best_train_loss': best_loss,
    'epochs_run':      epoch,
}
with open('/kaggle/working/fusion_head_config.json', 'w') as f:
    json.dump(config, f, indent=2)

print('Config saved → fusion_head_config.json')
print(json.dumps(config, indent=2))

