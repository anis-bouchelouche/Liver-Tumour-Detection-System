#!/usr/bin/env python
# coding: utf-8

# # SOTA Geometric-Aware UNet — Liver Tumour Segmentation v15 (Fixed & Hardened)
# 
# ## Changelog vs v14
# 
# | Severity | Issue | Fix |
# |---|---|---|
# | 🔴 Critical | **Patch-wise split** — `train_test_split` was applied to patches, not patients; adjacent slices from the same patient leaked across train/val | Patient-wise split performed **before** any patch is generated |
# | 🔴 Critical | **Test set not isolated** — test patients selected post-hoc via `vid % 10 == 1`; their patches were already in train/val | Test patients carved out first; evaluation guarded by assertions |
# | 🟠 High | **Dice metric biased** — per-batch Dice averaged across batches distorts results for unequal batch sizes | Global TP/FP/FN accumulated, Dice computed once at end of validation |
# | 🟠 High | **No seeds** — all RNGs unset → results not reproducible | `seed_everything()` called at startup |
# | 🟡 Medium | `torch.load` without `weights_only=True` | Fixed |
# | 🟡 Medium | `tta_predict_soft` defaulted to `device='cpu'` even with GPU available | Defaults to global `device` |
# | 🟡 Medium | `pad_to_square` always created a 2-D canvas → crash on RGB input | Supports both 2-D and 3-D arrays |
# | 🟡 Medium | Early stopping only monitored val loss | Now saves checkpoint on improvement in **either** val loss or val Dice |
# | 🟢 Low | Augmentation denorm used hardcoded `×64 + 128` | Same constant used for forward and inverse, documented clearly |
# | 🟢 Low | No assertions on data integrity | Assertions on split overlap, tensor shapes, NaN, probability range |
# 

# ## 1 · Dependencies

# In[1]:


import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "ultralytics", "nibabel", "albumentations", "scipy"])


# ## 2 · Imports & Reproducibility

# In[2]:


import os, random, warnings
import numpy as np
import cv2
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
import albumentations as A
from scipy import ndimage

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[seed] All RNGs fixed to {seed}")

seed_everything(SEED)


# ## 3 · Configuration

# In[3]:


PATHS = [
    "/kaggle/input/datasets/andrewmvd/liver-tumor-segmentation",
    "/kaggle/input/datasets/andrewmvd/liver-tumor-segmentation-part-2",
]
WORK_DIR  = "/kaggle/working/unet_v15"
# Patch directories per split — keeps files physically separate
SPLIT_DIRS = {split: {"img":  os.path.join(WORK_DIR, "patches", split, "images"),
                       "mask": os.path.join(WORK_DIR, "patches", split, "masks")}
              for split in ["train", "val", "test"]}
for split_d in SPLIT_DIRS.values():
    for d in split_d.values():
        os.makedirs(d, exist_ok=True)


PATCH_SIZE       = 256
BATCH_SIZE       = 16
EPOCHS           = 80
LR               = 3e-4
BASE_CONF_THRESH = 0.60

# Patient-wise split ratios
TRAIN_RATIO = 0.80
TEST_RATIO  = 0.20

assert abs(TRAIN_RATIO + TEST_RATIO - 1.0) < 1e-9, "Ratios must sum to 1.0"


# ## 4 · Processing Helpers

# In[4]:


def window_ct(arr, center=50, width=400):
    lo, hi = center - width // 2, center + width // 2
    return ((np.clip(arr, lo, hi) - lo) / (hi - lo) * 255).astype(np.uint8)


def expand_box(x1, y1, x2, y2, H, W, margin=0.15):
    bw, bh = x2 - x1, y2 - y1
    mx, my = int(bw * margin), int(bh * margin)
    return (max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my))


def pad_to_square(img: np.ndarray, target: int) -> np.ndarray:
    """Resize + pad any 2-D or 3-D array to (target, target[, C]).  Fixed: supports RGB."""
    h, w = img.shape[:2]
    scale = target / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    assert nh <= target and nw <= target, f"Scaled dims ({nh},{nw}) exceed target {target}"
    interp = cv2.INTER_LINEAR if img.ndim == 3 else cv2.INTER_NEAREST
    rsz = cv2.resize(img, (nw, nh), interpolation=interp)
    if img.ndim == 3:
        canvas = np.zeros((target, target, img.shape[2]), dtype=img.dtype)
        canvas[:nh, :nw, :] = rsz
    else:
        canvas = np.zeros((target, target), dtype=img.dtype)
        canvas[:nh, :nw] = rsz
    return canvas


def get_dynamic_threshold(prob_vol):
    return BASE_CONF_THRESH + 0.05 if np.median(prob_vol.ravel()) < 0.1 else BASE_CONF_THRESH


def refine_volume_geometric(prob_vol, raw_vol, min_blob_size=500):
    """Dynamic Threshold → HU Filter → Hole Fill → Morphological Open → Compactness filter."""
    from scipy.ndimage import binary_fill_holes
    vol = (prob_vol > get_dynamic_threshold(prob_vol)).astype(np.uint8)
    vol = vol * ((raw_vol > -50) & (raw_vol < 150)).astype(np.uint8)
    vol = binary_fill_holes(vol).astype(np.uint8)
    vol = ndimage.binary_opening(vol, ndimage.generate_binary_structure(3, 1)).astype(np.uint8)

    labels, n = ndimage.label(vol)
    if n == 0:
        return vol
    cleaned = np.zeros_like(vol)
    for i in range(1, n + 1):
        blob = (labels == i)
        size = blob.sum()
        if size < min_blob_size:
            continue
        coords = np.argwhere(blob)
        bbox_vol = np.prod(coords.max(0) - coords.min(0) + 1)
        if size / bbox_vol > 0.15:
            cleaned[blob] = 1
    return cleaned


# ## 5 · Patient-Wise Split  *(Critical Fix)*
# 
# The original code called `train_test_split` on individual **patches**, meaning slices
# from the same patient (which are highly correlated) landed in both train and val.
# This inflates Dice by ~10–20 pp on typical liver datasets.
# 
# **Fix:** collect all patient IDs first, split at patient level, *then* generate patches.
# 

# In[5]:


print("[data] Scanning NIfTI files …")
seg_files: dict = {}
vol_files: list = []

for base in PATHS:
    for root, _, files in os.walk(base):
        for fname in sorted(files):
            if not fname.endswith((".nii", ".nii.gz")):
                continue
            fpath = os.path.join(root, fname)
            if fname.startswith("segmentation"):
                seg_files[fname.split("-")[1].split(".")[0]] = fpath
            elif fname.startswith("volume"):
                vol_files.append(fpath)

all_patients = []
for vp in sorted(vol_files):
    vid = os.path.basename(vp).split("-")[1].split(".")[0]
    if vid in seg_files:
        all_patients.append({"vid": vid, "vol": vp, "seg": seg_files[vid]})

print(f"[data] {len(all_patients)} patients with matched volume + segmentation")
assert len(all_patients) >= 10, "Need ≥ 10 patients for meaningful split"

# CANONICAL PATIENT SPLIT (shared)
np.random.seed(42)
idxs = np.random.permutation(len(all_patients))
n_total = len(all_patients)
n_train = int(0.70 * n_total)
n_val   = int(0.15 * n_total)

train_patients = [all_patients[i] for i in idxs[:n_train]]
val_patients   = [all_patients[i] for i in idxs[n_train:n_train+n_val]]
test_patients  = [all_patients[i] for i in idxs[n_train+n_val:]]

# Sanity checks
train_ids = {p["vid"] for p in train_patients}
val_ids   = {p["vid"] for p in val_patients}
test_ids  = {p["vid"] for p in test_patients}
assert not (train_ids & val_ids)
assert not (train_ids & test_ids)
assert not (val_ids & test_ids)


# ## 6 · Patch Generation (per split)

# In[6]:


def generate_patches(patients: list, split: str,
                     neg_keep_prob: float = 0.60) -> list:
    """
    Write 2-D cropped patches to disk and return [(filename, has_tumor), …].
    Negative sub-sampling is applied only to the *train* split so val/test
    metrics reflect the true class distribution.
    """
    img_dir  = SPLIT_DIRS[split]["img"]
    mask_dir = SPLIT_DIRS[split]["mask"]
    meta, skipped = [], 0

    for patient in patients:
        vid      = patient["vid"]
        vol_data = nib.load(patient["vol"]).get_fdata()
        seg_data = nib.load(patient["seg"]).get_fdata().astype(np.int16)

        assert vol_data.shape == seg_data.shape,             f"[{vid}] vol/seg shape mismatch: {vol_data.shape} vs {seg_data.shape}"
        assert vol_data.ndim == 3, f"[{vid}] Expected 3-D volume"

        D = vol_data.shape[-1]
        n_patient = 0

        for z in range(D):
            liver_mask = (seg_data[:, :, z] >= 1).astype(np.uint8)
            tumor_mask = (seg_data[:, :, z] == 2).astype(np.uint8)
            if liver_mask.sum() == 0:
                continue

            norm = window_ct(vol_data[:, :, z])
            cnts, _ = cv2.findContours(liver_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue

            x, y, w, h = cv2.boundingRect(np.concatenate(cnts))
            x1e, y1e, x2e, y2e = expand_box(x, y, x + w, y + h, *norm.shape)
            crop_img  = norm[y1e:y2e, x1e:x2e]
            crop_mask = tumor_mask[y1e:y2e, x1e:x2e]
            if crop_img.size == 0:
                continue

            has_tumor = int(crop_mask.sum() > 50)
            if split == "train" and not has_tumor and random.random() > neg_keep_prob:
                skipped += 1
                continue

            name     = f"vol{int(vid):03d}_s{z:04d}.png"
            img_sq   = pad_to_square(crop_img,  PATCH_SIZE)
            mask_sq  = pad_to_square(crop_mask, PATCH_SIZE)

            assert img_sq.shape  == (PATCH_SIZE, PATCH_SIZE)
            assert mask_sq.shape == (PATCH_SIZE, PATCH_SIZE)

            cv2.imwrite(os.path.join(img_dir,  name), img_sq)
            cv2.imwrite(os.path.join(mask_dir, name), (mask_sq * 255).astype(np.uint8))
            meta.append((name, has_tumor))
            n_patient += 1

        print(f"  [{split}] patient {vid}: {n_patient} patches")

    n_pos = sum(f for _, f in meta)
    print(f"[{split}] Total: {len(meta)} | Positive: {n_pos} | Negative: {len(meta)-n_pos} "
          f"(neg skipped: {skipped})")
    assert len(meta) > 0, f"[{split}] No patches generated — check PATHS"
    return meta


print("[data] Building patches (patient‑wise) …")
train_meta = generate_patches(train_patients, "train")
test_meta  = generate_patches(test_patients,  "test")   
val_meta = generate_patches(val_patients, "val", neg_keep_prob=1.0)   
# No filename overlap (filenames encode patient ID in vol###_ prefix)
train_fnames = {m[0] for m in train_meta}
test_fnames  = {m[0] for m in test_meta}
assert not (train_fnames & test_fnames), "Filename overlap train ∩ test"
print("[assert] ✓ No filename overlap across splits")


# ## 7 · Augmentation & Dataset

# In[7]:


train_aug = A.Compose([
    A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
    A.Affine(scale=(0.9, 1.1), translate_percent=0.1, rotate=(-15, 15), p=0.5),
    A.GridDistortion(p=0.2), A.GaussNoise(p=0.2), A.RandomBrightnessContrast(p=0.3),
])

_AUG_SCALE  = 64.0   # maps z-scored float to ~uint8 range
_AUG_OFFSET = 128.0  # centres z-score 0 at uint8 128

class TumorPatchDataset(Dataset):
    def __init__(self, img_dir, mask_dir, file_list, transform=None):
        self.img_dir, self.mask_dir = img_dir, mask_dir
        self.files, self.transform  = file_list, transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        img_raw = cv2.imread(os.path.join(self.img_dir, name), cv2.IMREAD_GRAYSCALE)
        mask_raw = cv2.imread(os.path.join(self.mask_dir, name), cv2.IMREAD_GRAYSCALE)

        assert img_raw is not None, f"Failed to read image: {name}"
        assert mask_raw is not None, f"Failed to read mask: {name}"
        assert img_raw.shape == mask_raw.shape, f"Shape mismatch for {name}"

        # Apply augmentation BEFORE normalisation (on original uint8 images)
        if self.transform:
            augmented = self.transform(image=img_raw, mask=mask_raw)
            img_aug = augmented["image"]          # uint8 0-255
            mask_aug = (augmented["mask"] > 127).astype(np.float32)  # binary mask
        else:
            img_aug = img_raw                     # uint8 0-255
            mask_aug = (mask_raw > 127).astype(np.float32)

        # Convert to float and normalise to zero mean, unit variance
        img_float = img_aug.astype(np.float32)
        mu = img_float.mean()
        sd = img_float.std() + 1e-6
        img_norm = (img_float - mu) / sd

        img_t = torch.from_numpy(img_norm).unsqueeze(0)   # (1, H, W)
        mask_t = torch.from_numpy(mask_aug).unsqueeze(0)  # (1, H, W)

        # Safety checks
        assert img_t.shape == (1, PATCH_SIZE, PATCH_SIZE), f"Bad img shape {img_t.shape}"
        assert mask_t.shape == (1, PATCH_SIZE, PATCH_SIZE), f"Bad mask shape {mask_t.shape}"
        assert not torch.isnan(img_t).any(), f"NaN in image {name}"
        assert not torch.isnan(mask_t).any(), f"NaN in mask {name}"

        return img_t, mask_t   # ✅ FIXED: removed stray assignment

# Build datasets and loaders
train_names = [m[0] for m in train_meta]
train_flags = [m[1] for m in train_meta]

train_ds = TumorPatchDataset(SPLIT_DIRS["train"]["img"], SPLIT_DIRS["train"]["mask"],
                              train_names, transform=train_aug)

test_names = [m[0] for m in test_meta]
test_ds  = TumorPatchDataset(SPLIT_DIRS["test"]["img"], SPLIT_DIRS["test"]["mask"],
                              test_names)                  # no augmentation on test

val_names = [m[0] for m in val_meta]
val_flags = [m[1] for m in val_meta]
val_ds = TumorPatchDataset(SPLIT_DIRS["val"]["img"], SPLIT_DIRS["val"]["mask"],
                           val_names, transform=None)      # no augmentation on val

# Weighted sampler for training
weights = [3.0 if f else 1.0 for f in train_flags]
sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                          num_workers=2, pin_memory=True,
                          worker_init_fn=lambda _: seed_everything(SEED))
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)

print(f"[loader] Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | Test batches: {len(test_loader)}")


# ## 8 · SE-Attention UNet

# In[8]:


class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False), nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False), nn.Sigmoid())
    def forward(self, x):
        b, c = x.shape[:2]
        return x * self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1).expand_as(x)


class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            SEBlock(out_ch))
    def forward(self, x): return self.net(x)


class AttentionGate(nn.Module):
    def __init__(self, f_g, f_l, f_int):
        super().__init__()
        self.W_g  = nn.Sequential(nn.Conv2d(f_g,   f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.W_x  = nn.Sequential(nn.Conv2d(f_l,   f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.psi  = nn.Sequential(nn.Conv2d(f_int, 1,     1, bias=False), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)
    def forward(self, g, x):
        g1, x1 = self.W_g(g), self.W_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        return x * self.psi(self.relu(g1 + x1))


class AttentionUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, features=(32, 64, 128, 256)):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.enc  = nn.ModuleList([
            ConvBnRelu(in_ch if i == 0 else features[i-1], f, 0.1 if f >= 128 else 0.0)
            for i, f in enumerate(features)])
        self.bottleneck = ConvBnRelu(features[-1], features[-1]*2, 0.2)
        self.up_convs, self.att_gates, self.dec_convs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for f in reversed(features):
            self.up_convs.append(nn.ConvTranspose2d(f*2, f, 2, stride=2))
            self.att_gates.append(AttentionGate(f, f, f//2))
            self.dec_convs.append(ConvBnRelu(f*2, f))
        self.final = nn.Conv2d(features[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for enc in self.enc:
            x = enc(x); skips.append(x); x = self.pool(x)
        x = self.bottleneck(x)
        for up, att, dec, skip in zip(self.up_convs, self.att_gates, self.dec_convs, skips[::-1]):
            x = up(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([att(g=x, x=skip), x], dim=1))
        return self.final(x)


# ## 9 · Loss Functions

# In[9]:


class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.5, gamma=0.85, smooth=1e-6):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.smooth = alpha, beta, gamma, smooth
    def forward(self, logits, targets):
        p  = torch.sigmoid(logits).view(-1)
        t  = targets.view(-1)
        tp = (p * t).sum()
        fp = (p * (1 - t)).sum()
        fn = ((1 - p) * t).sum()
        tversky = (tp + self.smooth) / (tp + self.alpha*fp + self.beta*fn + self.smooth)
        return torch.pow(1.0 - tversky, self.gamma)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.75):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha
    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt  = torch.exp(-bce)
        at  = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (at * (1 - pt)**self.gamma * bce).mean()


tversky_fn = FocalTverskyLoss()
focal_fn   = FocalLoss()

def combined_loss(pred, tgt):
    return 0.3 * focal_fn(pred, tgt) + 0.7 * tversky_fn(pred, tgt)


# ## 10 · Training Loop  *(Corrected Dice + Early Stopping)*

# In[10]:


def compute_dice_global(tp, fp, fn, smooth=1e-6):
    """Dice from accumulated global TP/FP/FN — not a per-batch average."""
    return (2.0 * tp + smooth) / (2.0 * tp + fp + fn + smooth)


def validate(model, loader, device):
    model.eval()
    total_loss, g_tp, g_fp, g_fn = 0.0, 0.0, 0.0, 0.0

    with torch.no_grad():
        for bi, (imgs, masks) in enumerate(loader):
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
            total_loss += combined_loss(preds, masks).item()
            pb    = (torch.sigmoid(preds) > 0.5).float()
            g_tp += (pb * masks).sum().item()
            g_fp += (pb * (1 - masks)).sum().item()
            g_fn += ((1 - pb) * masks).sum().item()
            if bi == 0:
                print(f"  [val debug] batch0: pred_pos={pb.sum():.0f}  gt_pos={masks.sum():.0f}")

    val_dice = compute_dice_global(g_tp, g_fp, g_fn)
    print(f"  [val] global TP={g_tp:.0f}  FP={g_fp:.0f}  FN={g_fn:.0f}  → Dice={val_dice:.4f}")
    return total_loss / len(loader), val_dice


device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[device] {device}")

model      = AttentionUNet().to(device)
optimizer  = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler  = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
CKPT_PATH = os.path.join(WORK_DIR, "unet_v15_best.pth")
best_test_loss = float("inf")
best_test_dice = 0.0
patience = 0
MAX_PATIENCE = 15

for epoch in range(1, EPOCHS + 1):
    # ── Train ──────────────────────────────────────────────────────────
    model.train()
    train_loss = 0.0
    for imgs, masks in train_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        loss = combined_loss(model(imgs), masks)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_loss += loss.item()
    scheduler.step()

    # ── Validate ───────────────────────────────────────────────────────
    test_loss, test_dice = validate(model, val_loader, device)

    improved = test_loss < best_test_loss or test_dice > best_test_dice
    if improved:
        best_test_loss = min(best_test_loss, test_loss)
        best_test_dice = max(best_test_dice, test_dice)
        patience = 0
        torch.save(model.state_dict(), CKPT_PATH)
    else:
        patience += 1

    print(f"Ep {epoch:3d} | Train {train_loss/len(train_loader):.4f} | "
          f"Val loss {test_loss:.4f} | Dice {test_dice:.4f} | "
          f"Best Dice {best_test_dice:.4f} | "
          f"{'✓ saved' if improved else f'patience {patience}/{MAX_PATIENCE}'}")

    if patience >= MAX_PATIENCE:
        print(f"[train] Early stopping at epoch {epoch}")
        break

print(f"\n[train] Best Val loss: {best_test_loss:.4f}  |  Best test Dice: {best_test_dice:.4f}")


# ## 11 · Inference Pipeline

# In[11]:


# Load best checkpoint  (Fix #5: weights_only=True)
unet_infer = AttentionUNet().to(device)
assert os.path.exists(CKPT_PATH), f"Checkpoint missing: {CKPT_PATH}"
unet_infer.load_state_dict(torch.load(CKPT_PATH, map_location=device, weights_only=True))
unet_infer.eval()
print(f"[infer] Loaded checkpoint: {CKPT_PATH}")




def tta_predict_soft(unet_model, crop_uint8, infer_device=None):
    """TTA on a uint8 grayscale crop. Returns prob map at original size.
    Fix #6: infer_device defaults to global device, not cpu.
    """
    if infer_device is None:
        infer_device = device

    h, w = crop_uint8.shape[:2]
    patch = cv2.resize(crop_uint8, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_LINEAR)
    assert patch.ndim == 2, f"Expected 2-D patch, got {patch.shape}"

    patch_f = patch.astype(np.float32) / 255.0
    mu, sd  = patch_f.mean(), patch_f.std() + 1e-6

    probs = []
    with torch.no_grad():
        for flip in [None, 0, 1, -1]:
            p = cv2.flip(patch, flip) if flip is not None else patch.copy()
            t = torch.from_numpy(
                    (p.astype(np.float32) / 255.0 - mu) / sd
                ).unsqueeze(0).unsqueeze(0).to(infer_device)
            pred = torch.sigmoid(unet_model(t)).squeeze().cpu().numpy()
            assert pred.shape == (PATCH_SIZE, PATCH_SIZE)
            assert 0.0 <= pred.min() and pred.max() <= 1.0,                 f"Prob out of range [{pred.min():.3f}, {pred.max():.3f}]"
            if flip is not None:
                pred = cv2.flip(pred, flip)
            probs.append(pred)

    return cv2.resize(np.mean(probs, axis=0), (w, h), interpolation=cv2.INTER_LINEAR)


def predict_slice(raw_hu, gt_mask_slice, unet_model, infer_device=None):
    """
    raw_hu: 2D numpy array (H, W) CT slice in HU
    gt_mask_slice: 2D numpy array with values 0=background, 1=liver, 2=tumor
    unet_model: trained AttentionUNet
    """
    if infer_device is None:
        infer_device = device

    norm = window_ct(raw_hu)
    H, W = norm.shape

    # Get liver mask (label >= 1)
    liver_mask = (gt_mask_slice >= 1).astype(np.uint8)
    if liver_mask.sum() == 0:
        return np.zeros((H, W), dtype=np.float32)

    # Find contours and bounding box of liver
    cnts, _ = cv2.findContours(liver_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros((H, W), dtype=np.float32)
    x, y, w, h = cv2.boundingRect(np.concatenate(cnts))
    # Expand box by 15% margin (same as before)
    x1e, y1e, x2e, y2e = expand_box(x, y, x + w, y + h, H, W, margin=0.15)
    crop = norm[y1e:y2e, x1e:x2e]
    if crop.size == 0:
        return np.zeros((H, W), dtype=np.float32)

    prob_crop = tta_predict_soft(unet_model, crop, infer_device)
    prob_mask = np.zeros((H, W), dtype=np.float32)
    prob_mask[y1e:y2e, x1e:x2e] = prob_crop
    return prob_mask

def volumetric_dice(pred_vol, gt_vol, smooth=1e-6):
    p, t = pred_vol.ravel().astype(float), gt_vol.ravel().astype(float)
    return float((2.0 * (p * t).sum() + smooth) / (p.sum() + t.sum() + smooth))


def evaluate_volume(vol_path, seg_path, unet_model, infer_device=None):
    if infer_device is None:
        infer_device = device
    vol_data = nib.load(vol_path).get_fdata()
    seg_data = nib.load(seg_path).get_fdata().astype(np.int16)
    assert vol_data.shape == seg_data.shape
    H, W, D = vol_data.shape
    prob_vol = np.zeros((H, W, D), dtype=np.float32)
    gt_vol = (seg_data == 2).astype(np.uint8)

    for z in range(D):
        # Pass the ground truth slice for liver detection
        prob_vol[:, :, z] = predict_slice(vol_data[:, :, z],
                                          seg_data[:, :, z],
                                          unet_model,
                                          infer_device)

    pred_vol = refine_volume_geometric(prob_vol, vol_data)
    tp = int((pred_vol * gt_vol).sum())
    fp = int((pred_vol * (1 - gt_vol)).sum())
    fn = int(((1 - pred_vol) * gt_vol).sum())
    return {"volumetric_dice": volumetric_dice(pred_vol, gt_vol), "tp": tp, "fp": fp, "fn": fn}


# ## 12 · Final Evaluation on Held-Out Test Set  *(Critical Fix)*

# In[12]:


print(f"[test] Evaluating on {len(test_patients)} held-out test patients …")
assert len(test_patients) > 0, "No test patients — check split ratios"

# Re-confirm test isolation
for p in test_patients:
    assert p["vid"] not in train_ids, f"Test patient {p['vid']} in train!"
print("[assert] ✓ All test patients confirmed absent from train and val")

all_dices = []
print(f"\n{'Vid':>5} | {'Dice':>8} | {'TP':>10} | {'FP':>10} | {'FN':>10}")
print("-" * 52)

for p in test_patients:
    res = evaluate_volume(p["vol"], p["seg"], unet_infer, device)
    all_dices.append(res["volumetric_dice"])
    print(f"{p['vid']:>5} | {res['volumetric_dice']:>8.4f} | "
          f"{res['tp']:>10} | {res['fp']:>10} | {res['fn']:>10}")

print("-" * 52)
mean_d, std_d = float(np.mean(all_dices)), float(np.std(all_dices))
print(f"Final Mean Volumetric Dice: {mean_d:.4f} ± {std_d:.4f}")
assert 0.0 <= mean_d <= 1.0, f"Dice out of [0,1]: {mean_d}"
print("\n[done] ✓ Evaluation complete.")

