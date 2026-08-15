#!/usr/bin/env python
# coding: utf-8

# In[1]:


import subprocess, sys
import numpy as np
import scipy

# Capture exact current versions BEFORE anything installs
_np_ver = np.__version__
_sp_ver = scipy.__version__
print(f'Environment: numpy={_np_ver}  scipy={_sp_ver}')

# Install TotalSegmentator while hard-pinning numpy+scipy to current versions
subprocess.run([
    sys.executable, '-m', 'pip', 'install', '-q',
    f'numpy=={_np_ver}',        # hard pin — nothing can upgrade this
    f'scipy=={_sp_ver}',        # hard pin — nothing can upgrade this
    'TotalSegmentator',
    'dicom2nifti',              # the two deps TotalSegmentator actually reports missing
    'xmltodict',
], check=True)

print('✓ Install done')


# In[2]:


import os, json
import numpy as np
import nibabel as nib
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt, zoom as scipy_zoom

import torch


# In[3]:


DATA_PATHS = [
    '/kaggle/input/datasets/andrewmvd/liver-tumor-segmentation',
    '/kaggle/input/datasets/andrewmvd/liver-tumor-segmentation-part-2',
]
SPLIT_JSON   = '/kaggle/input/datasets/bachir2615/segformer-dataset/test_patient_ids.json'
PROB_CACHE   = '/kaggle/input/datasets/maamarfaroukbenbada/fusion/prob_cache'  # where you uploaded the .npy files
VESSEL_DIR   = '/kaggle/input/notebooks/maamarfaroukbenbada/totalseg/vessel_masks'
DIST_CKPT    = '/kaggle/working/distance_checkpoint.json'
CSV_OUT      = '/kaggle/working/tumor_vessel_distance.csv'
os.makedirs(VESSEL_DIR, exist_ok=True)


# In[4]:


USE_GT_FALLBACK = False   # set True if you don't have prob_cache uploaded

seg_files, vol_files = {}, []
for base in DATA_PATHS:
    for root, _, files in os.walk(base):
        for fname in sorted(files):
            if not fname.endswith(('.nii', '.nii.gz')): continue
            parts = fname.split('-')
            if len(parts) < 2: continue
            idx = parts[1].split('.')[0]
            p   = os.path.join(root, fname)
            if fname.startswith('segmentation'): seg_files[idx] = p
            elif fname.startswith('volume'):     vol_files.append(p)

id_to_paths = {}
for vp in sorted(vol_files):
    parts = os.path.basename(vp).split('-')
    if len(parts) < 2: continue
    vid = parts[1].split('.')[0]
    if vid in seg_files:
        id_to_paths[vid] = (vp, seg_files[vid])

with open(SPLIT_JSON) as f:
    split = json.load(f)

test_patients = []
for pid in split['test_patient_ids']:
    if pid in id_to_paths:
        vp, sp = id_to_paths[pid]
        test_patients.append({'vid': pid, 'vol': vp, 'seg': sp})
    else:
        print(f'⚠ {pid} not found on disk')

print(f'✓ {len(test_patients)} test patients')


# In[5]:


from totalsegmentator.python_api import totalsegmentator as run_totalseg

# ── Resume from checkpoint if it exists ──────────────────────────────────────
if os.path.exists(DIST_CKPT):
    with open(DIST_CKPT) as f:
        _dc = json.load(f)
    distance_results = _dc['results']
    done_vids        = set(_dc['processed'])
    print(f'↩ Resuming — {len(done_vids)} patients already done')
else:
    distance_results = []
    done_vids        = set()

ts_device = 'gpu' if torch.cuda.is_available() else 'cpu'
print(f'Device: {ts_device}')
print('=' * 60)

for idx, patient in enumerate(test_patients):
    vid      = patient['vid']
    vol_path = patient['vol']
    seg_path = patient['seg']
    tag      = f'[{idx+1}/{len(test_patients)}] {vid}'

    if vid in done_vids:
        print(f'{tag} — skipped (checkpoint)'); continue

    # ── Step A: load tumour mask ──────────────────────────────────────────────
    nii_vol     = nib.load(vol_path)
    spacing_vol = np.array(nii_vol.header.get_zooms()[:3], dtype=np.float64)

    tumour_mask = None

    if not USE_GT_FALLBACK:
        sf_p = os.path.join(PROB_CACHE, f'{vid}_sf.npy')
        un_p = os.path.join(PROB_CACHE, f'{vid}_un.npy')
        if os.path.exists(sf_p) and os.path.exists(un_p):
            psf       = np.load(sf_p)
            pun       = np.load(un_p)
            pfused    = psf + pun - psf * pun          # Smooth-OR
            vol_arr   = nii_vol.get_fdata().astype(np.float32)
            # simple threshold — no post-processing needed here
            tumour_mask = (pfused > 0.20).astype(np.uint8)
            del psf, pun, pfused, vol_arr
        else:
            print(f'{tag} ⚠ prob_cache files not found — falling back to GT')

    if tumour_mask is None:
        # GT fallback
        seg_arr     = nib.load(seg_path).get_fdata().astype(np.uint8)
        tumour_mask = (seg_arr == 2).astype(np.uint8)
        del seg_arr
        print(f'{tag}   using GT tumour mask')

    print(f'{tag}   tumour voxels={tumour_mask.sum()}')

    # ── Step B: run TotalSegmentator ─────────────────────────────────────────
    out_folder = os.path.join(VESSEL_DIR, vid)
    os.makedirs(out_folder, exist_ok=True)

    # check if we already have any vessel output
    _existing = [f for f in os.listdir(out_folder) if f.endswith('.nii.gz')]
    if _existing:
        print(f'{tag}   using cached TotalSeg output ({len(_existing)} files)')
    else:
        print(f'{tag}   running TotalSegmentator...')
        try:
            run_totalseg(
                vol_path, out_folder,
                fast=False,            # fast=False takes 15-20 min/patient
                device=ts_device,
                task='total',
            )
            print(f'{tag}   ✓ TotalSegmentator done')
        except Exception as e:
            # Print the FULL error so we know what's actually failing
            import traceback
            print(f'{tag}   ✗ TotalSegmentator FAILED:')
            traceback.print_exc()
            continue

    # ── Step C: find vessel mask ──────────────────────────────────────────────
    vessel_path = None
    for candidate in ['liver_vessels.nii.gz',
                       'portal_vein_and_splenic.nii.gz',
                       'portal_vein.nii.gz',
                       'inferior_vena_cava.nii.gz']:
        cp = os.path.join(out_folder, candidate)
        if os.path.exists(cp):
            vessel_path = cp
            print(f'{tag}   vessel file: {candidate}')
            break

    if vessel_path is None:
        available = os.listdir(out_folder)
        print(f'{tag}   ✗ no vessel mask found. Available: {available}')
        continue

    vessel_mask = nib.load(vessel_path).get_fdata() > 0   # bool

    # ── Step D: align vessel mask to CT space ─────────────────────────────────
    if vessel_mask.shape != tumour_mask.shape:
        zoom_factors = np.array(tumour_mask.shape) / np.array(vessel_mask.shape)
        vessel_mask  = scipy_zoom(vessel_mask.astype(np.float32),
                                  zoom_factors, order=0).astype(bool)
        print(f'{tag}   resampled vessel mask to {vessel_mask.shape}')

    # ── Step E: EDT — distance from every voxel to nearest vessel ─────────────
    if tumour_mask.sum() == 0:
        print(f'{tag}   ⚠ empty tumour mask — recording NaN')
        min_dist_mm = mean_dist_mm = np.nan
        tumor_vol_mm3 = 0.0
    else:
        voxel_vol     = float(np.prod(spacing_vol))
        tumor_vol_mm3 = float(tumour_mask.sum()) * voxel_vol
        dist          = distance_transform_edt(~vessel_mask, sampling=spacing_vol)
        tumor_dists   = dist[tumour_mask > 0]
        min_dist_mm   = float(tumor_dists.min())
        mean_dist_mm  = float(tumor_dists.mean())
        print(f'{tag}   vol={tumor_vol_mm3:.0f} mm³  '
              f'min_dist={min_dist_mm:.1f} mm  mean_dist={mean_dist_mm:.1f} mm')

    # ── Step F: save ──────────────────────────────────────────────────────────
    distance_results.append({
        'patient_id':             vid,
        'tumor_vol_mm3':          round(tumor_vol_mm3, 1),
        'min_dist_to_vessel_mm':  round(min_dist_mm,  2) if not np.isnan(min_dist_mm)  else None,
        'mean_dist_to_vessel_mm': round(mean_dist_mm, 2) if not np.isnan(mean_dist_mm) else None,
        'n_tumor_voxels':         int(tumour_mask.sum()),
        'vessel_file':            os.path.basename(vessel_path),
    })
    done_vids.add(vid)
    with open(DIST_CKPT, 'w') as f:
        json.dump({'processed': list(done_vids), 'results': distance_results}, f)
    del tumour_mask, vessel_mask
    if 'dist' in dir():
        del dist

print('\n✓ Loop complete')
print(f'  Processed: {len(distance_results)} / {len(test_patients)} patients')


# In[6]:


import os
import json
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.ndimage import zoom as scipy_zoom

VIZ_DIR = '/kaggle/working/distance_viz'
os.makedirs(VIZ_DIR, exist_ok=True)

# CT liver window
WL, WW = 50, 400
VMIN, VMAX = WL - WW/2, WL + WW/2

RISK_THRESH_MM = 20.0
VESSEL_CANDIDATES = ['liver_vessels.nii.gz',
                     'portal_vein_and_splenic.nii.gz',
                     'portal_vein.nii.gz',
                     'inferior_vena_cava.nii.gz']

def load_tumour_mask(patient, nii_vol):
    vid = patient['vid']
    if not USE_GT_FALLBACK:
        sf_p = os.path.join(PROB_CACHE, f'{vid}_sf.npy')
        un_p = os.path.join(PROB_CACHE, f'{vid}_un.npy')
        if os.path.exists(sf_p) and os.path.exists(un_p):
            psf = np.load(sf_p); pun = np.load(un_p)
            pfused = psf + pun - psf * pun
            return (pfused > 0.20).astype(np.uint8)
    seg_arr = nib.load(patient['seg']).get_fdata().astype(np.uint8)
    return (seg_arr == 2).astype(np.uint8)

def load_vessel_mask(vid, target_shape):
    folder = os.path.join(VESSEL_DIR, vid)
    if not os.path.isdir(folder):
        return None
    vpath = next((os.path.join(folder, c) for c in VESSEL_CANDIDATES
                  if os.path.exists(os.path.join(folder, c))), None)
    if vpath is None:
        return None
    vm = nib.load(vpath).get_fdata() > 0
    if vm.shape != target_shape:
        zf = np.array(target_shape) / np.array(vm.shape)
        vm = scipy_zoom(vm.astype(np.float32), zf, order=0).astype(bool)
    return vm

def visualize_patient(patient):
    vid = patient['vid']
    nii_vol = nib.load(patient['vol'])
    spacing = np.array(nii_vol.header.get_zooms()[:3], dtype=np.float64)

    tmask = load_tumour_mask(patient, nii_vol) > 0
    vmask = load_vessel_mask(vid, tmask.shape)
    if vmask is None or vmask.sum() == 0 or tmask.sum() == 0:
        print(f'{vid}: missing tumour/vessel mask — skipped')
        return None

    # Find the closest tumour-vessel pair
    tum_idx = np.argwhere(tmask)
    ves_idx = np.argwhere(vmask)
    tree = cKDTree(ves_idx * spacing)
    d_mm, nn = tree.query(tum_idx * spacing)
    k = int(d_mm.argmin())
    p_t = tum_idx[k]
    p_v = ves_idx[nn[k]]
    min_d = float(d_mm[k])

    # Choose axial slice (largest spacing = through-plane)
    z_axis = int(np.argmax(spacing))
    rows, cols = [a for a in range(3) if a != z_axis]
    z_t, z_v = int(p_t[z_axis]), int(p_v[z_axis])
    lo, hi = sorted([z_t, z_v])
    sl = [slice(None)] * 3
    sl[z_axis] = slice(lo, hi+1)
    ves_slab = vmask[tuple(sl)].any(axis=z_axis)

    vol = nii_vol.get_fdata().astype(np.float32)
    ct_slice = np.take(vol, z_t, axis=z_axis)
    tum_slice = np.take(tmask, z_t, axis=z_axis)
    aspect = spacing[rows] / spacing[cols]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(ct_slice, cmap='gray', vmin=VMIN, vmax=VMAX, aspect=aspect)
    ax.imshow(np.ma.masked_where(~tum_slice, tum_slice),
              cmap='autumn', alpha=0.45, aspect=aspect)
    ax.imshow(np.ma.masked_where(~ves_slab, ves_slab),
              cmap='cool', alpha=0.55, aspect=aspect)

    rt = (p_t[rows], p_t[cols])
    rv = (p_v[rows], p_v[cols])
    ax.plot([rt[1], rv[1]], [rt[0], rv[0]], '--', color='yellow', lw=2)
    ax.scatter(rt[1], rt[0], c='lime', s=60, edgecolors='k', zorder=5)
    ax.scatter(rv[1], rv[0], c='cyan', s=60, edgecolors='k', zorder=5)

    ax.set_title(f'{vid} – min distance = {min_d:.1f} mm')
    ax.axis('off')
    plt.tight_layout()
    out_path = os.path.join(VIZ_DIR, f'{vid}_distance_{min_d:.0f}mm.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    if SHOW_INLINE:
        plt.show()
    else:
        plt.close()
    return min_d

# -------------------------------------------------------------------
# Load the pre‑computed results or compute distances on the fly
# -------------------------------------------------------------------
if 'distance_results' not in dir() or not distance_results:
    # fallback: load from CSV if the 4th cell wasn't run
    import pandas as pd
    csv_path = '/kaggle/input/notebooks/maamarfaroukbenbada/totalseg/tumor_vessel_distance.csv'
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        distance_results = df.to_dict('records')
    else:
        print("No distance results found. Run the 4th cell first.")
        distance_results = []

# Show all high‑risk patients
SHOW_INLINE = True   # set False to just save figures

for rec in distance_results:
    vid = rec['patient_id']
    min_d = rec.get('min_dist_to_vessel_mm')
    if min_d is None or min_d >= RISK_THRESH_MM:
        continue
    # find the corresponding patient dict
    pat = next((p for p in test_patients if p['vid'] == vid), None)
    if pat is None:
        print(f'Skipping {vid} – not found in test_patients list')
        continue
    print(f'\nVisualising {vid} (min distance = {min_d:.1f} mm)')
    visualize_patient(pat)

print(f"\n✓ Figures saved to {VIZ_DIR}")

