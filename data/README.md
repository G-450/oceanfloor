# Dataset Manifest

Raw datasets, videos, extracted frames, and large 3D reference models are **excluded from Git** via `.gitignore`. Every teammate should place datasets at the paths below to keep scripts consistent.

## 1. BVI-Coral (Primary Untouched Underwater Videos)
- **Source:** Zenodo — *BVI-Coral: Underwater scenes for 3D reconstruction* (University of Bristol / BVI)
- **DOI / Record:** `10.5281/zenodo.11093417` (`https://zenodo.org/records/11093417`)
- **License:** CC BY 4.0
- **Local path:** `data/raw_videos/bvi_coral/`
- **Why included:** Unprocessed 1080p 50 fps underwater videos captured moving around coral targets — ideal for fair `E0` vs `E1` (white balance) / `E2` (CLAHE) / `E3` (Retinex) testing.
- **Downloaded clips:**
  - `Original11411.mp4` (38.5 MB) — green cast (`1920×1080`, 50 fps, 809 frames)
  - `Original11413.mp4` (34.0 MB) — warm/murky cast (`1920×1080`, 50 fps, 718 frames)
  - `Original11414.mp4` (36.5 MB) — blue-green / red-attenuated (`1920×1080`, 50 fps, 767 frames)

## 2. SeaThru-NeRF (Static Multi-View Underwater Images)
- **Source:** CVPR 2023 *SeaThru-NeRF* (photos credit: Matan Yuval)
- **Repository:** `https://github.com/deborahLevy130/seathru_NeRF`
- **Download:** Google Drive archive linked from the repo README (`SeathruNeRF_dataset.zip`, ~594 MB)
- **Local path:** `data/datasets/seathru_nerf/SeathruNeRF_dataset/`
- **Contents:**
  - `Curasao/` — 21 PNGs (`1776×1182`) + reference `sparse/0`
  - `IUI3-RedSea/` — 29 PNGs (`1370×913`) + reference `sparse/0`
  - `JapaneseGradens-RedSea/` — 20 PNGs (`1370×913`) + reference `sparse/0`
  - `Panama/` — 18 PNGs (`1776×1182`) + reference `sparse/0`
- **Important caveat:** Per the dataset's `README.txt`, the `images_wb` images are **already resized and globally white-balanced**. Report this explicitly when comparing `E0` vs `E1` on SeaThru-NeRF.

## 3. Abyssal (Large-Scale Wreck Photogrammetry)
- **Source:** Zenodo — *Abyssal: A Large-scale Underwater 3D Reconstruction Dataset* (Wang, Anantrasirichai, Seymour / NPS)
- **DOI / Record:** `https://zenodo.org/records/21824088`
- **License:** CC BY 4.0
- **Local path:** `data/datasets/abyssal/`
- **Archive:** `Abyssal.zip` (~2.89 GB) — `ISRO` (Tokai Maru shipwreck, 2,239 images) and `KWAJ` (F4U-1 Corsair aircraft wreck, 1,294 images) with cleaned reference photogrammetry models.
- **Note:** Use a manageable subset of images for controlled `E0–E3` runs on laptop GPUs.

## 4. DIGI4ECO OBSEA (Calibrated Underwater Stereo + Reference 3D Models)
- **Source:** Zenodo — Horizon Europe DIGI4ECO D4.2 (`2026-05-19`, OBSEA observatory, 20 m depth)
- **License:** CC BY 4.0
- **Local path:** `data/datasets/digi4eco_obsea/`
- **Records:**
  - **Calibration (`DS1`):** `https://zenodo.org/records/23533118` — `DIGI4ECO_OBSEA_20260519_DS1_calibration_v1.0.zip` (89.8 MB) — OpenCV in-air + flat-port Pinax underwater calibration & rectification script.
  - **Reference 3D model — `obsea` (`DS1P2`):** `https://zenodo.org/records/23534136` — `DIGI4ECO_OBSEA_20260519_DS1P2_3d-model_obsea_v1.0.zip` (459.9 MB)
  - **Reference 3D model — `biotope_1` (`DS1P3`):** `https://zenodo.org/records/23534544` — `DIGI4ECO_OBSEA_20260519_DS1P3_3d-model_biotope_1_v1.0.zip` (318.9 MB)
  - **Raw stereo images (`DS1`, optional/large):** `biotope_0` (5.78 GB), `obsea` (7.99 GB), `biotope_1` (8.37 GB) — from record `23533118`.
  - **Pre-enhanced/rectified (`DS1P1`, optional):** `https://zenodo.org/records/23533972` (2.8–3.6 GB per sequence).
- **Why useful:** Provides real underwater flat-port refraction parameters and textured reference meshes for geometric evaluation (Chamfer / cloud-to-cloud / F-score) without guessing accuracy.
