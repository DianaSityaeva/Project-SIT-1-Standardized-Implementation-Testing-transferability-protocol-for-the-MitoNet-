# Project-SIT-1-Standardized-Implementation-Testing-transferability-protocol-for-the-MitoNet-
SIT-1 (Standardized Implementation &amp; Testing): Cross-organ MitoNet transferability &amp; mitochondrial morphometry benchmark. (• : Comparative Analysis of MitoNet Transferability and Mitochondrial Morphometry Across Tissues and Organs) Lead: Diana V. Sityaeva (ICG SB RAS, 2026).

# Comparative Analysis of MitoNet Transferability Across Tissues and Organs (`SIT-1`)

**Project Lead & Concept Author:** Diana V. Sityaeva  
**Affiliation:** Federal Research Center Institute of Cytology and Genetics SB RAS (ICG SB RAS) — *Department of Mathematical Modeling and Bioinformatics; Department of Cell Biology*  
**Program:** Bioinformatics Institute Annual Project (`SIT-1`)

---

## 1. Scientific Rationale & Background

**MitoNet** (Conrad & Narayan, *Cell Systems*, 2023), built on the *Panoptic-DeepLab* architecture (Cheng et al., *CVPR*, 2020), is a generalist instance segmentation model trained on **CEM-MitoLab** (~21,860 2D patches derived from the unlabeled *CEM1.5M / CEM500K* dataset; Conrad & Narayan, *eLife*, 2021).

However, the modality and tissue distribution in *CEM-MitoLab* is strongly skewed:
* **By EM Modality:** **75.6%** FIB-SEM vs. only **14.3%** conventional TEM and **5.2%** SBF-SEM.
* **By Tissue / Organ:** Dominated by epithelium (20.4%), embryonic tissues (8.1%), and brain (7.7%), whereas lung (4.3%), colon/intestine (3.0%), pancreas (1.4%), and bone (1.4%) represent minor fractions.

Prior literature demonstrates that segmentation accuracy drops when transferring models to cells with altered ultrastructure (e.g., viral infection; *MMC 2023, abstract 227*) or complex morphologies with tight inter-mitochondrial contacts (Wei et al., *MitoEM, MICCAI*, 2020; Franco-Barranco et al., *IEEE TMI*, 2023). Therefore, this repository provides a reproducible benchmarking pipeline to answer a critical biological question: **Can raw, unedited MitoNet segmentation masks be trusted for quantitative mitochondrial morphometry across distinct organs, or does automated inference introduce statistically significant distortions compared to manual Ground Truth?**

---

## 2. End-to-End Pipeline Architecture

### Step 1. Automated Dataset Retrieval & Filtering from EMPIAR (`src/empiar_loader.py`)
* **Goal:** Automatically download raw, unlabeled electron microscopy (EM) datasets for distinct organs and tissues (e.g., kidney, liver, heart, lung, skeletal muscle) from the **EMPIAR** archive while preventing data leakage.
* **Implementation Details:**
  * Queries the EMPIAR REST API (`https://www.ebi.ac.uk/empiar/api/entry/EMPIAR-XXXXX/`) and FTP/HTTP servers.
  * **Data Leakage Filter:** Programmatically verifies `release_date > 2022-12-31` (strictly post-dating the *CEM-MitoLab* training release) and cross-checks against *CEM500K* (`EMPIAR-10592`).
  * **Metadata Registry (`data/datasets_registry.csv`):** Logs dataset ID (DOI `10.6019/EMPIAR-XXXXX`), organ/tissue, organism, EM modality (`TEM`, `FIB-SEM`, `SBF-SEM`), license (`CC-BY` / `CC0`), and physical resolution (`pixel_size_nm`).
  * **Standardization:** Stores raw images in `data/raw/<organ>/`, extracts representative 2D slices from 3D volumes at comparable resolutions (5–15 nm/pixel), and applies intensity normalization.
* **Key Literature:** Iudin et al., *Nature Methods*, 2016 (EMPIAR archive structure); Conrad & Narayan, *eLife*, 2021, Fig. 1c (*CEM500K* organism/tissue breakdown); He et al., *bioRxiv*, 2025 (`doi:10.1101/2025.04.13.648639` — cross-organ EM classification across 11–12 tissue types).

### Step 2. Batch MitoNet Inference & Visual Mask Rendering (`src/inference_mitonet.py`)
* **Goal:** Run pretrained **MitoNet v1** on raw EM images so that every individual mitochondrion is segmented and assigned a unique ID, generating visual copies of the original images overlaid with colored masks and labels.
* **Implementation Details:**
  * Uses `empanada-dl` (`PanopticDeepLabEngine2D`) with official `MitoNet_v1` weights (Zenodo DOI: `10.5281/zenodo.6512226`).
  * **Instance Segmentation:** Produces 16-bit integer label matrices (`uint16`) in `data/predictions_raw/<organ>/` where `0` = background and `1, 2, 3, ..., N` = unique mitochondrial instance IDs.
  * **Overlay Rendering:** Uses `skimage.color.label2rgb` to overlay semi-transparent colored masks, membrane contours, and `#ID` text labels at each mitochondrion's centroid, saving visual outputs to `data/visualized_masks/<organ>/` under the original filenames.
* **Key Literature:** Conrad & Narayan, *Cell Systems*, 2023 (*MitoNet* and `empanada` napari plugin); Cheng et al., *CVPR*, 2020 (*Panoptic-DeepLab*).

### Step 3. Interactive Side-by-Side Dataset Viewer (`app.py` via Streamlit)
* **Goal:** Provide a visual interface where raw EM images of a tissue (e.g., kidney) appear on the left and the exact same images with segmented mitochondria appear on the right, allowing row-by-row image selection with instant per-image segmentation and morphometry metrics.
* **Implementation Details:**
  * **Interactive Image Registry:** Clicking any row in the tissue dataset table (`Kidney_01.tif`, `Kidney_02.tif`, etc.) updates the viewer synchronously.
  * **Dual-Pane Viewer:**
    * *Left Panel:* Raw unlabeled EM image (for inspecting cristae, outer membranes, and fixation quality).
    * *Right Panel:* Identical image overlaid with *MitoNet* instance masks and `#ID` labels (with a toggle for manual *Ground Truth* masks or FP/FN error maps).
  * **Instant Frame Metrics:** Displays mitochondrial count, total mitochondrial area, `Pixel Dice`, `Object F1@0.50`, and `AP@0.50:0.95` directly below the image pair.
* **Key Literature:** Visual verification workflows from `napari` / `empanada` (Conrad & Narayan, 2023) and GT vs. Consensus comparison (*CEM-MitoLab*, Fig. 1b).

### Step 4. Level 1 Analytics — Individual Mitochondrion Feature Extraction (`src/morphometry.py`)
* **Goal:** Extract a comprehensive morphometric and ultrastructural feature table for every single numbered mitochondrion (`ID 1..N`) across all cells, scaled to physical units.
* **Implementation Details:**
  * Powered by `skimage.measure.regionprops_table` using both the instance mask and the original grayscale `intensity_image` scaled by `pixel_size_nm`. Border-touching objects are flagged (`is_border`) and excluded from size calculations.
  * **Linear & Area Dimensions (nm / nm²):**
    * `Mito_ID` & `Image_ID`
    * `Area_nm2` ($	ext{pixels} 	imes 	ext{pixel\_size}^2$) & `Perimeter_nm` ($	ext{pixels} 	imes 	ext{pixel\_size}$)
    * `Width_nm` (minor axis length) & `Length_nm` (major axis length)
  * **Shape Descriptors:**
    * `Circularity` ($4\pi \cdot 	ext{Area} / 	ext{Perimeter}^2$), `Eccentricity` ($0	ext{--}1$), `Aspect_Ratio` ($	ext{Length} / 	ext{Width}$), and `Solidity` ($	ext{Area} / 	ext{ConvexArea}$ — sensitive indicator of false merges between adjacent mitochondria).
  * **Cristae & Matrix Ultrastructure Proxies (within each instance mask):**
    * `Matrix_Mean_Intensity`: Mean electron density (distinguishing condensed dark vs. swollen electron-lucent mitochondria).
    * `Cristae_Density_Index` & `Cristae_Width_Proxy`: Intra-mitochondrial intensity standard deviation, GLCM texture contrast, and Sobel gradient magnitude capturing cristae packing and contrast (with optional direct cristae segmentation via *MitoS*).
* **Key Literature:** Fischer et al., *iScience*, 2020 (*MitoSegNet* feature set: area, perimeter, eccentricity, solidity); Jang et al., *Scientific Reports*, 2025 (automated TEM segmentation paired with automated mitochondrial morphology quantification).

### Step 5. Level 2 Analytics — Per-Image / Per-Cell Aggregation (`src/morphometry.py`)
* **Goal:** Aggregate all segmented mitochondria belonging to a single image/cell into a second summary table where **1 row = 1 image/cell**.
* **Implementation Details:**
  * Groups Level 1 features by `Image_ID` (`df.groupby("Image_ID")`).
  * Computes `Mito_Count`, `Mito_Area_Fraction (%)`, `Mean_Area_nm2 ± SD`, `Median_Area_nm2`, `Mean_Width_nm ± SD`, `Mean_Circularity ± SD`, `Mean_Solidity ± SD`, and `Mean_Cristae_Index ± SD`.

### Step 6. Level 3 Analytics — Whole-Tissue Summary & Manual GT vs. MitoNet Comparison (`src/evaluate.py`)
* **Goal:** Pool all images of a given tissue/organ into a unified dataset, compute tissue-wide averages, and quantify how unedited *MitoNet* predictions deviate from manual *Ground Truth* annotations.
* **Implementation Details:**
  * **Dual-Branch Evaluation:** Runs identical morphometric pipelines on manual *Ground Truth* (`napari` / `CVAT` / `QuPath`) and raw *MitoNet* predictions.
  * **Instance Segmentation Metrics:** Uses 1-to-1 Hungarian matching (`scipy.optimize.linear_sum_assignment`) to compute `Pixel Dice`, `Precision`, `Recall`, `F1@0.50`, `AP@0.50`, `AP@0.75`, `AP@0.50:0.95` (COCO standard), `Merge Rate` (false merges of touching organelles), and `False Positive Rate`.
  * **Tissue Distortion Table (`Tissue_Summary_Comparison`):**

| Tissue Metric (e.g., Kidney) | Manual Ground Truth (`Mean ± SD`) | Unedited MitoNet (`Mean ± SD`) | Algorithm Bias (`%`) | Statistical Significance |
| :--- | :--- | :--- | :--- | :--- |
| **Mitochondrial Area ($	ext{nm}^2$)** | Reference GT | Raw MitoNet | `(Auto - GT) / GT * 100` | Mann–Whitney U / t-test (`p-value`) |
| **Width & Perimeter ($	ext{nm}$)** | Reference GT | Raw MitoNet | Linear size shift (`%`) | `p-value` |
| **Shape (`Circularity` / `Solidity`)** | Reference GT | Raw MitoNet | Merge-induced distortion (`%`) | `p-value` |
| **Cristae & Matrix Contrast** | Reference GT | Raw MitoNet | Boundary drift bias (`%`) | `p-value` |

* **Key Literature:** Wei et al., *MICCAI*, 2020 (*MitoEM* AP adaptation and tight-contact failure analysis); Franco-Barranco et al., *IEEE TMI*, 2023 (instance segmentation benchmarking schemes); Lucchi et al., *IEEE TMI*, 2012 (classic EM mitochondria benchmark).

### Step 7. Ready-to-Use Processed Dataset Export (`src/exporter.py`)
* **Goal:** Allow one-click download of the complete processed dataset containing all original images overlaid with segmentation masks alongside a unified multi-level morphometry report.
* **Output Archive (`MitoNet_Benchmark_<Organ>.zip`):**
  * `01_images_with_masks/` — Full set of original EM images overlaid with colored masks and `#ID` labels (`.png` / `.tif`).
  * `02_raw_instance_masks/` — Clean 16-bit instance label matrices (`uint16 .tif`) for downstream computational reuse.
  * `03_Morphometry_and_Metrics_Report.xlsx` — Multi-sheet workbook:
    * *Sheet 1 (`All_Mitochondria_Level1`):* Individual features for every mitochondrion across all cells.
    * *Sheet 2 (`Per_Image_Summary_Level2`):* Mean and SD values aggregated per image/cell.
    * *Sheet 3 (`Tissue_GT_vs_MitoNet_Level3`):* Whole-tissue summary and statistical bias assessment (Manual GT vs. Automated MitoNet).
    * *Sheet 4 (`Segmentation_Quality_Metrics`):* `Pixel Dice`, `F1@0.50`, `AP@0.50:0.95`, and `Merge Rate` per image and organ.

---

## 3. Repository Structure

```text
mitonet-transferability-benchmark/
├── .gitignore
├── README.md
├── requirements.txt
├── app.py                          # Streamlit interactive side-by-side viewer & dataset exporter
├── docs/
│   └── annotation_protocol.md      # Standard Operating Procedure (SOP) for manual GT annotation
├── data/
│   ├── datasets_registry.csv       # Metadata registry of post-2022 EMPIAR datasets
│   ├── raw/                        # Raw unlabeled EM images (git-ignored)
│   ├── ground_truth/               # Manual expert instance masks (git-ignored)
│   ├── predictions_raw/            # Raw uint16 MitoNet label masks (git-ignored)
│   └── visualized_masks/           # EM images overlaid with colored masks & IDs (git-ignored)
├── notebooks/
│   ├── 01_empiar_exploration.ipynb
│   ├── 02_mitonet_inference.ipynb
│   └── 03_statistical_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── empiar_loader.py            # Step 1: EMPIAR API downloader & data leakage filter
│   ├── inference_mitonet.py        # Step 2: Batch MitoNet inference & overlay renderer
│   ├── morphometry.py              # Steps 4 & 5: Level 1 (per-mito) & Level 2 (per-image) features
│   ├── evaluate.py                 # Step 6: Hungarian matching, Dice, F1, AP@0.50:0.95 & GT vs Auto
│   └── exporter.py                 # Step 7: ZIP dataset & Excel report packager
└── results/
    ├── metrics_summary.csv
    └── figures/
```

---

## 4. Quickstart

```bash
# 1. Create and activate environment
conda create -n mitonet-bench python=3.11 -y
conda activate mitonet-bench

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the interactive side-by-side viewer
streamlit run app.py
```

---

## 5. Core References

1. **Conrad, R., & Narayan, K.** (2023). Instance segmentation of mitochondria in electron microscopy images with a generalist deep learning model trained on a diverse dataset. *Cell Systems*, 14(1), 58–71. `DOI: 10.1016/j.cels.2022.12.006`
2. **Conrad, R., & Narayan, K.** (2021). CEM500K, a large-scale heterogeneous unlabeled cellular electron microscopy image dataset for deep learning. *eLife*, 10, e65894. `DOI: 10.7554/eLife.65894`
3. **Cheng, B., et al.** (2020). Panoptic-DeepLab: A Simple, Strong, and Fast Baseline for Bottom-Up Panoptic Segmentation. *CVPR*, 12475–12485.
4. **Iudin, A., et al.** (2016). EMPIAR: a public archive for raw electron microscopy image data. *Nature Methods*, 13, 387–388. `DOI: 10.1038/nmeth.3806`
5. **Wei, D., et al.** (2020). MitoEM Dataset: Large-scale 3D Mitochondria Instance Segmentation from EM Images. *MICCAI*, LNCS 12265, 66–76. `DOI: 10.1007/978-3-030-59722-1_7`
6. **Franco-Barranco, D., et al.** (2023). Current Progress and Challenges in Large-scale 3D Mitochondria Instance Segmentation. *IEEE Transactions on Medical Imaging*, 42(12), 3956–3971. `DOI: 10.1109/TMI.2023.3320497`
7. **Lucchi, A., et al.** (2012). Supervoxel-Based Segmentation of Mitochondria in EM Image Stacks with Learned Shape Features. *IEEE Transactions on Medical Imaging*, 31(2), 474–486.
8. **Fischer, C. A., et al.** (2020). MitoSegNet: Easy-to-use Deep Learning Segmentation for Analyzing Mitochondrial Morphology. *iScience*, 23(10), 101601. `DOI: 10.1016/j.isci.2020.101601`
9. **Jang, C., Lee, H., Yoo, J., & Yoon, H.** (2025). Deep learning-driven automated mitochondrial segmentation for analysis of complex transmission electron microscopy images. *Scientific Reports*, s41598-025-03311-1.
10. **He, L., et al.** (2025). Unifying the Electron Microscopy Multiverse through a Large-scale Foundation Model. *bioRxiv*. `DOI: 10.1101/2025.04.13.648639`
11. **Microscience Microscopy Congress** (2023). Automated Segmentation of Mitochondria in Virus-Infected Cells using Deep Learning Models. *MMC 2023*, Abstract 227. `DOI: 10.22443/rms.mmc2023.227`
