# Project SIT-1 (Standardized Implementation & Testing): Comparative Analysis of MitoNet Transferability & Mitochondrial Morphometry Across Tissues and Organs

**Project Lead & Concept Author:** Diana V. Sityaeva  
**Affiliation:** Federal Research Center Institute of Cytology and Genetics SB RAS (ICG SB RAS) — *Department of Mathematical Modeling and Bioinformatics; Department of Cell Biology*  
**Program:** Bioinformatics Institute Annual Project (`SIT-1`)

---

## 1. Scientific Rationale & Domain Shift Context

**MitoNet** (Conrad & Narayan, *Cell Systems*, 2023), built on the *Panoptic-DeepLab* architecture (Cheng et al., *CVPR*, 2020), is a generalist instance segmentation model pre-trained on **CEM1.5M** (~1.5 × 10⁶ unlabeled EM images) and trained on **CEM-MitoLab** (~21,860 2D patches containing ~135,000 labeled mitochondrial instances).

However, both *CEM-MitoLab* and recent large-scale benchmarks (**MitoEM 2.0**; Liu et al., *bioRxiv*, Nov 2025) reveal critical structural biases and domain-shift challenges:
* **Modality Skew:** In *CEM-MitoLab*, **75.6%** of training patches originate from FIB-SEM, whereas conventional TEM accounts for only **14.3%** and SBF-SEM for **5.2%**.
* **Tissue Skew:** Training data is heavily concentrated in epithelium (20.4%), embryonic tissues (8.1%), and brain (7.7%), while visceral organs such as lung (4.3%), colon/intestine (3.0%), pancreas (1.4%), and bone (1.4%) represent tiny fractions.
* **Semantic vs. Instance Accuracy Gap:** As demonstrated in **MitoEM 2.0**, zero-shot **MitoNet** achieves solid semantic voxel overlap (**76.0%** average Accuracy@50), yet its **instance-level accuracy drops sharply to 27.2%** across complex tissues (e.g., **35.4%** in kidney podocytes `ME2-Podo`, **35.0%** in pancreatic $\beta$-cells `ME2-Beta`, and **27.0%** in cerebellar mossy fibers `ME2-Mossy`) due to false merges of tightly packed mitochondria and fragmentation of elongated organelles.
* **Need for Proofreading & Morphometric Validation:** In the original *MitoNet* study on mouse kidney and liver volumes (Conrad & Narayan, *Cell Systems*, 2023, Fig. 5), substantial manual cleanup operations (splitting merged instances, removing false positives, and filtering boundary objects) were required before extracting reliable biological morphometry (volume, surface area, cross-sectional radius, elongation, and flatness).

**Core Hypothesis of `SIT-1`:** This repository implements a standardized, reproducible benchmarking and visualization pipeline to evaluate **zero-shot MitoNet transferability** across distinct tissues and organs (kidney, liver, heart, lung, skeletal muscle, etc.) and quantify **how unedited automated segmentation distorts biological morphometry (area, perimeter, width, shape, and cristae/matrix ultrastructure) compared to expert manual Ground Truth**.

---

## 2. End-to-End Pipeline Architecture

### Step 1. Automated Dataset Retrieval, Standardization & Hardness Profiling (`src/empiar_loader.py`)
* **Objective:** Automatically query and download raw, unlabeled 2D/3D electron microscopy (EM) datasets for specific organs and tissues from the **EMPIAR** archive while enforcing strict data-leakage controls and recording physical metadata.
* **Implementation Details:**
  * **EMPIAR REST API & FTP Loader:** Connects to `https://www.ebi.ac.uk/empiar/api/entry/EMPIAR-XXXXX/` to fetch raw image volumes/slices (`.tif`, `.mrc`) into `data/raw/<organ>/`.
  * **Strict Data Leakage Filter:** Programmatically enforces `release_date > 2022-12-31` (strictly post-dating the *CEM-MitoLab* training corpus) and cross-checks entries against *CEM500K* (`EMPIAR-10592`).
  * **Metadata Registry (`data/datasets_registry.csv`):** Logs dataset ID (DOI `10.6019/EMPIAR-XXXXX`), organ/tissue, cell type, organism, imaging modality (`TEM`, `FIB-SEM`, `SBF-SEM`, `ssSEM`), license (`CC-BY` / `CC0`), and **physical resolution (`pixel_size_nm` / voxel spacing)**.
  * **Standardization & Instance Hardness Metrics:** Extracts representative 2D crops at comparable resolutions (5–16 nm/pixel), normalizes contrast (1–99th percentile / CLAHE), and computes quantitative dataset complexity metrics from **MitoEM 2.0**:
    * **Dilation Collision Index ($\text{DCI}$):** $\text{DCI}_i = \#\{j \neq i \mid \text{Dilate}(M_i, B_{r_d}) \cap M_j \neq \emptyset\}$ — quantifies mitochondrial crowding and boundary collision risk (predicting false merges).
    * **Erosion Fragility Index ($\text{EFI}$):** $\text{EFI}_i = N_{\text{components}}(\text{Erode}(M_i, B_{r_e}))$ — quantifies topological fragility of constricted or branched mitochondria (predicting split errors).
* **Literature Grounding:** Iudin et al., *Nature Methods*, 2016 (EMPIAR archive standards); Conrad & Narayan, *eLife*, 2021, Fig. 1c (*CEM500K* tissue/organism taxonomy); Liu et al., *MitoEM 2.0*, *bioRxiv*, 2025 ($\text{DCI}$ & $\text{EFI}$ instance hardness framework); He et al., *bioRxiv*, 2025 (`doi:10.1101/2025.04.13.648639` — cross-organ EM classification across 11–12 tissue types).

### Step 2. Batch Zero-Shot MitoNet Inference & Overlay Rendering (`src/inference_mitonet.py`)
* **Objective:** Run pretrained **MitoNet v1** in zero-shot mode on raw unlabeled EM images so that every individual mitochondrion is segmented and assigned a unique integer ID, generating visual copies of the original images overlaid with colored masks and labels.
* **Implementation Details:**
  * **Inference Engine:** Uses `empanada-dl` (`PanopticDeepLabEngine2D`) with official `MitoNet_v1` weights (Zenodo DOI: `10.5281/zenodo.6512226`), configurable semantic confidence (`0.5`) and contour/center thresholds (`0.3`), plus small-object filtering (`min_size`).
  * **Instance Label Matrices:** Saves 16-bit integer masks (`uint16 .tif`) to `data/predictions_raw/<organ>/` where `0` = background and `1, 2, 3, ..., N` = unique mitochondrial instance IDs.
  * **Visual Mask Rendering:** Uses `skimage.color.label2rgb` to overlay semi-transparent colored instance masks, outer membrane contours, and `#ID` text labels at each mitochondrion's centroid, saving ready-to-view images to `data/visualized_masks/<organ>/` under identical filenames.
* **Literature Grounding:** Conrad & Narayan, *Cell Systems*, 2023 (*MitoNet* and `empanada` package); Cheng et al., *CVPR*, 2020 (*Panoptic-DeepLab* bottom-up instance grouping).

### Step 3. Interactive Side-by-Side Dataset Viewer (`app.py` via Streamlit)
* **Objective:** Provide an interactive browser interface where raw EM images of a selected tissue (e.g., kidney) appear on the left and the exact same images with segmented mitochondria appear on the right, allowing row-by-row image selection with instant per-image segmentation and morphometry metrics.
* **Implementation Details:**
  * **Interactive Tissue Image Table:** Displays all images in the active organ dataset (`Kidney_01.tif`, `Kidney_02.tif`, etc.) with per-frame summary statistics. Clicking any row updates the dual-pane viewer synchronously.
  * **Dual-Pane Side-by-Side Viewer:**
    * *Left Panel:* Raw unlabeled EM image (for inspecting cristae architecture, double outer membranes, and fixation artifacts).
    * *Right Panel:* Identical image overlaid with colored *MitoNet* instance masks and `#ID` numbers, with a mode switcher to inspect **Manual Ground Truth** masks or **Error Maps (TP / False Merges / False Positives / False Negatives)**.
  * **Instant Frame Metrics Card:** Displays mitochondrial count, total mitochondrial area fraction, `Pixel Dice`, `Object F1@0.50`, `AP@0.50:0.95`, and `Panoptic Quality (PQ)` immediately beneath the image pair.
* **Literature Grounding:** Proofreading workflows from `empanada-napari` (Conrad & Narayan, 2023) and GT vs. Consensus visualization (*CEM-MitoLab*, Fig. 1b).

### Step 4. Level 1 Analytics — Individual Mitochondrion Morphometry & Cristae Ultrastructure (`src/morphometry.py`)
* **Objective:** Extract a comprehensive morphometric and ultrastructural feature table for every single numbered mitochondrion (`ID 1..N`) across all cells, scaled to physical units ($\text{nm}$ and $\text{nm}^2$).
* **Implementation Details:**
  * Computed via `skimage.measure.regionprops_table` combining the instance label matrix with the original grayscale `intensity_image` and `pixel_size_nm`. Border-touching instances (`skimage.segmentation.clear_border`) are flagged (`is_border = True`) and excluded from size statistics to prevent truncation bias (following Conrad & Narayan, 2023, Fig. 5a).
  * **Linear & Area Geometry (in $\text{nm}$ / $\text{nm}^2$):**
    * `Mito_ID` & `Image_ID`
    * `Area_nm2` ($\text{pixels} \times \text{pixel\_size}^2$) & `Perimeter_nm` ($\text{pixels} \times \text{pixel\_size}$)
    * `Width_nm` (minor axis length — cross-sectional mitochondrial width) & `Length_nm` (major axis length)
  * **Shape & Topology Descriptors:**
    * `Circularity` ($4\pi \cdot \text{Area} / \text{Perimeter}^2$), `Eccentricity` ($0\text{--}1$), `Aspect_Ratio` ($\text{Length} / \text{Width}$), and `Solidity` ($\text{Area} / \text{ConvexArea}$ — sensitive indicator of false merges between touching mitochondria).
  * **Cristae & Matrix Ultrastructure Proxies (computed inside each instance mask):**
    * `Matrix_Optical_Density`: Mean pixel intensity (`intensity_mean`), distinguishing dark condensed mitochondria from electron-lucent swollen mitochondria.
    * `Cristae_Contrast_Index` & `Cristae_Packing_Proxy`: Intra-mitochondrial intensity standard deviation (`intensity_std`), GLCM texture contrast, and Sobel edge density capturing cristae membrane packing and contrast (with optional direct cristae segmentation via *MitoS*).
* **Literature Grounding:** Fischer et al., *iScience*, 2020 (*MitoSegNet* feature set: area, perimeter, eccentricity, solidity); Jang et al., *Scientific Reports*, 2025 (automated TEM segmentation paired with automated mitochondrial morphology quantification); Conrad & Narayan, *Cell Systems*, 2023, Fig. 5e (cross-tissue morphometric distributions).

### Step 5. Level 2 Analytics — Per-Image / Per-Cell Aggregation (`src/morphometry.py`)
* **Objective:** Aggregate all segmented mitochondria belonging to a single image/cell into a second summary table where **1 row = 1 image/cell**.
* **Implementation Details:**
  * Groups Level 1 features by `Image_ID` (`df.groupby("Image_ID")`).
  * Outputs `Mito_Count`, `Mito_Density_per_um2`, `Mito_Area_Fraction (%)`, `Mean_Area_nm2 ± SD`, `Median_Area_nm2`, `Mean_Width_nm ± SD`, `Mean_Circularity ± SD`, `Mean_Solidity ± SD`, and `Mean_Cristae_Index ± SD`.

### Step 6. Level 3 Analytics — Whole-Tissue Summary & Manual GT vs. MitoNet Comparison (`src/evaluate.py`)
* **Objective:** Pool all images of a given tissue/organ into a unified dataset, compute tissue-wide averages, and rigorously evaluate how unedited *MitoNet* predictions deviate from manual *Ground Truth* annotations.
* **Implementation Details:**
  * **Dual-Branch Evaluation:** Runs identical morphometric pipelines on **Manual Ground Truth** (proofread in `napari` / `CVAT` / `QuPath` per `docs/annotation_protocol.md`) and **Unedited Zero-Shot MitoNet** predictions.
  * **Instance & Semantic Segmentation Metrics:** Uses 1-to-1 Hungarian matching (`scipy.optimize.linear_sum_assignment` on IoU cost matrix, following Franco-Barranco et al., *IEEE TMI*, 2023 and *MitoEM 2.0*) to compute:
    * Semantic overlap: `Pixel Dice` and `Semantic IoU`.
    * Object-level accuracy: `Precision`, `Recall`, `F1@0.50`, `AP@0.50`, `AP@0.75`, `AP@0.50:0.95` (COCO standard), and `Panoptic Quality (PQ)`.
    * Topological error breakdown: `Merge Rate` (under-segmentation of touching organelles), `Split Rate` (over-segmentation), `False Positive Rate`, and `False Negative Rate`.
  * **Unified Tissue Distortion Table (`Tissue_Summary_Comparison`):**

| Tissue Metric (e.g., Kidney) | Manual Ground Truth (`Mean ± SD`) | Unedited MitoNet (`Mean ± SD`) | Algorithm Bias (`%`) | Statistical Significance |
| :--- | :--- | :--- | :--- | :--- |
| **Mitochondrial Area ($\text{nm}^2$)** | Reference GT | Raw MitoNet | `(Auto - GT) / GT * 100` | Mann–Whitney U / t-test (`p-value`) |
| **Width & Perimeter ($\text{nm}$)** | Reference GT | Raw MitoNet | Linear size shift (`%`) | `p-value` |
| **Shape (`Circularity` / `Solidity`)** | Reference GT | Raw MitoNet | Merge-induced distortion (`%`) | `p-value` |
| **Cristae & Matrix Contrast** | Reference GT | Raw MitoNet | Boundary drift bias (`%`) | `p-value` |

* **Literature Grounding:** Franco-Barranco et al., *IEEE TMI*, 2023 (matching-based instance evaluation via Hungarian algorithm); Liu et al., *MitoEM 2.0*, *bioRxiv*, 2025 (zero-shot vs. fine-tuned *MitoNet* semantic/instance accuracy gap and $\text{DCI}/\text{EFI}$ correlation); Wei et al., *MICCAI*, 2020 (*MitoEM*); Conrad & Narayan, *Cell Systems*, 2023, Fig. 5c (quantifying cleanup operation fractions across kidney and liver).

### Step 7. Ready-to-Use Processed Dataset Export (`src/exporter.py`)
* **Objective:** Enable one-click download of the complete processed dataset containing all original images overlaid with segmentation masks alongside a unified multi-level morphometry and quality report.
* **Output Archive (`MitoNet_Benchmark_<Organ>.zip`):**
  * `01_images_with_masks/` — Full set of original EM images overlaid with colored instance masks and `#ID` labels (`.png` / `.tif`).
  * `02_raw_instance_masks/` — Clean 16-bit instance label matrices (`uint16 .tif`) for downstream computational reuse.
  * `03_Morphometry_and_Metrics_Report.xlsx` — Unified multi-sheet workbook:
    * *Sheet 1 (`All_Mitochondria_Level1`):* Individual features for every numbered mitochondrion across all cells.
    * *Sheet 2 (`Per_Image_Summary_Level2`):* Mean and SD values aggregated per image/cell.
    * *Sheet 3 (`Tissue_GT_vs_MitoNet_Level3`):* Whole-tissue summary and statistical bias assessment (Manual GT vs. Automated MitoNet).
    * *Sheet 4 (`Segmentation_Quality_Metrics`):* `Pixel Dice`, `F1@0.50`, `AP@0.50:0.95`, `PQ`, `Merge Rate`, and dataset hardness ($\text{DCI}/\text{EFI}$) per image and organ.

---

## 3. Repository Structure

```text
Project-SIT-1-Standardized-Implementation-Testing-MitoNet/
├── .gitignore
├── README.md
├── CITATION.cff
├── requirements.txt
├── app.py                          # Streamlit interactive side-by-side viewer & dataset exporter
├── docs/
│   └── annotation_protocol.md      # Standard Operating Procedure (SOP) for manual GT annotation
├── data/
│   ├── datasets_registry.csv       # Metadata registry of post-2022 EMPIAR datasets (with DCI/EFI)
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
│   ├── empiar_loader.py            # Step 1: EMPIAR API downloader, leakage filter & DCI/EFI profiler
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

## 5. Citation & Authorship

This benchmark architecture, study design (`SIT-1`), and morphometric evaluation protocol were conceived and led by **Diana V. Sityaeva** (Federal Research Center Institute of Cytology and Genetics SB RAS). If you use this pipeline, datasets registry, or evaluation framework in your research, please cite:

```bibtex
@misc{Sityaeva2026SIT1MitoNet,
  author       = {Sityaeva, Diana V.},
  title        = {Project SIT-1 (Standardized Implementation \& Testing): Comparative Analysis of MitoNet Transferability and Mitochondrial Morphometry Across Tissues and Organs},
  year         = {2026},
  publisher    = {GitHub},
  institution  = {Federal Research Center Institute of Cytology and Genetics SB RAS (ICG SB RAS)},
  howpublished = {\url{https://github.com/<your-username>/Project-SIT-1-Standardized-Implementation-Testing-MitoNet}}
}
```

---

## 6. Core References

1. **Conrad, R., & Narayan, K.** (2023). Instance segmentation of mitochondria in electron microscopy images with a generalist deep learning model trained on a diverse dataset. *Cell Systems*, 14(1), 58–71. `DOI: 10.1016/j.cels.2022.12.006`
2. **Liu, P., Shen, B., Liu, L., Wang, Q., Zhang, S., Bhardwaj, A., Arganda-Carreras, I., Narayan, K., & Wei, D.** (2025). MitoEM 2.0 — A Benchmark for Challenging 3D Mitochondria Instance Segmentation from EM Images. *bioRxiv*. `DOI: 10.1101/2025.11.12.687478`
3. **Conrad, R., & Narayan, K.** (2021). CEM500K, a large-scale heterogeneous unlabeled cellular electron microscopy image dataset for deep learning. *eLife*, 10, e65894. `DOI: 10.7554/eLife.65894`
4. **Cheng, B., et al.** (2020). Panoptic-DeepLab: A Simple, Strong, and Fast Baseline for Bottom-Up Panoptic Segmentation. *CVPR*, 12475–12485.
5. **Iudin, A., et al.** (2016). EMPIAR: a public archive for raw electron microscopy image data. *Nature Methods*, 13, 387–388. `DOI: 10.1038/nmeth.3806`
6. **Wei, D., et al.** (2020). MitoEM Dataset: Large-scale 3D Mitochondria Instance Segmentation from EM Images. *MICCAI*, LNCS 12265, 66–76. `DOI: 10.1007/978-3-030-59722-1_7`
7. **Franco-Barranco, D., et al.** (2023). Current Progress and Challenges in Large-scale 3D Mitochondria Instance Segmentation. *IEEE Transactions on Medical Imaging*, 42(12), 3956–3971. `DOI: 10.1109/TMI.2023.3320497`
8. **Lucchi, A., et al.** (2012). Supervoxel-Based Segmentation of Mitochondria in EM Image Stacks with Learned Shape Features. *IEEE Transactions on Medical Imaging*, 31(2), 474–486.
9. **Fischer, C. A., et al.** (2020). MitoSegNet: Easy-to-use Deep Learning Segmentation for Analyzing Mitochondrial Morphology. *iScience*, 23(10), 101601. `DOI: 10.1016/j.isci.2020.101601`
10. **Jang, C., Lee, H., Yoo, J., & Yoon, H.** (2025). Deep learning-driven automated mitochondrial segmentation for analysis of complex transmission electron microscopy images. *Scientific Reports*, s41598-025-03311-1.
11. **He, L., et al.** (2025). Unifying the Electron Microscopy Multiverse through a Large-scale Foundation Model. *bioRxiv*. `DOI: 10.1101/2025.04.13.648639`
12. **Archit, A., et al.** (2025). Segment anything for microscopy (`micro-SAM`). *Nature Methods*, 22(3), 579–591.
13. **Microscience Microscopy Congress** (2023). Automated Segmentation of Mitochondria in Virus-Infected Cells using Deep Learning Models. *MMC 2023*, Abstract 227. `DOI: 10.22443/rms.mmc2023.227`

