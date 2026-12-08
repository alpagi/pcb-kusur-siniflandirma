# DeepPCB: original paper and detection literature (mAP results)

Scope note: all numbers below were read from the paper full text (MDPI, PMC/Europe PMC, arXiv HTML/ar5iv), except where marked "abstract/snippet only". Research done 2026-12-08. Nature.com and Wiley pages blocked automated fetching; Nature papers were read via PMC/Europe PMC full text.

## Q1. Original paper (Tang et al., arXiv 1902.06197, 2019) and the DeepPCB README

### Takeaway
DeepPCB was introduced in a 4-page arXiv preprint (no peer-reviewed venue is listed) by Tang, He, Huang, Yang. It reports 98.6% mAP and 98.2% F-score at 62 FPS. Matching uses IoU > 0.33, which is looser than the 0.5 most later papers use. The README restricts use to research.

### Cited Findings
- Bibliography: Sanli Tang, Fan He, Xiaolin Huang, Jie Yang, "Online PCB Defect Detector On A New PCB Defect Dataset", arXiv:1902.06197 (cs.CV). v1 only, submitted 17 Feb 2019, 4 pages, 4 figures. DOI 10.48550/arXiv.1902.06197. The arXiv page lists no journal or conference venue. — [arXiv abs](https://arxiv.org/abs/1902.06197)
- Abstract claim: the model is "validated by 98.6% mAP @ 62 FPS" on DeepPCB, a dataset of 1,500 image pairs with 6 defect types. — [arXiv abs](https://arxiv.org/abs/1902.06197)
- Method:
  - The input is a pair: a defect-free template and a tested image. Features are extracted from both and their difference is used.
  - Backbone can be any efficient CNN, e.g. VGG16-tiny or ResNet18 without the FC layers.
  - **Group pyramid pooling (GPP):** pooling operations at many resolutions are grouped with overlaps, and each group predicts defects at a matching scale.
  - Default boxes: aspect ratios 0.5/1.0/2.0, sizes 0.04/0.08/0.16 of the input.
  - Training: Adam, lr 1e-3, weight decay 0.0005, 500 epochs, batch 16, on "a single Titan X GPU". The paper does not say which hardware the 62 FPS was measured on.
  - [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1902.06197)
- Results table in the original paper (mAP %, IoU > 0.33, official test set):

  | Method | mAP |
  |---|---|
  | Image Processing | 89.3 |
  | SSD | 95.9 |
  | YOLO | 92.6 |
  | Faster R-CNN | 97.6 |
  | ours (average pooling, "ours-AP") | 97.1 |
  | ours (max pooling, "ours-MP") | **98.6** |

  F-score (Table 2): ours-MP 98.2, SSD-FPN 95.8, ours without GPP 95.3. FPS of the other methods appear only in Fig. 4, as a plot with no numbers. — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1902.06197)
- Per-class AP (%), ours-MP: open 98.5, short 98.5, mousebite 99.1, spur 98.2, copper 98.5, pin-hole 99.4.
  Faster R-CNN baseline: 96.8 / 95.4 / 97.9 / 98.7 / 97.4 / 99.5. — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/1902.06197)
- Dataset facts from the README:
  - 1,500 image pairs (template + tested). Images come from a linear-scan CCD at about 48 pixels/mm. The originals are about 16k × 16k and are cropped to 640 × 640 and aligned by template matching.
  - "a threshold is carefully selected to employ binarization to avoid illumination disturbance", so the images are **binarized**.
  - Defects are partly artificial: "we manually argument some artificial defects on each tested image according to the PCB defect patterns, which leads to around 3 to 12 defects in each 640 x 640 image".
  - Split: "We separate 1,000 images as training set and the remains as test set" (so 500 test images).
  - Annotation format: `x1,y1,x2,y2,type`, with 1 open, 2 short, 3 mousebite, 4 spur, 5 copper, 6 pin-hole.
  - Per-class counts are shown only in a README figure.
  - [DeepPCB README (raw)](https://raw.githubusercontent.com/tangsanli5201/DeepPCB/master/README.md)
- Evaluation protocol in the README:
  - Metrics are mAP and F-score.
  - "A detection is correct only if the intersection of unit (IoU) ... with the same class is larger than 0.33."
  - F = 2PR/(P+R). The README notes F-score is threshold-sensitive.
  - The scripts are modified ICDAR2015 scripts, with gt.zip for the test set.
  - [DeepPCB README (raw)](https://raw.githubusercontent.com/tangsanli5201/DeepPCB/master/README.md)
- README result line: "98.6% mAp, 98.2% F-score @ 62FPS". — [DeepPCB README](https://github.com/tangsanli5201/DeepPCB)
- License and usage: the README says "You can only use this dataset for research purpose". The GitHub sidebar also shows an MIT license link, which the page does not reconcile with that restriction. — [DeepPCB GitHub](https://github.com/tangsanli5201/DeepPCB); [README](https://raw.githubusercontent.com/tangsanli5201/DeepPCB/master/README.md)

### Inferences
- The original 98.6% uses IoU > 0.33. Later YOLO papers report mAP@0.5 (and mAP@0.5:0.95), so even detection numbers are not strictly comparable with the original paper.
- The original method uses the template image as an extra input. Most later YOLO papers use only the tested image.
- The "1,000 images" in the README are image pairs. The project's 850/150 train/val is a sub-split of these 1,000. The project's 3,140 test crops come from the 500 official test images.

### Gaps
- The FPS hardware for the original model is not stated in the text; only the training GPU (Titan X) is named.
- Per-class defect counts are only in a README figure; I could not read numbers from it.
- I could not render the original PDF locally (no poppler). Table contents come from ar5iv's HTML conversion of the same arXiv paper.
- I found no peer-reviewed version of the paper. Some later papers cite it only as an arXiv preprint, e.g. ref. 42 in [Kiobya et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11300800/).

## Q2. Detection papers reporting results on DeepPCB

### Takeaway
Ten papers with DeepPCB numbers were verified (8 peer-reviewed plus 1 preprint read in full, and 1 known only from its abstract).
- **mAP@0.5:** the strongest results cluster at 96–99.3% (YOLOv5–YOLOv12 variants). Weaker baselines inside the same papers span roughly 74–98%.
- **mAP@0.5:0.95:** about 65–86%.
- **Splits:** only one paper (Kiobya et al. 2024) explicitly uses the official 1,000/500 split. Most use a random 8:1:1 split or do not state their split.
- **Baselines vary by paper:** the same baseline model often gets very different numbers in different papers (e.g. YOLOv8 at 92.6, 94.7, 97.1 and 99.05 mAP@0.5).

### Cited Findings

**Summary table** (main proposed model; all numbers as printed)

| # | Paper (venue, year) | Model | Split on DeepPCB | mAP@0.5 | mAP@0.5:0.95 | Params / FLOPs / FPS (hardware) |
|---|---|---|---|---|---|---|
| 1 | Tang et al., arXiv 2019 | GPP template-diff net | official 1000/500 | 98.6 (IoU>0.33) | – | 62 FPS (hardware not stated; trained on Titan X) |
| 2 | Du et al., *Electronics* 2023 | YOLO-MBBi (YOLOv5s) | unclear (see below), 3 random splits averaged | 99.0 | – | 12.8 GFLOPs, 69.5 FPS (RTX 3060) |
| 3 | Kiobya et al., *Sci. Rep.* 2024 | Cascade R-CNN R50 + ACASEM | **official 1000/500** | not reported as a single value | 78.4 (640) / 79.5 (800) | V100 / RTX 3080 |
| 4 | Liu et al., *Sensors* 2024 | YOLO-BFRV (YOLOv8) | not stated | 98.6 ("mAP", type not specified) | – | 2.9 M params (DeepPCB model) |
| 5 | Lin et al., *Engineering Reports* (Wiley) 2025 | Optimized YOLOv5s (CA+GSConv+NWD) | unknown (abstract only) | 99.1 | – | unknown |
| 6 | Song et al., *Electronics* 2025 | YOLO-HDEW (YOLOv8) | not stated (8:1:1 used for main dataset) | 98.9 | 80.1 | – for DeepPCB |
| 7 | Elsharkawy, *Sci. Rep.* 2025 | YOLOv11-PCB | random 80/10/10 of "3,600 images" | 98.9 | 81.0 | 22.6 GFLOPs, 227.2 FPS (2× RTX 3070) |
| 8 | Chen et al., *Sci. Rep.* 2025 | MS-YOLO (YOLOv10n) | not stated | 96.4 (table) / 97.7 (text) | 68.5 | 4.7 M, 164 FPS (RTX 4070) |
| 9 | Zhong et al., *Symmetry* 2026 | YOLO-SAM (YOLOv8n) | random ≈8:1:1 | 99.22 ± 0.28 (5 runs) | 80.12 ± 0.58 | – for DeepPCB |
| 10 | Edula et al., arXiv 2026 (preprint) | YOLOv9e + RefDiffNet | "exactly as released" (official split not named) | 99.3 | 86.1 | not reported |

**Per-paper details**

- **[2] Du, Wan, Lei, Xu, Xu, Xiong, "YOLO-MBBi: PCB Surface Defect Detection Method Based on Enhanced YOLOv5", *Electronics* 12(13):2821, 2023. DOI 10.3390/electronics12132821.**
  - DeepPCB Table 3 (P / mAP50 / R / GFLOPs / FPS):

    | Model | P | mAP50 | R | GFLOPs | FPS |
    |---|---|---|---|---|---|
    | Faster-RCNN | 0.927 | 0.942 | 0.934 | 33.6 | 21.5 |
    | TDD-Net | 0.976 | 0.983 | 0.961 | 52.4 | 17.2 |
    | YOLOv4 | 0.931 | 0.948 | 0.882 | 119.0 | 63.3 |
    | YOLOv5s | 0.984 | 0.988 | 0.978 | 15.8 | 84.0 |
    | YOLOv7 | 0.897 | 0.944 | 0.905 | 103.2 | 72.5 |
    | YOLO-MBBi | 0.987 | 0.990 | 0.975 | 12.8 | 69.5 |

  - Per-class AP50 for YOLO-MBBi: open 0.994, short 0.988, mousebite 0.991, spur 0.989, copper 0.983, pin hole 0.995.
  - Hardware: i7-11700, RTX 3060 12 GB. Training: no pretrained weights, 500 iterations.
  - Split: states "1200 images ... in the training set, 150 ... in each of the training and testing sets". This is garbled and is not the official 1000/500 split. Data was randomly divided 3 times and results averaged.
  - mAP50:95 and params are not reported.
  - [MDPI](https://www.mdpi.com/2079-9292/12/13/2821)
- **[3] Kiobya, Zhou, Maiseli, Khan, "Attentive context and semantic enhancement mechanism for printed circuit board defect detection with two-stage and multi-stage object detectors", *Scientific Reports* 14:18124, 2024. DOI 10.1038/s41598-024-69207-8.**
  - **Split:** "DeepPCB has 1,500 images, among them, 1,000 are in the training set and 500 are in the test set." This is the only paper found that explicitly uses the official split.
  - **Metric:** COCO-style mAP averaged over IoU 0.5:0.95, which is why the numbers are in the 70s.
  - Baselines at 640×640, mAP@[.5:.95]:

    | Model | mAP@[.5:.95] |
    |---|---|
    | Faster R-CNN R50 | 74.4 |
    | Faster R-CNN R101 | 73.8 |
    | Double-Head R-CNN R50 | 74.7 |
    | Cascade R-CNN R50 | 75.3 |

  - With ACASEM: Faster R-CNN 76.7 (640) / 78.1 (800); Double-Head 76.7 / 78.5; Cascade 78.4 / 79.5.
  - Comparison Table 9 (mAP, 640): YOLOv3 70.71, SSD 72.51, ID-YOLO 71.48, LightNet 76.22, Cascade R-CNN w/ Swin-T 77.24, DDTR w/ ReSwinT-T 78.75. These are numbers quoted from other works.
  - Training: SGD, lr 0.02, 35 epochs on DeepPCB, random-flip augmentation. GPUs: V100 / RTX 3080. FPS not reported.
  - [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11300800/) (read via Europe PMC XML)
- **[4] Liu, Kang, Liu, Peng, Bai, "YOLO-BFRV: An Efficient Model for Detecting Printed Circuit Board Defects", *Sensors* 24(18):6055, 2024. DOI 10.3390/s24186055.**
  - DeepPCB "mAP" 98.6% with 2.9 M params.
  - The text gives only differences from baselines: +5.4 over YOLOv7-tiny, +0.4 over RT-DETR, +3 over YOLOv8n. The implied baseline values (about 93.2 / 98.2 / 95.6) are my calculation, not printed numbers.
  - Split not stated. Calls DeepPCB "another publicly available black-and-white image dataset".
  - Hardware: Xeon Gold 6326 + A100. Its FPS (142.1) is for the HRIPCB dataset, not DeepPCB.
  - [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11436030/)
- **[5] Lin et al., "Optimized Design of YOLOv5s Algorithm for Printed Circuit Board Surface Defect Detection", *Engineering Reports* (Wiley), 2025. DOI 10.1002/eng2.13117.**
  - **Abstract/search snippet only** (Wiley returned 403).
  - mAP@0.5 is 0.970 on PCB_DATASET and **0.991 on DeepPCB**. The snippet also says baseline YOLOv7 scored 0.981 on DeepPCB.
  - Split, params and FPS unknown.
  - [Wiley](https://onlinelibrary.wiley.com/doi/full/10.1002/eng2.13117)
- **[6] Song, Zhou, Ma, Qi, Wang, Hu, "YOLO-HDEW: An Efficient PCB Defect Detection Model", *Electronics* 14(17):3383, 2025. DOI 10.3390/electronics14173383.**
  - DeepPCB Table 6 (P / R / mAP@0.5 / mAP@0.5:0.95):

    | Model | P | R | mAP@0.5 | mAP@0.5:0.95 |
    |---|---|---|---|---|
    | Faster R-CNN | .921 | .825 | .829 | .533 |
    | TDD-Net | .962 | .937 | .913 | .601 |
    | YOLOX-tiny | .923 | .719 | .806 | .577 |
    | YOLOv3 | .827 | .790 | .739 | .542 |
    | YOLOv5 | .937 | .898 | .902 | .550 |
    | YOLOv7 | .968 | .963 | .937 | .611 |
    | YOLOv8 | .972 | .953 | .926 | .786 |
    | YOLOv11 | .981 | .964 | .988 | .796 |
    | YOLO-HDEW | .973 | .971 | .989 | .801 |

  - Hardware: RTX 4060. Training: 300 epochs, SGD, 640×640.
  - DeepPCB split not stated (8:1:1 is described for the main PKU dataset). Params (3.461 M) and FPS (76.9) are for PKU-Market-PCB.
  - [MDPI](https://www.mdpi.com/2079-9292/14/17/3383)
- **[7] Elsharkawy, "Enhanced YOLOv11 framework for high precision defect detection in printed circuit boards", *Scientific Reports* 15:42550, 2025. DOI 10.1038/s41598-025-27415-w.**
  - YOLOv11-PCB (EMA attention + CARAFE + EIoU): P 98.4, R 96.5, mAP@0.5 98.9, mAP@0.5:0.95 81.0.
  - Per-class AP: pin-hole 99.5, mousebite 98.7, open 99.1, short 97.8, spur 99.2, copper 99.5.
  - Baselines: YOLOv11 98.5 / 79.2; YOLOv10 98.2 / 75.8; YOLOX 96.3 mAP@0.5; Faster R-CNN 87.8 mAP@0.5.
  - 22.6 GFLOPs, 227.2 FPS on a Threadripper 3960X + 2× RTX 3070. Input 608, 300 epochs.
  - **Split:** random 80/10/10 of "3,600 images". This conflicts with the official 1,500 pairs; possibly it counts templates or other files, but the paper does not explain.
  - Internal inconsistency: Table 9 gives 97.7% mAP@0.5 at epoch 300 vs 98.9% in Table 8.
  - [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12663553/)
- **[8] Chen, Ke, Meng, "Small defect detection in printed circuit boards based on the multiscale edge strengthening and an improved YOLOv10" (MS-YOLO), *Scientific Reports* 15:36445, 2025. DOI 10.1038/s41598-025-20387-x.**
  - DeepPCB Table 5 (P / R / mAP@0.5 / mAP@0.5:0.95 / params M / FPS):

    | Model | P | R | mAP@0.5 | mAP@0.5:0.95 | Params (M) | FPS |
    |---|---|---|---|---|---|---|
    | YOLOv5n | 98.2 | 94.7 | 97.5 | 67.5 | 3.8 | 184 |
    | YOLOv8n | 96.7 | 90.1 | 94.7 | 64.1 | 6.1 | 157 |
    | YOLOv9t | 98.4 | 95.8 | 95.7 | 67.2 | 4.5 | 164 |
    | YOLOv10n | 97.1 | 90.2 | 95.4 | 67.3 | 5.6 | 173 |
    | YOLOv11n | 95.3 | 90.4 | 94.7 | 66 | 5.3 | 163 |
    | GCC-YOLO | 96.3 | 92.8 | 96.7 | 67.5 | 14.8 | 94 |
    | MS-YOLO | 96.4 | 91.7 | 96.4 | 68.5 | 4.7 | 164 |

  - **Inconsistency:** the text claims MS-YOLO reaches 97.7% mAP@0.5, "surpassing all other YOLO series", but its table gives 96.4, below YOLOv5n.
  - Split not stated (7:1:2 is for PKU). Hardware: i9-13900HX + RTX 4070.
  - [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12534475/)
- **[9] Zhong, Zhang, Wang, "YOLO-SAM: An Asymmetric Lightweight Detector with Space-to-Depth Convolution for PCB Defect Detection", *Symmetry* 18(11):1836, 2026. DOI 10.3390/sym18111836.**
  - DeepPCB results, 5 runs, mean ± std:

    | Model | mAP@0.5 | mAP@0.5:0.95 | F1 |
    |---|---|---|---|
    | YOLO-SAM | 99.22 ± 0.28 | 80.12 ± 0.58 | 97.90 ± 0.35 |
    | YOLOv8n | 99.05 ± 0.32 | 78.45 ± 0.65 | 97.85 ± 0.41 |

  - Split: random ≈8:1:1 of 1,500 images. Trained on RTX 3090.
  - Params (1.50 M) and GFLOPs are given for the PKU setup only.
  - This is the only paper found that reports std over repeated runs on DeepPCB. The 0.17-point gain is smaller than one std.
  - [MDPI](https://www.mdpi.com/2073-8994/18/11/1836)
- **[10] Edula, Badwe, Bagade (IIT Kanpur), "RefDiffNet: Learning to Expose Subtle PCB Defects Before Detection", arXiv:2606.00852, May 2026, preprint (not peer reviewed).**
  - Large DeepPCB benchmark with 33 detectors (Faster R-CNN, RT-DETR, YOLOv8–v12, YOLOv26). Results as F1 / mAP50 / mAP50:95 without → with RefDiffNet:

    | Model | Without RefDiffNet | With RefDiffNet |
    |---|---|---|
    | Faster R-CNN | 94.4 / 95.3 / 76.5 | 97.8 / 97.8 / 79.9 |
    | RT-DETR | 96.4 / 97.1 / 81.8 | 96.7 / 98.1 / 82.7 |
    | YOLOv8n | 95.3 / 97.1 / 78.9 | 98.3 / 99.2 / 82.8 |
    | YOLOv11n | 96.0 / 97.9 / 81.5 | 98.5 / 99.2 / 84.2 |
    | YOLOv9e | 95.7 / 98.0 / 84.0 | 98.6 / 99.3 / 86.1 (best) |

  - All plain baselines fall in 95.3–98.6 mAP50.
  - Split: data used "exactly as released"; the 1,000/500 split is not explicitly named. Settings: 200 epochs, 640, batch 8, seed 42. No FPS or hardware reported.
  - [arXiv HTML](https://arxiv.org/html/2606.00852)

**Encountered, but no verified DeepPCB numbers**
- HSA-RTDETR (*Sci. Rep.* 2025) reports on its own dataset (RT-DETR 91.5 → 96.9 mAP50), not on DeepPCB. — [Nature](https://www.nature.com/articles/s41598-025-11394-z)
- I saw a Mamba-based PCB model and SCMEO-DETR (PMC) in search results but did not verify DeepPCB numbers for them. — [PMC13280455](https://pmc.ncbi.nlm.nih.gov/articles/PMC13280455/), [PMC13270041](https://pmc.ncbi.nlm.nih.gov/articles/PMC13270041/)
- YOLOv8-DEE (PMC11888845) could not be fetched (bot check). — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11888845/)
- DiffYOLO (arXiv 2401.01659) describes DeepPCB as "a real data set of 1500 samples" (search snippet only). — [arXiv](https://arxiv.org/pdf/2401.01659)
- Silva et al., "Automatic optical inspection for defective PCB detection using transfer learning", IEEE LA-CCI 2019, pp. 1–6, is a transfer-learning study on DeepPCB. It is cited by Kiobya et al. as ref. 57; not read directly. — [Kiobya et al. 2024 reference list](https://pmc.ncbi.nlm.nih.gov/articles/PMC11300800/)
- An unreviewed Hugging Face YOLO26n model card claims 0.9704 mAP@0.5 / 0.7830 mAP@0.5:0.95. This is not a publication; exclude it from the table. — [Hugging Face](https://huggingface.co/BryanFarrel/pcb-defect-detection-yolo26n)

### Inferences
- **Practical literature range on DeepPCB:**
  - mAP@0.5 for modern YOLO-family detectors is about 96–99.3%.
  - mAP@0.5:0.95 is about 65–86%.
  - The original paper's 98.6% uses a looser IoU > 0.33.
  - This should be the "detection" row of the project's literature table, clearly marked as a different task and metric.
- **Splits make cross-paper comparison unreliable:**
  - Most papers use a random re-split (8:1:1) or do not state their split.
  - Random image-level splits of DeepPCB are still image-level (crops from the same 640×640 image are not split). However, a random re-split does not keep the official test set, so their test sets differ from the official 500.
  - The project keeps the official test set, which matches the protocol of Tang et al. and Kiobya et al.
- **Baselines differ between papers:**
  - YOLOv8: 92.6 in Song 2025, 94.7 in Chen 2025, 97.1 in Edula 2026, 99.05 in Zhong 2026.
  - Faster R-CNN: 82.9 to 97.6 mAP@0.5.
  - So implementation and training details dominate the differences. This supports the project's "same conditions" design.
- **Per-class weakness:** short is the weakest class in several detection papers (YOLOv11-PCB 97.8; YOLO-MBBi 0.988 vs ≥0.989 for others; Faster R-CNN 95.4 in Tang). This matches the project's finding that `short` is the weakest class.
- **Comparison with the project:**
  - The project's crop classifiers reach 98.5–99.1% accuracy on 3,140 crops.
  - The detection papers report 96–99% mAP@0.5. The numbers look similar but measure different things.
  - Detection must also localize; the classifiers get ground-truth boxes for free.
  - A fair statement: "classification of GT-cropped defects is an easier sub-task. Our accuracy is not comparable to detection mAP, but per-class difficulty ordering (short weakest) is consistent."

### Gaps
- No Papers with Code DeepPCB leaderboard page was found or checked; PwC was shut down in 2025, so it is likely unavailable.
- Google Scholar "cited by" was not accessed. Citation counts are unknown.
- Several 2021–2023 papers (e.g. TDD-Net was evaluated on PKU, not DeepPCB, in its own paper; GCC-YOLO; DDTR; LightNet; ID-YOLO) have DeepPCB numbers only as quoted by other papers. Their original papers were not checked.
- **Lin et al. 2025 (Wiley):** only abstract-level numbers. Author list beyond "Lin" not verified.
- **YOLO-BFRV:** whether "mAP" means mAP@0.5 is not stated in the text.
- **The "3,600 images" claim** in Elsharkawy 2025 is unexplained.

## Q3. Reported issues with DeepPCB (saturation, label errors, binarized / easy data)

### Takeaway
No paper found explicitly reports label errors in DeepPCB. Several sources, however, document characteristics that make it easy and near-saturated:
- images are binarized;
- defects are artificially added;
- only six defect types;
- shallow models suffice;
- mAP@0.5 is tightly clustered near 99%.

### Cited Findings
- **Binarized images and artificial defects (dataset authors):** the README says a threshold is applied "to employ binarization to avoid illumination disturbance". It also says "we manually argument some artificial defects on each tested image". — [DeepPCB README](https://raw.githubusercontent.com/tangsanli5201/DeepPCB/master/README.md)
- **Artificially generated defects (dataset paper):** Lv et al., "A dataset for deep learning based detection of printed circuit board surface defect", *Scientific Data* 11:811, 2024 (DOI 10.1038/s41597-024-03656-8), says PKU-Market-PCB, its extensions, "as well as DeepPCB are primarily generated through artificial synthesis". — [Europe PMC full text PMC11263390](https://pmc.ncbi.nlm.nih.gov/articles/PMC11263390/)
- **Shallow models suffice:**
  - Kiobya et al. 2024 found that ResNet50 baselines beat ResNet101 on DeepPCB because "DeepPCB data is still insufficient to optimally train deeper backbone like Resnet101".
  - They add: "The very same phenomenon was also observed by Silva et al. who pointed out that shallower models perform well on DeepPCB because images in this dataset do not represent complex texture and color information."
  - [PMC11300800](https://pmc.ncbi.nlm.nih.gov/articles/PMC11300800/)
- **Critique of the mAP@0.5-only habit:** Kiobya et al. note that "most of the existing works only offer an analysis on one evaluation metric, the mean Average Precision at the IoU = 0.5". For that reason they report mAP@[.5:.95]. — [PMC11300800](https://pmc.ncbi.nlm.nih.gov/articles/PMC11300800/)
- **Clustered mAP@0.5:** Elsharkawy 2025 notes that mAP@0.5 values across models are "closely clustered" and therefore emphasizes mAP@0.5:0.95. The same paper still calls DeepPCB challenging ("low-resolution grayscale imagery", subtle defects). — [PMC12663553](https://pmc.ncbi.nlm.nih.gov/articles/PMC12663553/)
- **Strong baselines:** RefDiffNet notes that "On DeepPCB, where the baseline detectors are already strong", its module still improves. — [arXiv 2606.00852](https://arxiv.org/html/2606.00852)
- **Near-ceiling result:** YOLO-SAM's DeepPCB gain over YOLOv8n is 0.17 points (99.22 vs 99.05) with stds of 0.28–0.32. — [MDPI Symmetry](https://www.mdpi.com/2073-8994/18/11/1836)
- **"Black-and-white" description:** YOLO-BFRV calls DeepPCB "another publicly available black-and-white image dataset". — [PMC11436030](https://pmc.ncbi.nlm.nih.gov/articles/PMC11436030/)
- **Reporting errors in DeepPCB papers** (these are inconsistencies in the papers, not in the dataset):
  - MS-YOLO: text says 97.7 while the table says 96.4. — [PMC12534475](https://pmc.ncbi.nlm.nih.gov/articles/PMC12534475/)
  - YOLOv11-PCB: Table 8 vs Table 9 mismatch. — [PMC12663553](https://pmc.ncbi.nlm.nih.gov/articles/PMC12663553/)
  - YOLO-MBBi: garbled split description. — [MDPI](https://www.mdpi.com/2079-9292/12/13/2821)

### Inferences
- mAP@0.5 on DeepPCB is effectively saturated (most modern detectors fall within about 96–99.3%). Differences under 1 point are within run-to-run noise (YOLO-SAM std ≈ 0.3). This parallels the project's finding that accuracy differences across its 6 classifiers are not significant under McNemar.
- **The project's own data-quality finding is not reported in any paper found:** test image 44000020 has green boxes and class names drawn on it, and some "short" crops look like copper. It is novel relative to this literature and is worth reporting as such. Phrase it as "not reported in the papers we reviewed", not "never reported".

### Gaps
- No paper found that systematically audits DeepPCB labels.
- The Silva et al. 2019 (LA-CCI) original text was not read. The "shallow models" claim is via Kiobya et al.'s citation.

## Q4. Note on classification-on-crops / lightweight-backbone papers (out of scope, brief)

### Takeaway
None of the verified detection papers above does crop-level classification. Silva et al. (IEEE LA-CCI 2019, transfer learning on DeepPCB) was encountered only as a citation and may be relevant to the classification-literature researcher.

### Cited Findings
- Silva, L. H. d. S. et al., "Automatic optical inspection for defective PCB detection using transfer learning", 2019 IEEE Latin American Conference on Computational Intelligence (LA-CCI), pp. 1–6. — cited in [Kiobya et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11300800/)

### Inferences
- Lightweight detector papers (YOLO-BFRV 2.9 M, MS-YOLO 4.7 M, YOLO-SAM 1.50 M params) report parameter counts in the same range as the project's mobile classifiers. This gives a rough model-size context, but only with the task-difference caveat.

### Gaps
- Not researched in depth (assigned to other researchers).
