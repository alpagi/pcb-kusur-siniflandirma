# Lightweight / mobile architectures in PCB defect inspection, and their reported efficiency

Scope note: research done 2026-12-08. "Full text read" means I extracted the tables myself (via Europe PMC full-text XML, MDPI page, arXiv/ar5iv HTML or the preprint PDF). "Snippet only" means the number came from a search-engine summary or abstract, and the full text was not accessible (403 / bot check). Snippet-only numbers should be re-checked before they go into the report. Unless stated otherwise, every speed number is on a GPU, NOT a CPU, and is NOT comparable with this project's ONNX Runtime CPU numbers (Apple M3, 4 threads, batch 1).

## 1. PCB defect DETECTORS that swap in a lightweight backbone (MobileNetV2/V3, ShuffleNetV2, GhostNet, EfficientNet-Lite, FasterNet, MobileNetV4)

### Takeaway
Most "lightweight PCB" papers are YOLO/DETR detectors that replace the backbone with MobileNetV3, GhostNet, ShuffleNetV2, PP-LCNet, EfficientNet-Lite or FasterNet modules. They report mAP (detection), mostly on PKU-Market-PCB, rarely on DeepPCB, and they measure FPS on desktop GPUs (RTX 2060/2080 Ti/3080/4090), rarely on Jetson. Nobody measures CPU latency the way this project does. A backbone swap often cuts params/FLOPs a lot but changes GPU FPS very little.

### Cited Findings

**Full text read**

- **YOLOv4-MN3** (Liao, Lv, Li, Luo, Zhu, Jiang; *Applied Sciences* 11(24):11701, 2021; DOI 10.3390/app112411701). Dataset: own factory dataset from Guangzhou (2,008 originals augmented to 19,029, 6 classes), **not DeepPCB/PKU**. Input 416×416. Hardware: NVIDIA RTX 3080. Backbone table (Table 3):
  - MobileNetV2: mAP 94.95%, 38.66 M params, 26.71 G Madds, 56.99 FPS
  - MobileNetV3: mAP 97.26%, 39.59 M params, 26.15 G Madds, 57.12 FPS
  - CSPDarknet53 (original YOLOv4): mAP 96.49%, 63.96 M params, 59.75 G Madds, 51.64 FPS
  - Final YOLOv4-MN3 (with Mish): headline mAP 98.64%. Table 3 and Table 4 do not match and the paper does not explain why.
  - [MDPI](https://www.mdpi.com/2076-3417/11/24/11701/htm)
- **LDLFModel: "PCB Defect Detection Based on Lightweight Deep Learning Fusion Model"** (Wang Y., Chen Z., Wang J., Shang P., Sowmya A., Sun C.; *Sensors* 25(24):7403, Dec 2025; DOI 10.3390/s25247403). Dataset: **PKU-Market-PCB** (Peking University Open Lab), augmented to 10,800 images. Hardware: RTX 3080 (10 GB) and a Xeon Silver 4210R. Base detector: YOLOv7.
  - Backbone comparison (Table 2):
    - PP-LCNet: mAP 95.3%, 4.2 M params, 9.8 G, 9.8 MB
    - ShuffleNet-v2: mAP 94.9%, 5.8 M, 8.5 G, 9.2 MB
    - "Efficient lite": mAP 98.6%, 6.2 M, 11.9 G, 12.5 MB
    - MobileNet v3 Small: mAP 97.4%, 3.6 M, 6.3 G, 7.4 MB
  - The authors chose MobileNetV3-Small for the best overall trade-off.
  - Inference time (Table 4):
    - YOLOv7: 36.49 M params, 18.3 ms
    - MobileNetV3-Small + YOLOv7: 7.2 M params, 13.5 ms
    - Final LDLFModel: 5.6 M params, 5.4 MB, 12.7 ms, 1.6 GFLOPs, mAP 99.0%
  - LDLFModel without the image-cutting layer runs at 78.73 FPS.
  - [Europe PMC full text PMC12736545](https://pmc.ncbi.nlm.nih.gov/articles/PMC12736545/)
- **"A lightweight detection algorithm of PCB surface defects based on YOLO"** (Yu S. et al., CGN Digital Technology; *PLOS ONE* 20(4):e0320344, Apr 2025; DOI 10.1371/journal.pone.0320344). Dataset: **PKU-Market-PCB** (693 images cropped into 10,668). Input 640×640. Hardware: laptop RTX 2060 6 GB with AMD R7 4800H. Ablation (Table 3):
  - YOLOv5s baseline: 7.08 M params, 16.5 GFLOPs, mAP 94.8%, "FPS" 5.1
  - +GhostNet: 4.17 M, 9.3 GFLOPs, mAP 94.7%, FPS 5.0
  - Final model: 3.74 M, 8.5 GFLOPs, mAP 97.1%, FPS 5.0
  - GhostNet cut params by about 41% and FLOPs by about 44% with almost no mAP change, and **FPS did not improve**.
  - The FPS values (about 5) are oddly low for an RTX 2060. That is how they are reported.
  - [Europe PMC full text PMC12007705](https://pmc.ncbi.nlm.nih.gov/articles/PMC12007705)
  - Conflict: a search summary attributed "99.13% mAP, 47.6 FPS, 3.79 M params" to this paper. The full text does not contain these numbers (it reports 97.1%, 5.0 FPS, 3.74 M), so they probably come from a different paper. Do not use them.
- **LW-YOLO** (Yuan, Tang, Ning, Yang; *Symmetry* 16(4):418, 2024; DOI 10.3390/sym16040418). Based on YOLOv8 with a FasterNet PConv module and BiFPN.
  - Main dataset PKU-Market-PCB: mAP0.5 96.4%, 141.5 FPS, 6.5 MB.
  - Also tested on **DeepPCB** (1,500 images): P 96.7, R 95.7, mAP0.5 95.2%, 138.1 FPS, 6.5 MB. YOLOv8 on DeepPCB: mAP0.5 94.5%, 129.1 FPS.
  - GFLOPs: YOLOv8 8.9 G vs LW-YOLO 6.8 G.
  - Environment: RTX 2080 Ti and Xeon 8255C. The paper does not say explicitly that FPS was measured on that GPU.
  - It does **not** compare MobileNet/ShuffleNet/GhostNet backbones.
  - [MDPI](https://www.mdpi.com/2073-8994/16/4/418)
- **MicroDETR** (Hu Y., Zou X., Huang X., Tian S.; *Scientific Reports* 16, 2026; DOI 10.1038/s41598-025-28617-y). Dataset: a mixed industrial + public + self-built PCB set (not DeepPCB); generalization tested on PKU-Market-PCB. Hardware: RTX 4090 (i9-14900K), 640×640.
  - Baseline **RT-DETR-MobileNetV4**: mAP@0.5 72.56%, 11.46 M params, 48.8 GFLOPs, 201 FPS (RTX 4090).
  - RT-DETR-r18: 75.2%, 19.88 M, 57 GFLOPs, 237.1 FPS.
  - So the MobileNetV4 backbone had fewer params but was **slower on GPU**.
  - Edge deployment: MicroDETR on **Jetson TX2 (TensorRT FP16)** runs at 18.9 FPS with mAP 79.8%. RT-DETR-r18 on TX2 runs at 10.1 FPS.
  - Internal inconsistency: RT-DETR-r18 is listed at 237.1 FPS in Table 1 but 153.2 FPS in Table 11.
  - [Europe PMC full text PMC13319737](https://pmc.ncbi.nlm.nih.gov/articles/PMC13319737/)

**Snippet only (full text not accessed; verify before citing)**

- **ASTKD-PCB-LDD** (YOLOv5-based): compares MobileNetV3, ShuffleNetV2, GhostNet and FasterNet as YOLOv5 backbones.
  - MobileNetV3 row: mAP50 87.4%, 3.2 MB, 127.8 FPS.
  - Proposed model: 95.97% mAP, 92.5 FPS.
  - Dataset and hardware not seen.
  - [ResearchGate](https://www.researchgate.net/publication/378815311_ASTKD-PCB-LDDA_Lightweight_High_Performance_PCB_Defect_Detection_Algorithm)
- **CSPGhost-YOLO** (*Measurement*, 2026, Elsevier): GhostNet-style CSP blocks; 153.91 FPS (GPU), about 25 FPS on a **Jetson Nano**. Dataset not seen. [ScienceDirect abstract](https://www.sciencedirect.com/science/article/abs/pii/S0263224126002307)
- **YOLO-CEA** (MobileNetV3 backbone), as cited inside CSPGhost-YOLO: mAP 98.5%, 99 FPS. [Same source](https://www.sciencedirect.com/science/article/abs/pii/S0263224126002307)
- **PeerJ CS cs-3243**, "A lightweight PCB defect detection method based on group convolution and adaptive pruning": the page returned HTTP 403.
  - Its baseline "YOLOv8n + MobileNetV4" reportedly reached mAP@50 91.5% on **PKU-Market-PCB** and 95.4% on **DeepPCB**, at 72 FPS with 5.7 M params.
  - Hardware not seen.
  - [PeerJ](https://peerj.com/articles/cs-3243/)
- **YOLO-SUMAS** (*Micromachines*, 2025): adds MobileNetV4 to YOLOv8n "to speed up inference on mobile hardware". In the ablation, MobileNetV4 raised recall and mAP@50. Exact numbers not seen. [PMC12113754](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12113754/)
- **CDI-YOLO**: 98.3% mAP, 5.8 M params, 128 FPS. Dataset and hardware not seen. [PMC10978831](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10978831/)
- **SCF-YOLO** uses MobileNetV3 to improve speed. LDLFModel's comparison table (Sensors 2025, above) lists SCF-YOLO at 6.1 M params, 3.4 GFLOPs, mAP 98.3%, 13.0 ms (on PKU-derived data, in LDLFModel's own setup). [PMC11975093](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11975093/)

### Inferences
- In detectors, the neck and head dominate GPU time. In YOLOv4-MN3, MobileNetV2 vs V3 changes FPS by only 0.13, and in the PLOS ONE paper GhostNet halves the FLOPs with no FPS gain. Backbone FLOP savings therefore do not translate one-to-one into speed. This supports the project's choice to measure real latency rather than quote FLOPs.
- Almost all speed numbers are desktop-GPU FPS. The only edge numbers are Jetson TX2 (MicroDETR) and Jetson Nano (CSPGhost-YOLO, snippet only). None are CPU/ONNX Runtime numbers, so the project's CPU table fills a real gap, but it cannot be compared numerically with these papers.
- DeepPCB is a secondary benchmark in this literature; PKU-Market-PCB is the main one. Only LW-YOLO (full text) and PeerJ cs-3243 (snippet) report DeepPCB detection mAP for lightweight models: about 95% mAP@0.5.

### Gaps
- The full texts of ASTKD-PCB-LDD, CSPGhost-YOLO, YOLO-CEA, PeerJ cs-3243, YOLO-SUMAS and CDI-YOLO were not accessible (ResearchGate, Elsevier, PeerJ 403 and PMC bot check), so their dataset and hardware are unverified.
- arXiv 2507.17176 ("Multi-Scale PCB Defect Detection with YOLOv8 Network Improved via Pruning and Lightweight Network") surfaced in search but was not read.
- I found no PCB paper using MobileViT as a backbone, and no PCB paper using EfficientNet-Lite under that exact name ("Efficient lite" in LDLFModel is the closest). I did not run dedicated searches for these.

## 2. Lightweight PCB defect CLASSIFICATION (MobileNet / ShuffleNet / EfficientNet)

### Takeaway
Only a few works classify cropped PCB defects with lightweight CNNs. The closest to this project are:
- a 2026 Research Square preprint (MobileNetV3 on PKU-Market-PCB crops, 99.3–100% accuracy, but with a random crop-level split);
- a non-peer-reviewed GitHub project (MobileNetV2 on DeepPCB crops with a board-level split, 98.83% accuracy, Macro-F1 0.9888). That figure is almost identical to this project's MobileNetV2 result (98.68 ± 0.14).

No paper found compares all six architectures under identical conditions on DeepPCB's original split.

### Cited Findings
- **TRIBRID-Optimized MobileNetV3** (Asuti, Benni, Ramesh B T, Kannari, Chaitra, Kavitha, Mishra). **Research Square preprint, not peer reviewed**, posted 29 July 2026; DOI 10.21203/rs.3.rs-10433184/v1. Full PDF read.
  - Dataset: **PKU-Market-PCB**. Defects were cropped from 693 annotated boards into 2,953 crops, 6 classes, 224×224.
  - Split: **70:15:15 at crop level** (2,067/443/443). No board-level grouping is described, so crops from the same board may appear in both train and test.
  - Hardware: Apple Silicon Mac, PyTorch 2.11, AdamW, 40 epochs, seed 42.
  - Accuracy (Table 4): CNN 84.42%, ResNet18 99.77%, EfficientNet-B0 99.77%, MobileNetV3 99.32%, TRIBRID-MobileNetV3 100.00% (also P/R/F1 = 100%).
  - The authors themselves note that classification results should not be compared directly with detection mAP.
  - [Research Square PDF](https://assets-eu.researchsquare.com/files/rs-10433184/v1_covered_343766e2-7b3d-432a-81a3-374eeeaad3a6.pdf)
- **PCBVisionNet** (Albalooshi & Qader, University of Bahrain; *Computation* 14(8):168, 2026; DOI 10.3390/computation14080168). Full page read.
  - Datasets: DeepPCB (1050/225/225 **image-level** split), PKU-Market-PCB and HRIPCB. The task is described both as image-level classification and as patch-level classification, which is inconsistent.
  - **DeepPCB results** (Table 2):
    - PCBVisionNet: accuracy 0.9827, F1 0.9839
    - EfficientNet-B0: 0.9596 / 0.9566
    - MobileNetV3: 0.9591 / 0.9572
    - ResNet50: 0.9086
    - ViT-Base: 0.9104
  - Efficiency (512×512, FP32, batch 1, **RTX 4090**):
    - MobileNetV3: 5.48 M params, 0.22 GFLOPs, 14.2 ms
    - EfficientNet-B0: 5.28 M, 0.39 GFLOPs, 18.2 ms
    - PCBVisionNet: 2.61 M, 1.24 GFLOPs, 12.3 ms
  - Internal inconsistencies: the Figure 3 caption gives 98.67% instead of 98.27%, and the ablation table and the abstract's "23 ms" claim do not match Table 4.
  - [MDPI](https://www.mdpi.com/2079-3197/14/8/168)
- **GitHub "Sudeep-Samarth/PCB-Defect-Inspection"** (not peer reviewed).
  - Dataset: **DeepPCB**. Defects cropped with a 15% margin and resized to 224×224; same 6 classes.
  - Split: **by board, 80/20** (not DeepPCB's original split). 8,046 train and 1,967 test patches.
  - Results: custom CNN accuracy 98.07%, Macro-F1 0.9816; **MobileNetV2 (pretrained) 98.83%, Macro-F1 0.9888**.
  - Latency: CNN 49 ms, MobileNetV2 "+8 ms", hardware unspecified. The repo's "sub-millisecond" claim is not supported by the numbers it shows.
  - [GitHub](https://github.com/Sudeep-Samarth/PCB-Defect-Inspection)
- **Snippet only:** an MDPI *Eng* paper, "Performance Analysis of PCB Defect Detection with Hybrid CNN Module Image Feature Extraction and Clustering", reports MobileNet features + t-SNE + K-means at 95.50% and ResNet50 at 97.33%. These are unsupervised and clustering-based, so not comparable. [MDPI](https://www.mdpi.com/2673-4117/7/1/41)

### Inferences
- This project's MobileNetV2 on DeepPCB crops (98.68 ± 0.14, original split, 3,140 test crops) is consistent with the independent GitHub result (98.83%, board-level split). Lightweight CNNs reaching about 98.5–99% on DeepPCB crops looks reproducible.
- The 99.3–100% TRIBRID numbers come from a random crop-level split on PKU-Market-PCB. Crops from the same board can fall into both train and test, which is exactly the leakage the instructor's requirement 5 forbids. The project's original-split protocol is stricter, and the report can make this point explicitly.
- The PCBVisionNet efficiency table shows that a model with 5.6× the FLOPs of MobileNetV3 (1.24 vs 0.22 GFLOPs) was faster on GPU, and that EfficientNet-B0 was slower than MobileNetV3 despite similar params. This is another FLOPs ≠ latency data point (GPU, 512×512).

### Gaps
- I found no peer-reviewed paper that classifies DeepPCB crops with ShuffleNetV2, MobileNetV1 or MobileNetV4 and reports accuracy.
- I found no PCB classification paper reporting CPU latency or FPS with ONNX Runtime.

## 3. Is there PCB work using MobileNetV4 or EfficientFormer?

### Takeaway
**MobileNetV4: yes, but only as a backbone or baseline inside detectors**:
- RT-DETR-MobileNetV4 baseline in MicroDETR (full text read);
- YOLOv8n + MobileNetV4 in PeerJ cs-3243 and YOLO-SUMAS (snippet only);
- a gold-finger PCB baseline in J. Intell. Manuf. 2026 (snippet only).

None of these is a cropped-defect classifier. **EfficientFormer: none found.** I found no PCB defect paper that uses EfficientFormer as a classifier or backbone.

### Cited Findings
- RT-DETR-MobileNetV4 (baseline): mAP@0.5 72.56%, 11.46 M params, 48.8 GFLOPs, 201 FPS on RTX 4090, mixed PCB dataset. [MicroDETR, Sci Rep 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13319737/)
- YOLOv8n + MobileNetV4 baseline: mAP@50 91.5% on PKU-Market-PCB and 95.4% on DeepPCB, 72 FPS, 5.7 M params (snippet only, page 403). [PeerJ CS cs-3243](https://peerj.com/articles/cs-3243/)
- YOLO-SUMAS integrates MobileNetV4 into YOLOv8n (snippet only). [PMC12113754](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12113754/)
- MobileNetV4 is a comparison baseline for OPG-ResNet on edge-connector PCB gold-finger defects (snippet only). [Springer, J. Intell. Manuf. 2026](https://link.springer.com/article/10.1007/s10845-026-03041-9)
- A search for "EfficientFormer PCB defect" returned only YOLO/RT-DETR PCB papers (YOLO-BFRV, CDI-YOLO, SCP-DETR, SCF-YOLO), none of which use EfficientFormer. [YOLO-BFRV](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11436030/), [SCP-DETR](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12396718/)

### Inferences
- As far as these searches show, this project appears to be among the first to report MobileNetV4-Conv-S and EfficientFormer-L1 as **classifiers on DeepPCB crops** under identical training conditions. The report can say this carefully ("we did not find…"), not as an absolute claim.

### Gaps
- The EfficientFormer search was a single standard-mode web search. IEEE Xplore and Scopus were not searched directly, so a paper in a non-indexed venue could have been missed.

## 4. Original architecture papers for the six models (related-work citations)

### Takeaway
All six original papers were checked against arXiv metadata and their own tables (ar5iv/arXiv HTML), and ImageNet numbers for the exact pretrained weights were taken from the timm results CSV and model cards and from torchvision source. timm's retrained weights are generally more accurate than the original papers' figures (for example, MobileNetV1 75.4% vs 70.6%). The report should state which source each number comes from.

### Cited Findings

**Original papers (top-1 / params / mult-adds as reported by the original authors, ImageNet, 224×224)**

| Model | Paper | Original top-1 | Params | MAdds/FLOPs | Speed claimed in paper |
|---|---|---|---|---|---|
| MobileNetV1 (1.0-224) | Howard, Zhu, Chen, Kalenichenko, Wang, Weyand, Andreetto, Adam. "MobileNets: Efficient CNNs for Mobile Vision Applications", arXiv:1704.04861, 2017 (arXiv preprint) | 70.6% | 4.2 M | 569 M | — (Table 6) |
| MobileNetV2 (1.0) | Sandler, Howard, Zhu, Zhmoginov, Chen. "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018, pp. 4510–4520; arXiv:1801.04381 | 72.0% | 3.4 M | 300 M | 75 ms, Pixel 1 single large core, TF-Lite (V1: 113 ms) |
| MobileNetV3-Large (1.0) | Howard, Sandler, Chu, Chen, Chen, Tan, Wang, Zhu, Pang, Vasudevan, Le, Adam. "Searching for MobileNetV3", ICCV 2019; arXiv:1905.02244 | 75.2% | 5.4 M | 219 M | 51 ms Pixel-1 (V2 1.0: 64 ms), single large core, batch 1 |
| ShuffleNetV2 1× | Ma, Zhang, Zheng, Sun. "ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design", arXiv:1807.11164 (ECCV 2018; venue not printed on the arXiv page) | 69.4% (top-1 error 30.6%) | 2.3 M | 146 M | GPU (GTX 1080Ti, batch 8) 341 batches/s; ARM (Snapdragon 810, 1 thread, batch 1) 24.4 images/s |
| MobileNetV4-Conv-S | Qin, Leichner, Delakis, Fornoni, Luo, Yang, Wang, Banbury, Ye, Akin, Aggarwal, Zhu, Moro, Howard. "MobileNetV4 – Universal Models for the Mobile Ecosystem", arXiv:2404.10518, 2024 (ECCV 2024; venue not printed in the arXiv metadata) | 73.8% | 3.8 M | 0.2 G MACs | 2.4 ms Pixel 6 CPU |
| EfficientFormer-L1 | Li, Yuan, Wen, Hu, Evangelidis, Tulyakov, Wang, Ren. "EfficientFormer: Vision Transformers at MobileNet Speed", arXiv:2206.01191, 2022 (NeurIPS 2022; venue not printed in the arXiv metadata) | 79.2% (300 ep) / 80.2% (1000 ep, distilled) | 12.3 M | 1.3 GMACs | 1.6 ms iPhone 12 NPU (CoreML); 11.5 ms iPhone 12 CPU; 6.2 ms A100 (batch 64) |

Sources for the table:
- MobileNetV1: [arXiv:1704.04861](https://arxiv.org/abs/1704.04861), Table 6 via [ar5iv](https://ar5iv.labs.arxiv.org/html/1704.04861)
- MobileNetV2: [arXiv:1801.04381](https://arxiv.org/abs/1801.04381), Table 4 via [ar5iv](https://ar5iv.labs.arxiv.org/html/1801.04381)
- MobileNetV3: [arXiv:1905.02244](https://arxiv.org/abs/1905.02244), Table 3 via [ar5iv](https://ar5iv.labs.arxiv.org/html/1905.02244)
- ShuffleNetV2: [arXiv:1807.11164](https://arxiv.org/abs/1807.11164), Tables 5 and 8 via [ar5iv](https://ar5iv.labs.arxiv.org/html/1807.11164)
- MobileNetV4: [arXiv:2404.10518](https://arxiv.org/html/2404.10518v2)
- EfficientFormer: [arXiv:2206.01191](https://arxiv.org/abs/2206.01191), Table 1 via [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.01191)

**Pretrained weights this project actually uses (identifiers from `train.py`)**

The ImageNet-1k top-1 values are from timm's own evaluation.

| Project model | Weight (likely default tag) | top-1 @224 | Params | GMACs | Source |
|---|---|---|---|---|---|
| MobileNetV1 | `mobilenetv1_100.ra4_e3600_r224_in1k` | 75.388 (76.088 @256) | 4.23 M | 0.6 | [timm results CSV](https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/results-imagenet.csv), [HF card](https://huggingface.co/timm/mobilenetv1_100.ra4_e3600_r224_in1k) |
| MobileNetV2 | `mobilenetv2_100.ra_in1k` | 72.910 | 3.50 M | 0.3 | [CSV](https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/results-imagenet.csv), [HF card](https://huggingface.co/timm/mobilenetv2_100.ra_in1k) |
| MobileNetV3-Large | `mobilenetv3_large_100.ra_in1k` | 75.784 | 5.48 M | 0.2 | [CSV](https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/results-imagenet.csv), [HF card](https://huggingface.co/timm/mobilenetv3_large_100.ra_in1k) |
| MobileNetV4-Conv-S | `mobilenetv4_conv_small.e2400_r224_in1k` | 73.756 (74.644 @256) | 3.77 M | 0.2 | [CSV](https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/results-imagenet.csv), [HF card](https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k) |
| EfficientFormer-L1 | `efficientformer_l1.snap_dist_in1k` | 80.502 (card: 80.496) | 12.29 M | 1.3 | [CSV](https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/results-imagenet.csv), [HF card](https://huggingface.co/timm/efficientformer_l1.snap_dist_in1k) |
| ShuffleNetV2 | torchvision `shufflenet_v2_x1_0` (IMAGENET1K_V1) | acc@1 69.362, acc@5 88.316 | 2,278,604 | 0.145 GFLOPS | file 8.791 MB; [torchvision source](https://github.com/pytorch/vision/blob/main/torchvision/models/shufflenetv2.py) |

- The timm cards credit these weights to timm training recipes. MobileNetV2/V3 use the "RA" RandAugment recipe from "ResNet Strikes Back", arXiv:2110.00476. MobileNetV1's card cites both the MobileNetV1 and MobileNetV4 papers because it uses the MNv4-style recipe. [HF mobilenetv2_100.ra_in1k](https://huggingface.co/timm/mobilenetv2_100.ra_in1k), [HF mobilenetv1_100.ra4_e3600_r224_in1k](https://huggingface.co/timm/mobilenetv1_100.ra4_e3600_r224_in1k)

### Inferences
- The project's parameter ordering (ShuffleV2 2.3 M < V2 3.5 M < V4-S 3.8 M < V1 4.2 M < V3-L 5.5 M < EffF 12.3 M) can be cross-checked against these cards. Parameter counts after the 6-class head will be slightly smaller.
- ImageNet ranking (EffF-L1 > V3-L ≈ V1(timm) > V4-S > V2 > ShuffleV2) does not predict DeepPCB ranking. On DeepPCB, ShuffleV2 (the lowest on ImageNet) is near the top. This is consistent with the project finding that accuracy differences are not significant.

### Gaps
- The venues for ShuffleNetV2 (ECCV 2018), MobileNetV4 (ECCV 2024) and EfficientFormer (NeurIPS 2022) are not printed on the arXiv records I retrieved. They are well known but should be confirmed against the proceedings, along with DOIs/page numbers, before going into the bibliography.
- The default pretrained tags in the table are assumptions about timm's defaults. Confirm them by printing `model.pretrained_cfg['tag']` or the HF hub id in the project environment.

## 5. FLOPs vs. real (CPU) latency for these architectures

### Takeaway
All three newer papers argue that FLOPs/MACs are a poor proxy for latency. The original papers' own tables already predict this project's CPU ordering:
- EfficientFormer-L1 is fast only on the iPhone NPU; on the iPhone CPU it is slower than MobileNetV2.
- ShuffleNetV2 was designed against measured speed (memory access cost) and is the fastest per FLOP on ARM.
- MobileNetV4 shows that V1 is slower than V2 on a mobile CPU, and that Conv-S is about 2× faster than V2.

### Cited Findings
- **ShuffleNetV2: FLOPs is an indirect metric.** The paper says FLOPs is "an approximation of, but usually not equivalent to" speed. For example, MobileNetV2 is much faster than NASNet-A at comparable FLOPs. The authors propose evaluating directly on the target platform and give four guidelines:
  - G1: equal channel width minimizes memory access cost (MAC);
  - G2: excessive group convolution increases MAC. 8 groups were more than 2× slower on GPU and up to 30% slower on ARM at fixed FLOPs;
  - G3: network fragmentation reduces parallelism;
  - G4: element-wise operations (ReLU, add, depthwise conv) are non-negligible.
  - [arXiv:1807.11164](https://ar5iv.labs.arxiv.org/html/1807.11164)
- **Same FLOPs, different ARM speed** (ShuffleNetV2 Table 8, Snapdragon 810, single thread, batch 1): ShuffleNetV2 1× at 146 MFLOPs runs at 24.4 images/s, while 0.75 MobileNetV2 at 145 MFLOPs runs at 15.9 images/s. [arXiv:1807.11164](https://ar5iv.labs.arxiv.org/html/1807.11164)
- **EfficientFormer: latency-driven design, measured on an iPhone 12 NPU** (CoreML). L1 runs at 1.6 ms, "as fast as MobileNetV2×1.4". However, its own Table 1 shows that on the **iPhone 12 CPU**:
  - EfficientFormer-L1: 11.5 ms
  - MobileNetV2 (3.5 M): 8.0 ms
  - MobileNetV2 (6.1 M): 10.7 ms
  - On the A100 (batch 64): L1 6.2 ms vs MobileNetV2 5.0 ms.
  - [arXiv:2206.01191](https://ar5iv.labs.arxiv.org/html/2206.01191)
- **MobileNetV4: a "universal" Pareto-optimal design.** The paper reports MNv4 to be "mostly Pareto optimal across mobile CPUs, DSPs, GPUs, as well as specialized accelerators like Apple Neural Engine and Google Pixel EdgeTPU". It uses a Roofline model to explain hardware differences. Its design insights:
  - group convolutions and multi-path designs "despite lower MAC counts, can be less efficient due to memory access complexity";
  - SE, GELU and LayerNorm are poorly supported on DSPs, and SE is slow on accelerators;
  - plain depthwise/pointwise conv + ReLU + BatchNorm are the most portable.
  - [arXiv:2404.10518](https://arxiv.org/html/2404.10518v2)
- In the MobileNetV4 comparison table, the column that matches the abstract's "2.4 ms Pixel 6 CPU" for MNv4-Conv-S gives MobileNet-V2 5.0 ms and MobileNet-V1 6.1 ms. MobileNet-V1 has 0.6 G MACs vs 0.3 G for V2. The column header was not captured; I identified the column by matching that 2.4 ms value. [arXiv:2404.10518](https://arxiv.org/html/2404.10518v2)
- MobileNetV3 was "tuned to mobile phone CPUs" through hardware-aware NAS + NetAdapt. It reports V3-Large to be 3.2% more accurate than V2 at 15% lower latency on Pixel phones (TFLite, single large core). [arXiv:1905.02244](https://arxiv.org/abs/1905.02244)
- MobileNetV2 vs V1 on Pixel 1 CPU (TF-Lite, single large core): 75 ms vs 113 ms, for 300 M vs 575 M MAdds. [arXiv:1801.04381](https://ar5iv.labs.arxiv.org/html/1801.04381)

### Inferences
These inferences relate the published claims to the project's M3/ONNX Runtime numbers; they are the author's synthesis, not taken from a source.

- **Ordering vs MACs.** The project's CPU ordering is ShuffleV2 1.6 < V4-S 2.1 < V2 3.0 < V3-L 3.5 < V1 4.3 < EffF 11.6 ms. This mostly follows MACs (0.146 < 0.2 ≈ 0.22 < 0.3 < 0.57 < 1.3 G), with one exception: V3-L is slower than V2 despite fewer MACs. A plausible explanation, consistent with MNv4's notes on SE and activation support, is that V3's SE blocks and hard-swish map less efficiently to ONNX Runtime CPU kernels than V2's plain ReLU6 blocks. MobileNetV3's speed claims come from Pixel TFLite, not from ONNX Runtime on Apple M3. This is a hypothesis, not a measured result.
- **EfficientFormer-L1.** It is the slowest on the M3 CPU (11.6 ms), which is consistent with its own paper: its "MobileNet speed" claim holds on the iPhone NPU, but on the iPhone CPU it was already 1.4× slower than MobileNetV2 (11.5 vs 8.0 ms). The project's M3 ratio (11.6/3.0 ≈ 3.9×) is larger. The report should state clearly that EfficientFormer's speed advantage is accelerator-specific.
- **MobileNetV4-Conv-S.** Being second fastest and about 1.4× faster than V2 on the M3 matches the direction of MNv4's Pixel 6 CPU numbers (2.4 vs 5.0 ms, about 2×).
- **ShuffleNetV2.** Being fastest matches its design goal and its lowest-FLOPs status. ShuffleNetV2's channel split/shuffle and concat operations were specifically tuned against MAC on ARM.
- **Apple M3 vs ARM phone CPUs.** M3 is also an ARM CPU, so the phone-CPU results (Pixel, Snapdragon, iPhone CPU) are the most relevant published reference points. GPU FPS from the PCB papers is not.

### Gaps
- No published source found reports ONNX Runtime CPU latency for all six models on the same machine. The project's own measurement is therefore the only directly comparable table.
- I did not obtain full column headers for the MobileNetV4 latency table (the other hardware columns), so only the Pixel 6 CPU column is used above.
