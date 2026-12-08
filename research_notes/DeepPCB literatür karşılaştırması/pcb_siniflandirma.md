# PCB defect classification literature (crops/patches): numbers, protocols, comparability

Team setup for reference: DeepPCB, 6 classes, defect-centred square crop (side = max(64, 1.6 × box side)) → 224×224; official image-level split (trainval 1,000 → 5,814 train / 1,059 val crops; test 500 images → 3,140 test crops); 6 ImageNet-pretrained lightweight models; test Acc 98.5–99.1 %, Macro-F1 98.5–99.1 % (3-seed means).

Comparability legend used below: **[HIGH]** same dataset + crop classification + image/board-level split; **[MED]** same dataset but different unit (tiles/whole images) or unclear split; **[LOW]** different dataset and/or random crop-level split (leakage risk) or different task.

## Q1. Which papers classify DeepPCB defects as patches/crops, and with what protocol and numbers?

### Takeaway
No peer-reviewed paper was found that classifies defect-centred DeepPCB crops under the official image-level split. The only peer-reviewed DeepPCB "classification" number found (PCBVisionNet, 2026: Acc 98.27 %, F1 98.39 %) uses a different unit (whole images/tiles) and an unclear split, and contains internal inconsistencies. The closest protocol match is a non-peer-reviewed GitHub project (board-level split, 224×224 crops, MobileNetV2 98.83 % Acc, macro-F1 0.9888), which is strikingly close to the team's numbers.

### Cited Findings
- **PCBVisionNet** — Albalooshi & Qader, *Computation* 14(8):168, 2026, DOI 10.3390/computation14080168. Datasets: DeepPCB (1,500 pairs, 640×640, 6 classes), PKU-Market-PCB, HRIPCB. For DeepPCB no defect cropping is described (images used whole; the paper states 512×512 input for all three datasets without explaining how 640×640 DeepPCB is handled). DeepPCB split 1050/225/225 "following the standard protocol established in prior work" — this is NOT the official 1,000/500 DeepPCB split; granularity not stated. — [MDPI full text](https://www.mdpi.com/2079-3197/14/8/168)
- PCBVisionNet DeepPCB results (Table 2): Acc 0.9827, Precision 0.9825, Recall 0.9853, F1 0.9839, mAP 0.9940; params 2.61 M. Baselines on DeepPCB (Table 2): ResNet50 0.9086, EfficientNet-B0 0.9596, MobileNetV3 0.9591, DenseNet121 0.9158, ViT-Base 0.9104, Swin-T 0.8969. Params (Table 4): EfficientNet-B0 5.28 M, MobileNetV3 5.48 M, DenseNet121 7.98 M, ResNet50 25.56 M, Swin 27.52 M, ViT-Base 86.57 M. — [MDPI](https://www.mdpi.com/2079-3197/14/8/168)
- **Inconsistency in PCBVisionNet:** a figure caption states 98.67 % DeepPCB accuracy, conflicting with Table 2 / text (98.27 %); ablation on an unspecified "combined dataset" gives 0.984 Acc / 0.983 F1. The paper claims significance via std over three runs but reports no standard deviations. No discussion of leakage. — [MDPI](https://www.mdpi.com/2079-3197/14/8/168) **[MED/LOW]**
- **Sudeep-Samarth / PCB-Defect-Inspection (GitHub, not peer-reviewed):** DeepPCB defects cropped with a 15 % margin around the box, resized to 224×224; 10,013 patches (8,046 train / 1,967 test); 80/20 split done **at board level before cropping** (not stated whether it reuses the official DeepPCB split; no validation set mentioned). Custom 4-block CNN: Acc 98.07 %, macro-F1 0.9816; pretrained MobileNetV2: Acc 98.83 %, macro-F1 0.9888. Explicitly argues that random crop-level splits leak board-specific cues. — [GitHub](https://github.com/Sudeep-Samarth/PCB-Defect-Inspection) **[HIGH protocol similarity, but non-peer-reviewed]**
- **duwei128 / pcb-defect-classification (GitHub, only search-result summary seen, page not fetched):** reports ~99.9 % on paired template-vs-test differences, but the author notes normal controls were template-vs-itself, so the model may only learn "differs / doesn't differ"; single-image classification of downscaled whole boards was near chance (~50 %). — [GitHub](https://github.com/duwei128/pcb-defect-classification) **[LOW; cautionary example]**
- **ResearchGate "Deep Learning Based Automated Defect Classification in PCB Manufacturing Using CNNs"** (publication 398473411; only search-snippet seen): custom CNN on pre-cropped defect patches, 98.7 % test accuracy, compared with ResNet50 and VGG16; includes a "no defect" class in addition to six defect classes. Dataset and split not verified. — [ResearchGate](https://www.researchgate.net/publication/398473411_Deep_Learning_Based_Automated_Defect_Classification_in_PCB_Manufacturing_Using_CNNs) **[unverified]**
- **DeepPCB original paper** (Tang et al., "Online PCB Defect Detector On A New PCB Defect Dataset", arXiv:1902.06197) is detection, headline 98.6 % mAP @ 62 FPS — not a classification accuracy. — [arXiv](https://arxiv.org/pdf/1902.06197) (number taken from search-result summary)
- **Ding et al. 2019** ("Unknown defect detection for PCB based on multi-scale deep similarity measure method", J. Eng. / ACAIT 2019, DOI 10.1049/joe.2019.1188): Siamese template-vs-test patch similarity (512×512×3 patches, ImageNet-pretrained, 15 epochs); full text does not mention DeepPCB; it is a binary similarity/defect-presence task, not 6-class classification. — [PDF](https://robotics.pkusz.edu.cn/static/papers/ACAIT2019-dingrunwei.pdf) **[LOW]**

### Inferences
- The team's DeepPCB crop-classification results (98.5–99.1 %) sit in the same band as every DeepPCB classification figure found (98.07–98.83 % GitHub; 98.27 % PCBVisionNet). There is no published evidence that higher accuracy is achievable under a leakage-free protocol.
- PCBVisionNet's lightweight baselines on DeepPCB (EfficientNet-B0 95.96 %, MobileNetV3 95.91 %) are far below the team's (MobileNetV3-L 98.54 %), but the units differ (whole images/tiles with multiple defects vs. single-defect crops), so this gap cannot be attributed to training quality.
- The team appears to be one of few (possibly the only) works using DeepPCB's official 1,000/500 image split for crop classification with multiple seeds and significance tests; this is a defensible methodological contribution to state in the report.

### Gaps
- No peer-reviewed DeepPCB defect-centred crop classification paper with the official split was found in this search budget (Google Scholar/IEEE Xplore not queried directly; IEEE/Elsevier paywalled papers not checked).
- The ResearchGate 98.7 % paper's dataset/split could not be verified (only snippet).
- How PCBVisionNet derives single labels for DeepPCB images that contain multiple defect types is not explained in what was read.

## Q2. Classification on other PCB datasets (PKU-Market-PCB/HRIPCB, factory data etc.)

### Takeaway
Crop classification on PKU-Market-PCB is more common, but reported numbers (97.7–100 %) come from colour images, different classes (missing hole instead of pinhole), small crop counts, and usually random crop-level splits that likely leak board information; they should be presented as context, not as direct competitors.

### Cited Findings
- **Huang & Wei, "A PCB Dataset for Defects Detection and Classification"** (arXiv:1901.08204, PKU-Market-PCB origin paper): 1,386 synthesized images, 6 classes (missing hole, mouse bite, open circuit, short, spur, spurious copper). Each defect cut by its bounding box, resized to **64×64**; augmentation shifts box by 5–10 px. Patches: train 3,597 / val 1,161 / test 1,148 (per-class test counts sum to 1,132 — internal inconsistency). Split method not described (random vs. board unclear; whether augmentation happened before splitting unclear). Small DenseNet-style CNN (2 dense blocks). Per-class "precision" (defined as fraction of actual defects correctly predicted, i.e. recall): missing hole 98.96, mouse bite 97.94, open 97.74, short 99.48, spur 93.65, spurious copper 98.52; average 97.74 %. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.08204) **[LOW: different dataset, split unclear, possible augmentation leakage]**
- **TRIBRID-Optimized MobileNetV3** — Asuti et al., Research Square preprint (not peer-reviewed), posted 29 July 2026, DOI 10.21203/rs.3.rs-10433184/v1. PKU PCB dataset: 2,953 bounding-box crops from 693 images, resized 224×224; **random 70:15:15 split of crops** (2,067/443/443), seed 42. Test results (Table 4): custom CNN 84.42 % Acc / 84.48 F1; ResNet18 99.77/99.77; EfficientNet-B0 99.77/99.77; MobileNetV3 99.32/99.32; TRIBRID-tuned MobileNetV3 100.00 on all metrics (Random Search and PSO tuning also reached 100 %). Augmentation incl. brightness–contrast; Grad-CAM used. No leakage discussion. — [Research Square PDF](https://assets-eu.researchsquare.com/files/rs-10433184/v1_covered_343766e2-7b3d-432a-81a3-374eeeaad3a6.pdf) **[LOW: crop-level random split; 443 test crops]**
- **PCBVisionNet on other datasets:** PKU-Market-PCB 1,386 images resized to 512×512, random 70/15/15 image-level split (970/208/208, seed 42) → 97.12 % Acc; HRIPCB non-overlapping 512×512 tiles kept only if they contain a defect, 2,100 patches, stratified split **after tiling** (1,470/315/315) → 97.14 % Acc. Precision/recall/F1 not reported for these. — [MDPI](https://www.mdpi.com/2079-3197/14/8/168) **[LOW]**
- **vijaysatchi / pcb-defect-classifier (GitHub, search summary only):** PKU crops via bounding boxes at 128×128, only 4 classes (missing hole, spur, short, open circuit), board-level split reported; test Acc 0.9789 (baseline CNN), 0.9860 (deeper CNN). — [GitHub](https://github.com/vijaysatchi/pcb-defect-classifier) **[LOW; non-peer-reviewed]**
- **Cost-Sensitive Siamese Network (CSS-Net)** — Miao et al., Computational Intelligence and Neuroscience 2021, DOI 10.1155/2021/7550670: private factory "PCB-ds", true vs. pseudo defect (binary) with test/standard image pairs at 224×244×3, InceptionResNetV2 features + threshold moving; 90/10 train/val plus a separate test set of 2,500+2,500 pairs; true-defect accuracy 97.60 %, pseudo-defect accuracy 61.24 %, F-score 82.59 %, G-mean 77.31 %. — [PMC8526275 via Europe PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8526275/) **[LOW: binary, private data]**
- **ResNet-SE-CBAM Siamese** — Hsiao et al., Sensors 25(13):4233, 2025, DOI 10.3390/s25134233: Innodisk production images (1,050: 900 normal / 150 defective; solder cracks, oxidation, pin misalignment), binary NG/OK, 224×224, few-shot (20 normal + 20–100 defective). Best Acc 94 % (FNR 2 %, MCC 0.88) at 20:40; YOLOv12-Nano 90–91 % in comparison. Discusses train–test leakage only in the sense of per-class metric learning. — [MDPI](https://www.mdpi.com/1424-8220/25/13/4233) **[LOW: different task]**
- **Bhattacharya & Cloutier**, "End-to-end deep learning framework for PCB manufacturing defect classification", Sci Rep 12:12559, 2022, DOI 10.1038/s41598-022-16302-3: despite the title it is **detection** on the PKU 6-class dataset; 98.1 % mAP@0.5 (low-res), 7.02 M params; per-class mAP e.g. spur 96.9, open 99.5. — [PMC9307836 via Europe PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9307836/) **[not comparable: mAP]**
- Older IET study "Convolutional neural network-based multi-label classification of PCB defects" (J. Eng. 2018, DOI 10.1049/joe.2018.8279): patch input, 89.89 % overall accuracy over six categories, per-class ~97 % (search-result summary only, dataset not DeepPCB). — [IET](https://digital-library.theiet.org/doi/10.1049/joe.2018.8279) **[unverified details]**

### Inferences
- PKU-Market-PCB crop classifiers report 97.7–100 %; the 99.3–100 % values (TRIBRID preprint) come from a 443-crop test set from a random crop-level split, where crops of the same board (and same defect-insertion procedure) can fall in train and test — these values are likely optimistic and are not evidence that the team's models underperform.
- Differences that block direct comparison with the team: colour vs. binarized images; "missing hole" vs. "pinhole" and different class definitions; 64/128/224 crop sizes with tight boxes vs. the team's 1.6× context window; far fewer test crops (443–1,148 vs. 3,140).

### Gaps
- Whether PKU-Market-PCB's 693/1,386 images derive from a small number of physical boards (which would make any random split leaky) was not verified from a source in this session.
- MIXED PCB, Kaggle PCB-defect crop notebooks, DsPCBSD+ and VisA PCB subsets: no classification-accuracy papers were retrieved within the tool budget.
- IEEE Xplore paper "Defect Classification in Electronic Components on PCBs With Deep Learning Models" (ieeexplore 11556143) surfaced but was not read (component defects, likely different dataset). — [IEEE](https://ieeexplore.ieee.org/document/11556143/)

## Q3. Works comparing multiple CNN architectures (ResNet, VGG, MobileNet, EfficientNet, ShuffleNet, DenseNet)

### Takeaway
Multi-architecture comparisons exist (PCBVisionNet: 6 baselines on DeepPCB; TRIBRID: CNN/ResNet18/EfficientNet-B0/MobileNetV3 on PKU crops; Zhang et al. JETTA: VGG16/InceptionV3/ResNet50), but none found compares six lightweight ImageNet-pretrained models under identical conditions with multiple seeds on DeepPCB crops, and none includes ShuffleNet, MobileNetV4 or EfficientFormer.

### Cited Findings
- PCBVisionNet (DeepPCB, whole-image/tile unit): ResNet50 90.86 %, EfficientNet-B0 95.96 %, MobileNetV3 95.91 %, DenseNet121 91.58 %, ViT-Base 91.04 %, Swin-T 89.69 %; params 5.28 M (EffNet-B0), 5.48 M (MobileNetV3), 25.56 M (ResNet50). — [MDPI](https://www.mdpi.com/2079-3197/14/8/168)
- TRIBRID preprint (PKU crops, random split): ResNet18 99.77 %, EfficientNet-B0 99.77 %, MobileNetV3 99.32 %, custom CNN 84.42 %; authors state MobileNetV3 has "significantly lower computational complexity" (no param table values extracted). — [Research Square](https://assets-eu.researchsquare.com/files/rs-10433184/v1_covered_343766e2-7b3d-432a-81a3-374eeeaad3a6.pdf)
- Zhang et al., JETTA 40(5):657–667 (2024): compared VGG16, InceptionV3, ResNet50 on PCB defect images; concluded ResNet50 classifies best (numbers not extracted; search summary only). — [JETTA PDF](https://www.eng.auburn.edu/~agrawvd/JETTA/FULL_ISSUE_40-5/P06_40-5_Zhang_p657-667.pdf)
- Improved FCN study (ResearchGate 364526413, search summary only): MobileNet-V2-based FCN 92.86 % average recognition over four PCB defect types vs. ResNet-50 88.93 %. — [ResearchGate](https://www.researchgate.net/publication/364526413_Printed_Circuit_Boards_Defect_Detection_Method_Based_on_Improved_Fully_Convolutional_Networks)
- MDPI Eng 7(1):41 (search summary only): pretrained ResNet50 + t-SNE + K-means reaches 97.33 %; inference time order AlexNet < GoogleNet < MobileNet < ResNet50. — [MDPI Eng](https://www.mdpi.com/2673-4117/7/1/41)
- GitHub Sudeep-Samarth (DeepPCB, board-level split): MobileNetV2 98.83 % vs. custom CNN 98.07 %. — [GitHub](https://github.com/Sudeep-Samarth/PCB-Defect-Inspection)

### Inferences
- Across sources, pretrained transfer models consistently beat shallow custom CNNs, and lightweight models (MobileNetV3, EfficientNet-B0) match heavy ones (ResNet) — consistent with the team's finding that accuracy differences are small and speed/size decide.
- The team's multi-seed + McNemar/Holm analysis is more rigorous than every comparison found (none reported per-seed variance or significance tests; PCBVisionNet claims 3 runs but reports no std).

### Gaps
- No ShuffleNet, MobileNetV4 or EfficientFormer PCB-defect classification results found.
- CPU latency/FPS of classifiers on PCB crops was not reported in any source read.

## Q4. Any work explicitly discussing data leakage from cropping the same board into train and test?

### Takeaway
No peer-reviewed PCB paper found quantifies or explicitly discusses same-board crop leakage; the only explicit discussion found is in a non-peer-reviewed GitHub project. Several papers split after cropping/tiling (HRIPCB in PCBVisionNet; PKU crops in TRIBRID), which is exactly the leaky setup.

### Cited Findings
- Sudeep-Samarth GitHub: states that randomly splitting cropped patches puts patches from the same board in both sets, letting the model learn board-specific lighting/solder-mask cues; uses a board-level split before cropping. — [GitHub](https://github.com/Sudeep-Samarth/PCB-Defect-Inspection)
- PCBVisionNet: HRIPCB patches created by tiling and then split by stratified class — patches from the same source image may land in different splits; paper does not mention leakage. — [MDPI](https://www.mdpi.com/2079-3197/14/8/168)
- TRIBRID preprint: 2,953 crops from 693 images randomly split 70:15:15 at crop level; no leakage discussion. — [Research Square](https://assets-eu.researchsquare.com/files/rs-10433184/v1_covered_343766e2-7b3d-432a-81a3-374eeeaad3a6.pdf)
- Huang & Wei (PKU dataset paper): crops divided into train/val/test folders without stating whether grouping is by image; augmentation (box shifts) applied, order relative to split unstated. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.08204)
- duwei128 GitHub: shows a different leakage/shortcut failure — template-vs-itself negatives yield 99.9 % that likely only measures "images differ". — [GitHub](https://github.com/duwei128/pcb-defect-classification) (search summary only)
- Hsiao et al. (Sensors 2025) mention test–training leakage only in the context of per-class metric learning, not board-level grouping. — [MDPI](https://www.mdpi.com/1424-8220/25/13/4233)

### Inferences
- The team's adherence to the official DeepPCB image-level split (teacher's requirement 5) is a genuine differentiator worth stating explicitly in the report's literature section; most high (99–100 %) figures in the literature come from protocols that allow image/board overlap.
- Note: even DeepPCB's official split is image-level, not physical-board-level; DeepPCB images are grouped (e.g. group44000), and whether groups/boards overlap between trainval and test was not checked here.

### Gaps
- No paper found that measures the accuracy drop between random crop-level and image-level splits on PCB data; this would have to be shown experimentally by the team if desired.
