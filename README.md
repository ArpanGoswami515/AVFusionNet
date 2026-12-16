# AVFusionNet: Extended Novelty Clarification and Literature Survey

This file contains the additional materials. Section numbers and reference numbers [1]–[25] follow the paper. New references are numbered [26]–[31] and listed at the end.

---

## Part 1: Claimed Novelty and Advantages

### What is new in AVFusionNet

Existing audio-visual detectors mostly improve detection by making the model bigger or the training more complicated, for example with reference identities, diffusion-based frame generation, multi-stage pretraining, or contrastive objectives. AVFusionNet takes a simpler route and makes three design choices that work together.

1. **Speech-aware audio input.** Instead of feeding the whole waveform, we keep only the speech segments found by Silero VAD, merge them in temporal order, and convert them to log-mel spectrograms. If VAD finds nothing, we fall back to energy-based segmentation, and finally to the whole waveform, so the model always receives an input. This removes silence and background noise that waste computation and can confuse the detector.

2. **Change-driven keyframe selection.** Talking-head videos are highly redundant. We score consecutive MTCNN face crops with 1 − SSIM and keep only local peaks above a per-video threshold (median + 1.5 · IQR), plus the first frame, with at most K = 8 frames. The threshold adapts to each video, so no global hand-tuned value is needed.

3. **Learnable weighted fusion with temperature scaling.** The audio and video features are projected to a shared 256-D space and combined with two learnable scalars normalized by a softmax with a learnable temperature τ. The weights start at 0.5 each, so neither modality is favored at the beginning, and they are learned jointly with the network. Two modality-specific heads and one fused head are trained together, so each stream keeps learning useful features of its own.

### Advantages over existing multimodal fusion approaches

- **No reference samples needed.** Reference-based methods such as Referee [16] and IG-NMDAN [17] need authentic reference clips or speaker embeddings at deployment time, which may not exist. AVFusionNet works on the input video alone.
- **Addresses modality bias inside the model.** Existing remedies for modality imbalance usually change the training procedure, for example gradient modulation [8] or prototype-based rebalancing [26], or add expensive contrastive modules [11]. Our weighting is a single pair of learnable scalars with a learnable temperature, so it adds almost no cost and needs no extra training stage.
- **Lightweight.** The full model has 5.4M parameters, 8.1 GFLOPs and 24.9 ms latency per video (Table IV), which is lower than many multi-stream or multi-stage detectors.
- **Fusion that is more than a vote.** Multi-agent detectors such as DeepAgent [20] and DSNet [21] aggregate at the decision level. Our fusion works on learned feature representations and is trained end to end together with the unimodal heads.
- **Consistent results across seeds.** The results are averaged over five seeds, and the fused model is better than both unimodal models on FakeAVCeleb in accuracy, macro F1 and AUC.

---

## Part 2: Extended Literature Survey

### Joint audio-visual learning and fusion

Early audio-visual detectors showed that using both streams is better than using one. AVoiD-DF [27] embeds temporal and spatial information with a dual-stream encoder and then fuses the two streams with a multimodal joint decoder, which learns the relationship between audio and video together. Other works combine joint audio-visual attention with contrastive learning [28], or use multimodal contrastive learning to compare the two modalities directly [29]. These methods fuse the modalities well, but their fusion modules are fairly heavy, and most of them do not say how much each modality actually contributes to the final decision. In our model, the contribution of each stream is explicit and can be read directly from the two learned weights.

### Self-supervised and correspondence-based detection

A second group of methods avoids relying only on labeled fake samples. AVFF [30] first learns audio-visual correspondence from real videos using contrastive learning and autoencoding with complementary masking, and then trains a classifier on top of the learned representation. It reports 98.6% accuracy and 99.1% AUC on FakeAVCeleb. Such a two-stage procedure is strong for generalization, but it needs large-scale pretraining and large transformer encoders. AVFusionNet is trained in a single stage with a small CNN-BiLSTM and an EfficientNet-B0, which is easier to train and deploy, although we have not tested whether it generalizes as well to unseen generators.

### Dataset shortcuts and why audio preprocessing matters

Smeu et al. [31] found that FakeAVCeleb and AV-Deepfake1M contain a leading-silence bias: fake videos begin with a very short silence, and models can use this shortcut instead of real forgery cues. This is relevant to our audio branch because we keep only speech segments through VAD. This could reduce reliance on silence-based cues, but we have not tested this directly, so we mention it as a limitation of our evaluation and as a topic for future work. It also shows why reporting performance across several datasets, as we do with PolyGlotFake, is important.

### Modality imbalance

The problem of modality bias is also studied in general multimodal learning. On-the-fly gradient modulation [8] slows the better-performing modality, while PMR [26] speeds up the slow-learning modality with a prototype-based loss and reduces the suppression from the dominant one with an entropy term. These approaches change how the network is trained. Deepfake-specific methods such as MACB-DF [11] handle conflicts with contrastive learning and adaptive temperature estimation. AVFusionNet uses a different and much cheaper approach: it keeps training standard, adds a learnable weight and temperature at the fusion step, and supervises each modality separately so that neither is ignored.

### Comparison at a glance

| Approach | Main idea | Main limitation | How AVFusionNet differs |
|---|---|---|---|
| Referee [16], IG-NMDAN [17] | Identity or reference cues | Need reference samples at test time | No reference samples |
| LoCC [10], BioLip [18] | Lip-sync and temporal consistency | Mostly lip-sync forgeries | Uses audio and facial change cues together |
| MSCT [19], MACB-DF [11], MCL [29] | Contrastive learning and cross-modal attention | Complicated and costly to train | Single-stage, 5.4M parameters |
| AVoiD-DF [27], joint attention [28] | Joint audio-visual encoding and fusion | Heavier fusion modules, contribution of each modality is not explicit | Learnable and readable modality weights |
| AVFF [30] | Self-supervised correspondence learning | Two-stage, needs large pretraining | Single-stage, lightweight |
| DeepAgent [20], DSNet [21] | Decision-level fusion | Close to simple aggregation | Feature-level fusion trained end to end |
| PMR [26], gradient modulation [8] | Rebalancing during training | Changes the training procedure | Balancing done inside the fusion layer |

---

## References

[26] Y. Fan, W. Xu, H. Wang, J. Wang, and S. Guo, "PMR: Prototypical modal rebalance for multimodal learning," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2023, pp. 20029–20038. doi: 10.1109/CVPR52729.2023.01918.

[27] W. Yang, X. Zhou, Z. Chen, B. Guo, Z. Ba, Z. Xia, X. Cao, and K. Ren, "AVoiD-DF: Audio-visual joint learning for detecting deepfake," *IEEE Transactions on Information Forensics and Security*, vol. 18, 2023. doi: 10.1109/TIFS.2023.3262148.

[28] Y. Zhang, W. Lin, and J. Xu, "Joint audio-visual attention with contrastive learning for more general deepfake detection," *ACM Transactions on Multimedia Computing, Communications, and Applications*, 2024.

[29] X. Liu, Y. Yu, X. Li, and Y. Zhao, "MCL: Multimodal contrastive learning for deepfake detection," *IEEE Transactions on Circuits and Systems for Video Technology*, 2023.

[30] T. Oorloff, S. Koppisetti, N. Bonettini, D. Solanki, B. Colman, Y. Yacoob, A. Shahriyari, and G. Bharaj, "AVFF: Audio-visual feature fusion for video deepfake detection," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2024, pp. 27102–27112.

[31] S. Smeu, D.-A. Boldisor, D. Oneata, and E. Oneata, "Circumventing shortcuts in audio-visual deepfake detection datasets with unsupervised learning," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2025, pp. 18815–18825.
