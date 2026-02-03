# CSP-Seg

**Counterfactual Semantic Purification for Text-Driven Zero-Shot Medical Image Segmentation**

CSP-Seg turns text descriptions into spatial prompts for the Segment Anything Model (SAM). A prompt describing the kidneys, for example, can also activate the spine and nearby muscles. CSP-Seg uses counterfactual descriptions of these structures to identify and suppress competing responses before generating bounding boxes for SAM.

The repository provides inference and evaluation scripts for kidney MRI, brain tumor MRI, and breast tumor ultrasound. The pipeline requires no task-specific training or manually drawn boxes.

## How CSP-Seg works

![CSP-Seg combines three counterfactual saliency maps to suppress spinal responses in a kidney MRI scan](assets/counterfactual-purification.jpg)

**Kidney MRI example.** The positive prompt activates both kidneys and the region between them. CSP-Seg fuses the three counterfactual maps into $H^-$ and subtracts a scaled version of it from $H^+$. The purified map highlights the two kidneys more distinctly. The red overlays labeled GT show the ground truth for comparison.

1. **Localize the target and potential distractors.** BiomedCLIP and multimodal information bottleneck attribution (M2IB) produce one positive saliency map and one map for each counterfactual prompt. The supplied scripts use the first three entries of the selected [counterfactual pool](saliency_maps/text_prompts/counterfactual_pool.json).
2. **Fuse the counterfactual maps.** Each prompt receives a weight based on its cosine similarity to the image. The same weights combine the maps and the similarity scores.
3. **Purify the positive map.** As the counterfactual score increases relative to the positive score, the model suppresses competing regions more strongly.
4. **Generate the mask.** Two-cluster K-means separates high and low responses. The pipeline keeps the largest connected regions and converts them into box prompts. SAM ViT-H uses the original image and these boxes to predict the final mask.

### Adaptive suppression

Let $H^+$ and $H_i^-$ denote the positive and counterfactual saliency maps, and let $s^+$ and $s_i^-$ denote their corresponding image–text cosine similarities. The [purification function](saliency_maps/generate_saliency_maps_1.py#L221-L232) uses the following weights and weighted sums.

$$
w_i = \frac{\exp(s_i^-/\tau)}{\sum_j \exp(s_j^-/\tau)}, \qquad
H^- = \sum_i w_i H_i^-, \qquad
s^- = \sum_i w_i s_i^-.
$$

The implementation uses $\tau = 0.40$ and linearly maps the cosine similarity difference from $[-2,2]$ to $[0,1]$.

$$
m = \frac{s^+ - s^- + 2}{4}, \qquad
P = \max\left(0, H^+ - (1-m) H^-\right).
$$

The suppression coefficient $1-m$ is shared across the image. The amount subtracted at each pixel depends on the local value of $H^-$.

## Setup

Clone [this repository](https://github.com/LukuiXiong/CSP-Seg) on a Linux machine with Conda and a CUDA-capable GPU.

```bash
cd CSP-Seg
conda env create -f csp_seg_env.yml
conda activate csp_seg
python -m pip install -e ./segment-anything
python -m pip install "transformers==4.35.2" "numpy==1.23.5" "opencv-python<4.12" pandas scipy scikit-learn
python -c "import torch; print(torch.cuda.is_available())"
```

Check that the last command prints `True`. The [environment file](csp_seg_env.yml) targets Python 3.10 and PyTorch 2.1.2. Use a PyTorch and torchvision build compatible with your GPU.

### Model checkpoints

Download both checkpoints separately and place them at the paths below. Keep the model configuration and tokenizer files already present in `saliency_maps/model/`.

| Checkpoint | Required path |
| --- | --- |
| [DHN-NCE fine-tuned BiomedCLIP](https://drive.google.com/file/d/1jjnZabUlc9_gpcP0d2nz_GNS-EGX0lq5/view?usp=sharing) | `saliency_maps/model/pytorch_model.bin` |
| [SAM ViT-H](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) | `segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth` |

## Prepare the test data

Obtain the images and annotations separately. Place each test set in its own directory, following this example from the kidney MRI dataset.

```text
data/
└── CHAOS_selected_kidney_T1DUAL_InPhase/
    ├── test_images/
    │   └── IMG-0004-00008.png
    └── test_masks/
        └── IMG-0004-00008.png
```

Each image needs a mask with the same filename and a matching key in the positive prompt JSON. Use binary masks with background 0 and foreground 255. The scripts read the prompts from disk, so inference requires no language model API.

| Task | Test data | Positive prompts | Counterfactual key |
| --- | --- | --- | --- |
| Kidney segmentation | CHAOS T1-DUAL In-Phase MRI | [kidneys_testing.json](saliency_maps/text_prompts/kidneys_testing.json) | `kidney_abnormal_neg` |
| Brain tumor segmentation | Figshare T1-weighted MRI | [brain_tumors_testing.json](saliency_maps/text_prompts/brain_tumors_testing.json) | `brain_tumor` |
| Breast tumor segmentation | UDIAT ultrasound | [breast_tumors_testing.json](saliency_maps/text_prompts/breast_tumors_testing.json) | `breast_ultrasound_tumor_neg` |

**Ground-truth masks.** The supplied scripts load annotations for visualization and evaluation. The model derives its saliency maps and SAM boxes from the image and text alone. The current saliency script skips a case if it cannot read its annotation.

## Run inference and evaluation

Choose the command for your task. The first argument is the dataset directory and the second is the GPU index. These examples explicitly select GPU 0. If you omit the index, the kidney script defaults to GPU 1 and the other two scripts default to GPU 0.

```bash
bash zeroshot_scripts/zeroshot_kidneys_MR_copy.sh data/CHAOS_selected_kidney_T1DUAL_InPhase 0
```

```bash
bash zeroshot_scripts/zeroshot_brain_tumors_copy.sh data/brain_tumors 0
```

```bash
bash zeroshot_scripts/zeroshot_breast_tumors_copy.sh data/breast_tumors 0
```

The kidney script keeps two connected regions and generates a separate box for each contour. The brain and breast scripts keep one region. Each script runs the following stages in order, with `<dataset>` representing the full first argument, including `data/`.

| Stage | Output |
| --- | --- |
| [Saliency purification](saliency_maps/generate_saliency_maps_1.py) | `saliency_map_outputs/csp_seg/<dataset>/test_masks/` |
| [K-means and connected components](postprocessing/postprocess_saliency_maps.py) | `coarse_outputs/csp_seg/<dataset>/test_masks/` |
| [SAM segmentation](segment-anything/prompt_sam.py) | `sam_outputs/csp_seg/<dataset>/test_masks/` |
| [Evaluation](evaluation/eval.py) | The terminal displays the mean and standard deviation of DSC and NSD. |

**Rerunning an experiment.** The saliency stage skips existing filenames. When changing prompts or parameters, use a fresh `RESULT_DIR` in the task script to keep runs separate.

## Acknowledgments

CSP-Seg builds on [MedCLIP-SAMv2](https://github.com/HealthX-Lab/MedCLIP-SAMv2), [M2IB](https://github.com/YingWANGG/M2IB), and [Segment Anything](https://github.com/facebookresearch/segment-anything). See the [repository license](LICENSE) and the [SAM license](https://github.com/LukuiXiong/CSP-Seg/blob/main/segment-anything/LICENSE).
