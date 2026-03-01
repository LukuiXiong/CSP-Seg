import warnings
warnings.filterwarnings('ignore')
import os
import torch
import cv2
import numpy as np
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor, AutoTokenizer
from scripts.clip_wrapper import ClipWrapper
from scripts.plot import visualize_vandt_heatmap
import matplotlib.pyplot as plt
import argparse
import pandas as pd
import itertools
import torch
import time
import json
import random
import numpy as np, cv2, os
from transformers import CLIPProcessor, CLIPModel, CLIPTokenizerFast
from PIL import Image
from scripts.methods import vision_heatmap_iba, text_heatmap_iba
from text_prompts import *
import torch
import torch.nn.functional as F

# Disable parallel tokenization warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Function to calculate Dice coefficient for evaluating segmentation
def calculate_dice_coefficient(mask1, mask2):
    # Calculate intersection and Dice score
    intersection = np.logical_and(mask1, mask2).sum()
    dice_coefficient = (2.0 * intersection) / (mask1.sum() + mask2.sum())
    return dice_coefficient

# Function to evaluate a model on a sample image and calculate the Dice score
def evaluate_on_sample(model, processor, tokenizer, text, image_paths, args):
    dice_scores = []  # Store Dice scores for each image
    for image_id in tqdm(image_paths):  # Iterate through images
        try:
            # Open and preprocess the image
            image = Image.open(f"{args.val_path}/{image_id}").convert('RGB')
        except:
            continue
        
        # Convert the image to tensor
        image_feat = processor(images=image, return_tensors="pt")['pixel_values'].to(args.device)
        
        # Tokenize the input text
        text_ids = torch.tensor([tokenizer.encode(text, add_special_tokens=True)]).to(args.device)
        
        # Generate a visual attention map using a custom method
        vmap = vision_heatmap_iba(text_ids, image_feat, model, args.vlayer, args.vbeta, args.vvar, ensemble=args.ensemble, progbar=False)
        
        # Load the ground truth mask for comparison
        gt_path = args.val_path.replace("images", "masks")
        gt_mask = np.array(Image.open(f"{gt_path}/{image_id}").convert("L"))
        
        # Resize the generated map to match the ground truth mask size
        vmap_resized = cv2.resize(np.array(vmap), (gt_mask.shape[1], gt_mask.shape[0]))
        
        # Threshold the map to create a binary mask
        cam_img = vmap_resized > 0.3
        
        # Calculate the Dice score
        dice_score = calculate_dice_coefficient(gt_mask.astype(bool), cam_img.astype(bool))
        dice_scores.append(dice_score)
    
    # Return the average Dice score
    average_dice = np.mean(dice_scores)
    return average_dice

# Function to perform hyperparameter optimization
def hyper_opt(model, processor, tokenizer, text, args):
    print("Running Hyperparameter Optimization ...")

    # Define lists of possible hyperparameter values
    vbeta_list = [0.1, 1.0, 2.0]
    vvar_list = [0.1, 1.0, 2.0]
    layers_list = [9]

    # Create all combinations of the hyperparameters
    hyperparameter_combinations = list(itertools.product(vbeta_list, vvar_list, layers_list))

    # Get all image IDs from the validation path
    all_image_ids = sorted(os.listdir(args.val_path))

    results = []  # Store results of each combination

    # Iterate through each hyperparameter combination
    for combo in hyperparameter_combinations:
        vbeta, vvar, layer = combo
        args.vbeta = vbeta
        args.vvar = vvar
        args.vlayer = layer
        
        sample_dice_scores = []  # Store Dice scores for each sample

        print(f"Evaluating combination: vbeta={vbeta}, vvar={vvar}, layer={layer}")

        # Run 3 random samples to get an average performance
        for i in range(3):
            random.seed(i)
            sampled_images = random.sample(all_image_ids, 1)
            avg_dice = evaluate_on_sample(model, processor, tokenizer, text, sampled_images, args)
            sample_dice_scores.append(avg_dice)
            print(f"  Sample {i+1}: Average Dice Score = {avg_dice}")

        # Calculate mean Dice score for this hyperparameter combination
        mean_dice = np.mean(sample_dice_scores)
        results.append({
            'vbeta': vbeta,
            'vvar': vvar,
            'vlayer': layer,
            'average_dice': mean_dice
        })
        print(f"Mean Dice Score for this combination: {mean_dice}\n")

    # Convert results to a DataFrame for easy analysis
    results_df = pd.DataFrame(results)

    # Find the combination with the best Dice score
    best_combo = results_df.loc[results_df['average_dice'].idxmax()]
    
    print("Best Hyperparameter Combination:")
    print(best_combo)
    print("\n")
    
    return best_combo


def _ensure_uint8(x):
    x = np.clip(x, 0, 255).astype(np.uint8)
    return x

def _to_bgr(img_np):
    # 输入可能是灰度或RGB（PIL -> np.array默认RGB），用于cv2显示/保存统一转BGR
    if img_np.ndim == 2:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
    elif img_np.shape[2] == 3:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    return img_np

def make_heatmap_overlay(
    pil_image,
    M_float01,
    alpha=0.45,
    colormap=cv2.COLORMAP_JET,
    gt_mask=None,
    gt_alpha=0.45     # GT 叠加透明度
):
    """
    pil_image: PIL.Image
    M_float01: 显著图，0~1，已与原图同尺寸或自动resize
    gt_mask: HxW 的二值mask，可选
    """
    img_rgb = np.array(pil_image)
    H, W = img_rgb.shape[:2]

    # Resize M
    if M_float01.shape[:2] != (H, W):
        M_float01 = cv2.resize(M_float01, (W, H), interpolation=cv2.INTER_NEAREST)

    # 原图转 BGR
    if img_rgb.ndim == 2:
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2BGR)
    else:
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # === 强度拉伸 ===
    vmin, vmax = np.percentile(M_float01, (1, 99))
    M_stretch = np.clip((M_float01 - vmin) / (vmax - vmin + 1e-6), 0, 1)
    M_u8 = (M_stretch * 255).astype(np.uint8)

    # === 显著图伪彩色 ===
    heat_bgr = cv2.applyColorMap(M_u8, colormap)

    # === 显著图叠加 ===
    overlay_bgr = cv2.addWeighted(img_bgr, 1 - alpha, heat_bgr, alpha, 0)

    # === GT 红色叠加 ===
    gt_overlay_bgr = None
    if gt_mask is not None:
        gt = np.array(gt_mask)
        if gt.ndim == 3:
            gt = gt.squeeze()

        # 调整尺寸
        if gt.shape[:2] != (H, W):
            gt = cv2.resize(gt.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)

        gt_bin = (gt > 0).astype(np.uint8)

        # 红色图层
        red_layer = np.zeros_like(img_bgr)
        red_layer[..., 2] = 255  # BGR → Red

        gt_overlay_bgr = img_bgr.copy()
        mask_bool = gt_bin.astype(bool)

        # 只在 mask==1 的位置做加权混合
        # new = (1-gt_alpha)*原图 + gt_alpha*红色
        src = gt_overlay_bgr.astype(np.float32)
        red = red_layer.astype(np.float32)
        src[mask_bool] = ((1.0 - gt_alpha) * src[mask_bool] +
                          gt_alpha * red[mask_bool])
        gt_overlay_bgr = src.astype(np.uint8)


    # === 拼图（原图 | 显著图伪彩 | 显著叠加 | GT叠加）===
    panels = [img_bgr, heat_bgr, overlay_bgr]
    if gt_overlay_bgr is not None:
        panels.append(gt_overlay_bgr)

    panel = np.concatenate(panels, axis=1)

    return panel, overlay_bgr, gt_overlay_bgr


def purify_saliency(H_pos, H_negs, s_negs, s_pos):
    weights = torch.softmax(s_negs.float() / 0.40, dim=0)
    H_neg = np.tensordot(weights.cpu().numpy(), np.stack(H_negs), axes=(0, 0))

    lam = 0.40
    if s_pos is not None:
        s_neg = torch.dot(weights, s_negs.float()).item()
        margin = np.clip((s_pos - s_neg + 2.0) / 4.0, 0.0, 1.0)
        lam = 1.0 - margin

    return np.maximum(0.0, H_pos - lam * H_neg)


def symmetrize_residual(M):
    M = np.asarray(M, dtype=np.float32)
    peak = float(M.max()) if M.size else 0.0
    if M.ndim != 2 or M.shape[1] < 2 or not np.isfinite(peak) or peak <= 0.0:
        return M
    symmetric = 0.5 * (M + np.flip(M, axis=1))
    symmetric *= peak / max(float(symmetric.max()), 1e-12)
    return symmetric.astype(np.float32)


# Main function to load the model, handle input/output, and generate saliency maps
def main(args):

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    print("Loading models ...")
    
    # Load the appropriate model based on the arguments
    if(args.model_name == "BiomedCLIP" and args.finetuned):
        model = AutoModel.from_pretrained("./saliency_maps/model", trust_remote_code=True).to(args.device)
        processor = AutoProcessor.from_pretrained("./saliency_maps/model", trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained("./saliency_maps/model", trust_remote_code=True)
    elif(args.model_name == "BiomedCLIP" and not args.finetuned):
        model = AutoModel.from_pretrained("chuhac/BiomedCLIP-vit-bert-hf", trust_remote_code=True).to(args.device)
        processor = AutoProcessor.from_pretrained("chuhac/BiomedCLIP-vit-bert-hf", trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained("chuhac/BiomedCLIP-vit-bert-hf", trust_remote_code=True)
    elif(args.model_name == "CLIP" and not args.finetuned):
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(args.device)
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
        tokenizer = CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch16")
    elif(args.model_name == "CLIP" and args.finetuned):
        model = AutoModel.from_pretrained("./model", trust_remote_code=True).to(args.device)

    if(not args.reproduce):
        # Get user input for the text to generate saliency maps
        text = str(input("Enter the text: "))

    # Perform hyperparameter optimization if required
    if(args.hyper_opt):
        best_combo = hyper_opt(model, processor, tokenizer, text, args)
        args.vbeta = best_combo['vbeta']
        args.vvar = best_combo['vvar']
        args.vlayer = int(best_combo['vlayer'])
        
    print("Generating Saliency Maps ...")

    # Create the output directory if it does not exist
    if(not os.path.exists(args.output_path)):
        os.makedirs(args.output_path)
        
    if(not os.path.exists(args.neg_output_path)):
        os.makedirs(args.neg_output_path)
        
    if(not os.path.exists(args.overlay_output_path)):
        os.makedirs(args.overlay_output_path)       
        
    cf_list = []
    if args.cf_json is not None and args.cf_key is not None:
        with open(args.cf_json, encoding="utf-8") as json_file:
            cf_list = json.load(json_file)[args.cf_key][:3]
        model.eval()
        enc = tokenizer(cf_list, return_tensors="pt", padding=True, truncation=True).to(args.device)
        with torch.no_grad():
            z_neg = model.get_text_features(**enc)
    if args.symmetry_on and not cf_list:
        raise ValueError("--symmetry_on requires non-empty counterfactuals from --cf-json and --cf-key")

    # Iterate through the input images and generate saliency maps
    for image_id in tqdm(sorted(os.listdir(args.input_path))):
        # Skip if the saliency map already exists
        if(image_id in os.listdir(args.output_path)):
            continue
        try:
            image = Image.open(f"{args.input_path}/{image_id}").convert('RGB')
            gt = Image.open(f"{args.gt_path}/{image_id}").convert('RGB')
        except:
            print(f"Unable to load image at {image_id}", flush=True)
            continue

        if(args.reproduce):
            
            with open(args.json_path) as json_file:
                json_decoded = json.load(json_file)

            text = json_decoded[image_id]
            
        image_feat = processor(images=image, return_tensors="pt")['pixel_values'].to(args.device)
        # 正向
        text_pos = text  
        text_ids_pos = torch.tensor([tokenizer.encode(text_pos, add_special_tokens=True)]).to(args.device)
        H_pos = vision_heatmap_iba(text_ids_pos, image_feat, model, args.vlayer, args.vbeta, args.vvar,
                                ensemble=args.ensemble, progbar=False)
        #T_pos = text_heatmap_iba(text_ids_pos, image_feat, model, args.vlayer, args.vbeta, args.vvar, progbar=False)

        #tokens = tokenizer.convert_ids_to_tokens(text_ids_pos[0])
        #for tok, score in zip(tokens, T_pos):
            #print(f"{tok:<15}  {score:.5f}")

        H_pos = np.asarray(H_pos, dtype=np.float32)
        M_pos = cv2.resize(H_pos, (image.width, image.height), interpolation=cv2.INTER_NEAREST)
        panel_bgr, overlay_bgr, gt_overlay_bgr = make_heatmap_overlay(image, M_pos, alpha=0.45, gt_mask=gt, gt_alpha=0.45)

        base = os.path.splitext(image_id)[0]
        cv2.imwrite(os.path.join(args.overlay_output_path, f"{base}_pos_panel.png"), panel_bgr)          # 五联图：原图/灰度热图/伪彩/叠加/叠加+轮廓
        
        M = H_pos
        if cf_list:
            H_negs = []
            for tneg in cf_list:
                ids_neg = torch.tensor([tokenizer.encode(tneg, add_special_tokens=True)]).to(args.device)
                H_neg_i = vision_heatmap_iba(ids_neg, image_feat, model, args.vlayer, args.vbeta, args.vvar,
                                            ensemble=args.ensemble, progbar=False)
                H_negs.append(np.asarray(H_neg_i, dtype=np.float32))

            with torch.no_grad():
                z_img = model.get_image_features(pixel_values=image_feat)
                s_negs = F.cosine_similarity(z_img, z_neg, dim=1)
                s_pos = None
                if args.lambda_sched == "auto":
                    z_pos = model.get_text_features(input_ids=text_ids_pos)
                    s_pos = F.cosine_similarity(z_img, z_pos, dim=1).item()

            M = purify_saliency(H_pos, H_negs, s_negs, s_pos)
            if args.symmetry_on:
                M = symmetrize_residual(M)
        img = np.array(image)
        # （可选）与原图同尺寸后再存
        M = cv2.resize(M, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(f"{args.output_path}/{image_id}", (M*255).astype(np.uint8))
        #panel_bgr, overlay_bgr, overlay_cnt_bgr = make_heatmap_overlay(image, M, alpha=0.45, gt_mask=gt, gt_alpha=0.45)

        #base = os.path.splitext(image_id)[0]
        #cv2.imwrite(os.path.join(args.overlay_output_path, f"{base}_panel.png"), panel_bgr)          # 五联图：原图/灰度热图/伪彩/叠加/叠加+轮廓
        #cv2.imwrite(os.path.join(args.overlay_output_path, f"{base}_overlay.png"), overlay_bgr)      # 叠加图
        #cv2.imwrite(os.path.join(args.overlay_output_path, f"{base}_overlay_cnt.png"), overlay_cnt_bgr)  # 叠加+轮廓


# Entry point for the script
if __name__ == '__main__':
    # Define argument parser for input/output paths and hyperparameters
    parser = argparse.ArgumentParser('M2IB argument parser')
    parser.add_argument('--input-path', required=True, default="data/input_images", type=str, help='path to the images')
    parser.add_argument('--gt-path', required=True, default="data/input_masks", type=str, help='path to the masks')
    parser.add_argument('--output-path', required=True, default="saliency_map_outputs", type=str, help='path to the output')
    parser.add_argument('--overlay_output-path', required=False, default="saliency_map_outputs", type=str, help='path to the output')
    parser.add_argument('--neg_output-path', required=False, default="saliency_map_outputs", type=str, help='path to the output')
    parser.add_argument('--val-path', type=str, default="data/val_images", help='path to the validation set for hyperparameter optimization')
    parser.add_argument('--vbeta', type=float, default=2)
    parser.add_argument('--vvar', type=float, default=1.0)
    parser.add_argument('--vlayer', type=int, default=9)
    parser.add_argument('--tbeta', type=float, default=0.3)
    parser.add_argument('--tvar', type=float, default=1)
    parser.add_argument('--tlayer', type=int, default=9)
    parser.add_argument('--model-name', type=str, default="BiomedCLIP", help="Which CLIP model to use")
    parser.add_argument('--finetuned', action='store_true', help="Whether to use finetuned weights or not")
    parser.add_argument('--hyper-opt', action='store_true', help="Whether to optimize hyperparameters or not")
    parser.add_argument('--device', type=str, default="cuda", help="Device to run the model on")
    parser.add_argument('--ensemble', action='store_true', help="Whether to use text ensemble or not")
    parser.add_argument('--seed', type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument('--json-path', type=str, default="saliency_maps/text_prompts/brain_tumors_testing.json", help="Path to the JSON file containing the text prompts")
    parser.add_argument('--reproduce', action='store_true')
    
    parser.add_argument('--cf-json', type=str, default=None, help='counterfactual pool json')
    parser.add_argument('--cf-key', type=str, default=None, help='which key to use in cf json')
    parser.add_argument('--lambda-sched', type=str, default='const', choices=['const','auto'])
    parser.add_argument('--symmetry_on', action='store_true', help='mirror-average the post-CSP residual')

    args = parser.parse_args()

    start_time = time.time()

    main(args)

    end_time = time.time()

    total_time = end_time - start_time

    print("Saliency Map Generation Done!")
    print(f"Total runtime: {total_time:.4f} seconds")
