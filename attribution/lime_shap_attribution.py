import os
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
import lime
import lime.lime_image
import shap
from skimage.segmentation import mark_boundaries
import json

## ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR    = r'C:\Users\KIIT\Desktop\adversarial-captcha\data\digits'
MODEL_PATH  = r'C:\Users\KIIT\Desktop\adversarial-captcha\solver\lenet5_digit_solver.keras'
OUTPUT_DIR  = r'C:\Users\KIIT\Desktop\adversarial-captcha\attribution'
RESULTS_DIR = r'C:\Users\KIIT\Desktop\adversarial-captcha\results'
IMG_WIDTH   = 48
IMG_HEIGHT  = 64
CHANNELS    = 3
CHARSET     = list('0123456789')
NUM_CLASSES = len(CHARSET)
char2idx    = {c: i for i, c in enumerate(CHARSET)}

# Confusion pairs we care about
CONFUSION_PAIRS = [('1','7'), ('0','8'), ('6','9'), ('3','8'), ('4','9')]

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
# ── Load model ────────────────────────────────────────────────────────────────
print("Loading solver model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

def preprocess(img_array):
    return np.array(img_array, dtype=np.float32) / 255.0

def predict_fn(images):
    images = np.array(images, dtype=np.float32)
    if images.max() > 1.0:
        images = images / 255.0
    return model.predict(images, verbose=0)

# ── Load one sample per digit ─────────────────────────────────────────────────
def load_sample(digit, idx=0):
    path = os.path.join(DATA_DIR, digit, f"{digit}_{idx:04d}.png")
    img  = Image.open(path).convert('RGB')
    img  = img.resize((IMG_WIDTH, IMG_HEIGHT))
    return np.array(img, dtype=np.float32)

# ── LIME Attribution ──────────────────────────────────────────────────────────
def run_lime(img_array, true_class_idx, label):
    print(f"  Running LIME for digit {label}...")
    explainer = lime.lime_image.LimeImageExplainer()

    explanation = explainer.explain_instance(
        img_array.astype(np.double),
        predict_fn,
        top_labels=NUM_CLASSES,
        hide_color=0,
        num_samples=500       # lower for speed on CPU
    )

    # Get importance map for true class
    temp, mask = explanation.get_image_and_mask(
        true_class_idx,
        positive_only=True,
        num_features=10,
        hide_rest=False
    )

    # Convert mask to float importance map (0 or 1 per superpixel)
    lime_map = mask.astype(np.float32)
    return lime_map, temp

# ── SHAP Attribution ──────────────────────────────────────────────────────────
def run_shap(img_array, true_class_idx, label, background_images):
    print(f"  Running SHAP for digit {label}...")

    background = background_images[:20] / 255.0
    explainer  = shap.DeepExplainer(model, background)
    img_input  = np.expand_dims(img_array / 255.0, axis=0)
    shap_vals  = explainer.shap_values(img_input)

    # shap_vals shape: (1, H, W, C, num_classes) or (H, W, C, num_classes)
    sv = np.array(shap_vals)
    print(f"    SHAP raw array shape: {sv.shape}")

    # sv shape is (num_classes, 1, H, W, C) OR output is (1, H, W, C, num_classes)
    # Handle both cases
    if sv.ndim == 5 and sv.shape[0] == NUM_CLASSES:
        # (num_classes, 1, H, W, C) → pick true class
        sv = sv[true_class_idx, 0]          # (H, W, C)
    elif sv.ndim == 4 and sv.shape[-1] == NUM_CLASSES:
        # (H, W, C, num_classes) → pick true class
        sv = sv[..., true_class_idx]        # (H, W, C)
    elif sv.ndim == 5 and sv.shape[-1] == NUM_CLASSES:
        # (1, H, W, C, num_classes)
        sv = sv[0, ..., true_class_idx]     # (H, W, C)
    else:
        sv = sv.squeeze()

    print(f"    SHAP after indexing shape: {sv.shape}")

    # Average over channel dim to get (H, W)
    if sv.ndim == 3:
        shap_map = np.abs(sv).mean(axis=-1)
    elif sv.ndim == 2:
        shap_map = np.abs(sv)
    else:
        shap_map = np.abs(sv).reshape(IMG_HEIGHT, IMG_WIDTH)

    shap_map = (shap_map - shap_map.min()) / (shap_map.max() - shap_map.min() + 1e-8)
    return shap_map
# ── Fuse LIME and SHAP maps ───────────────────────────────────────────────────
def fuse_maps(lime_map, shap_map):
    # Normalize lime_map to [0,1]
    lime_norm = (lime_map - lime_map.min()) / (lime_map.max() - lime_map.min() + 1e-8)
    # Simple average fusion
    fused = (lime_norm + shap_map) / 2.0
    fused = (fused - fused.min()) / (fused.max() - fused.min() + 1e-8)
    return fused

# ── Compute divergence map between two importance maps ────────────────────────
def compute_divergence_map(map_c1, map_c2):
    # Regions where c1 and c2 differ most → perturb these
    divergence = np.abs(map_c1 - map_c2)
    divergence = (divergence - divergence.min()) / (divergence.max() - divergence.min() + 1e-8)
    # Threshold — keep top 30% most divergent pixels
    threshold  = np.percentile(divergence, 70)
    binary_map = (divergence > threshold).astype(np.float32)
    return divergence, binary_map

# ── Load background images for SHAP ──────────────────────────────────────────
print("Loading background images for SHAP...")
background_images = []
for digit in CHARSET:
    for i in range(5):      # 5 per digit = 50 total background
        img = load_sample(digit, i)
        background_images.append(img)
background_images = np.array(background_images, dtype=np.float32)
print(f"Background set: {background_images.shape}")

# ── Run attribution for each digit ────────────────────────────────────────────
print("\nRunning LIME + SHAP attribution for all digits...")
importance_maps = {}

fig_attr, axes_attr = plt.subplots(3, 10, figsize=(20, 7))

for idx, digit in enumerate(CHARSET):
    print(f"\nDigit {digit}:")
    img_array     = load_sample(digit, idx=0)
    true_class    = char2idx[digit]

    # LIME
    lime_map, lime_overlay = run_lime(img_array, true_class, digit)

    # SHAP
    shap_map = run_shap(img_array, true_class, digit, background_images)

    # Fuse
    fused_map = fuse_maps(lime_map, shap_map)
    importance_maps[digit] = fused_map

    # Save maps
    np.save(os.path.join(OUTPUT_DIR, f'importance_map_{digit}.npy'), fused_map)

    # Plot
    axes_attr[0][idx].imshow(img_array.astype(np.uint8))
    axes_attr[0][idx].set_title(f'{digit}', fontsize=10)
    axes_attr[0][idx].axis('off')

    axes_attr[1][idx].imshow(shap_map, cmap='hot')
    axes_attr[1][idx].set_title('SHAP', fontsize=8)
    axes_attr[1][idx].axis('off')

    axes_attr[2][idx].imshow(fused_map, cmap='hot')
    axes_attr[2][idx].set_title('Fused', fontsize=8)
    axes_attr[2][idx].axis('off')

plt.suptitle('LIME + SHAP Attribution Maps per Digit', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'attribution_maps.png'))
print(f"\nAttribution maps saved to results/attribution_maps.png")

# ── Compute divergence maps for confusion pairs ───────────────────────────────
print("\nComputing divergence maps for confusion pairs...")
divergence_maps = {}

fig_div, axes_div = plt.subplots(3, len(CONFUSION_PAIRS), figsize=(15, 7))

for col, (c1, c2) in enumerate(CONFUSION_PAIRS):
    map_c1 = importance_maps[c1]
    map_c2 = importance_maps[c2]

    divergence, binary_map = compute_divergence_map(map_c1, map_c2)
    divergence_maps[f"{c1}→{c2}"] = binary_map

    # Save
    np.save(os.path.join(OUTPUT_DIR, f'divergence_{c1}_to_{c2}.npy'), binary_map)

    print(f"  {c1}→{c2}: {binary_map.sum():.0f} pixels in divergence region")

    # Plot
    img_c1 = load_sample(c1, 0).astype(np.uint8)
    axes_div[0][col].imshow(img_c1)
    axes_div[0][col].set_title(f'{c1}→{c2}', fontsize=10)
    axes_div[0][col].axis('off')

    axes_div[1][col].imshow(divergence, cmap='RdYlGn_r')
    axes_div[1][col].set_title('Divergence', fontsize=8)
    axes_div[1][col].axis('off')

    axes_div[2][col].imshow(binary_map, cmap='gray')
    axes_div[2][col].set_title('Attack Mask', fontsize=8)
    axes_div[2][col].axis('off')

plt.suptitle('Divergence Maps for Confusion Pairs', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'divergence_maps.png'))
print(f"Divergence maps saved to results/divergence_maps.png")

print("\nAll attribution maps saved to attribution/")
print("Ready for PGD perturbation step.")