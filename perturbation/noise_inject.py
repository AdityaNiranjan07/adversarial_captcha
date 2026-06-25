import os
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import random

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR        = r'C:\Users\KIIT\Desktop\adversarial-captcha\data\digits'
ATTRIBUTION_DIR = r'C:\Users\KIIT\Desktop\adversarial-captcha\attribution'
OUTPUT_DIR      = r'C:\Users\KIIT\Desktop\adversarial-captcha\perturbation\noise_injected'
RESULTS_DIR     = r'C:\Users\KIIT\Desktop\adversarial-captcha\results'
IMG_WIDTH       = 48
IMG_HEIGHT      = 64
CHARSET         = list('0123456789')
char2idx        = {c: i for i, c in enumerate(CHARSET)}

CONFUSION_PAIRS = [('1','7'), ('0','8'), ('6','9'), ('3','8'), ('4','9')]
SAMPLES         = 50

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Load image ────────────────────────────────────────────────────────────────
def load_samples(digit, n=SAMPLES):
    images = []
    ch_dir = os.path.join(DATA_DIR, digit)
    files  = sorted([f for f in os.listdir(ch_dir) if f.endswith('.png')])[:n]
    for fname in files:
        img = Image.open(os.path.join(ch_dir, fname)).convert('RGB')
        img = img.resize((IMG_WIDTH, IMG_HEIGHT))
        images.append(np.array(img, dtype=np.float32))
    return images

# ── Load divergence mask ──────────────────────────────────────────────────────
def load_mask(c1, c2):
    map_c1 = np.load(os.path.join(ATTRIBUTION_DIR, f'importance_map_{c1}.npy'))
    map_c2 = np.load(os.path.join(ATTRIBUTION_DIR, f'importance_map_{c2}.npy'))
    divergence = np.abs(map_c1 - map_c2)
    divergence = (divergence - divergence.min()) / (divergence.max() - divergence.min() + 1e-8)
    threshold  = np.percentile(divergence, 70)
    binary     = (divergence > threshold).astype(np.float32)  # (H, W)
    return binary

# ── Noise injection ONLY inside mask ─────────────────────────────────────────
def inject_noise(img_array, mask):
    """
    img_array : (H, W, 3) float32 0-255
    mask      : (H, W)    binary  1=attack region
    """
    result = img_array.copy()
    
    # Get all pixel positions inside the mask
    ys, xs = np.where(mask > 0)
    
    if len(ys) == 0:
        return result
    
    # ── Type 1: Gaussian noise on mask pixels ─────────────────────────────────
    noise = np.random.normal(0, 15, (len(ys), 3))   # std=40 on 0-255 scale
    for i, (y, x) in enumerate(zip(ys, xs)):
        result[y, x] = np.clip(result[y, x] + noise[i], 0, 255)
    
    # ── Type 2: Random dots inside mask ───────────────────────────────────────
    num_dots = max(5, len(ys) // 8)   # ~12% of mask pixels get dots
    dot_indices = random.sample(range(len(ys)), min(num_dots, len(ys)))
    for idx in dot_indices:
        y, x = ys[idx], xs[idx]
        # Small dot (2x2) — dark colored
        for dy in range(2):
            for dx in range(2):
                ny, nx = y+dy, x+dx
                if 0 <= ny < IMG_HEIGHT and 0 <= nx < IMG_WIDTH and mask[ny, nx] > 0:
                    result[ny, nx] = [random.randint(150, 200)] * 3   
    
    # ── Type 3: Small strokes inside mask ─────────────────────────────────────
    num_strokes = max(2, len(ys) // 20)
    stroke_indices = random.sample(range(len(ys)), min(num_strokes, len(ys)))
    for idx in stroke_indices:
        y, x   = ys[idx], xs[idx]
        length = random.randint(3, 6)
        # Horizontal or vertical stroke
        direction = random.choice(['h', 'v'])
        for k in range(length):
            ny = y + (k if direction == 'v' else 0)
            nx = x + (k if direction == 'h' else 0)
            if 0 <= ny < IMG_HEIGHT and 0 <= nx < IMG_WIDTH and mask[ny, nx] > 0:
                result[ny, nx] = [random.randint(150, 200)] * 3
    
    return result

# ── Assemble 4-digit CAPTCHA ──────────────────────────────────────────────────
def make_captcha(digit_images, add_overlay=True):
    """
    digit_images: list of 4 (H, W, 3) float32 arrays
    Returns: full CAPTCHA as PIL Image
    """
    captcha_arr = np.ones((IMG_HEIGHT, IMG_WIDTH * 4, 3), dtype=np.float32) * 255
    for i, img in enumerate(digit_images):
        captcha_arr[:, i*IMG_WIDTH:(i+1)*IMG_WIDTH, :] = img
    
    captcha = Image.fromarray(captcha_arr.astype(np.uint8))
    
    if add_overlay:
        draw = ImageDraw.Draw(captcha)
        W, H = captcha.size
        
        # Random crossing lines
        for _ in range(4):
            x1, y1 = random.randint(0, W), random.randint(0, H)
            x2, y2 = random.randint(0, W), random.randint(0, H)
            draw.line([(x1,y1),(x2,y2)], fill=(100,100,180), width=1)
        
        # Background noise dots
        for _ in range(80):
            x = random.randint(0, W-1)
            y = random.randint(0, H-1)
            draw.point((x, y), fill=(random.randint(100,200),)*3)
    
    return captcha

# ── Main ──────────────────────────────────────────────────────────────────────
print("Running targeted noise injection on confusion pairs...")
print()

for c1, c2 in CONFUSION_PAIRS:
    pair_key = f"{c1}→{c2}"
    print(f"Processing {pair_key}...")
    
    images = load_samples(c1, n=SAMPLES)
    mask   = load_mask(c1, c2)
    
    print(f"  Mask pixels: {int(mask.sum())}")
    
    pair_dir = os.path.join(OUTPUT_DIR, f"{c1}_to_{c2}")
    os.makedirs(pair_dir, exist_ok=True)
    
    # Generate noisy digits
    noisy_images = []
    for i, img in enumerate(images):
        noisy = inject_noise(img, mask)
        noisy_images.append(noisy)
        # Save individual noisy digit
        Image.fromarray(noisy.astype(np.uint8)).save(
            os.path.join(pair_dir, f"noisy_{c1}_{i:04d}.png"))
    
    # ── Build sample CAPTCHAs ─────────────────────────────────────────────────
    captcha_dir = os.path.join(pair_dir, 'captchas')
    os.makedirs(captcha_dir, exist_ok=True)
    
    for i in range(0, min(SAMPLES, len(noisy_images))-3, 4):
        four_digits = noisy_images[i:i+4]
        captcha     = make_captcha(four_digits, add_overlay=True)
        captcha.save(os.path.join(captcha_dir, f"captcha_{i//4:04d}.png"))
    
    # ── Visual comparison: original vs noisy vs mask ──────────────────────────
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    
    for i in range(5):
        # Original
        axes[0][i].imshow(images[i].astype(np.uint8))
        axes[0][i].set_title(f'Original {c1}', fontsize=9)
        axes[0][i].axis('off')
        
        # Noisy
        axes[1][i].imshow(noisy_images[i].astype(np.uint8))
        axes[1][i].set_title(f'Noisy {c1}', fontsize=9)
        axes[1][i].axis('off')
        
        # Difference (amplified)
        diff = np.abs(noisy_images[i] - images[i]).mean(axis=-1)
        axes[2][i].imshow(diff, cmap='hot')
        axes[2][i].set_title('Noise region', fontsize=9)
        axes[2][i].axis('off')
    
    plt.suptitle(f'Targeted Noise Injection: {pair_key}\n'
                 f'Noise injected only in divergence region ({int(mask.sum())} pixels)',
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'noise_{c1}_to_{c2}.png'))
    plt.close()
    print(f"  Saved comparison → results/noise_{c1}_to_{c2}.png")
    print(f"  Saved CAPTCHAs  → perturbation/noise_injected/{c1}_to_{c2}/captchas/")
    print()

print("Done. Now run the solver on these CAPTCHAs to measure accuracy drop.")