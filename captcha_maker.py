import os
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import shap
import lime.lime_image
import json
import random

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR    = r'C:\Users\KIIT\Desktop\adversarial-captcha\data\digits'
MODEL_PATH  = r'C:\Users\KIIT\Desktop\adversarial-captcha\solver\lenet5_digit_solver.keras'
OUTPUT_DIR  = r'C:\Users\KIIT\Desktop\adversarial-captcha\captcha_output'
RESULTS_DIR = r'C:\Users\KIIT\Desktop\adversarial-captcha\results'
IMG_WIDTH   = 48
IMG_HEIGHT  = 64
CHANNELS    = 3
CHARSET     = list('0123456789')
NUM_CLASSES = len(CHARSET)
char2idx    = {c: i for i, c in enumerate(CHARSET)}
idx2char    = {i: c for i, c in enumerate(CHARSET)}

NUM_CAPTCHAS   = 100
CAPTCHA_LENGTH = 4

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading solver model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.\n")

# ── Load samples ──────────────────────────────────────────────────────────────
def load_sample(digit, idx=0):
    path = os.path.join(DATA_DIR, digit, f"{digit}_{idx:04d}.png")
    img  = Image.open(path).convert('RGB')
    img  = img.resize((IMG_WIDTH, IMG_HEIGHT))
    return np.array(img, dtype=np.float32)

def load_all_samples(digit, n=200):
    images = []
    ch_dir = os.path.join(DATA_DIR, digit)
    files  = sorted([f for f in os.listdir(ch_dir) if f.endswith('.png')])[:n]
    for fname in files:
        img = Image.open(os.path.join(ch_dir, fname)).convert('RGB')
        img = img.resize((IMG_WIDTH, IMG_HEIGHT))
        images.append(np.array(img, dtype=np.float32))
    return images

def predict_fn(images):
    images = np.array(images, dtype=np.float32)
    if images.max() > 1.0:
        images = images / 255.0
    return model.predict(images, verbose=0)

# ── STEP 1: LIME + SHAP attribution per digit ─────────────────────────────────
print("="*55)
print("STEP 1: Computing LIME + SHAP attribution maps")
print("="*55)

print("Loading background images for SHAP...")
background = []
for d in CHARSET:
    for i in range(5):
        img = load_sample(d, i)
        background.append(img / 255.0)
background = np.array(background, dtype=np.float32)

importance_maps = {}

for digit in CHARSET:
    print(f"\nDigit {digit}:")
    img_array  = load_sample(digit, 0)
    true_class = char2idx[digit]

    print(f"  LIME...")
    explainer   = lime.lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        img_array.astype(np.double),
        predict_fn,
        top_labels=NUM_CLASSES,
        hide_color=0,
        num_samples=300
    )
    _, lime_mask = explanation.get_image_and_mask(
        true_class, positive_only=True, num_features=10, hide_rest=False)
    lime_map = lime_mask.astype(np.float32)
    lime_map = (lime_map - lime_map.min()) / (lime_map.max() - lime_map.min() + 1e-8)

    print(f"  SHAP...")
    shap_explainer = shap.DeepExplainer(model, background[:20])
    img_input      = np.expand_dims(img_array / 255.0, axis=0)
    shap_vals      = shap_explainer.shap_values(img_input)

    sv = np.array(shap_vals)
    sv = np.squeeze(sv)
    if sv.ndim == 4 and sv.shape[-1] == NUM_CLASSES:
        sv = sv[..., true_class]
    elif sv.ndim == 5:
        sv = sv[true_class, 0]

    if sv.ndim == 3:
        shap_map = np.abs(sv).mean(axis=-1)
    else:
        shap_map = np.abs(sv)

    if shap_map.shape != (IMG_HEIGHT, IMG_WIDTH):
        shap_map = shap_map.reshape(IMG_HEIGHT, IMG_WIDTH)

    shap_map = (shap_map - shap_map.min()) / (shap_map.max() - shap_map.min() + 1e-8)

    fused = (lime_map + shap_map) / 2.0
    fused = (fused - fused.min()) / (fused.max() - fused.min() + 1e-8)

    threshold = np.percentile(fused, 70)
    mask      = (fused > threshold).astype(np.float32)

    importance_maps[digit] = {'fused': fused, 'mask': mask}
    print(f"  Attack mask: {int(mask.sum())} pixels")

print("\nAttribution done for all digits.")

# ── Save attribution visualization ────────────────────────────────────────────
fig, axes = plt.subplots(3, 10, figsize=(20, 7))
for i, digit in enumerate(CHARSET):
    sample = load_sample(digit, 0).astype(np.uint8)
    fused  = importance_maps[digit]['fused']
    mask   = importance_maps[digit]['mask']

    axes[0][i].imshow(sample)
    axes[0][i].set_title(digit, fontsize=10)
    axes[0][i].axis('off')

    axes[1][i].imshow(fused, cmap='hot')
    axes[1][i].set_title('SHAP+LIME', fontsize=8)
    axes[1][i].axis('off')

    axes[2][i].imshow(mask, cmap='Reds')
    axes[2][i].set_title('Attack Region', fontsize=8)
    axes[2][i].axis('off')

plt.suptitle('LIME + SHAP Attribution Maps — Critical Pixels per Digit', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'attribution_all_digits.png'))
plt.close()
print("Attribution saved to results/attribution_all_digits.png")

# ── STEP 2: Distortion functions ──────────────────────────────────────────────
print("\n" + "="*55)
print("STEP 2: Preparing distortion functions")
print("="*55)

def apply_targeted_distortions(img_array, mask):
    """
    Same number and length of strokes as random —
    but placed precisely at LIME+SHAP critical region centroid.
    """
    result = img_array.copy()
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return result

    cy = int(np.mean(ys))
    cx = int(np.mean(xs))

    # Same params as random — only placement differs
    num_strokes = random.randint(3, 4)
    for _ in range(num_strokes):
        sy        = cy + random.randint(-4, 4)
        sx        = cx + random.randint(-4, 4)
        length    = random.randint(8, 14)
        direction = random.choice(['h', 'v', 'd1', 'd2'])
        color     = random.randint(40, 90)

        for k in range(length):
            if direction == 'h':
                ny, nx = sy, sx + k
            elif direction == 'v':
                ny, nx = sy + k, sx
            elif direction == 'd1':
                ny, nx = sy + k, sx + k
            else:
                ny, nx = sy + k, sx - k

            if 0 <= ny < IMG_HEIGHT and 0 <= nx < IMG_WIDTH:
                result[ny, nx] = [color] * 3

    return result

def apply_random_distortions(img_array):
    """
    Same number and length of strokes as targeted —
    but placed at completely random positions.
    """
    result      = img_array.copy()
    num_strokes = random.randint(3, 4)

    for _ in range(num_strokes):
        sy        = random.randint(0, IMG_HEIGHT - 1)
        sx        = random.randint(0, IMG_WIDTH  - 1)
        length    = random.randint(8, 14)
        direction = random.choice(['h', 'v', 'd1', 'd2'])
        color     = random.randint(40, 90)

        for k in range(length):
            if direction == 'h':
                ny, nx = sy, sx + k
            elif direction == 'v':
                ny, nx = sy + k, sx
            elif direction == 'd1':
                ny, nx = sy + k, sx + k
            else:
                ny, nx = sy + k, sx - k

            if 0 <= ny < IMG_HEIGHT and 0 <= nx < IMG_WIDTH:
                result[ny, nx] = [color] * 3

    return result

# ── STEP 3: Generate all digit variants ───────────────────────────────────────
print("\n" + "="*55)
print("STEP 3: Generating digit variants")
print("="*55)

print("Loading digit images...")
all_images = {d: load_all_samples(d) for d in CHARSET}

print("Applying targeted distortions...")
distorted_targeted = {}
for digit in CHARSET:
    mask = importance_maps[digit]['mask']
    distorted_targeted[digit] = [
        apply_targeted_distortions(img, mask)
        for img in all_images[digit]
    ]
    print(f"  {digit}: targeted done")

print("Applying random distortions...")
distorted_random = {}
for digit in CHARSET:
    distorted_random[digit] = [
        apply_random_distortions(img)
        for img in all_images[digit]
    ]
    print(f"  {digit}: random done")

# ── CAPTCHA assembly ──────────────────────────────────────────────────────────
def make_captcha(digit_images, add_overlay=True):
    arr = np.ones((IMG_HEIGHT, IMG_WIDTH * CAPTCHA_LENGTH, 3),
                  dtype=np.float32) * 255
    for i, img in enumerate(digit_images):
        arr[:, i*IMG_WIDTH:(i+1)*IMG_WIDTH, :] = img

    captcha = Image.fromarray(arr.astype(np.uint8))
    draw    = ImageDraw.Draw(captcha)
    W, H    = captcha.size

    if add_overlay:
        # Light overlay — 2 lines only
        for _ in range(2):
            x1, y1 = random.randint(0, W), random.randint(0, H)
            x2, y2 = random.randint(0, W), random.randint(0, H)
            color  = (random.randint(100, 180),
                      random.randint(100, 180),
                      random.randint(100, 180))
            draw.line([(x1,y1),(x2,y2)], fill=color, width=1)

        # Light noise dots — 30 only
        for _ in range(30):
            x = random.randint(0, W-1)
            y = random.randint(0, H-1)
            draw.point((x,y), fill=(random.randint(150, 210),)*3)

    return captcha

def solver_predict(captcha_img):
    arr  = np.array(captcha_img, dtype=np.float32) / 255.0
    pred = []
    for i in range(CAPTCHA_LENGTH):
        char_arr = arr[:, i*IMG_WIDTH:(i+1)*IMG_WIDTH, :]
        char_arr = np.expand_dims(char_arr, 0)
        p        = np.argmax(model.predict(char_arr, verbose=0))
        pred.append(idx2char[p])
    return ''.join(pred)

# ── STEP 4: Generate and evaluate all three types ─────────────────────────────
print("\n" + "="*55)
print("STEP 4: Evaluating all three CAPTCHA types")
print("="*55)

cln_char, cln_full = 0, 0
rnd_char, rnd_full = 0, 0
tgt_char, tgt_full = 0, 0
total_chars        = 0
total_full         = 0
sample_captchas    = []

for i in range(NUM_CAPTCHAS):
    label = ''.join(random.choices(CHARSET, k=CAPTCHA_LENGTH))

    # 1. Clean — no strokes, no overlay
    cln_digits  = [random.choice(all_images[d])         for d in label]
    cln_captcha = make_captcha(cln_digits, add_overlay=False)

    # 2. Random strokes + light overlay
    rnd_digits  = [random.choice(distorted_random[d])   for d in label]
    rnd_captcha = make_captcha(rnd_digits, add_overlay=True)

    # 3. Targeted strokes + light overlay
    tgt_digits  = [random.choice(distorted_targeted[d]) for d in label]
    tgt_captcha = make_captcha(tgt_digits, add_overlay=True)

    cln_pred = solver_predict(cln_captcha)
    rnd_pred = solver_predict(rnd_captcha)
    tgt_pred = solver_predict(tgt_captcha)

    for p, l in zip(cln_pred, label):
        if p == l: cln_char += 1
        total_chars += 1
    if cln_pred == label: cln_full += 1

    for p, l in zip(rnd_pred, label):
        if p == l: rnd_char += 1
    if rnd_pred == label: rnd_full += 1

    for p, l in zip(tgt_pred, label):
        if p == l: tgt_char += 1
    if tgt_pred == label: tgt_full += 1

    total_full += 1

    if i < 5:
        cln_captcha.save(os.path.join(OUTPUT_DIR, f'cln_{i:04d}_{label}.png'))
        rnd_captcha.save(os.path.join(OUTPUT_DIR, f'rnd_{i:04d}_{label}.png'))
        tgt_captcha.save(os.path.join(OUTPUT_DIR, f'tgt_{i:04d}_{label}.png'))
        sample_captchas.append((cln_captcha, rnd_captcha, tgt_captcha, label))

cln_char_acc = cln_char / total_chars * 100
cln_full_acc = cln_full / total_full  * 100
rnd_char_acc = rnd_char / total_chars * 100
rnd_full_acc = rnd_full / total_full  * 100
tgt_char_acc = tgt_char / total_chars * 100
tgt_full_acc = tgt_full / total_full  * 100

# ── STEP 5: Results ───────────────────────────────────────────────────────────
print("\n" + "="*65)
print("FINAL RESULTS — THREE-WAY COMPARISON")
print("="*65)
print(f"{'CAPTCHA Type':<35} {'Char Acc':>10} {'Full CAPTCHA':>14}")
print("-"*65)
print(f"{'1. Clean (baseline)':35} {cln_char_acc:>9.1f}% {cln_full_acc:>13.1f}%")
print(f"{'2. Random strokes + overlay':35} {rnd_char_acc:>9.1f}% {rnd_full_acc:>13.1f}%")
print(f"{'3. Targeted strokes + overlay':35} {tgt_char_acc:>9.1f}% {tgt_full_acc:>13.1f}%")
print("-"*65)
print(f"{'Drop: Random vs Clean':35} "
      f"{cln_char_acc-rnd_char_acc:>9.1f}% {cln_full_acc-rnd_full_acc:>13.1f}%")
print(f"{'Drop: Targeted vs Clean':35} "
      f"{cln_char_acc-tgt_char_acc:>9.1f}% {cln_full_acc-tgt_full_acc:>13.1f}%")
print(f"{'Targeted advantage over Random':35} "
      f"{rnd_char_acc-tgt_char_acc:>9.1f}% {rnd_full_acc-tgt_full_acc:>13.1f}%")
print("="*65)

# ── Three-way visualization ───────────────────────────────────────────────────
fig, axes = plt.subplots(3, 5, figsize=(18, 7))

for i, (cln, rnd, tgt, label) in enumerate(sample_captchas):
    for row, (img, rl) in enumerate([
        (cln, 'Clean'),
        (rnd, 'Random'),
        (tgt, 'Targeted')
    ]):
        axes[row][i].imshow(np.array(img))
        axes[row][i].set_title(f'{rl}: {label}', fontsize=8)
        axes[row][i].axis('off')

plt.suptitle('Three-Way Comparison: Clean vs Random vs Targeted Strokes\n'
             '(Same stroke count/length — only placement differs)',
             fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'three_way_comparison.png'))
plt.close()
print("Three-way comparison saved to results/three_way_comparison.png")

# ── Bar chart ─────────────────────────────────────────────────────────────────
labels_bar = ['Character Accuracy', 'Full CAPTCHA Accuracy']
x = np.arange(len(labels_bar))
w = 0.25

plt.figure(figsize=(10, 6))
plt.bar(x - w, [cln_char_acc, cln_full_acc], w,
        label='Clean',            color='green',  alpha=0.8)
plt.bar(x,     [rnd_char_acc, rnd_full_acc], w,
        label='Random Strokes',   color='orange', alpha=0.8)
plt.bar(x + w, [tgt_char_acc, tgt_full_acc], w,
        label='Targeted Strokes', color='red',    alpha=0.8)

plt.xticks(x, labels_bar, fontsize=12)
plt.ylabel('Solver Accuracy %')
plt.title('Solver Accuracy: Clean vs Random vs Targeted Strokes\n'
          'Same stroke count/length — only placement differs')
plt.legend()
plt.ylim(0, 115)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'three_way_chart.png'))
plt.close()
print("Chart saved to results/three_way_chart.png")

# ── Save JSON ─────────────────────────────────────────────────────────────────
results = {
    'clean':    {'char_acc': round(cln_char_acc,2), 'full_acc': round(cln_full_acc,2)},
    'random':   {'char_acc': round(rnd_char_acc,2), 'full_acc': round(rnd_full_acc,2)},
    'targeted': {'char_acc': round(tgt_char_acc,2), 'full_acc': round(tgt_full_acc,2)},
    'drops': {
        'random_vs_clean':    {'char': round(cln_char_acc-rnd_char_acc,2),
                               'full': round(cln_full_acc-rnd_full_acc,2)},
        'targeted_vs_clean':  {'char': round(cln_char_acc-tgt_char_acc,2),
                               'full': round(cln_full_acc-tgt_full_acc,2)},
        'targeted_advantage': {'char': round(rnd_char_acc-tgt_char_acc,2),
                               'full': round(rnd_full_acc-tgt_full_acc,2)}
    }
}
with open(os.path.join(RESULTS_DIR, 'three_way_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print("Results saved to results/three_way_results.json")