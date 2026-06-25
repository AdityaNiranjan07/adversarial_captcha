import os
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import json
import random

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR        = r'C:\Users\KIIT\Desktop\adversarial-captcha\data\digits'
MODEL_PATH      = r'C:\Users\KIIT\Desktop\adversarial-captcha\solver\lenet5_digit_solver.keras'
ATTRIBUTION_DIR = r'C:\Users\KIIT\Desktop\adversarial-captcha\attribution'
CAPTCHA_DIR     = r'C:\Users\KIIT\Desktop\adversarial-captcha\perturbation\captchas'
RESULTS_DIR     = r'C:\Users\KIIT\Desktop\adversarial-captcha\results'
IMG_WIDTH       = 48
IMG_HEIGHT      = 64
CHARSET         = list('0123456789')
NUM_CLASSES     = len(CHARSET)
char2idx        = {c: i for i, c in enumerate(CHARSET)}
idx2char        = {i: c for i, c in enumerate(CHARSET)}

CONFUSION_PAIRS = [('1','7'), ('0','8'), ('6','9'), ('3','8'), ('4','9')]
NUM_CAPTCHAS    = 100
CAPTCHA_LENGTH  = 4

os.makedirs(CAPTCHA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading solver model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.\n")

# ── Helpers ───────────────────────────────────────────────────────────────────
def load_samples(digit, n=200):
    images = []
    ch_dir = os.path.join(DATA_DIR, digit)
    files  = sorted([f for f in os.listdir(ch_dir) if f.endswith('.png')])[:n]
    for fname in files:
        img = Image.open(os.path.join(ch_dir, fname)).convert('RGB')
        img = img.resize((IMG_WIDTH, IMG_HEIGHT))
        images.append(np.array(img, dtype=np.float32))
    return images

def load_mask(c1, c2):
    map_c1 = np.load(os.path.join(ATTRIBUTION_DIR, f'importance_map_{c1}.npy'))
    map_c2 = np.load(os.path.join(ATTRIBUTION_DIR, f'importance_map_{c2}.npy'))
    div    = np.abs(map_c1 - map_c2)
    div    = (div - div.min()) / (div.max() - div.min() + 1e-8)
    thr    = np.percentile(div, 50 if f"{c1}→{c2}" in ['3→8','4→9'] else 70)
    return (div > thr).astype(np.float32)

def inject_noise(img_array, mask):
    result = img_array.copy()
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return result

    noise = np.random.normal(0, 15, (len(ys), 3))
    for i, (y, x) in enumerate(zip(ys, xs)):
        result[y, x] = np.clip(result[y, x] + noise[i], 0, 255)

    num_dots = max(5, len(ys) // 8)
    dot_idx  = random.sample(range(len(ys)), min(num_dots, len(ys)))
    for idx in dot_idx:
        y, x = ys[idx], xs[idx]
        for dy in range(2):
            for dx in range(2):
                ny, nx = y+dy, x+dx
                if 0 <= ny < IMG_HEIGHT and 0 <= nx < IMG_WIDTH and mask[ny,nx] > 0:
                    result[ny, nx] = [random.randint(150, 200)] * 3

    num_strokes = max(2, len(ys) // 20)
    stroke_idx  = random.sample(range(len(ys)), min(num_strokes, len(ys)))
    for idx in stroke_idx:
        y, x      = ys[idx], xs[idx]
        length    = random.randint(3, 6)
        direction = random.choice(['h', 'v'])
        for k in range(length):
            ny = y + (k if direction == 'v' else 0)
            nx = x + (k if direction == 'h' else 0)
            if 0 <= ny < IMG_HEIGHT and 0 <= nx < IMG_WIDTH and mask[ny,nx] > 0:
                result[ny, nx] = [random.randint(150, 200)] * 3

    return result

def make_captcha(digit_images, label):
    arr = np.ones((IMG_HEIGHT, IMG_WIDTH * CAPTCHA_LENGTH, 3), dtype=np.float32) * 255
    for i, img in enumerate(digit_images):
        arr[:, i*IMG_WIDTH:(i+1)*IMG_WIDTH, :] = img

    captcha = Image.fromarray(arr.astype(np.uint8))
    draw    = ImageDraw.Draw(captcha)
    W, H    = captcha.size

    for _ in range(4):
        x1, y1 = random.randint(0, W), random.randint(0, H)
        x2, y2 = random.randint(0, W), random.randint(0, H)
        draw.line([(x1,y1),(x2,y2)], fill=(100,100,180), width=1)

    for _ in range(80):
        x = random.randint(0, W-1)
        y = random.randint(0, H-1)
        draw.point((x,y), fill=(random.randint(100,200),)*3)

    return captcha, label

def solver_predict_captcha(captcha_img):
    arr  = np.array(captcha_img, dtype=np.float32) / 255.0
    pred = []
    for i in range(CAPTCHA_LENGTH):
        char_arr = arr[:, i*IMG_WIDTH:(i+1)*IMG_WIDTH, :]
        char_arr = np.expand_dims(char_arr, 0)
        p        = np.argmax(model.predict(char_arr, verbose=0))
        pred.append(idx2char[p])
    return ''.join(pred)

# ── Load all digits ───────────────────────────────────────────────────────────
print("Loading all digit images...")
all_digit_images_clean = {d: load_samples(d) for d in CHARSET}
print("Done.\n")

# ── Generate + evaluate CAPTCHAs ──────────────────────────────────────────────
print("Generating adversarial CAPTCHAs and testing solver...")
print()

computer_results = {}

for c1, c2 in CONFUSION_PAIRS:
    pair_key = f"{c1}→{c2}"
    mask     = load_mask(c1, c2)

    all_digit_images = {d: list(imgs) for d, imgs in all_digit_images_clean.items()}
    all_digit_images[c1] = [inject_noise(img, mask) for img in all_digit_images_clean[c1]]

    pair_dir = os.path.join(CAPTCHA_DIR, f"{c1}_to_{c2}")
    os.makedirs(pair_dir, exist_ok=True)

    correct_chars = 0
    correct_full  = 0
    total_chars   = 0
    total_full    = 0

    for i in range(NUM_CAPTCHAS):
        # Mixed label with at least one c1
        label_list = [random.choice(CHARSET) for _ in range(CAPTCHA_LENGTH)]
        label_list[random.randint(0, CAPTCHA_LENGTH-1)] = c1
        label = ''.join(label_list)

        four    = [random.choice(all_digit_images[d]) for d in label]
        captcha, _ = make_captcha(four, label)
        captcha.save(os.path.join(pair_dir, f"captcha_{i:04d}.png"))

        pred = solver_predict_captcha(captcha)
        for p, l in zip(pred, label):
            if p == l:
                correct_chars += 1
            total_chars += 1
        if pred == label:
            correct_full += 1
        total_full += 1

    char_acc = correct_chars / total_chars * 100
    full_acc = correct_full  / total_full  * 100

    computer_results[pair_key] = {
        'char_acc': round(char_acc, 2),
        'full_acc': round(full_acc, 2)
    }
    print(f"  {pair_key}: char acc = {char_acc:.1f}% | full CAPTCHA acc = {full_acc:.1f}%")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("COMPUTER ACCURACY ON ADVERSARIAL CAPTCHAs")
print("="*55)
print(f"{'Pair':<8} {'Char Acc':>10} {'Full CAPTCHA Acc':>18}")
print("-"*55)
for pair, r in computer_results.items():
    print(f"{pair:<8} {r['char_acc']:>9.1f}% {r['full_acc']:>17.1f}%")
print("="*55)

# ── Plot ──────────────────────────────────────────────────────────────────────
pairs     = list(computer_results.keys())
char_accs = [computer_results[p]['char_acc'] for p in pairs]
full_accs = [computer_results[p]['full_acc'] for p in pairs]
x         = np.arange(len(pairs))
w         = 0.3

plt.figure(figsize=(12, 6))
plt.bar(x - w/2, char_accs, w, label='Character Accuracy', color='red',    alpha=0.8)
plt.bar(x + w/2, full_accs, w, label='Full CAPTCHA Accuracy', color='darkred', alpha=0.8)
plt.xticks(x, pairs, fontsize=12)
plt.ylabel('Solver Accuracy %')
plt.title('Computer Solver Accuracy on Adversarial CAPTCHAs\n'
          '(Targeted noise injected at LIME/SHAP divergence regions)')
plt.legend()
plt.ylim(0, 110)
plt.axhline(y=50, color='gray', linestyle='--', alpha=0.4, label='50% baseline')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'computer_accuracy.png'))
plt.close()
print("\nPlot saved: results/computer_accuracy.png")

with open(os.path.join(RESULTS_DIR, 'computer_results.json'), 'w') as f:
    json.dump(computer_results, f, indent=2)
print("Results saved: results/computer_results.json")