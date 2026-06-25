import os
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
import json
import random

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR        = r'C:\Users\KIIT\Desktop\adversarial-captcha\data\digits'
MODEL_PATH      = r'C:\Users\KIIT\Desktop\adversarial-captcha\solver\lenet5_digit_solver.keras'
ATTRIBUTION_DIR = r'C:\Users\KIIT\Desktop\adversarial-captcha\attribution'
RESULTS_DIR     = r'C:\Users\KIIT\Desktop\adversarial-captcha\results'
IMG_WIDTH       = 48
IMG_HEIGHT      = 64
CHARSET         = list('0123456789')
NUM_CLASSES     = len(CHARSET)
char2idx        = {c: i for i, c in enumerate(CHARSET)}
idx2char        = {i: c for i, c in enumerate(CHARSET)}

CONFUSION_PAIRS = [('1','7'), ('0','8'), ('6','9'), ('3','8'), ('4','9')]
SAMPLES         = 50

os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading solver model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.\n")

# ── Helpers ───────────────────────────────────────────────────────────────────
def load_samples(digit, n=SAMPLES):
    images = []
    ch_dir = os.path.join(DATA_DIR, digit)
    files  = sorted([f for f in os.listdir(ch_dir) if f.endswith('.png')])[:n]
    for fname in files:
        img = Image.open(os.path.join(ch_dir, fname)).convert('RGB')
        img = img.resize((IMG_WIDTH, IMG_HEIGHT))
        images.append(np.array(img, dtype=np.float32))
    return images

def load_mask(c1, c2, threshold_pct=70):
    map_c1 = np.load(os.path.join(ATTRIBUTION_DIR, f'importance_map_{c1}.npy'))
    map_c2 = np.load(os.path.join(ATTRIBUTION_DIR, f'importance_map_{c2}.npy'))
    divergence = np.abs(map_c1 - map_c2)
    divergence = (divergence - divergence.min()) / (divergence.max() - divergence.min() + 1e-8)
    threshold  = np.percentile(divergence, threshold_pct)
    return (divergence > threshold).astype(np.float32)

def inject_noise(img_array, mask):
    result = img_array.copy()
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return result

    # Gaussian noise
    noise = np.random.normal(0, 40, (len(ys), 3))
    for i, (y, x) in enumerate(zip(ys, xs)):
        result[y, x] = np.clip(result[y, x] + noise[i], 0, 255)

    # Dots
    num_dots = max(5, len(ys) // 8)
    dot_indices = random.sample(range(len(ys)), min(num_dots, len(ys)))
    for idx in dot_indices:
        y, x = ys[idx], xs[idx]
        for dy in range(2):
            for dx in range(2):
                ny, nx = y+dy, x+dx
                if 0 <= ny < IMG_HEIGHT and 0 <= nx < IMG_WIDTH and mask[ny, nx] > 0:
                    result[ny, nx] = [random.randint(30, 80)] * 3

    # Strokes
    num_strokes = max(2, len(ys) // 20)
    stroke_indices = random.sample(range(len(ys)), min(num_strokes, len(ys)))
    for idx in stroke_indices:
        y, x   = ys[idx], xs[idx]
        length = random.randint(3, 6)
        direction = random.choice(['h', 'v'])
        for k in range(length):
            ny = y + (k if direction == 'v' else 0)
            nx = x + (k if direction == 'h' else 0)
            if 0 <= ny < IMG_HEIGHT and 0 <= nx < IMG_WIDTH and mask[ny, nx] > 0:
                result[ny, nx] = [random.randint(30, 100)] * 3

    return result

def inject_random_noise(img_array, mask, epsilon=40):
    """Baseline: random noise anywhere on the image, not mask-guided"""
    result   = img_array.copy()
    noise    = np.random.normal(0, epsilon, img_array.shape)
    result   = np.clip(result + noise, 0, 255)
    return result

def predict_batch(images_list):
    """Predict on list of (H,W,3) float32 arrays"""
    batch = np.array(images_list, dtype=np.float32) / 255.0
    preds = model.predict(batch, verbose=0)
    return np.argmax(preds, axis=1)

# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 1: Targeted noise vs random noise vs clean
# ══════════════════════════════════════════════════════════════════════════════
print("="*65)
print("EXPERIMENT 1: Targeted Noise vs Random Noise vs Clean")
print("="*65)

results = {}

for c1, c2 in CONFUSION_PAIRS:
    pair_key   = f"{c1}→{c2}"
    true_idx   = char2idx[c1]
    target_idx = char2idx[c2]

    # Sparse pairs need lower threshold
    thr = 50 if pair_key in ['3→8', '4→9'] else 70

    images = load_samples(c1)
    mask   = load_mask(c1, c2, thr)

    # Clean predictions
    clean_preds = predict_batch(images)
    clean_acc   = np.mean(clean_preds == true_idx) * 100

    # Targeted noise
    noisy_targeted = [inject_noise(img, mask) for img in images]
    tgt_preds      = predict_batch(noisy_targeted)
    tgt_acc        = np.mean(tgt_preds == true_idx)   * 100
    tgt_confused   = np.mean(tgt_preds == target_idx) * 100

    # Random noise baseline (same intensity, no mask)
    noisy_random = [inject_random_noise(img, mask) for img in images]
    rnd_preds    = predict_batch(noisy_random)
    rnd_acc      = np.mean(rnd_preds == true_idx)   * 100
    rnd_confused = np.mean(rnd_preds == target_idx) * 100

    results[pair_key] = {
        'clean_acc':        round(clean_acc,    2),
        'targeted_acc':     round(tgt_acc,      2),
        'targeted_gap':     round(clean_acc - tgt_acc, 2),
        'targeted_confused':round(tgt_confused, 2),
        'random_acc':       round(rnd_acc,      2),
        'random_gap':       round(clean_acc - rnd_acc, 2),
        'random_confused':  round(rnd_confused, 2),
        'advantage':        round((clean_acc - tgt_acc) - (clean_acc - rnd_acc), 2)
    }

    print(f"\n{pair_key}:")
    print(f"  Clean accuracy:               {clean_acc:.1f}%")
    print(f"  Targeted noise solver acc:    {tgt_acc:.1f}%  "
          f"(confused as {c2}: {tgt_confused:.1f}%)")
    print(f"  Random noise solver acc:      {rnd_acc:.1f}%  "
          f"(confused as {c2}: {rnd_confused:.1f}%)")
    print(f"  Targeted gap:                 {clean_acc - tgt_acc:.1f}%")
    print(f"  Random gap:                   {clean_acc - rnd_acc:.1f}%")
    print(f"  Targeted advantage over random: {results[pair_key]['advantage']:.1f}%")

# ── Final summary table ───────────────────────────────────────────────────────
print("\n" + "="*75)
print("FINAL SUMMARY")
print("="*75)
print(f"{'Pair':<8} {'Clean':>7} {'Tgt Acc':>9} {'Tgt Gap':>9} "
      f"{'Rnd Acc':>9} {'Rnd Gap':>9} {'Advantage':>11}")
print("-"*75)
for pair, r in results.items():
    print(f"{pair:<8} {r['clean_acc']:>6.1f}% "
          f"{r['targeted_acc']:>8.1f}% "
          f"{r['targeted_gap']:>8.1f}% "
          f"{r['random_acc']:>8.1f}% "
          f"{r['random_gap']:>8.1f}% "
          f"{r['advantage']:>10.1f}%")
print("="*75)

# ── Plot ──────────────────────────────────────────────────────────────────────
pairs     = list(results.keys())
clean     = [results[p]['clean_acc']    for p in pairs]
tgt       = [results[p]['targeted_acc'] for p in pairs]
rnd       = [results[p]['random_acc']   for p in pairs]
x         = np.arange(len(pairs))
w         = 0.25

plt.figure(figsize=(13, 6))
plt.bar(x - w, clean, w, label='Clean Accuracy',        color='green',  alpha=0.8)
plt.bar(x,     tgt,   w, label='After Targeted Noise',  color='red',    alpha=0.8)
plt.bar(x + w, rnd,   w, label='After Random Noise',    color='orange', alpha=0.8)
plt.xticks(x, pairs, fontsize=12)
plt.ylabel('Solver Accuracy %')
plt.title('Targeted Noise Injection vs Random Noise Baseline\n'
          '(Solver accuracy after attack — lower is better)')
plt.legend()
plt.ylim(0, 115)
plt.axhline(y=50, color='gray', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'eval_noise_results.png'))
plt.close()

# ── Save JSON ─────────────────────────────────────────────────────────────────
with open(os.path.join(RESULTS_DIR, 'noise_evaluation.json'), 'w') as f:
    json.dump(results, f, indent=2)

print("\nPlot saved: results/eval_noise_results.png")
print("Results saved: results/noise_evaluation.json")