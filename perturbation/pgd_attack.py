import os
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
import json

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR        = r'C:\Users\KIIT\Desktop\adversarial-captcha\data\digits'
MODEL_PATH      = r'C:\Users\KIIT\Desktop\adversarial-captcha\solver\lenet5_digit_solver.keras'
ATTRIBUTION_DIR = r'C:\Users\KIIT\Desktop\adversarial-captcha\attribution'
OUTPUT_DIR      = r'C:\Users\KIIT\Desktop\adversarial-captcha\perturbation\adversarial_examples'
RESULTS_DIR     = r'C:\Users\KIIT\Desktop\adversarial-captcha\results'
IMG_WIDTH       = 48
IMG_HEIGHT      = 64
CHANNELS        = 3
CHARSET         = list('0123456789')
NUM_CLASSES     = len(CHARSET)
char2idx        = {c: i for i, c in enumerate(CHARSET)}

# PGD base parameters
ALPHA           = 0.01
T               = 40
SAMPLES         = 50

# Confusion pairs
CONFUSION_PAIRS = [('1','7'), ('0','8'), ('6','9'), ('3','8'), ('4','9')]

# ── Adaptive parameters per pair ──────────────────────────────────────────────
# Based on divergence pixel count from attribution step:
# Dense pairs (>200px): keep original settings
# Sparse pairs (<200px): lower threshold + higher epsilon
PAIR_PARAMS = {
    '1→7': {'epsilon': 0.1,  'threshold_pct': 70},   # 922px — dense
    '0→8': {'epsilon': 0.1,  'threshold_pct': 70},   # 606px — dense
    '6→9': {'epsilon': 0.1,  'threshold_pct': 70},   # 809px — dense
    '3→8': {'epsilon': 0.2,  'threshold_pct': 50},   # 99px  — sparse
    '4→9': {'epsilon': 0.2,  'threshold_pct': 50},   # 43px  — sparse
}

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading solver model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

# ── Load images ───────────────────────────────────────────────────────────────
def load_samples(digit, n=SAMPLES):
    images = []
    ch_dir = os.path.join(DATA_DIR, digit)
    files  = [f for f in os.listdir(ch_dir) if f.endswith('.png')][:n]
    for fname in files:
        img = Image.open(os.path.join(ch_dir, fname)).convert('RGB')
        img = img.resize((IMG_WIDTH, IMG_HEIGHT))
        arr = np.array(img, dtype=np.float32) / 255.0
        images.append(arr)
    return np.array(images)

# ── Load and re-threshold divergence mask ─────────────────────────────────────
def load_mask(c1, c2, threshold_pct):
    # Load raw divergence map (continuous values)
    raw_path = os.path.join(ATTRIBUTION_DIR, f'divergence_{c1}_to_{c2}.npy')
    raw_map  = np.load(raw_path)          # (H, W) — raw binary from attribution

    # Load importance maps to recompute raw divergence
    map_c1_path = os.path.join(ATTRIBUTION_DIR, f'importance_map_{c1}.npy')
    map_c2_path = os.path.join(ATTRIBUTION_DIR, f'importance_map_{c2}.npy')
    map_c1 = np.load(map_c1_path)
    map_c2 = np.load(map_c2_path)

    # Recompute divergence with adaptive threshold
    divergence  = np.abs(map_c1 - map_c2)
    divergence  = (divergence - divergence.min()) / (divergence.max() - divergence.min() + 1e-8)
    threshold   = np.percentile(divergence, threshold_pct)
    binary_mask = (divergence > threshold).astype(np.float32)

    pixel_count = binary_mask.sum()
    print(f"  Mask pixels with {threshold_pct}th percentile threshold: {pixel_count:.0f}")

    # Expand to (H, W, C)
    mask = np.stack([binary_mask]*CHANNELS, axis=-1)
    return mask

# ── PGD Attack ────────────────────────────────────────────────────────────────
def pgd_attack(images, true_label_idx, target_label_idx, mask, epsilon):
    images_tf = tf.constant(images, dtype=tf.float32)
    mask_tf   = tf.constant(mask,   dtype=tf.float32)
    target    = tf.one_hot([target_label_idx] * len(images), NUM_CLASSES)

    X_adv = tf.Variable(images_tf)

    for step in range(T):
        with tf.GradientTape() as tape:
            tape.watch(X_adv)
            preds = model(X_adv, training=False)
            loss  = tf.keras.losses.categorical_crossentropy(target, preds)
            loss  = tf.reduce_mean(loss)

        grads       = tape.gradient(loss, X_adv)
        perturbation = ALPHA * tf.sign(grads)
        perturbation = perturbation * mask_tf      # mask to divergence regions

        X_adv.assign(X_adv - perturbation)
        X_adv.assign(tf.clip_by_value(X_adv, images_tf - epsilon, images_tf + epsilon))
        X_adv.assign(tf.clip_by_value(X_adv, 0.0, 1.0))

    return X_adv.numpy()

# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate_attack(original, adversarial, true_idx, target_idx):
    orig_preds = np.argmax(model.predict(original,    verbose=0), axis=1)
    adv_preds  = np.argmax(model.predict(adversarial, verbose=0), axis=1)

    orig_correct   = np.mean(orig_preds == true_idx)   * 100
    attack_success = np.mean(adv_preds  == target_idx) * 100
    solver_acc_adv = np.mean(adv_preds  == true_idx)   * 100

    return orig_correct, attack_success, solver_acc_adv

# ── Save visual comparison ────────────────────────────────────────────────────
def save_comparison(original, adversarial, c1, c2, n=5):
    fig, axes = plt.subplots(3, n, figsize=(15, 6))

    orig_preds = np.argmax(model.predict(original[:n],    verbose=0), axis=1)
    adv_preds  = np.argmax(model.predict(adversarial[:n], verbose=0), axis=1)

    for i in range(n):
        axes[0][i].imshow(original[i])
        axes[0][i].set_title(f'Original\nPred: {CHARSET[orig_preds[i]]}', fontsize=8)
        axes[0][i].axis('off')

        axes[1][i].imshow(np.clip(adversarial[i], 0, 1))
        axes[1][i].set_title(f'Adversarial\nPred: {CHARSET[adv_preds[i]]}', fontsize=8)
        axes[1][i].axis('off')

        diff = np.abs(adversarial[i] - original[i]) * 10
        axes[2][i].imshow(np.clip(diff, 0, 1))
        axes[2][i].set_title('Diff x10', fontsize=8)
        axes[2][i].axis('off')

    params = PAIR_PARAMS[f"{c1}→{c2}"]
    plt.suptitle(
        f'PGD Attack: {c1}→{c2} | epsilon={params["epsilon"]} | '
        f'threshold={params["threshold_pct"]}th pct | steps={T}',
        fontsize=11)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f'pgd_{c1}_to_{c2}.png')
    plt.savefig(path)
    plt.close()
    print(f"  Comparison saved to results/pgd_{c1}_to_{c2}.png")

# ── Main ──────────────────────────────────────────────────────────────────────
print(f"\nRunning adaptive PGD attack on confusion pairs...")
print(f"alpha={ALPHA} | steps={T} | samples={SAMPLES}")
print(f"Dense pairs: epsilon=0.1, threshold=70th pct")
print(f"Sparse pairs: epsilon=0.2, threshold=50th pct")
print()

results = {}

for c1, c2 in CONFUSION_PAIRS:
    pair_key = f"{c1}→{c2}"
    params   = PAIR_PARAMS[pair_key]
    epsilon  = params['epsilon']
    thr_pct  = params['threshold_pct']

    print(f"Attacking {pair_key} | epsilon={epsilon} | threshold={thr_pct}th pct...")

    true_idx   = char2idx[c1]
    target_idx = char2idx[c2]

    images = load_samples(c1, n=SAMPLES)
    mask   = load_mask(c1, c2, thr_pct)

    adversarial = pgd_attack(images, true_idx, target_idx, mask, epsilon)

    orig_acc, attack_success, solver_acc_adv = evaluate_attack(
        images, adversarial, true_idx, target_idx)

    results[pair_key] = {
        'epsilon':             epsilon,
        'threshold_pct':       thr_pct,
        'original_accuracy':   round(orig_acc, 2),
        'attack_success_rate': round(attack_success, 2),
        'solver_acc_on_adv':   round(solver_acc_adv, 2),
        'perceptibility_gap':  round(100 - solver_acc_adv, 2)
    }

    print(f"  Original accuracy:         {orig_acc:.1f}%")
    print(f"  Attack success rate:       {attack_success:.1f}%")
    print(f"  Solver acc on adversarial: {solver_acc_adv:.1f}%")
    print(f"  Perceptibility gap:        {100 - solver_acc_adv:.1f}%")

    pair_dir = os.path.join(OUTPUT_DIR, f"{c1}_to_{c2}")
    os.makedirs(pair_dir, exist_ok=True)
    for i, adv_img in enumerate(adversarial):
        adv_pil = Image.fromarray((np.clip(adv_img, 0, 1) * 255).astype(np.uint8))
        adv_pil.save(os.path.join(pair_dir, f"adv_{c1}_{i:04d}.png"))

    save_comparison(images, adversarial, c1, c2)
    print()

# ── Summary ───────────────────────────────────────────────────────────────────
print("=" * 65)
print("RESULTS SUMMARY (Adaptive PGD)")
print("=" * 65)
print(f"{'Pair':<8} {'Epsilon':>8} {'Thr%':>6} {'Orig':>8} {'Attack%':>9} {'SolverAdv':>11} {'Gap':>8}")
print("-" * 65)
for pair, r in results.items():
    print(f"{pair:<8} {r['epsilon']:>8} "
          f"{r['threshold_pct']:>6} "
          f"{r['original_accuracy']:>7.1f}% "
          f"{r['attack_success_rate']:>8.1f}% "
          f"{r['solver_acc_on_adv']:>10.1f}% "
          f"{r['perceptibility_gap']:>7.1f}%")
print("=" * 65)

with open(os.path.join(RESULTS_DIR, 'pgd_results_adaptive.json'), 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to results/pgd_results_adaptive.json")

# ── Summary plot ──────────────────────────────────────────────────────────────
pairs      = list(results.keys())
orig_accs  = [results[p]['original_accuracy']   for p in pairs]
atk_succ   = [results[p]['attack_success_rate'] for p in pairs]
solver_adv = [results[p]['solver_acc_on_adv']   for p in pairs]
gaps       = [results[p]['perceptibility_gap']  for p in pairs]

x = np.arange(len(pairs))
w = 0.2

plt.figure(figsize=(14, 6))
plt.bar(x - 1.5*w, orig_accs,  w, label='Original Solver Acc',      color='green',  alpha=0.8)
plt.bar(x - 0.5*w, atk_succ,   w, label='Attack Success Rate',       color='red',    alpha=0.8)
plt.bar(x + 0.5*w, solver_adv,  w, label='Solver Acc on Adversarial', color='orange', alpha=0.8)
plt.bar(x + 1.5*w, gaps,        w, label='Perceptibility Gap',        color='blue',   alpha=0.8)

plt.xticks(x, pairs, fontsize=12)
plt.ylabel('Accuracy %')
plt.title('Adaptive PGD Attack Results\n(Dense pairs: ε=0.1, Sparse pairs: ε=0.2)')
plt.legend()
plt.ylim(0, 115)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'pgd_summary_adaptive.png'))
print("Summary plot saved to results/pgd_summary_adaptive.png")