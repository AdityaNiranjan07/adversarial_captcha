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
RESULTS_DIR     = r'C:\Users\KIIT\Desktop\adversarial-captcha\results'
IMG_WIDTH       = 48
IMG_HEIGHT      = 64
CHANNELS        = 3
CHARSET         = list('0123456789')
NUM_CLASSES     = len(CHARSET)
char2idx        = {c: i for i, c in enumerate(CHARSET)}

CONFUSION_PAIRS = [('1','7'), ('0','8'), ('6','9'), ('3','8'), ('4','9')]

# Adaptive params from PGD step
PAIR_PARAMS = {
    '1→7': {'epsilon': 0.1, 'threshold_pct': 70},
    '0→8': {'epsilon': 0.1, 'threshold_pct': 70},
    '6→9': {'epsilon': 0.1, 'threshold_pct': 70},
    '3→8': {'epsilon': 0.2, 'threshold_pct': 50},
    '4→9': {'epsilon': 0.2, 'threshold_pct': 50},
}

SAMPLES  = 50
ALPHA    = 0.01
T        = 40

# Epsilon sweep values (for Figure analogous to paper Fig 14)
EPSILON_SWEEP = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]

os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

# ── Helpers ───────────────────────────────────────────────────────────────────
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

def load_mask(c1, c2, threshold_pct):
    map_c1 = np.load(os.path.join(ATTRIBUTION_DIR, f'importance_map_{c1}.npy'))
    map_c2 = np.load(os.path.join(ATTRIBUTION_DIR, f'importance_map_{c2}.npy'))
    divergence = np.abs(map_c1 - map_c2)
    divergence = (divergence - divergence.min()) / (divergence.max() - divergence.min() + 1e-8)
    threshold  = np.percentile(divergence, threshold_pct)
    binary     = (divergence > threshold).astype(np.float32)
    return np.stack([binary]*CHANNELS, axis=-1)

def pgd_attack(images, target_idx, mask, epsilon):
    images_tf = tf.constant(images, dtype=tf.float32)
    mask_tf   = tf.constant(mask,   dtype=tf.float32)
    target    = tf.one_hot([target_idx] * len(images), NUM_CLASSES)
    X_adv     = tf.Variable(images_tf)
    for _ in range(T):
        with tf.GradientTape() as tape:
            tape.watch(X_adv)
            loss = tf.reduce_mean(
                tf.keras.losses.categorical_crossentropy(
                    target, model(X_adv, training=False)))
        grads = tape.gradient(loss, X_adv)
        X_adv.assign(X_adv - ALPHA * tf.sign(grads) * mask_tf)
        X_adv.assign(tf.clip_by_value(X_adv, images_tf - epsilon, images_tf + epsilon))
        X_adv.assign(tf.clip_by_value(X_adv, 0.0, 1.0))
    return X_adv.numpy()

def random_noise_attack(images, mask, epsilon):
    """Baseline: random noise masked to same divergence regions"""
    noise = np.random.uniform(-epsilon, epsilon, images.shape).astype(np.float32)
    noise = noise * mask
    adv   = np.clip(images + noise, 0, 1)
    return adv

def get_solver_acc(images, true_idx):
    preds = np.argmax(model.predict(images, verbose=0), axis=1)
    return np.mean(preds == true_idx) * 100

# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 1: Main results table
# (Baseline vs PGD vs Random noise)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("EXPERIMENT 1: Main Results — PGD vs Random Noise Baseline")
print("="*70)

main_results = {}

for c1, c2 in CONFUSION_PAIRS:
    pair_key   = f"{c1}→{c2}"
    params     = PAIR_PARAMS[pair_key]
    epsilon    = params['epsilon']
    thr_pct    = params['threshold_pct']
    true_idx   = char2idx[c1]
    target_idx = char2idx[c2]

    images = load_samples(c1)
    mask   = load_mask(c1, c2, thr_pct)

    # Clean accuracy
    clean_acc = get_solver_acc(images, true_idx)

    # PGD adversarial
    adv_pgd   = pgd_attack(images, target_idx, mask, epsilon)
    pgd_acc   = get_solver_acc(adv_pgd, true_idx)
    pgd_gap   = clean_acc - pgd_acc

    # Random noise baseline
    adv_rand  = random_noise_attack(images, mask, epsilon)
    rand_acc  = get_solver_acc(adv_rand, true_idx)
    rand_gap  = clean_acc - rand_acc

    main_results[pair_key] = {
        'epsilon':      epsilon,
        'clean_acc':    round(clean_acc,  2),
        'pgd_acc':      round(pgd_acc,    2),
        'pgd_gap':      round(pgd_gap,    2),
        'random_acc':   round(rand_acc,   2),
        'random_gap':   round(rand_gap,   2),
    }

    print(f"\n{pair_key} (ε={epsilon}):")
    print(f"  Clean accuracy:          {clean_acc:.1f}%")
    print(f"  PGD solver acc:          {pgd_acc:.1f}%  (gap: {pgd_gap:.1f}%)")
    print(f"  Random noise solver acc: {rand_acc:.1f}%  (gap: {rand_gap:.1f}%)")
    print(f"  PGD vs Random advantage: {pgd_gap - rand_gap:.1f}%")

# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 2: Epsilon sweep
# (How does epsilon affect solver accuracy — analogous to paper Fig 14)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("EXPERIMENT 2: Epsilon Sweep")
print("="*70)

sweep_results = {f"{c1}→{c2}": [] for c1,c2 in CONFUSION_PAIRS}

for eps in EPSILON_SWEEP:
    print(f"\nepsilon = {eps}:")
    for c1, c2 in CONFUSION_PAIRS:
        pair_key   = f"{c1}→{c2}"
        thr_pct    = PAIR_PARAMS[pair_key]['threshold_pct']
        true_idx   = char2idx[c1]
        target_idx = char2idx[c2]

        images = load_samples(c1)
        mask   = load_mask(c1, c2, thr_pct)
        adv    = pgd_attack(images, target_idx, mask, eps)
        acc    = get_solver_acc(adv, true_idx)
        sweep_results[pair_key].append(acc)
        print(f"  {pair_key}: solver acc = {acc:.1f}%")

# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 3: Divergence region size vs attack success
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("EXPERIMENT 3: Divergence Region Size vs Attack Effectiveness")
print("="*70)

div_sizes = {
    '1→7': 922, '0→8': 606, '6→9': 809, '3→8': 99, '4→9': 43
}
pgd_gaps = {p: main_results[p]['pgd_gap'] for p in main_results}

print(f"\n{'Pair':<8} {'Div Pixels':>12} {'PGD Gap':>10}")
print("-"*35)
for pair in div_sizes:
    print(f"{pair:<8} {div_sizes[pair]:>12} {pgd_gaps[pair]:>9.1f}%")

# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════

# Plot 1: Main results comparison
pairs  = list(main_results.keys())
clean  = [main_results[p]['clean_acc']  for p in pairs]
pgd    = [main_results[p]['pgd_acc']    for p in pairs]
rand   = [main_results[p]['random_acc'] for p in pairs]
x      = np.arange(len(pairs))
w      = 0.25

plt.figure(figsize=(13, 6))
plt.bar(x - w, clean, w, label='Clean Accuracy',       color='green',  alpha=0.8)
plt.bar(x,     pgd,   w, label='After PGD Attack',     color='red',    alpha=0.8)
plt.bar(x + w, rand,  w, label='After Random Noise',   color='orange', alpha=0.8)
plt.xticks(x, pairs, fontsize=12)
plt.ylabel('Solver Accuracy %')
plt.title('Experiment 1: Attribution-Guided PGD vs Random Noise Baseline\n(Solver accuracy after attack — lower is better for attacker)')
plt.legend()
plt.ylim(0, 115)
plt.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='50% chance')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'eval_main_results.png'))
plt.close()
print("\nPlot saved: results/eval_main_results.png")

# Plot 2: Epsilon sweep
plt.figure(figsize=(12, 6))
colors = ['blue', 'red', 'green', 'orange', 'purple']
for i, (c1, c2) in enumerate(CONFUSION_PAIRS):
    pair_key = f"{c1}→{c2}"
    plt.plot(EPSILON_SWEEP,
             sweep_results[pair_key],
             marker='o',
             color=colors[i],
             label=pair_key)
plt.xlabel('Epsilon (perturbation budget)')
plt.ylabel('Solver Accuracy % (lower = stronger attack)')
plt.title('Experiment 2: Epsilon Sweep\n(Effect of perturbation budget on solver accuracy)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'eval_epsilon_sweep.png'))
plt.close()
print("Plot saved: results/eval_epsilon_sweep.png")

# Plot 3: Divergence size vs attack gap
plt.figure(figsize=(8, 6))
sizes = [div_sizes[p] for p in pairs]
gaps  = [pgd_gaps[p]  for p in pairs]
plt.scatter(sizes, gaps, color='red', s=100, zorder=5)
for i, pair in enumerate(pairs):
    plt.annotate(pair, (sizes[i], gaps[i]),
                 textcoords='offset points',
                 xytext=(8, 4), fontsize=11)
plt.xlabel('Divergence Region Size (pixels)')
plt.ylabel('Perceptibility Gap (%)')
plt.title('Experiment 3: Divergence Region Size vs Attack Effectiveness')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'eval_divergence_vs_gap.png'))
plt.close()
print("Plot saved: results/eval_divergence_vs_gap.png")

# ── Save all results ──────────────────────────────────────────────────────────
all_results = {
    'experiment_1_main': main_results,
    'experiment_2_epsilon_sweep': {
        p: {str(e): sweep_results[p][i]
            for i, e in enumerate(EPSILON_SWEEP)}
        for p in sweep_results
    },
    'experiment_3_divergence': {
        p: {'div_pixels': div_sizes[p], 'pgd_gap': pgd_gaps[p]}
        for p in pairs
    }
}

with open(os.path.join(RESULTS_DIR, 'full_evaluation.json'), 'w') as f:
    json.dump(all_results, f, indent=2)

# ── Final summary ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("FINAL EVALUATION SUMMARY")
print("="*70)
print(f"\n{'Pair':<8} {'Clean':>7} {'PGD Acc':>9} {'PGD Gap':>9} {'Rand Acc':>10} {'Rand Gap':>10} {'Advantage':>11}")
print("-"*70)
for pair in pairs:
    r = main_results[pair]
    adv = r['pgd_gap'] - r['random_gap']
    print(f"{pair:<8} {r['clean_acc']:>6.1f}% "
          f"{r['pgd_acc']:>8.1f}% "
          f"{r['pgd_gap']:>8.1f}% "
          f"{r['random_acc']:>9.1f}% "
          f"{r['random_gap']:>9.1f}% "
          f"{adv:>10.1f}%")
print("="*70)
print("\nAll results saved to results/full_evaluation.json")