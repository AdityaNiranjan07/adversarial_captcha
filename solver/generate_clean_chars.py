import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2

# ── Config ────────────────────────────────────────────────────────────────────
OUTPUT_DIR   = r'C:\Users\KIIT\Desktop\adversarial-captcha\data\printed'
IMG_WIDTH    = 48
IMG_HEIGHT   = 64
CHARSET      = [c for c in 'ABCDEFGHIJKLMNOPQRSTUVWXY']  # A-Y, 25 chars
FONT_COLOR   = (65, 103, 141)                              # Baidu RGB from paper
SAMPLES_PER_CLASS = 200                                    # 200 per character = 5000 total

FONT_PATHS = [
    r'C:\Windows\Fonts\arial.ttf',
    r'C:\Windows\Fonts\arialbd.ttf',
    r'C:\Windows\Fonts\ANTQUAB.TTF',
    r'C:\Windows\Fonts\ALGER.TTF',
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
for ch in CHARSET:
    os.makedirs(os.path.join(OUTPUT_DIR, ch), exist_ok=True)

# ── Generate ──────────────────────────────────────────────────────────────────
print(f"Generating {SAMPLES_PER_CLASS} clean samples per character...")
print(f"Total: {SAMPLES_PER_CLASS * len(CHARSET)} images")
print()

total = 0
for ch in CHARSET:
    for i in range(SAMPLES_PER_CLASS):
        # White background
        img  = Image.new('RGB', (IMG_WIDTH, IMG_HEIGHT), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)

        # Random font and size — slight variation for robustness
        font_path = random.choice(FONT_PATHS)
        font_size = random.randint(32, 42)
        try:
            font = ImageFont.truetype(font_path, font_size)
        except:
            font = ImageFont.load_default()

        # Slight random position offset — center with small jitter
        x_offset = random.randint(4, 10)
        y_offset = random.randint(4, 12)

        # Slight rotation — small, not as extreme as full captcha
        char_img  = Image.new('RGBA', (IMG_WIDTH, IMG_HEIGHT), (255, 255, 255, 0))
        char_draw = ImageDraw.Draw(char_img)
        char_draw.text((x_offset, y_offset), ch, font=font, fill=FONT_COLOR + (255,))

        # Small rotation only [-10, 10] — keep readable
        angle    = random.randint(-10, 10)
        char_img = char_img.rotate(angle, expand=False)

        img.paste(char_img, (0, 0), char_img)

        # Save
        save_path = os.path.join(OUTPUT_DIR, ch, f"{ch}_{i:04d}.png")
        img.save(save_path)
        total += 1

    print(f"  {ch}: {SAMPLES_PER_CLASS} images done")

print(f"\nDone! Total images generated: {total}")
print(f"Saved to: {OUTPUT_DIR}")

# ── Verify — show sample ──────────────────────────────────────────────────────
import matplotlib.pyplot as plt

fig, axes = plt.subplots(5, 5, figsize=(10, 10))
for i, ch in enumerate(CHARSET):
    sample_path = os.path.join(OUTPUT_DIR, ch, f"{ch}_0000.png")
    img = Image.open(sample_path)
    axes[i//5][i%5].imshow(img)
    axes[i//5][i%5].set_title(ch)
    axes[i//5][i%5].axis('off')
plt.suptitle('Clean Character Samples (A-Y)')
plt.tight_layout()
plt.savefig(r'C:\Users\KIIT\Desktop\adversarial-captcha\results\clean_chars_sample.png')
print("Sample grid saved to results/clean_chars_sample.png")