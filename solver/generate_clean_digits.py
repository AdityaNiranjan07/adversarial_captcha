import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────────────
OUTPUT_DIR        = r'C:\Users\KIIT\Desktop\adversarial-captcha\data\digits'
IMG_WIDTH         = 48
IMG_HEIGHT        = 64
CHARSET           = list('0123456789')
FONT_COLOR        = (65, 103, 141)       # same Baidu RGB as before
SAMPLES_PER_CLASS = 500                  # 500 per digit = 5000 total

FONT_PATHS = [
    r'C:\Windows\Fonts\arial.ttf',
    r'C:\Windows\Fonts\arialbd.ttf',
    r'C:\Windows\Fonts\ANTQUAB.TTF',
    r'C:\Windows\Fonts\times.ttf',
    r'C:\Windows\Fonts\cour.ttf',
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
for ch in CHARSET:
    os.makedirs(os.path.join(OUTPUT_DIR, ch), exist_ok=True)

# ── Generate ──────────────────────────────────────────────────────────────────
print(f"Generating {SAMPLES_PER_CLASS} clean samples per digit...")
print(f"Total: {SAMPLES_PER_CLASS * len(CHARSET)} images")
print()

total = 0
for ch in CHARSET:
    for i in range(SAMPLES_PER_CLASS):
        img  = Image.new('RGB', (IMG_WIDTH, IMG_HEIGHT), color=(255, 255, 255))

        font_path = random.choice(FONT_PATHS)
        font_size = random.randint(32, 44)
        try:
            font = ImageFont.truetype(font_path, font_size)
        except:
            font = ImageFont.load_default()

        x_offset = random.randint(4, 12)
        y_offset = random.randint(4, 12)

        char_img  = Image.new('RGBA', (IMG_WIDTH, IMG_HEIGHT), (255, 255, 255, 0))
        char_draw = ImageDraw.Draw(char_img)
        char_draw.text((x_offset, y_offset), ch, font=font, fill=FONT_COLOR + (255,))

        # Small rotation [-10, 10]
        angle    = random.randint(-10, 10)
        char_img = char_img.rotate(angle, expand=False)

        img.paste(char_img, (0, 0), char_img)

        save_path = os.path.join(OUTPUT_DIR, ch, f"{ch}_{i:04d}.png")
        img.save(save_path)
        total += 1

    print(f"  {ch}: {SAMPLES_PER_CLASS} images done")

print(f"\nDone! Total: {total} images")
print(f"Saved to: {OUTPUT_DIR}")

# ── Verify sample grid ────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 5, figsize=(12, 6))
for i, ch in enumerate(CHARSET):
    sample_path = os.path.join(OUTPUT_DIR, ch, f"{ch}_0000.png")
    img = Image.open(sample_path)
    axes[i//5][i%5].imshow(img)
    axes[i//5][i%5].set_title(f'Digit: {ch}', fontsize=12)
    axes[i//5][i%5].axis('off')
plt.suptitle('Clean Digit Samples (0-9)', fontsize=14)
plt.tight_layout()
plt.savefig(r'C:\Users\KIIT\Desktop\adversarial-captcha\results\clean_digits_sample.png')
print("Sample grid saved to results/clean_digits_sample.png")