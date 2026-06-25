import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import json

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR    = r'C:\Users\KIIT\Desktop\adversarial-captcha\data\printed'
MODEL_DIR   = r'C:\Users\KIIT\Desktop\adversarial-captcha\solver'
RESULTS_DIR = r'C:\Users\KIIT\Desktop\adversarial-captcha\results'
IMG_WIDTH   = 48
IMG_HEIGHT  = 64
CHANNELS    = 3
EPOCHS      = 30
BATCH_SIZE  = 32
CHARSET     = list('ABCDEFGHIJKLMNOPQRSTUVWXY')
NUM_CLASSES = len(CHARSET)
char2idx    = {c: i for i, c in enumerate(CHARSET)}
idx2char    = {i: c for i, c in enumerate(CHARSET)}

os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading character images...")
images, labels = [], []

for ch in CHARSET:
    ch_dir = os.path.join(DATA_DIR, ch)
    for fname in os.listdir(ch_dir):
        if fname.endswith('.png'):
            img = Image.open(os.path.join(ch_dir, fname)).convert('RGB')
            img = img.resize((IMG_WIDTH, IMG_HEIGHT))
            arr = np.array(img, dtype=np.float32) / 255.0
            images.append(arr)
            labels.append(char2idx[ch])

images = np.array(images)
labels = np.array(labels)
print(f"Loaded {len(images)} images | shape: {images.shape}")

# ── Train/test split ──────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42, stratify=labels)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

y_train_cat = tf.keras.utils.to_categorical(y_train, NUM_CLASSES)
y_test_cat  = tf.keras.utils.to_categorical(y_test,  NUM_CLASSES)

# ── LeNet-5 (extended for multi-class, paper Section 4.3.1) ──────────────────
def build_lenet5():
    model = models.Sequential(name='LeNet5_Solver')

    # Conv block 1
    model.add(layers.Conv2D(32, (3,3), activation='relu', padding='same',
                            input_shape=(IMG_HEIGHT, IMG_WIDTH, CHANNELS)))
    model.add(layers.MaxPooling2D((2,2)))

    # Conv block 2
    model.add(layers.Conv2D(64, (3,3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2,2)))

    # Conv block 3
    model.add(layers.Conv2D(128, (3,3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2,2)))

    # Conv block 4
    model.add(layers.Conv2D(128, (3,3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2,2)))

    # Conv block 5
    model.add(layers.Conv2D(64, (3,3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2,2)))

    # Fully connected
    model.add(layers.Flatten())
    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dense(NUM_CLASSES, activation='softmax'))

    return model

model = build_lenet5()
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ── Train ─────────────────────────────────────────────────────────────────────
print(f"\nTraining LeNet-5 solver...")
print(f"Classes: {NUM_CLASSES} | Epochs: {EPOCHS} | Batch: {BATCH_SIZE}")

history = model.fit(
    X_train, y_train_cat,
    validation_data=(X_test, y_test_cat),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1
)

# ── Evaluate ──────────────────────────────────────────────────────────────────
loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\nTest Accuracy: {acc*100:.2f}%")
print(f"Test Loss:     {loss:.4f}")

# ── Confusion matrix ──────────────────────────────────────────────────────────
y_pred     = np.argmax(model.predict(X_test, verbose=0), axis=1)
conf_matrix = tf.math.confusion_matrix(y_test, y_pred).numpy()

# Find top confusion pairs automatically
confusion_pairs = []
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        if i != j and conf_matrix[i][j] > 0:
            confusion_pairs.append((CHARSET[i], CHARSET[j], int(conf_matrix[i][j])))

confusion_pairs.sort(key=lambda x: x[2], reverse=True)
print(f"\nTop confusion pairs (c1 misclassified as c2):")
for c1, c2, count in confusion_pairs[:10]:
    print(f"  {c1} → {c2}: {count} times")

# ── Save model ────────────────────────────────────────────────────────────────
model.save(os.path.join(MODEL_DIR, 'lenet5_solver.keras'))
print(f"\nModel saved to solver/lenet5_solver.keras")

# ── Save confusion pairs ──────────────────────────────────────────────────────
with open(os.path.join(MODEL_DIR, 'confusion_pairs.json'), 'w') as f:
    json.dump(confusion_pairs[:10], f, indent=2)
print(f"Confusion pairs saved to solver/confusion_pairs.json")

# ── Plot training history ─────────────────────────────────────────────────────
plt.figure(figsize=(12, 4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'],     label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.xlabel('Epoch'); plt.ylabel('Accuracy')
plt.title('LeNet-5 Solver Accuracy'); plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'],     label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.title('LeNet-5 Solver Loss'); plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'solver_training.png'))
print("Training plot saved to results/solver_training.png")