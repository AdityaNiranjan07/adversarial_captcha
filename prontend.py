import streamlit as st
from PIL import Image
import os
import random

CAPTCHA_DIR = r"C:\Users\KIIT\Desktop\adversarial-captcha\captcha_output"

st.set_page_config(page_title="Targeted CAPTCHA Demo")

st.title("Targeted Adversarial CAPTCHA")

target_files = sorted([
    f for f in os.listdir(CAPTCHA_DIR)
    if f.startswith("tgt_") and f.endswith(".png")
])

if not target_files:
    st.error("No targeted CAPTCHA images found!")
    st.stop()

if "current" not in st.session_state:
    st.session_state.current = random.randint(0, len(target_files)-1)

file = target_files[st.session_state.current]

img = Image.open(os.path.join(CAPTCHA_DIR, file))

actual_label = file.split("_")[-1].replace(".png", "")

st.image(img, width=400)

user_input = st.text_input(
    "Enter CAPTCHA",
    max_chars=4
)

col1, col2 = st.columns(2)

with col1:
    if st.button("Verify"):
        if user_input.strip() == actual_label:
            st.success("✅ Correct")
        else:
            st.error("❌ Incorrect")

with col2:
    if st.button("Next CAPTCHA"):
        st.session_state.current = random.randint(
            0,
            len(target_files)-1
        )
        st.rerun()
