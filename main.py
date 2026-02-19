# Juda ham sodda Streamlit + 2 ta YOLO model (2 ta sahifa)

import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile

st.set_page_config(page_title="YOLO Web App", layout="centered")

st.title("YOLO Web App")

# Sidebar orqali sahifa tanlash
page = st.sidebar.radio("Sahifani tanlang", ["Detect Model", "Segmentation Model"])

# Ikkala modelni yuklaymiz
model_detect = YOLO("train12/weights/best.pt")
model_segment = YOLO("nexia_seg_train/weights/best.pt")

# Rasm yuklash
uploaded_file = st.file_uploader("Rasm yuklang", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Original rasm")

    if st.button("Predict"):
        # Rasmni vaqtinchalik saqlaymiz
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(uploaded_file.getbuffer())
            temp_path = tmp.name

        # Qaysi sahifa tanlanganiga qarab model ishlatamiz
        if page == "Detect Model":
            results = model_detect.predict(source=temp_path, line_width=3)
        else:
            results = model_segment.predict(source=temp_path)

        annotated_image = results[0].plot()

        st.image(annotated_image, caption="Natija")