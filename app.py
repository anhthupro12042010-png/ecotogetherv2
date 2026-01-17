import streamlit as st
import numpy as np
from PIL import Image
import hashlib
from database import create_table, get_user, update_user
from tensorflow import lite as tflite

# ================== PAGE CONFIG ==================
st.set_page_config(
    page_title="EcoTogether",
    page_icon="♻️",
    layout="centered"
)

# ================== INIT ==================
create_table()

# ================== CSS ==================
st.markdown("""
<style>
.card {
    background:white;
    padding:1.2rem;
    border-radius:18px;
    box-shadow:0 10px 25px rgba(0,0,0,0.08);
    margin-bottom:1.2rem;
}
</style>
""", unsafe_allow_html=True)

# ================== TITLE ==================
st.title("♻️ EcoTogether")
st.caption("Cùng nhau phân loại rác – tích điểm – đổi quà 🌱")
st.divider()

# ================== LOGIN ==================
st.subheader("👤 Đăng nhập")
username = st.text_input("Tên người dùng")

if not username:
    st.stop()

st.success(f"Xin chào **{username}** 👋")

# ================== LOAD AI ==================
@st.cache_resource
def load_ai():
    interpreter = tflite.Interpreter(model_path="model.tflite")
    interpreter.allocate_tensors()
    return interpreter

@st.cache_resource
def load_labels():
    with open("labels.txt", "r", encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]

interpreter = load_ai()
labels = load_labels()

def predict_trash(img):
    img = img.resize((224, 224))
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    interpreter.set_tensor(input_details[0]["index"], arr)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]["index"])[0]
    idx = np.argmax(output)

    return labels[idx], float(output[idx] * 100)

# ================== IMAGE ==================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📷 Ảnh thùng rác")

image = st.file_uploader("Chụp ảnh bằng camera", type=["jpg", "jpeg", "png"])
points_image = 0

def has_exif(img):
    try:
        return img._getexif() is not None
    except:
        return False

if image:
    img = Image.open(image)
    st.image(img, width=400)

    if not has_exif(img):
        st.error("❌ Ảnh không phải ảnh camera")
    else:
        label, conf = predict_trash(img)
        st.success(f"♻️ {label} – {conf:.2f}%")

        if conf >= 60:
            points_image = 1
            st.success("✅ Ảnh hợp lệ")
        else:
            st.warning("⚠️ AI chưa đủ tin cậy")

st.markdown('</div>', unsafe_allow_html=True)

# ================== VIDEO (NO OPENCV) ==================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("🎥 Video bỏ rác")

video = st.file_uploader("Quay video bỏ rác (≥3s)", type=["mp4", "mov"])
points_video = 0

def file_hash(file):
    return hashlib.md5(file.getvalue()).hexdigest()

if "used_videos" not in st.session_state:
    st.session_state.used_videos = set()

if video:
    st.video(video)

    size_mb = len(video.getvalue()) / (1024 * 1024)
    h = file_hash(video)

    if h in st.session_state.used_videos:
        st.error("❌ Video đã được sử dụng")
    elif size_mb < 0.5:
        st.error("❌ Video quá ngắn")
    else:
        st.success("🎥 Video hợp lệ (xác nhận hành vi)")
        points_video = 5
        st.session_state.used_videos.add(h)

st.markdown('</div>', unsafe_allow_html=True)

# ================== POINTS ==================
points = 0
if points_image:
    points += 1
if points_video:
    points += 5
if points_image and points_video:
    points = 7

# ================== CONFIRM ==================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("⭐ Xác nhận")

if st.button("✅ Cộng điểm"):
    if points == 0:
        st.warning("Chưa đủ điều kiện")
    else:
        total = update_user(username, points)
        st.success(f"+{points} điểm | Tổng: {total}")

st.markdown('</div>', unsafe_allow_html=True)

# ================== TOTAL ==================
total = get_user(username)
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("🎯 Tổng điểm của bạn") 
st.metric("⭐ Điểm", total) 
st.subheader("🎁 Đổi quà") 
if total >= 500:
 st.success("🎉 Bạn đủ điều kiện đổi quà 100K")
else: st.info(f"Còn thiếu {500 - total} điểm") 
st.markdown('</div>', unsafe_allow_html=True)

