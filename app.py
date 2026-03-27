"""Flask MNIST 3모델 비교 서버 (RandomForest / SVM / CNN)."""

import os
import base64
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
from PIL import Image, ImageDraw, ImageFont
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# =========================================
# CNN 모델 정의
# =========================================
class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Dropout(0.25), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.fc(self.conv(x))


# =========================================
# 3개 모델 로드
# =========================================
BASE_DIR = os.path.dirname(__file__)
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081

models = {}

# 1) RandomForest
rf_path = os.path.join(BASE_DIR, "mnist_rf_model.joblib")
if os.path.exists(rf_path):
    models["RandomForest"] = {"model": joblib.load(rf_path), "type": "sklearn", "accuracy": "96.81%"}

# 2) SVM
svm_path = os.path.join(BASE_DIR, "mnist_model.joblib")
if os.path.exists(svm_path):
    models["SVM"] = {"model": joblib.load(svm_path), "type": "sklearn", "accuracy": "98.26%"}

# 3) CNN
cnn_path = os.path.join(BASE_DIR, "mnist_cnn_model.pth")
if os.path.exists(cnn_path):
    cnn = MNISTNet()
    cnn.load_state_dict(torch.load(cnn_path, map_location="cpu", weights_only=True))
    cnn.eval()
    models["CNN"] = {"model": cnn, "type": "cnn", "accuracy": "99.29%"}

print(f"로드된 모델: {list(models.keys())}")

# =========================================
# 폰트 목록
# =========================================
FONTS = {
    "Arial": "/System/Library/Fonts/Supplemental/Arial.ttf",
    "Arial Bold": "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "Helvetica": "/System/Library/Fonts/Helvetica.ttc",
    "Courier New": "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "Georgia": "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "Apple SD Gothic Neo": "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "Times New Roman": "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "Menlo": "/System/Library/Fonts/Menlo.ttc",
}
FONTS = {k: v for k, v in FONTS.items() if os.path.exists(v)}


# =========================================
# 공통 함수
# =========================================
def preprocess_to_mnist(gray_img: np.ndarray):
    """그레이스케일 → 28x28 중앙 정렬."""
    coords = cv2.findNonZero(gray_img)
    if coords is None:
        return None
    x, y, w, h = cv2.boundingRect(coords)
    cropped = gray_img[y:y+h, x:x+w]
    side = max(w, h)
    padded = np.zeros((side, side), dtype=np.uint8)
    ox, oy = (side - w) // 2, (side - h) // 2
    padded[oy:oy+h, ox:ox+w] = cropped
    inner = cv2.resize(padded, (20, 20), interpolation=cv2.INTER_AREA)
    result = np.zeros((28, 28), dtype=np.uint8)
    result[4:24, 4:24] = inner
    return result


def predict_single(model_info: dict, img28: np.ndarray) -> dict:
    """단일 모델로 예측."""
    if model_info["type"] == "sklearn":
        flat = (img28.astype("float32") / 255.0).reshape(1, 784)
        m = model_info["model"]
        pred = int(m.predict(flat)[0])
        probs = m.predict_proba(flat)[0]
        return {
            "prediction": pred,
            "confidence": round(float(probs[pred]) * 100, 2),
            "probabilities": [round(float(p) * 100, 2) for p in probs],
        }
    else:  # CNN
        normalized = img28.astype("float32") / 255.0
        normalized = (normalized - MNIST_MEAN) / MNIST_STD
        tensor = torch.FloatTensor(normalized).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            output = model_info["model"](tensor)
            probs = F.softmax(output, dim=1).squeeze().numpy()
        pred = int(probs.argmax())
        return {
            "prediction": pred,
            "confidence": round(float(probs[pred]) * 100, 2),
            "probabilities": [round(float(p) * 100, 2) for p in probs],
        }


def predict_all(img28: np.ndarray) -> dict:
    """3개 모델 전부로 예측."""
    results = {}
    for name, info in models.items():
        r = predict_single(info, img28)
        r["accuracy"] = info["accuracy"]
        results[name] = r
    return results


def render_digit(digit: int, font_path: str) -> np.ndarray:
    """폰트 → 28x28."""
    img = Image.new("L", (140, 140), color=0)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(font_path, 120)
    except Exception:
        font = ImageFont.load_default()
    text = str(digit)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (140 - tw) // 2 - bbox[0]
    y = (140 - th) // 2 - bbox[1]
    draw.text((x, y), text, fill=255, font=font)
    arr = np.array(img, dtype=np.uint8)
    result = preprocess_to_mnist(arr)
    return result if result is not None else np.zeros((28, 28), dtype=np.uint8)


def img_to_base64(img28: np.ndarray) -> str:
    _, buffer = cv2.imencode(".png", img28)
    return base64.b64encode(buffer).decode("utf-8")


# =========================================
# 라우트
# =========================================
@app.route("/")
def index():
    model_names = list(models.keys())
    model_accs = {k: v["accuracy"] for k, v in models.items()}
    return render_template("index.html", fonts=list(FONTS.keys()),
                           models=model_names, model_accs=model_accs)


@app.route("/predict", methods=["POST"])
def predict():
    """캔버스 이미지 → 3모델 비교 예측."""
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "이미지 데이터가 없습니다."}), 400

    img_data = data["image"].split(",")[1]
    img_bytes = base64.b64decode(img_data)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_UNCHANGED)

    if img is None:
        return jsonify({"error": "이미지 디코딩 실패"}), 400

    if img.shape[2] == 4:
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if np.max(gray) == 0:
        return jsonify({"error": "빈 캔버스입니다."}), 400

    img28 = preprocess_to_mnist(gray)
    if img28 is None:
        return jsonify({"error": "전처리 실패"}), 400

    results = predict_all(img28)
    return jsonify({
        "models": results,
        "preprocessed": img_to_base64(img28),
    })


@app.route("/font-test", methods=["POST"])
def font_test():
    """폰트별 3모델 비교 인식률."""
    data = request.get_json()
    selected = data.get("fonts", list(FONTS.keys())[:4])

    results = {}
    for font_name in selected:
        if font_name not in FONTS:
            continue
        font_path = FONTS[font_name]
        font_results = {}

        for model_name, model_info in models.items():
            correct = 0
            digits = []
            for digit in range(10):
                img28 = render_digit(digit, font_path)
                pred = predict_single(model_info, img28)
                is_correct = pred["prediction"] == digit
                if is_correct:
                    correct += 1
                digits.append({
                    "digit": digit,
                    "prediction": pred["prediction"],
                    "confidence": pred["confidence"],
                    "correct": is_correct,
                    "image": img_to_base64(img28),
                })
            font_results[model_name] = {
                "accuracy": correct * 10,
                "digits": digits,
            }

        results[font_name] = font_results

    return jsonify({"results": results, "model_names": list(models.keys())})


if __name__ == "__main__":
    app.run(debug=True, port=5001)
