# 🫁 PneumoScan AI — TB Detection System

Advanced UI for tuberculosis detection using a fine-tuned DenseNet121 model.

## 📂 Project Structure

```
tb_detector/
├── app.py                  # Flask backend
├── requirements.txt        # Python dependencies
├── static/
│   └── index.html          # Advanced frontend UI
└── tb_densenet121_final_model.h5   ← Place your model here
```

## ⚙️ Setup & Run

### Step 1 — Copy your model
Place `tb_densenet121_final_model.h5` in the `tb_detector/` folder (same level as `app.py`).

### Step 2 — Install dependencies
```bash
cd tb_detector
pip install -r requirements.txt
```

> For GPU support, install `tensorflow[and-cuda]` instead.

### Step 3 — Start the server
```bash
python app.py
```

### Step 4 — Open the UI
Visit: **http://localhost:5000**

---

## 🧪 Features

- **Drag & drop** chest X-ray upload (JPG/PNG)
- **Real-time prediction** with confidence score
- **Probability bars** for Normal vs TB
- **Grad-CAM heatmap** — visual explainability
- **Risk level** classification (Low / Moderate / High)
- **Demo mode** if model is not present (simulates predictions)
- **Model status** indicator in header

## 📊 Model Details

| Property       | Value                         |
|----------------|-------------------------------|
| Architecture   | DenseNet121 (fine-tuned)      |
| Input Size     | 224 × 224 × 3 (RGB)           |
| Classes        | Normal, Tuberculosis          |
| AUC Score      | 0.9858                        |
| Training Data  | 3,008 chest X-rays            |
| Framework      | TensorFlow / Keras            |

## ⚠️ Disclaimer

This tool is for **research and screening purposes only**. It is not a substitute for professional medical diagnosis. Always consult a qualified physician.
