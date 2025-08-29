# PPE Detection with YOLOv8 (RTX 4060)

## Project Overview

This project trains and deploys a YOLOv8 model to detect Personal Protective Equipment (PPE) in images and real-time webcam video. The model is optimized for use on an RTX 4060 GPU and achieves high accuracy for 8 PPE classes:

- Gloves
- Helmet
- No-Gloves
- No-Helmet
- No-Shoes
- No-Vest
- Shoes
- Vest

### Key Features

- End-to-end training pipeline using Ultralytics YOLOv8
- Dataset: 10,515 images (train/val/test split)
- Optimized for RTX 4060 (batch size 16, 640x640 resolution)
- Final model achieves >84% mAP50 accuracy
- Real-time webcam detection using OpenCV
- Exported model formats: PyTorch (`best.pt`), ONNX, TorchScript

## How to Use

### 1. **Setup Environment**

- Install Python 3.8+
- Install required packages:
  ```bash
  pip install ultralytics opencv-python
  ```

### 2. **Run Webcam Detection**

- Place `best.pt` in the project folder (or update the path in the script)
- Run the webcam test script:
  ```bash
  python ppe_webcam_test.py
  ```
- If you have multiple cameras, use:
  ```bash
  python ppe_webcam_test_selectcam.py
  ```
- Press `q` to quit the detection window

### 3. **Class Names**

The model predicts the following classes:

```
['Gloves', 'Helmet', 'No-Gloves', 'No-Helmet', 'No-Shoes', 'No-Vest', 'Shoes', 'Vest']
```

### 4. **Using the Model in Your Own Code**

You can load and use `best.pt` with Ultralytics YOLOv8:

```python
from ultralytics import YOLO
model = YOLO('best.pt')
results = model('your_image.jpg')
```

## Files to Share

- `best.pt` (YOLOv8 trained model)
- `README.md` (this file)
- Optionally: `ppe_webcam_test.py` for webcam detection

## Credits

- Model: YOLOv8 (Ultralytics)
- Hardware: RTX 4060 Laptop GPU
- Dataset: Custom PPE dataset

---

For questions or help, contact the project author.
