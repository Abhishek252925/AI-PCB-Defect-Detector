# AI-Based PCB Defect Detection (MobileNetV2 + Streamlit)

A beginner-friendly educational prototype that classifies an uploaded PCB image into one of two classes: `Defective` or `Non_Defective`.

## 1. Requirements

- Python 3.10 or 3.11 recommended
- Internet connection for the first MobileNetV2 ImageNet weights download
- VS Code or another terminal/editor

## 2. Project structure

```text
pcb_defect_detector/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── dataset/
│   ├── Defective/
│   └── Non_Defective/
└── model/                 # created after training
    ├── pcb_model.keras
    ├── class_names.json
    └── metrics.json
```

Put multiple labelled PCB images in each class folder. Use JPG, JPEG or PNG images. Aim for at least 50–100 images per class for an initial experiment; more diverse, correctly labelled images are better. Avoid near-duplicate images across the training/validation split.

## 3. Dataset

You need two classes:
- `Defective`: PCB images that contain a visible defect.
- `Non_Defective`: PCB images that are considered acceptable/normal.

Possible public starting point:
- DeepPCB dataset: https://github.com/tangsanli5201/DeepPCB

Important: DeepPCB is primarily an object-detection dataset with template/test image pairs and defect annotations. It is not automatically arranged into the two image-level folders expected by this starter code. You must inspect the labels and create appropriate image-level labels. Do not simply label every image from a pair as defective. For a quick first demo, use a clearly labelled binary image dataset or manually curate a small, balanced sample. Follow the dataset's licence/terms.

## 4. Setup (Windows PowerShell)

Open a terminal in this project folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:
```bat
.venv\Scripts\activate.bat
```

## 5. Train the model

After placing images in the two dataset folders:

```bash
python train.py
```

The script:
1. Loads images from `dataset/`.
2. Creates an 80% training / 20% validation split.
3. Resizes images to 224 × 224.
4. Uses MobileNetV2 pretrained on ImageNet as a frozen feature extractor.
5. Trains a small binary classification head.
6. Saves the model and validation metrics in `model/`.

The default training run is five epochs with early stopping. On CPU it may take longer than a few minutes. Use a small dataset for a quick classroom demo. For Colab, select Runtime → Change runtime type → T4 GPU (if available), then upload this folder or clone/copy the files and dataset.

## 6. Run the Streamlit application

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually http://localhost:8501. Open it in your browser, upload a PCB image, and view the predicted class and confidence score.

## 7. How to test properly

- Test images should not be the same files used for training.
- Try several examples from both classes.
- Record the validation accuracy and confusion matrix.
- Check false negatives carefully: a defective board predicted as non-defective is especially important in quality inspection.
- If possible, keep a separate test folder that is never used for training or tuning.

## 8. Model explanation for viva

"We developed a binary PCB image-classification prototype using transfer learning. MobileNetV2, pretrained on ImageNet, is used as a convolutional feature extractor. The PCB images are resized to 224 by 224 pixels and preprocessed using the MobileNetV2 preprocessing function. We freeze the pretrained base and train a new classification head with global average pooling, dropout and a sigmoid output. The model predicts one of two image-level classes: defective or non-defective. We evaluate it using a held-out validation split, accuracy, a confusion matrix and a classification report."

## 9. Limitations

- This is image-level classification, not defect localization.
- It cannot identify the exact defect type or mark its position.
- Confidence is not a calibrated probability or safety certification.
- Performance depends heavily on image quality, lighting, board type and correct labels.
- A small classroom dataset is not sufficient for production inspection.
