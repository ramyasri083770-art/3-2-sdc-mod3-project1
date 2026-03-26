# OCR System for Document Digitization

This project implements an Optical Character Recognition (OCR) system using a **Convolutional Recurrent Neural Network (CRNN)** architecture.

## Features
- **Deep Learning Architecture**: Uses CNN for feature extraction and Bidirectional LSTM for sequence recognition.
- **CTC Decoding**: Utilizes Connectionist Temporal Classification (CTC) for reading text sequences without per-character alignment.
- **Document Pipeline**: Includes automatic line segmentation using horizontal projection to process full-page documents.
- **Modular Design**: Separate modules for preprocessing, modeling, and inference.

## Project Structure
- `src/model.py`: CRNN model definition (CNN + LSTM).
- `src/preprocessing.py`: Image cleaning and line segmentation logic.
- `src/inference.py`: Prediction and decoding logic.
- `main.py`: Entry point for batch processing images.
- `train.py`: Skeleton for training the model on datasets like IAM or MJ.

## How to Use

### 1. Requirements
Install the necessary dependencies:
```bash
pip install tensorflow opencv-python numpy pillow
```

### 2. Prepare Data
Place your document images in `data/images`.

### 3. Training (Optional)
If you have a labeled dataset, you can train the model using `train.py`. You will need to provide a weight file (`weights.h5`) for inference.

### 4. Running OCR
To process documents in the `data/images` directory:
```bash
python main.py --dir data/images
```
*Note: Without weights, the system will output random characters. You must load pre-trained CRNN weights for meaningful results.*

## Architecture Details
The CRNN model consists of:
1. **CNN**: 2D-Convolutional layers to extract spatial features from the image.
2. **LSTM**: Bidirectional LSTM layers to capture temporal dependencies between character slices.
3. **CTC**: The output layer uses Softmax with a blank character category, decoded via CTC greedy search.
