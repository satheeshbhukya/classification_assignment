# Hand-Written Digit Classification

A deep learning pipeline for classifying hand-written digits using a Convolutional Neural Network (CNN) trained on the MNIST dataset.

## Project Overview

This project implements a simple yet effective CNN model with three convolutional blocks for digit recognition. The pipeline includes training scripts, inference capabilities, and visualization tools for model performance analysis.

## Project Structure

```
classification_assignment/
│
├── scripts/
│   ├── classifier.py          # Model training script
│   └── inference.py            # Inference script for predictions
│
├── sample_data/                # Directory for test images
│   └── (place your digit images here)
│
├── plots/
│   ├── accuracy_plot.png       # Training/validation accuracy visualization
│   └── loss_plot.png           # Training/validation loss visualization
│
├── model/
│   └── mnist_cnn_model.h5     # Trained CNN model on MNIST data
│
├── inference_results/        # Prediction outputs with labels and confidence score
│
├── .gitignore    
│      
├── readme.md        
│
└── requirements.txt              # Project dependencies 

```

## Requirements

- Python 3.8 or higher
- See `requirements.txt` for all dependencies

## clone repository
```bash
git clone https://github.com/satheeshbhukya/classification_assignment.git
cd classification_assignment

```
## Installation

### 1. Create a Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
``` 
**Note**: Make sure to activate your virtual environment.

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

To train the CNN model on MNIST data:

```bash
python scripts/classifier.py
```

This will:
- Train the model on MNIST dataset
- Generate accuracy and loss plots in the `plots/` directory
- Save the trained model in the `model/` directory

### Running Inference

To test the model on your own hand-written digit images:

1. **Prepare your images:**
   - Place your digit images in the `sample_data/` folder
   - Ensure images matches with format of mnist dataset

2. **Run inference:**
   ```bash
   python scripts/inference.py
   ```

3. **View results:**
   - Predictions with labels and confidence scores will be saved in `inference_results/`


## Model Architecture

The CNN architecture consists of three convolutional blocks for feature extraction.  
Each block includes:
- A convolutional layer
- Batch normalization
- ReLU activation
- Max pooling for spatial downsampling

The convolutional blocks are followed by:
- A flattening layer
- A fully connected dense layer with ReLU activation
- Dropout for regularization
- A Softmax output layer for digit classification


## Dataset

The model is trained on the MNIST dataset, which consists of:
- 60,000 training images
- 10,000 test images
- Grayscale images of size 28×28
- Digits ranging from 0 to 9


## Results

After training, you can view:
- **Accuracy Plot**: Training and validation accuracy over epochs
- **Loss Plot**: Training and validation loss trends
- **Inference Results**: Predicted labels with confidence scores for test images
