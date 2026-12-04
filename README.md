# Pneumonia Detection System

## 1. Project Aim / Scope

The aim of this project is to develop a computer vision system that uses
deep learning and a Convolutional Neural Network (CNN) to classify chest
X-ray images into two categories: **NORMAL** and **PNEUMONIA**.

## 2. Project Description

Pneumonia Detection System is a machine learning project developed using
Python and TensorFlow/Keras.

The system analyses chest X-ray images using a trained CNN model and
predicts whether an image belongs to the NORMAL or PNEUMONIA category.

An interactive web interface built with Streamlit allows users to upload
a chest X-ray image and view the model's prediction.

## 3. Dataset

**Dataset:** Chest X-Ray Images (Pneumonia)

**Source:** [Kaggle -- Chest X-Ray Images
(Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

**Classes:** - NORMAL - PNEUMONIA

**Dataset organization:** - Training dataset - Testing dataset -
Validation dataset

**Image preprocessing:** - Resize images to 224 × 224 pixels - Use RGB
image format - Normalize pixel values - Load images in batches

The dataset is not included in this GitHub repository. Download it from
the Kaggle link above and place it in the expected project folder
structure before training or evaluating the model.

## 4. Libraries / Tools Used

**Libraries and frameworks:** - Python - TensorFlow - Keras - NumPy -
Matplotlib - Scikit-learn - Streamlit

**Development tools:** - Visual Studio Code - Jupyter Notebook - Git and
GitHub

## 5. Outcome

The project produces a trained CNN model that classifies an uploaded
chest X-ray image as NORMAL or PNEUMONIA.

The trained model is saved in `.keras` format and can be loaded by the
Streamlit application to make predictions.

## 6. Feature Scope

-   Upload a chest X-ray image.
-   Preprocess the uploaded image.
-   Classify the image as NORMAL or PNEUMONIA.
-   Display the prediction through a Streamlit web interface.
-   Reuse the saved CNN model for image classification.

## 7. How to Run the Project

### Prerequisites

-   Python 3.12
-   pip

### Setup

1.  Clone the repository:

    ``` bash
    git clone https://github.com/visitvaibhav-code/Pneumonia-Detection-System.git
    ```

2.  Move into the project directory:

    ``` bash
    cd Pneumonia-Detection-System
    ```

3.  Create and activate a virtual environment:

    ``` bash
    python -m venv .venv
    source .venv/bin/activate
    ```

    On Windows, activate it with:

    ``` powershell
    .venv\Scripts\activate
    ```

4.  Install the dependencies:

    ``` bash
    pip install -r requirements.txt
    ```

5.  Download the dataset from
    [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
    and place it in the expected `Dataset` directory.

6.  Train the model using the project's training script, if a trained
    model is not available:

    ``` bash
    python train.py
    ```

7.  Start the Streamlit application:

    ``` bash
    streamlit run app.py
    ```

**Model note:** The trained `pneumonia_model.keras` file is not included
in this repository because it is a large generated model file. Generate
it by training the model or obtain it separately and place it in the
project directory before running an application workflow that loads it.

## 8. Disclaimer

This project is developed for educational purposes only. It is not a
clinically validated diagnostic tool and must not be used as a
substitute for professional medical advice or diagnosis.


## 9. Model Performance and Outcome

The CNN model was trained for 6 epochs using TensorFlow and Keras.

### Training Results

| Metric | Result |
|---|---:|
| Final Training Accuracy | 97.80% |
| Final Validation Accuracy | 87.50% |
| Best Validation Accuracy | 93.75% |
| Test Accuracy | **78.37%** |
| Test Loss | 0.9393 |

### Test Dataset Results

The model was evaluated on 624 chest X-ray images.

| Actual Class | Number of Images |
|---|---:|
| NORMAL | 234 |
| PNEUMONIA | 390 |

### Prediction Distribution

| Predicted Class | Predictions |
|---|---:|
| NORMAL | 113 |
| PNEUMONIA | 511 |

### Confusion Matrix

| Actual / Predicted | NORMAL | PNEUMONIA |
|---|---:|---:|
| NORMAL | 106 | 128 |
| PNEUMONIA | 7 | 383 |

The model correctly classified 106 NORMAL images and 383 PNEUMONIA images.

**Observation:** The model identifies most PNEUMONIA images but misclassifies some NORMAL images. Further model improvements and evaluation are needed.

**Validation note:** The validation dataset contains only 16 images, so its accuracy is not a reliable estimate of generalization performance.

The trained model is saved in `.keras` format and can be loaded by the Streamlit application for predictions.

