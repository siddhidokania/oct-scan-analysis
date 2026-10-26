# OCT Scan Analysis: Retinal Disease Classification

A deep learning web app that classifies retinal **Optical Coherence Tomography (OCT)** scans into four categories: **CNV** (choroidal neovascularization), **DME** (diabetic macular edema), **Drusen** (early age-related macular degeneration), and **Normal**. Upload a scan in the Streamlit app and it returns the predicted condition along with general information about it.

> This is an academic project and is not a medical device. Predictions are not a diagnosis.

## Results

The model was evaluated on a held-out test set of **10,934 OCT images**.

| Metric | Score |
|---|---|
| Test accuracy | **95%** |
| Macro F1-score | 0.91 |
| Weighted F1-score | 0.95 |

| Class | Precision | Recall | F1-score | Test images |
|---|---|---|---|---|
| CNV | 0.97 | 0.95 | 0.96 | 3,746 |
| DME | 0.95 | 0.88 | 0.91 | 1,161 |
| Drusen | 0.79 | 0.79 | 0.79 | 888 |
| Normal | 0.96 | 0.99 | 0.97 | 5,139 |

Drusen is the hardest class. It is the smallest class in the data, and its early-stage deposits look similar to CNV and normal scans.

## How It Works

1. **Data loading:** images are loaded from `train/`, `val/`, and `test/` folders with `image_dataset_from_directory`, resized to 224 x 224, and batched.
2. **Model:** transfer learning on **MobileNetV3-Large** pretrained on ImageNet, with a 4-class softmax layer on top. The whole network is fine-tuned with the Adam optimizer (learning rate 1e-4) and categorical cross-entropy loss.
3. **Evaluation:** accuracy, per-class F1-score, a classification report, and a confusion matrix on the test set.
4. **App:** a Streamlit app loads the trained model, preprocesses the uploaded scan the same way as in training, and shows the predicted class with notes on the condition.

## Dataset

[Kermany et al. retinal OCT dataset](https://data.mendeley.com/datasets/rscbjbr9sj/3) (also on [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/kermany2018)). It contains about 84,000 labelled OCT images from adult patients, graded by ophthalmologists and retinal specialists.

The dataset is about 6 GB, so it is **not stored in this repository**. To retrain, download it and arrange it as:

```
train/  CNV/  DME/  DRUSEN/  NORMAL/
val/    CNV/  DME/  DRUSEN/  NORMAL/
test/   CNV/  DME/  DRUSEN/  NORMAL/
```

## Tech Stack

Python, TensorFlow / Keras, MobileNetV3, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit

## Run the App

```bash
git clone https://github.com/siddhidokania/oct-scan-analysis.git
cd oct-scan-analysis
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL that Streamlit prints, go to **Disease Identification**, and upload an OCT image (JPEG).

The trained model (`Trained_Model.h5`, about 64 MB) is included, so you do not need to retrain to use the app.

## Project Structure

```
oct-scan-analysis/
├── app.py                   # Streamlit web app
├── recommendation.py        # Information shown for each predicted condition
├── Training_model.ipynb     # Data loading, training, and evaluation
├── Model_Prediction.ipynb   # Single-image prediction example
├── Trained_Model.h5         # Trained model weights
├── Training_history.pkl     # Saved training metrics
└── requirements.txt
```
