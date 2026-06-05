# Breast Cancer Classification — Multi-Layer Perceptron from Scratch

A neural network built **from scratch with NumPy** (no TensorFlow / PyTorch) that
classifies breast tumours as **malignant** or **benign** from the Wisconsin
Diagnostic Breast Cancer (WDBC) dataset.

The goal of this project is to demonstrate a solid understanding of how neural
networks work *under the hood* — forward propagation, backpropagation, gradient
descent, and the maths of activation and loss functions — rather than calling a
high-level library.

---

## Results

| Metric    | Test set |
|-----------|:--------:|
| Accuracy  | **97.4%** |
| Precision | **100%**  |
| Recall    | **92.9%** |
| F1 score  | **96.3%** |

> On a held-out test set of 114 patients the model produced **zero false
> positives** and only 3 false negatives.

<p align="center">
  <img src="results/01_training_curve.png" width="520">
</p>

---

## What it does

The implementation includes:

- A configurable `MLP` class: **Input → Hidden (ReLU) → Output (Sigmoid)**
- Manual **forward & backward propagation** written by hand
- **Binary cross-entropy** loss with batch-averaged gradients
- He/Xavier weight initialisation for stable training
- Feature standardisation and a stratified train/test split
- A full evaluation report: accuracy, precision, recall, F1 and confusion matrix

### Experiments
Three self-contained studies are included:

1. **Training curve** — accuracy vs. epochs (train and test).
2. **Learning-rate study** — how the learning rate affects convergence.
3. **Hidden-size study** — how the number of hidden neurons affects accuracy.

All figures are saved automatically to the `results/` folder.

---

## Project structure

```
.
├── main.py                 # entry point: train, evaluate, run experiments
├── requirements.txt
├── data/
│   └── wdbc.data           # WDBC dataset
├── results/                # generated figures
└── src/
    ├── mlp.py              # the neural network (from scratch)
    ├── data.py            # loading, preprocessing, metrics
    └── experiments.py      # the three studies + plotting
```

---

## Getting started

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. run everything
python main.py
```

The script prints the evaluation metrics to the console and writes three plots
to `results/`.

---

## Dataset

Wisconsin Diagnostic Breast Cancer (WDBC) — 569 patients, 30 numeric features
computed from digitised images of fine-needle aspirates of breast masses.
Each instance is labelled **M** (malignant) or **B** (benign).

Source: UCI Machine Learning Repository.

---

## Tech stack

`Python` · `NumPy` · `scikit-learn` (preprocessing & split only) · `Matplotlib`
