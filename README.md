# Handwritten Digits Recognition: MLP vs CNN

Recognise handwritten digits (0-9) from 8x8 images, comparing a scikit-learn MLP with a small Keras CNN when TensorFlow is installed.

Part of a bachelor-level machine learning projects collection by **Muhammad Bilal**.

## Dataset

Digits dataset (`sklearn.datasets.load_digits`): 1,797 images of 8x8 pixels, 10 classes.

## Models

- MLP (scikit-learn)
- CNN (Keras/TensorFlow, if installed)

## Approach

- Train/test split (80/20) with a fixed random seed, so results are reproducible.
- Feature scaling (`StandardScaler`) for linear models and neural networks, which need it; tree-based models (Random Forest, XGBoost) use the original features.
- All models are evaluated on the same held-out test set for a fair comparison.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

## Results

Real results from an actual local run of `main.py` are in [`results.md`](results.md). MLP accuracy: 0.9694. Run `python main.py` to reproduce them.

## Project structure

```
.
├── main.py            # training and evaluation code
├── requirements.txt   # Python dependencies
├── results.md         # real run output (where included)
└── README.md
```

## Author

Muhammad Bilal ([@muhammadbilal1010](https://github.com/muhammadbilal1010))
