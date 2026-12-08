<p align="center">
  <img src="https://raw.githubusercontent.com/MazenMohamed20/MazenMohamed20/main/assets/26-repo-flower-classification.png" alt="flower-classification" width="100%">
</p>

# Iris Flower Classification

Classify iris flowers into three species from four measurements, comparing logistic regression with a decision tree.

This is a small classification exercise from the SyntecxHub machine learning track (Week 2), built on the classic scikit-learn Iris dataset. It is a learning project.

## What it does

- Loads the Iris dataset (150 samples, 4 features, 3 classes: setosa, versicolor, virginica).
- Draws a seaborn pair plot for a first look at the data. Setosa separates cleanly; versicolor and virginica overlap.
- Splits 90/10 with stratification (135 train, 15 test, `random_state=42`).
- Trains a logistic regression and a decision tree, reports accuracy and the logistic regression confusion matrix.
- Saves the logistic regression to `logistic_model.pkl`. `predict.py` asks for the four measurements and prints the species.

## Results

| Model | Test accuracy |
| --- | --- |
| Logistic regression | 0.9333 (14 of 15 correct) |
| Decision tree | 0.8667 in the author's run |

Confusion matrix for logistic regression: one versicolor flower was predicted as virginica, everything else was correct.

```
[[5 0 0]
 [0 4 1]
 [0 0 5]]
```

Caveat: the test set is only 15 flowers, so one flower is worth 6.7 percentage points. The decision tree is created without a fixed `random_state`, so its accuracy changes between runs (a re-run gave 0.9333). Treat the gap between the two models as inconclusive.

## Stack

Python, scikit-learn, pandas, NumPy, matplotlib, seaborn, pickle.

## Repository layout

```
main.py               EDA, training, evaluation, model saving
predict.py            interactive prediction from four measurements
logistic_model.pkl    saved logistic regression
```

## Run it locally

```bash
git clone https://github.com/MazenMohamed20/Syntecxhub_Flower_Classification.git
cd Syntecxhub_Flower_Classification
pip install pandas numpy scikit-learn matplotlib seaborn
python main.py      # opens the pair plot window, then trains and saves the model
python predict.py   # prompts for sepal and petal measurements
```

No dataset file is needed; Iris ships with scikit-learn.

## Author

Mazen Mohamed Fayez, [@MazenMohamed20](https://github.com/MazenMohamed20)


