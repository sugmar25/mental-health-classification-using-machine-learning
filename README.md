# mental-health-classification-using-machine-learning
Classifying social-media statements into seven mental health categories using Support Vector Machines and optimised XGBoost, with a full machine-learning life cycle: data cleaning, TF-IDF encoding, exploratory data analysis, model building, 3-D visualisation, and hyperparameter tuning and evaluation.

## Structure
```
mental-health-classification-using-machine-learning/
├── data/Combined_Data.csv              # Dataset (53,043 rows, 7 classes)
├── output_plots/                       # Generated figures (auto-created)
├── src/mental_health_analysis.py       # Main script
└── README.md
```

## Setup & run
```bash
pip install pandas numpy matplotlib scikit-learn xgboost
python src/mental_health_analysis.py
```
Plots are saved to `output_plots/`; model metrics print to the console.

## Workflow
1. EDA — class distribution, statement length by class, indicative terms per class
2. Cleaning — drop missing/duplicate rows, lower-case, strip URLs and non-alphabetic characters
3. Encoding — TF-IDF (20,000 uni/bigram features), label-encode the 7 classes
4. SVM — class-weighted linear SVM, one-vs-rest, with 3-D class and boundary visualisation
5. XGBoost — 4×4 grid search over learning rate and n_estimators to minimise error
6. Evaluation — confusion matrices, per-class F1, model comparison

## Results
| Model                        | Accuracy | Macro F1 | Weighted F1 |
|-------                       |----------|----------|-------------|
| SVM (linear, class-weighted) | 73.7%    | 0.668    | 0.732       |
| XGBoost (lr = 0.2, 200 trees)| 71.4%    | 0.587    | 0.704       |

Best XGBoost configuration: **learning rate 0.2, 200 estimators** (28.6% error); error rose
again beyond 200 trees, a visible overfitting signal. The linear SVM on full sparse TF-IDF
outperformed the boosted trees on SVD-compressed features, because dimensionality reduction
discards the rare terms the minority classes depend on. Strongest classes: Normal (F1 0.88),
Anxiety (0.76), Bipolar (0.74); weakest: Stress and Personality disorder.
