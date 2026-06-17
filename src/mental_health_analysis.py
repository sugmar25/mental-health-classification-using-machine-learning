"""
Mental Health Status Classification from Social-Media Text
===========================================================
Chapter 1: Data types, cleaning, encoding, EDA
Chapter 2: SVM classification + 3-D visualization of classes and boundary
Chapter 3: XGBoost with tuning of n_estimators and learning_rate

Requires: pandas, numpy, matplotlib, scikit-learn, xgboost
Data: Combined_Data.csv (Kaggle "Sentiment Analysis for Mental Health")
"""
import re
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC, SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from xgboost import XGBClassifier

RS = 42  # fixed seed for reproducibility

# ── 0. CONFIG ──────────────────────────────────────────────────────────────────
# All plots go inside this folder
OUTPUT_DIR = "output_plolts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# TASK 1 — LOAD, CLEAN, ENCODE, EDA
# ----------------------------------------------------------------------
df = pd.read_csv(r"data\Combined Data.csv")
print('Raw rows:', len(df), '| missing statements:', df['statement'].isna().sum())

df = df.drop(columns=['Unnamed: 0']).dropna(subset=['statement'])
print('Duplicates removed:', df.duplicated(subset=['statement']).sum())
df = df.drop_duplicates(subset=['statement']).reset_index(drop=True)

def clean_text(t):
    t = str(t).lower()
    t = re.sub(r'http\S+|www\.\S+', ' ', t)   # strip URLs
    t = re.sub(r'[^a-z\s]', ' ', t)            # keep letters only
    return re.sub(r'\s+', ' ', t).strip()

df['clean'] = df['statement'].apply(clean_text)
df = df[df['clean'].str.len() > 0]
df['n_words'] = df['clean'].str.split().str.len()
print('Clean rows:', len(df))
print(df['status'].value_counts())

# Plot 1: class distribution
order = df['status'].value_counts()
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(order.index, order.values, color='#4878A8')
ax.bar_label(bars, fmt='%d'); ax.set_ylabel('Number of statements')
ax.set_title('Class distribution after cleaning')
plt.xticks(rotation=30, ha='right'); plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/plot1_class_dist.png', dpi=150); plt.close()

# Plot 2: statement length by class
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.boxplot([df[df.status == s]['n_words'].clip(upper=400) for s in order.index],
           tick_labels=order.index, showfliers=False)
ax.set_ylabel('Words per statement'); ax.set_title('Statement length by class')
plt.xticks(rotation=30, ha='right'); plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/plot2_length_box.png', dpi=150); plt.close()

# Stratified sample (computational budget) and TF-IDF encoding
df_s, _ = train_test_split(df, train_size=16000, stratify=df['status'], random_state=RS)
le = LabelEncoder()
y = le.fit_transform(df_s['status'])
Xtr_txt, Xte_txt, ytr, yte = train_test_split(
    df_s['clean'], y, test_size=0.2, stratify=y, random_state=RS)

tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2),
                        stop_words='english', min_df=2)
Xtr = tfidf.fit_transform(Xtr_txt)
Xte = tfidf.transform(Xte_txt)

# Plot 3: most indicative terms per class (LR weights)
lrm = LogisticRegression(max_iter=300, class_weight='balanced').fit(Xtr, ytr)
terms = np.array(tfidf.get_feature_names_out())
fig, axes = plt.subplots(2, 4, figsize=(15, 7)); axes = axes.ravel()
for i, cls in enumerate(le.classes_):
    top = np.argsort(lrm.coef_[i])[-8:]
    axes[i].barh(terms[top], lrm.coef_[i][top], color='#4878A8')
    axes[i].set_title(cls, fontsize=10)
axes[-1].axis('off')
fig.suptitle('Most indicative terms per class')
plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/plot3_top_terms.png', dpi=150); plt.close()

# ----------------------------------------------------------------------
# TASK 2 — SVM
# ----------------------------------------------------------------------
svm = LinearSVC(C=1.0, class_weight='balanced', random_state=RS).fit(Xtr, ytr)
pred = svm.predict(Xte)
print('\nSVM accuracy:', round(accuracy_score(yte, pred), 4),
      '| macro F1:', round(f1_score(yte, pred, average='macro'), 4))
print(classification_report(yte, pred, target_names=le.classes_))

fig, ax = plt.subplots(figsize=(7.5, 6.5))
ConfusionMatrixDisplay(confusion_matrix(yte, pred, normalize='true').round(2),
                       display_labels=le.classes_
                       ).plot(ax=ax, cmap='Blues', colorbar=False, xticks_rotation=30)
ax.set_title('SVM confusion matrix (row-normalised)')
plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/plot4_svm_cm.png', dpi=150); plt.close()

# 3-D visualization: project TF-IDF to 3 SVD components
svd3 = TruncatedSVD(n_components=3, random_state=RS)
Xtr3 = svd3.fit_transform(Xtr); Xte3 = svd3.transform(Xte)
sc = StandardScaler(); Xtr3s = sc.fit_transform(Xtr3); Xte3s = sc.transform(Xte3)

colors = plt.cm.tab10(np.linspace(0, 1, len(le.classes_)))
fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(111, projection='3d')
for i, cls in enumerate(le.classes_):
    m = yte == i
    ax.scatter(Xte3s[m, 0], Xte3s[m, 1], Xte3s[m, 2], s=6, alpha=0.45,
               color=colors[i], label=cls)
ax.set_xlabel('SVD 1'); ax.set_ylabel('SVD 2'); ax.set_zlabel('SVD 3')
ax.set_title('Test data in 3-D semantic space'); ax.legend(fontsize=8, markerscale=2)
plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/plot5_3d_classes.png', dpi=150); plt.close()

# 3-D optimal boundary: Suicidal vs Normal hyperplane
i_su = list(le.classes_).index('Suicidal'); i_no = list(le.classes_).index('Normal')
mtr = np.isin(ytr, [i_su, i_no]); mte = np.isin(yte, [i_su, i_no])
yb_tr = (ytr[mtr] == i_su).astype(int); yb_te = (yte[mte] == i_su).astype(int)
svm3 = SVC(kernel='linear', C=1.0).fit(Xtr3s[mtr], yb_tr)
print('3-D binary SVM accuracy (Suicidal vs Normal):',
      round(svm3.score(Xte3s[mte], yb_te), 4))

w, b = svm3.coef_[0], svm3.intercept_[0]
P = Xte3s[mte]
fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(111, projection='3d')
ax.scatter(*P[yb_te == 0].T, s=8, alpha=0.45, c='#2E7D32', label='Normal')
ax.scatter(*P[yb_te == 1].T, s=8, alpha=0.45, c='#C62828', label='Suicidal')
xx, yy = np.meshgrid(np.linspace(P[:, 0].min(), P[:, 0].max(), 12),
                     np.linspace(P[:, 1].min(), P[:, 1].max(), 12))
zz = np.clip((-w[0]*xx - w[1]*yy - b) / w[2], P[:, 2].min(), P[:, 2].max())
ax.plot_surface(xx, yy, zz, alpha=0.30, color='#1565C0')
ax.set_title('SVM optimal separating hyperplane (3-D)'); ax.legend()
plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/plot6_3d_boundary.png', dpi=150); plt.close()

# ----------------------------------------------------------------------
# TASK 3 — XGBOOST TUNING (n_estimators x learning_rate)
# ----------------------------------------------------------------------
svd100 = TruncatedSVD(n_components=100, random_state=RS)
Xtr_r = svd100.fit_transform(Xtr); Xte_r = svd100.transform(Xte)

lrs = [0.05, 0.1, 0.2, 0.3]
ckpts = [50, 100, 200, 300]
err = np.zeros((len(lrs), len(ckpts)))
models = {}
for i, lr in enumerate(lrs):
    xgb = XGBClassifier(n_estimators=300, learning_rate=lr, max_depth=5,
                        subsample=0.9, colsample_bytree=0.9, tree_method='hist',
                        eval_metric='mlogloss', random_state=RS, n_jobs=-1)
    xgb.fit(Xtr_r, ytr)
    models[lr] = xgb
    for j, ne in enumerate(ckpts):   # evaluate error at tree-count checkpoints
        p = xgb.predict(Xte_r, iteration_range=(0, ne))
        err[i, j] = 1 - accuracy_score(yte, p)

bi, bj = np.unravel_index(err.argmin(), err.shape)
print('\nXGBoost error grid (rows=lr, cols=n_estimators):\n', err.round(4))
print('Best: learning_rate =', lrs[bi], ', n_estimators =', ckpts[bj],
      ', error =', round(err.min(), 4))

# Plot 7: heat map
fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(err, cmap='viridis_r')
ax.set_xticks(range(len(ckpts)), ckpts); ax.set_yticks(range(len(lrs)), lrs)
ax.set_xlabel('n_estimators'); ax.set_ylabel('learning_rate')
ax.set_title('XGBoost tuning: test error rate')
for i in range(len(lrs)):
    for j in range(len(ckpts)):
        ax.text(j, i, f'{err[i, j]:.3f}', ha='center', va='center',
                color='white' if err[i, j] > err.mean() else 'black')
plt.colorbar(im, label='error rate'); plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/plot7_xgb_grid.png', dpi=150); plt.close()

# Plot 8: error curves
fig, ax = plt.subplots(figsize=(8, 5))
for i, lr in enumerate(lrs):
    ax.plot(ckpts, err[i], marker='o', label=f'learning_rate={lr}')
ax.scatter([ckpts[bj]], [err[bi, bj]], s=160, facecolors='none',
           edgecolors='red', linewidths=2, zorder=5, label='best')
ax.set_xlabel('n_estimators'); ax.set_ylabel('Test error rate')
ax.set_title('Prediction error vs number of estimators')
ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/plot8_xgb_curves.png', dpi=150); plt.close()

# Final tuned model
best = models[lrs[bi]]
xpred = best.predict(Xte_r, iteration_range=(0, ckpts[bj]))
print('\nTuned XGBoost accuracy:', round(accuracy_score(yte, xpred), 4),
      '| macro F1:', round(f1_score(yte, xpred, average='macro'), 4))
print(classification_report(yte, xpred, target_names=le.classes_))

fig, ax = plt.subplots(figsize=(7.5, 6.5))
ConfusionMatrixDisplay(confusion_matrix(yte, xpred, normalize='true').round(2),
                       display_labels=le.classes_
                       ).plot(ax=ax, cmap='Greens', colorbar=False, xticks_rotation=30)
ax.set_title('Tuned XGBoost confusion matrix (row-normalised)')
plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/plot9_xgb_cm.png', dpi=150); plt.close()

print('\nDone — 9 plots saved.')
