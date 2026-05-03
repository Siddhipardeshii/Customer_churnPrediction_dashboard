import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

os.makedirs('plots', exist_ok=True)
os.makedirs('outputs', exist_ok=True)

print('Loading dataset...')

BASE_DIR = Path(__file__).resolve().parent


def resolve_data_path(filename: str) -> Path:
    candidates = [filename]
    if filename == "final_review_dataset.csv":
        candidates.extend(["features_reviews.csv", "clean_reviews.csv"])

    for name in candidates:
        data_path = BASE_DIR / "data" / name
        root_path = BASE_DIR / name
        if data_path.exists():
            return data_path
        if root_path.exists():
            return root_path

    raise FileNotFoundError(
        f"Missing dataset: {filename} (checked data/ and project root with fallbacks)"
    )


df = pd.read_csv(resolve_data_path('final_review_dataset.csv'))

# Features and target
feature_cols = ['rating','sentiment_score','word_count','exclamation_count',
                'contains_network_issue','contains_billing_issue','contains_support_issue',
                'contains_app_bug_issue','contains_pricing_issue','contains_churn_phrase',
                'has_reply','reply_delay_days']

# Clean missing values
X = df[feature_cols].copy()
X['reply_delay_days'] = X['reply_delay_days'].fillna(X['reply_delay_days'].median())
X['reply_delay_days'] = X['reply_delay_days'].clip(lower=0)
y = df['churn_intent_label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=2000))
    ]),
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42)
}

results = []
reports = []
best_name = None
best_model = None
best_acc = -1

for name, model in models.items():
    print(f'\nTraining {name}...')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results.append([name, acc])
    rep = classification_report(y_test, y_pred, digits=4)
    reports.append(f'===== {name} =====\nAccuracy: {acc:.4f}\n{rep}\n')
    print(rep)
    if acc > best_acc:
        best_acc = acc
        best_name = name
        best_model = model

# Save reports
with open('outputs/classification_report.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(reports))

score_df = pd.DataFrame(results, columns=['Model', 'Accuracy'])
score_df.to_csv('outputs/model_scores.csv', index=False)

# Accuracy comparison plot
plt.figure(figsize=(8,5))
sns.barplot(x='Model', y='Accuracy', data=score_df)
plt.title('Model Accuracy Comparison')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('plots/model_accuracy_comparison.png')
plt.close()

# Confusion matrix for best model
y_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_best)
disp = ConfusionMatrixDisplay(cm, display_labels=['No Churn','Possible','Strong'])
disp.plot(cmap='Blues')
plt.title(f'Confusion Matrix - {best_name}')
plt.savefig('plots/confusion_matrix.png')
plt.close()

# Feature importance (tree models only)
if best_name in ['Random Forest', 'Gradient Boosting']:
    importances = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values(ascending=True)
    plt.figure(figsize=(8,6))
    importances.plot(kind='barh')
    plt.title(f'Feature Importance - {best_name}')
    plt.tight_layout()
    plt.savefig('plots/feature_importance.png')
    plt.close()

with open('outputs/best_model.txt', 'w', encoding='utf-8') as f:
    f.write(f'Best Model: {best_name}\nAccuracy: {best_acc:.4f}')
train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)
print(train_acc, test_acc)

print('\nModeling Completed Successfully!')
print('Best Model:', best_name)
print('Accuracy:', round(best_acc,4))
