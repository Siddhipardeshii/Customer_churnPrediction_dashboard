import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path

# ==============================
# TELECOM PROJECT - EDA V2
# Clean Final Version
# ==============================

os.makedirs('plots', exist_ok=True)
os.makedirs('outputs', exist_ok=True)

sns.set(style='whitegrid')
plt.rcParams['figure.figsize'] = (9,5)

# Load datasets
print('Loading datasets...')
BASE_DIR = Path(__file__).resolve().parent


def resolve_data_path(filename: str) -> Path:
    # Support multiple dataset naming patterns used in this repo.
    candidate_map = {
        "final_review_dataset.csv": ["final_review_dataset.csv", "features_reviews.csv", "clean_reviews.csv"],
        "final_time_series_dataset.csv": ["final_time_series_dataset.csv"],
        "final_provider_month_dataset.csv": ["final_provider_month_dataset.csv", "provider_month_dataset.csv"],
    }
    candidates = candidate_map.get(filename, [filename])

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
ts = pd.read_csv(resolve_data_path('final_time_series_dataset.csv'))
pm = pd.read_csv(resolve_data_path('final_provider_month_dataset.csv'))
ts['date'] = pd.to_datetime(ts['date'])

print('Dataset Loaded Successfully')
print('Shape:', df.shape)
print('Columns:', df.columns.tolist())

# Save basic info
with open('outputs/data_summary.txt', 'w', encoding='utf-8') as f:
    f.write(f'Shape: {df.shape}\n\n')
    f.write(str(df.dtypes))

# Descriptive stats
num_cols = ['rating','sentiment_score','word_count','exclamation_count']
stats = pd.DataFrame({
    'Mean': df[num_cols].mean(),
    'Median': df[num_cols].median(),
    'Mode': df[num_cols].mode().iloc[0],
    'Std Dev': df[num_cols].std(),
    'Variance': df[num_cols].var(),
    'Min': df[num_cols].min(),
    'Max': df[num_cols].max()
})
stats.to_csv('outputs/descriptive_statistics.csv')
print('\nDescriptive Statistics:\n', stats)

# 1 Rating Distribution
plt.figure()
sns.countplot(x='rating', data=df, hue='rating', palette='Reds_r', legend=False)
plt.title('Rating Distribution')
plt.savefig('plots/01_rating_distribution.png', bbox_inches='tight')
plt.close()

# 2 Reviews by Provider
plt.figure()
sns.countplot(x='provider', data=df, hue='provider', palette='Set2', legend=False)
plt.title('Reviews by Provider')
plt.savefig('plots/02_reviews_by_provider.png', bbox_inches='tight')
plt.close()

# 3 Average Rating by Provider
avg_rating = df.groupby('provider')['rating'].mean().reset_index()
plt.figure()
sns.barplot(x='provider', y='rating', data=avg_rating, hue='provider', palette='viridis', legend=False)
plt.title('Average Rating by Provider')
plt.ylabel('Average Rating')
plt.savefig('plots/03_avg_rating_provider.png', bbox_inches='tight')
plt.close()

# 4 Churn Label Distribution
plt.figure()
sns.countplot(x='churn_intent_label', data=df, hue='churn_intent_label', palette='Set1', legend=False)
plt.title('Churn Label Distribution')
plt.xlabel('0=No, 1=Possible, 2=Strong')
plt.savefig('plots/04_churn_label_distribution.png', bbox_inches='tight')
plt.close()

# 5 Strong Churn % by Provider
churn = df.groupby('provider')['churn_intent_label'].apply(lambda x: (x==2).mean()*100).reset_index(name='strong_churn_pct')
plt.figure()
sns.barplot(x='provider', y='strong_churn_pct', data=churn, hue='provider', palette='Oranges', legend=False)
plt.title('Strong Churn % by Provider')
plt.ylabel('Percentage')
plt.savefig('plots/05_strong_churn_provider.png', bbox_inches='tight')
plt.close()

# 6 Scatter Rating vs Sentiment
plt.figure()
sns.scatterplot(x='rating', y='sentiment_score', hue='provider', data=df, alpha=0.7)
plt.title('Rating vs Sentiment Score')
plt.savefig('plots/06_scatter_rating_sentiment.png', bbox_inches='tight')
plt.close()

# 7 Churn Trend Over Time
plt.figure(figsize=(10,5))
for provider in ts['provider'].unique():
    sub = ts[ts['provider']==provider]
    plt.plot(sub['date'], sub['strong_churn_count_smooth'], marker='o', label=provider)
plt.legend()
plt.title('Churn Trend Over Time')
plt.xlabel('Date')
plt.ylabel('Strong Churn Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('plots/07_churn_trend_time.png')
plt.close()

# 8 Heatmap
corr_cols = ['rating','sentiment_score','word_count','exclamation_count','contains_network_issue','contains_billing_issue','contains_support_issue','churn_intent_label']
plt.figure(figsize=(10,6))
sns.heatmap(df[corr_cols].corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.savefig('plots/08_heatmap.png', bbox_inches='tight')
plt.close()

# 9 Issue Breakdown by Provider
issue_cols = ['contains_network_issue','contains_billing_issue','contains_support_issue','contains_app_bug_issue','contains_pricing_issue']
issue = df.groupby('provider')[issue_cols].mean()
issue.plot(kind='bar', figsize=(10,5))
plt.title('Issue Type Breakdown by Provider')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('plots/09_issue_breakdown.png')
plt.close()

# 10 Boxplot of Word Count
plt.figure()
sns.boxplot(x='provider', y='word_count', data=df, hue='provider', palette='pastel', legend=False)
plt.title('Word Count by Provider (Outliers)')
plt.savefig('plots/10_boxplot_wordcount.png', bbox_inches='tight')
plt.close()

# 11 Sentiment Label Distribution
plt.figure(); 
sns.countplot(x='sentiment_label',data=df,hue='sentiment_label',legend=False); 
plt.title('Sentiment Label Distribution'); plt.savefig('plots/11_sentiment_label_distribution.png'); 
plt.close()
# 12 Sentiment by Provider
sent=pd.crosstab(df['provider'],df['sentiment_label'],normalize='index')*100; 
sent.plot(kind='bar',stacked=True,figsize=(10,5)); plt.title('Sentiment by Provider (%)'); 
plt.xticks(rotation=0); plt.tight_layout(); 
plt.savefig('plots/12_sentiment_by_provider.png'); 
plt.close()
# 13 Reply Rate by Provider
rep=df.groupby('provider')['has_reply'].mean().reset_index(); rep['has_reply']*=100; 
plt.figure(); sns.barplot(x='provider',y='has_reply',data=rep,hue='provider',legend=False); 
plt.title('Reply Rate by Provider (%)'); plt.savefig('plots/13_reply_rate.png'); 
plt.close()
# 14 Churn by Rating
cr=df.groupby('rating')['churn_intent_label'].mean().reset_index(); 
plt.figure(); sns.barplot(x='rating',y='churn_intent_label',data=cr,hue='rating',legend=False); 
plt.title('Average Churn by Rating'); 
plt.savefig('plots/14_churn_by_rating.png'); 
plt.close()
# 15 Rating Trend Over Time
if 'avg_rating' in ts.columns:
    plt.figure(figsize=(10,5))
    for p in ts['provider'].unique():
        s=ts[ts['provider']==p]; plt.plot(s['date'],s['avg_rating'],marker='o',label=p)
    plt.legend(); plt.title('Average Rating Trend Over Time'); plt.xticks(rotation=45); plt.tight_layout(); plt.savefig('plots/15_rating_trend.png'); plt.close()
# 16 Churn Pressure Index
if 'churn_pressure_index' in pm.columns:
    plt.figure(); sns.barplot(x='provider',y='churn_pressure_index',data=pm,hue='provider',legend=False); plt.title('Churn Pressure Index'); plt.savefig('plots/16_churn_pressure.png'); plt.close()
# 17 Reply Delay Analysis
if 'reply_delay_days' in df.columns:
    temp=df[df['reply_delay_days'].notna() & (df['reply_delay_days']>=0)]
    rd=temp.groupby('provider')['reply_delay_days'].mean().reset_index()
    plt.figure(); sns.barplot(x='provider',y='reply_delay_days',data=rd,hue='provider',legend=False); plt.title('Average Reply Delay (Days)'); plt.savefig('plots/17_reply_delay.png'); plt.close()
# 18 Complaint Rate per 100k
if 'complaint_rate_per_100k' in pm.columns:
    plt.figure(); sns.barplot(x='provider',y='complaint_rate_per_100k',data=pm,hue='provider',legend=False); plt.title('Complaint Rate per 100k'); plt.savefig('plots/18_complaint_rate.png'); plt.close()


print('\nEDA Completed Successfully!')
print('Plots saved in plots folder.')
