import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import train_test_split, cross_validate
from collections import defaultdict

# Load
df = pd.read_csv("Reviews.csv", engine='python')

print("Loaded rows:", len(df))
print(df.head())

# We only need these columns
df = df[['UserId', 'ProductId', 'Score']].dropna()

# Remove multiple reviews by same user on same product
df = df.drop_duplicates(subset=['UserId', 'ProductId'])

# Rename columns for simplicity
df = df.rename(columns={
    'UserId': 'user_raw',
    'ProductId': 'item_raw',
    'Score': 'rating'
})

print("After cleaning rows:", len(df))

# 3) OPTIONAL: FILTER USERS & ITEMS WITH FEW RATINGS
# Collaborative filtering needs enough data to work well

MIN_USER_RATINGS = 5
MIN_ITEM_RATINGS = 5

user_counts = df['user_raw'].value_counts()
item_counts = df['item_raw'].value_counts()

df = df[df['user_raw'].isin(user_counts[user_counts >= MIN_USER_RATINGS].index)]
df = df[df['item_raw'].isin(item_counts[item_counts >= MIN_ITEM_RATINGS].index)]

print("After filtering cold users/items:")
print("- rows:", len(df))
print("- unique users:", df['user_raw'].nunique())
print("- unique items:", df['item_raw'].nunique())

# 4) ENCODE TEXT IDs INTO NUMBERS
# Surprise library requires user & item IDs to be integers.
user_encoder = LabelEncoder()
item_encoder = LabelEncoder()

df['user'] = user_encoder.fit_transform(df['user_raw'])
df['item'] = item_encoder.fit_transform(df['item_raw'])

# 5) BUILD SURPRISE DATASET
# Rating scale for Amazon is usually 1–5 stars
reader = Reader(rating_scale=(1, 5))

# Convert pandas DataFrame → Surprise dataset
data = Dataset.load_from_df(df[['user', 'item', 'rating']], reader)

# 6) EVALUATE MODEL USING CROSS-VALIDATION
algo = SVD(
    n_factors=50,     # number of latent dimensions
    n_epochs=20,      # training iterations
    lr_all=0.005,     # learning rate
    reg_all=0.02,     # regularization
    random_state=42
)

print("\nRunning 5-fold cross validation...")
cv_results = cross_validate(
    algo, data,
    measures=['RMSE', 'MAE'],
    cv=5,
    verbose=True
)

print("Mean CV RMSE: {:.4f} ± {:.4f}".format(
    np.mean(cv_results['test_rmse']),
    np.std(cv_results['test_rmse'])
))

# 7) TRAIN/TEST SPLIT FOR FINAL RMSE CHECK
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

algo.fit(trainset)               # train algorithm
preds = algo.test(testset)       # test on unseen data
rmse = accuracy.rmse(preds)      # report RMSE


# 8) TRAIN FINAL MODEL ON ALL DATA
trainset_full = data.build_full_trainset()
algo.fit(trainset_full)

# 9) RECOMMENDATION FUNCTION FOR A SINGLE USER
def recommend_for_user(algo, df, user_id, n=10):
    """
    Recommend top-N unseen items for a given encoded user_id.
    """
    # All items in dataset
    all_items = df['item'].unique()

    # Items the user has already rated
    rated_items = set(df[df['user'] == user_id]['item'].unique())

    # Items user has NOT rated → candidates
    candidates = [iid for iid in all_items if iid not in rated_items]

    # Predict rating for each candidate
    predictions = []
    for item in candidates:
        pred = algo.predict(user_id, item)
        predictions.append((item, pred.est))

    # Sort by estimated rating
    predictions.sort(key=lambda x: x[1], reverse=True)

    return predictions[:n]

# 10) SHOW SAMPLE RECOMMENDATIONS
sample_users = df['user'].unique()[:5]

for u in sample_users:
    print(f"\nTop recommendations for user {u}:")
    recs = recommend_for_user(algo, df, u, n=5)
    for item, score in recs:
        raw_item = item_encoder.inverse_transform([item])[0]
        print(f"  {raw_item}  (predicted rating: {score:.3f})")

print("\nDone.")
