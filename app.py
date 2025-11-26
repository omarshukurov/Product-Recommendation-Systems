import streamlit as st
import pandas as pd
from surprise import SVD, Dataset, Reader
from sklearn.preprocessing import LabelEncoder
from surprise.model_selection import train_test_split
from collections import defaultdict
import numpy as np

# LOAD & PREPARE DATA
@st.cache_data
def load_data():
    df = pd.read_csv("Reviews.csv", engine='python')
    df = df[['UserId', 'ProductId', 'Score']].dropna()
    df = df.drop_duplicates(subset=['UserId', 'ProductId'])

    df = df.rename(columns={
        'UserId': 'user_raw',
        'ProductId': 'item_raw',
        'Score': 'rating'
    })

    # Filter cold users/items
    user_counts = df['user_raw'].value_counts()
    item_counts = df['item_raw'].value_counts()
    df = df[df['user_raw'].isin(user_counts[user_counts >= 5].index)]
    df = df[df['item_raw'].isin(item_counts[item_counts >= 5].index)]

    # Encode to integers
    user_enc = LabelEncoder()
    item_enc = LabelEncoder()
    df['user'] = user_enc.fit_transform(df['user_raw'])
    df['item'] = item_enc.fit_transform(df['item_raw'])

    return df, user_enc, item_enc

df, user_enc, item_enc = load_data()

# TRAIN SVD MODEL
@st.cache_resource
def train_model(df):
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(df[['user', 'item', 'rating']], reader)

    trainset = data.build_full_trainset()

    algo = SVD(
        n_factors=50,
        n_epochs=20,
        lr_all=0.005,
        reg_all=0.02,
        random_state=42
    )
    algo.fit(trainset)

    return algo

algo = train_model(df)

# RECOMMENDATION FUNCTION
def recommend_for_user(user_id, n=10):

    all_items = df['item'].unique()
    user_rated_items = set(df[df['user'] == user_id]['item'].unique())
    candidates = [iid for iid in all_items if iid not in user_rated_items]

    preds = []
    for iid in candidates:
        pred = algo.predict(user_id, iid).est
        preds.append((iid, pred))

    preds.sort(key=lambda x: x[1], reverse=True)

    # Decode raw product IDs
    decoded = [(item_enc.inverse_transform([iid])[0], score) for iid, score in preds[:n]]

    return decoded


# STREAMLIT UI
st.title("📦 Product Recommendation System Dashboard")

# KPIs
col1, col2, col3 = st.columns(3)
col1.metric("👤 Total Users", df['user'].nunique())
col2.metric("📦 Total Products", df['item'].nunique())
col3.metric("⭐ Total Ratings", len(df))

st.write("---")

# Sidebar – user list
st.sidebar.header("Select a User")
user_list = df['user'].unique()
selected_user = st.sidebar.selectbox("Choose User ID", user_list)

# Show how many ratings this user gave
user_rating_count = df[df['user'] == selected_user].shape[0]
st.sidebar.write(f"Ratings by user: **{user_rating_count}**")

# Show user's rating history
st.subheader(f"📄 Ratings Given by User {selected_user}")
user_history = df[df['user'] == selected_user][['item', 'rating']]
st.dataframe(user_history)

# Generate recommendations
st.subheader(f"🎯 Recommendations for User {selected_user}")

recommendations = recommend_for_user(selected_user, n=10)

rec_df = pd.DataFrame(recommendations, columns=["Product ID", "Predicted Rating"])
st.dataframe(rec_df.style.format({"Predicted Rating": "{:.2f}"}))

st.success("Recommendations generated successfully!")
