# app.py
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------
# Streamlit Page Settings
# --------------------------
st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

st.title("📊 Customer Segmentation & Promotion Zone Insights")

# --------------------------
# Load trained dataset with predictions
# --------------------------
@st.cache_data
def load_data():
    return pd.read_csv("customers_with_predictions.csv")

try:
    df = load_data()
    st.success("✅ Loaded customers_with_predictions.csv")
except FileNotFoundError:
    st.error("❌ Run train_and_evaluate.py first to generate customers_with_predictions.csv")
    st.stop()

# --------------------------
# Show dataset preview
# --------------------------
st.subheader("🔍 Dataset Preview")
st.dataframe(df.head())

# --------------------------
# Base Dataset Distribution
# --------------------------
st.subheader("📈 Promotion Zone Distribution (Trained Data)")

# Map numeric labels to readable names
zone_map = {0: "Loyal", 1: "Medium", 2: "High", 3: "Low"}
df["promotion_zone_label"] = df["promotion_zone_pred"].map(zone_map)

zone_counts = df["promotion_zone_label"].value_counts()
col1, col2 = st.columns(2)

with col1:
    st.bar_chart(zone_counts)

with col2:
    fig, ax = plt.subplots()
    zone_counts.plot.pie(autopct="%.1f%%", ax=ax, ylabel="")
    st.pyplot(fig)

# --------------------------
# 🔥 New Graph: Income vs Purchases by Promotion Zone
# --------------------------
st.subheader("💰 Income vs Purchases by Promotion Zone")

if "income" in df.columns and "monetary" in df.columns:
    fig3, ax3 = plt.subplots(figsize=(8,5))
    sns.scatterplot(
        data=df,
        x="income",
        y="monetary",  # purchases column
        hue="promotion_zone_label",
        palette="Set2",
        alpha=0.7,
        ax=ax3
    )
    ax3.set_title("Income vs Purchases (Promotion Zones)")
    ax3.set_xlabel("Customer Income")
    ax3.set_ylabel("Purchases / Spending (Monetary)")
    st.pyplot(fig3)
else:
    st.warning("⚠️ Dataset must contain 'income' and 'monetary' columns to plot this graph.")

# --------------------------
# Upload new CSV for prediction
# --------------------------
st.subheader("📤 Predict Promotion Zones for New Customers")
uploaded_file = st.file_uploader("Upload a CSV file (customer data only)", type=["csv"])

if uploaded_file:
    new_df = pd.read_csv(uploaded_file)
    st.write("📄 Uploaded Data Preview:", new_df.head())

    # Load best model
    best_model = joblib.load("model_RandomForest.pkl")  # update if different model is saved

    # --------------------------
    # Align features with training
    # --------------------------
    rename_map = {
        "Age": "age",
        "AnnualIncome": "income",
        "CustomerID": "customer_id",
        "CustomerType": "customer_type",
        "SpendingScore": "monetary",
        "Frequency": "frequency"
    }
    new_df = new_df.rename(columns=rename_map)

    expected_features = best_model.feature_names_in_
    new_df = new_df.reindex(columns=expected_features, fill_value=0)

    # --------------------------
    # Predict promotion zones
    # --------------------------
    preds = best_model.predict(new_df)
    new_df["promotion_zone_pred"] = preds
    new_df["promotion_zone_label"] = new_df["promotion_zone_pred"].map(zone_map)

    st.success("✅ Predictions Complete")
    st.write(new_df.head())

    # --------------------------
    # Show distribution for uploaded customers
    # --------------------------
    st.subheader("📊 Promotion Zone Distribution (New Customers)")
    new_zone_counts = new_df["promotion_zone_label"].value_counts()

    col3, col4 = st.columns(2)
    with col3:
        st.bar_chart(new_zone_counts)

    with col4:
        fig2, ax2 = plt.subplots()
        new_zone_counts.plot.pie(autopct="%.1f%%", ax=ax2, ylabel="")
        st.pyplot(fig2)

    # --------------------------
    # 📊 New Graph for Uploaded Data
    # --------------------------
    st.subheader("💰 Income vs Purchases (New Customers)")
    if "income" in new_df.columns and "monetary" in new_df.columns:
        fig4, ax4 = plt.subplots(figsize=(8,5))
        sns.scatterplot(
            data=new_df,
            x="income",
            y="monetary",
            hue="promotion_zone_label",
            palette="Set1",
            alpha=0.7,
            ax=ax4
        )
        ax4.set_title("Income vs Purchases (New Customers)")
        ax4.set_xlabel("Customer Income")
        ax4.set_ylabel("Purchases / Spending (Monetary)")
        st.pyplot(fig4)

    # --------------------------
    # Download predictions
    # --------------------------
    st.download_button(
        label="📥 Download Predictions CSV",
        data=new_df.to_csv(index=False),
        file_name="predicted_customers.csv",
        mime="text/csv"
    )
