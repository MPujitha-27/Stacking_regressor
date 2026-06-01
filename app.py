import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor

# ==================================
# PAGE CONFIG
# ==================================

st.set_page_config(
    page_title="🚗 Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# ==================================
# LOAD MODEL
# ==================================

with open("models/stacking_regressor.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("models/encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

# ==================================
# LOAD DATA
# ==================================

df = pd.read_csv(
    "data/CarPrice_Assignment.csv"
)

df.drop(
    ["car_ID", "CarName"],
    axis=1,
    inplace=True
)

# Encode categorical columns
for col in encoders.keys():

    df[col] = encoders[col].transform(
        df[col]
    )

# ==================================
# FEATURES
# ==================================

x = df.drop(
    "price",
    axis=1
)

y = df["price"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

x_train_scaled = scaler.transform(
    x_train
)

x_test_scaled = scaler.transform(
    x_test
)

# ==================================
# BASE MODELS
# ==================================

rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=8,
    random_state=42
)

dt = DecisionTreeRegressor(
    max_depth=5,
    random_state=42
)

knn = KNeighborsRegressor(
    n_neighbors=5
)

rf.fit(
    x_train_scaled,
    y_train
)

dt.fit(
    x_train_scaled,
    y_train
)

knn.fit(
    x_train_scaled,
    y_train
)

rf_r2 = r2_score(
    y_test,
    rf.predict(x_test_scaled)
)

dt_r2 = r2_score(
    y_test,
    dt.predict(x_test_scaled)
)

knn_r2 = r2_score(
    y_test,
    knn.predict(x_test_scaled)
)

# ==================================
# STACKING METRICS
# ==================================

y_pred = model.predict(
    x_test_scaled
)

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

r2 = r2_score(
    y_test,
    y_pred
)

# ==================================
# HEADER
# ==================================

st.title(
    "🚗 Car Price Prediction using Stacking Regressor"
)

st.markdown("""
### 🤖 Ensemble Learning Project

🌳 Random Forest Regressor

🌲 Decision Tree Regressor

🎯 KNN Regressor

📈 Linear Regression (Meta Learner)
""")

# ==================================
# METRICS
# ==================================

st.subheader(
    "📊 Model Performance Dashboard"
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "📉 MAE",
    f"{mae:.2f}"
)

c2.metric(
    "📉 RMSE",
    f"{rmse:.2f}"
)

c3.metric(
    "🏆 R² Score",
    f"{r2:.3f}"
)

# ==================================
# MODEL COMPARISON
# ==================================

st.subheader(
    "📈 Base Models vs Stacking"
)

fig1, ax1 = plt.subplots(
    figsize=(5,3)
)

models = [
    "RF",
    "DT",
    "KNN",
    "Stacking"
]

scores = [
    rf_r2,
    dt_r2,
    knn_r2,
    r2
]

ax1.bar(
    models,
    scores
)

st.pyplot(fig1)

# ==================================
# FEATURE IMPORTANCE
# ==================================

st.subheader(
    "🔥 Top Features"
)

feature_importance = pd.DataFrame({

    "Feature": x.columns,

    "Importance":
    rf.feature_importances_

})

feature_importance = (
    feature_importance
    .sort_values(
        by="Importance",
        ascending=False
    )
    .head(10)
)

fig2, ax2 = plt.subplots(
    figsize=(6,4)
)

ax2.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

ax2.invert_yaxis()

st.pyplot(fig2)

# ==================================
# ACTUAL VS PREDICTED
# ==================================

st.subheader(
    "🎯 Actual vs Predicted"
)

fig3, ax3 = plt.subplots(
    figsize=(5,4)
)

ax3.scatter(
    y_test,
    y_pred
)

ax3.set_xlabel(
    "Actual Price"
)

ax3.set_ylabel(
    "Predicted Price"
)

st.pyplot(fig3)

# ==================================
# RESIDUAL PLOT
# ==================================

st.subheader(
    "📉 Residual Plot"
)

residuals = y_test - y_pred

fig4, ax4 = plt.subplots(
    figsize=(5,4)
)

ax4.scatter(
    y_pred,
    residuals
)

ax4.axhline(
    y=0,
    linestyle="--"
)

st.pyplot(fig4)

# ==================================
# FUEL TYPE PIE CHART
# ==================================

st.subheader(
    "⛽ Fuel Type Distribution"
)

fuel_counts = (
    pd.read_csv(
        "data/CarPrice_Assignment.csv"
    )["fueltype"]
    .value_counts()
)

fig5, ax5 = plt.subplots(
    figsize=(4,4)
)

ax5.pie(
    fuel_counts,
    labels=fuel_counts.index,
    autopct="%1.1f%%"
)

st.pyplot(fig5)

# ==================================
# STACKING ARCHITECTURE
# ==================================

st.subheader(
    "🧠 Stacking Architecture"
)

st.info("""
🌳 Random Forest

        ↓

🌲 Decision Tree

        ↓

🎯 KNN

        ↓

📈 Linear Regression

        ↓

🚗 Car Price Prediction
""")

# ==================================
# USER INPUT
# ==================================

st.subheader(
    "🚘 Enter Car Details"
)

col1, col2 = st.columns(2)

with col1:

    fueltype = st.selectbox(
        "Fuel Type",
        ["gas", "diesel"]
    )

    aspiration = st.selectbox(
        "Aspiration",
        ["std", "turbo"]
    )

    doornumber = st.selectbox(
        "Doors",
        ["two", "four"]
    )

    carbody = st.selectbox(
        "Car Body",
        [
            "sedan",
            "hatchback",
            "wagon",
            "hardtop",
            "convertible"
        ]
    )

with col2:

    enginesize = st.slider(
        "Engine Size",
        60,
        350,
        120
    )

    horsepower = st.slider(
        "Horsepower",
        40,
        300,
        100
    )

    curbweight = st.slider(
        "Curb Weight",
        1500,
        4500,
        2500
    )

    citympg = st.slider(
        "City MPG",
        10,
        60,
        25
    )

    highwaympg = st.slider(
        "Highway MPG",
        15,
        60,
        30
    )

# ==================================
# PREDICT
# ==================================

if st.button(
    "🚀 Predict Price"
):

    input_df = pd.DataFrame(
        [x.mean()]
    )

    input_df["fueltype"] = encoders["fueltype"].transform(
        [fueltype]
    )[0]

    input_df["aspiration"] = encoders["aspiration"].transform(
        [aspiration]
    )[0]

    input_df["doornumber"] = encoders["doornumber"].transform(
        [doornumber]
    )[0]

    input_df["carbody"] = encoders["carbody"].transform(
        [carbody]
    )[0]

    input_df["enginesize"] = enginesize
    input_df["horsepower"] = horsepower
    input_df["curbweight"] = curbweight
    input_df["citympg"] = citympg
    input_df["highwaympg"] = highwaympg

    scaled_input = scaler.transform(
        input_df
    )

    prediction = model.predict(
        scaled_input
    )[0]

    st.balloons()

    st.success(
        f"💰 Estimated Car Price: ${prediction:,.2f}"
    )

    if prediction < 10000:

        st.success(
            "🟢 Budget Car"
        )

    elif prediction < 25000:

        st.warning(
            "🟡 Mid-Range Car"
        )

    else:

        st.error(
            "🔴 Premium Car"
        )