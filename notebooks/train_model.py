import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.ensemble import (
    RandomForestRegressor,
    StackingRegressor
)

from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ====================================
# LOAD DATASET
# ====================================

df = pd.read_csv(
    "../data/CarPrice_Assignment.csv"
)

# ====================================
# DROP UNNECESSARY COLUMNS
# ====================================

df.drop(
    ["car_ID", "CarName"],
    axis=1,
    inplace=True
)

# ====================================
# LABEL ENCODING
# ====================================

encoders = {}

categorical_cols = df.select_dtypes(
    include="object"
).columns

for col in categorical_cols:

    le = LabelEncoder()

    df[col] = le.fit_transform(
        df[col]
    )

    encoders[col] = le

# ====================================
# FEATURES & TARGET
# ====================================

x = df.drop(
    "price",
    axis=1
)

y = df["price"]

# ====================================
# SPLIT
# ====================================

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# ====================================
# SCALING
# ====================================

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(
    x_train
)

x_test_scaled = scaler.transform(
    x_test
)

# ====================================
# BASE LEARNERS
# ====================================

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

# ====================================
# META LEARNER
# ====================================

meta_model = LinearRegression()

# ====================================
# STACKING REGRESSOR
# ====================================

stacking_model = StackingRegressor(

    estimators=[

        ("rf", rf),

        ("dt", dt),

        ("knn", knn)

    ],

    final_estimator=meta_model
)

# ====================================
# TRAIN MODEL
# ====================================

stacking_model.fit(
    x_train_scaled,
    y_train
)

# ====================================
# EVALUATION
# ====================================

y_pred = stacking_model.predict(
    x_test_scaled
)

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = mean_squared_error(
    y_test,
    y_pred
) ** 0.5

r2 = r2_score(
    y_test,
    y_pred
)

print("\nModel Performance")
print("-" * 30)

print(
    f"MAE  : {mae:.2f}"
)

print(
    f"RMSE : {rmse:.2f}"
)

print(
    f"R²   : {r2:.4f}"
)

# ====================================
# SAVE MODEL
# ====================================

with open(
    "../models/stacking_regressor.pkl",
    "wb"
) as f:

    pickle.dump(
        stacking_model,
        f
    )

# ====================================
# SAVE SCALER
# ====================================

with open(
    "../models/scaler.pkl",
    "wb"
) as f:

    pickle.dump(
        scaler,
        f
    )

# ====================================
# SAVE ENCODERS
# ====================================

with open(
    "../models/encoders.pkl",
    "wb"
) as f:

    pickle.dump(
        encoders,
        f
    )

print(
    "\n✅ Model Saved Successfully"
)