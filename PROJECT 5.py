
# ============================================================
# OUTFIT O'CLOCK - COMPLETE MACHINE LEARNING PROJECT
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# ============================================================
# 1. PAGE SETTINGS
# ============================================================

st.set_page_config(
    page_title="Outfit O'Clock",
    page_icon="👗",
    layout="wide"
)

st.title("👗 Outfit O'Clock")

st.write(
    "A Machine Learning project that predicts whether a customer "
    "will buy an outfit and recommends their preferred fashion style."
)


# ============================================================
# 2. CREATE SYNTHETIC DATASET
# ============================================================

@st.cache_data
def create_dataset():

    np.random.seed(42)

    n = 1000

    age = np.random.randint(18, 55, n)

    budget = np.random.randint(1000, 15000, n)

    occasion = np.random.choice(
        ["Wedding", "Party", "Office", "Casual", "Festive"],
        n
    )

    comfort = np.random.randint(1, 6, n)

    weather = np.random.choice(
        ["Sunny", "Rainy", "Cold", "Hot", "Cloudy"],
        n
    )

    trend_score = np.random.randint(1, 11, n)

    previous_purchases = np.random.randint(0, 15, n)

    outfit_price = np.random.randint(500, 16000, n)


    # Preferred Style Generation

    preferred_style = []

    for i in range(n):

        if occasion[i] in ["Wedding", "Festive"]:

            style = "Traditional"

        elif occasion[i] == "Office":

            style = "Formal"

        elif occasion[i] == "Party":

            style = "Sporty" if comfort[i] >= 4 else "Casual"

        else:

            style = "Casual" if comfort[i] >= 3 else "Formal"

        preferred_style.append(style)


    # Purchase Probability

    probability = (
        0.25
        + 0.25 * (budget > outfit_price)
        + 0.08 * (trend_score >= 7)
        + 0.05 * (previous_purchases >= 5)
        + 0.04 * (comfort >= 3)
    )

    probability = np.clip(probability, 0.05, 0.95)

    will_buy = np.random.binomial(1, probability)


    df = pd.DataFrame({

        "Age": age,
        "Budget": budget,
        "Occasion": occasion,
        "Comfort": comfort,
        "Weather": weather,
        "Trend_Score": trend_score,
        "Previous_Purchases": previous_purchases,
        "Outfit_Price": outfit_price,
        "Will_Buy": will_buy,
        "Preferred_Style": preferred_style

    })


    # Adding Missing Values

    for column in ["Budget", "Weather", "Occasion", "Comfort"]:

        missing_indices = np.random.choice(
            df.index,
            size=20,
            replace=False
        )

        df.loc[missing_indices, column] = np.nan

    return df


# ============================================================
# 3. LOAD AND INSPECT DATA
# ============================================================

df = create_dataset()

st.header("1. Dataset Overview")

st.dataframe(df.head(10), use_container_width=True)

st.write("Total rows:", df.shape[0])

st.write("Total columns:", df.shape[1])


col1, col2 = st.columns(2)

with col1:

    st.subheader("Dataset Shape")

    st.write(df.shape)


with col2:

    st.subheader("Missing Values")

    st.dataframe(
        df.isnull().sum().rename("Missing Values")
    )


# ============================================================
# 4. DATA CLEANING
# ============================================================

st.header("2. Data Cleaning")

clean_df = df.copy()


numeric_columns = [

    "Age",
    "Budget",
    "Comfort",
    "Trend_Score",
    "Previous_Purchases",
    "Outfit_Price"

]


categorical_columns = [

    "Occasion",
    "Weather"

]


# Numerical Missing Values - MEDIAN

for column in numeric_columns:

    clean_df[column] = clean_df[column].fillna(
        clean_df[column].median()
    )


# Categorical Missing Values - MODE

for column in categorical_columns:

    clean_df[column] = clean_df[column].fillna(
        clean_df[column].mode()[0]
    )


# Target Missing Values

clean_df["Will_Buy"] = clean_df["Will_Buy"].fillna(
    clean_df["Will_Buy"].mode()[0]
)

clean_df["Preferred_Style"] = clean_df["Preferred_Style"].fillna(
    clean_df["Preferred_Style"].mode()[0]
)


st.success("Missing Values Handled Successfully!")

st.write("Missing Values After Cleaning:")

st.dataframe(
    clean_df.isnull().sum().rename("Missing Values")
)


# ============================================================
# 5. EXPLORATORY DATA ANALYSIS
# ============================================================

st.header("3. Exploratory Data Analysis")


chart_col1, chart_col2 = st.columns(2)


with chart_col1:

    st.subheader("Purchase Distribution")

    purchase_counts = clean_df["Will_Buy"].value_counts().sort_index()

    fig, ax = plt.subplots()

    ax.bar(
        ["Will not buy (0)", "Will buy (1)"],
        purchase_counts.values
    )

    ax.set_ylabel("Number of Customers")

    st.pyplot(fig)

    plt.close(fig)


with chart_col2:

    st.subheader("Preferred Style Distribution")

    style_counts = clean_df["Preferred_Style"].value_counts()

    fig, ax = plt.subplots()

    ax.bar(
        style_counts.index,
        style_counts.values
    )

    ax.set_ylabel("Number of Customers")

    ax.tick_params(axis="x", rotation=20)

    st.pyplot(fig)

    plt.close(fig)


# Budget vs Outfit Price

st.subheader("Budget vs Outfit Price")

fig, ax = plt.subplots()

ax.scatter(
    clean_df["Budget"],
    clean_df["Outfit_Price"],
    alpha=0.5
)

ax.set_xlabel("Budget")

ax.set_ylabel("Outfit Price")

st.pyplot(fig)

plt.close(fig)


# ============================================================
# 6. FEATURES, TARGETS AND PREPROCESSING
# ============================================================

FEATURES = [

    "Age",
    "Budget",
    "Occasion",
    "Comfort",
    "Weather",
    "Trend_Score",
    "Previous_Purchases",
    "Outfit_Price"

]


NUMERIC_FEATURES = [

    "Age",
    "Budget",
    "Comfort",
    "Trend_Score",
    "Previous_Purchases",
    "Outfit_Price"

]


CATEGORICAL_FEATURES = [

    "Occasion",
    "Weather"

]


X = clean_df[FEATURES]

y_buy = clean_df["Will_Buy"]

y_style = clean_df["Preferred_Style"]


# Numerical Preprocessing

numeric_preprocessor = Pipeline(steps=[

    ("imputer", SimpleImputer(strategy="median")),

    ("scaler", StandardScaler())

])


# Categorical Preprocessing

categorical_preprocessor = Pipeline(steps=[

    ("imputer", SimpleImputer(strategy="most_frequent")),

    ("onehot", OneHotEncoder(handle_unknown="ignore"))

])


# Combining Preprocessing

preprocessor = ColumnTransformer(transformers=[

    ("num", numeric_preprocessor, NUMERIC_FEATURES),

    ("cat", categorical_preprocessor, CATEGORICAL_FEATURES)

])


# ============================================================
# 7. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y_buy,
    test_size=0.20,
    random_state=42,
    stratify=y_buy

)


# ============================================================
# 8. LOGISTIC REGRESSION + GRID SEARCH
# ============================================================

st.header("4. Model Training and Hyperparameter Tuning")


base_model = Pipeline(steps=[

    ("preprocessor", preprocessor),

    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))

])


param_grid = {

    "classifier__C": [0.01, 0.1, 1, 10, 100],

    "classifier__class_weight": [None, "balanced"]

}


with st.spinner("Running GridSearchCV..."):

    grid_search = GridSearchCV(

        estimator=base_model,

        param_grid=param_grid,

        cv=5,

        scoring="f1",

        n_jobs=-1

    )

    grid_search.fit(X_train, y_train)


st.subheader("Grid Search Results")

st.write("Best Parameters:", grid_search.best_params_)

st.write(
    "Best F1 Score:",
    round(grid_search.best_score_, 4)
)


# ============================================================
# 9. RANDOMIZED SEARCH
# ============================================================

param_dist = {

    "classifier__C": [0.01, 0.1, 1, 10, 100],

    "classifier__class_weight": [None, "balanced"]

}


with st.spinner("Running RandomizedSearchCV..."):

    random_search = RandomizedSearchCV(

        estimator=base_model,

        param_distributions=param_dist,

        n_iter=8,

        cv=5,

        scoring="f1",

        random_state=42,

        n_jobs=-1

    )

    random_search.fit(X_train, y_train)


st.subheader("Random Search Results")

st.write("Best Parameters:", random_search.best_params_)

st.write(
    "Best F1 Score:",
    round(random_search.best_score_, 4)
)


# Selecting Best Model

if random_search.best_score_ > grid_search.best_score_:

    best_buy_model = random_search.best_estimator_

    selected_model_name = "RandomizedSearchCV"

else:

    best_buy_model = grid_search.best_estimator_

    selected_model_name = "GridSearchCV"


st.info("Selected Model: " + selected_model_name)


# ============================================================
# 10. PURCHASE MODEL EVALUATION
# ============================================================

st.header("5. Purchase Prediction Model Evaluation")


y_pred = best_buy_model.predict(X_test)

y_probability = best_buy_model.predict_proba(X_test)[:, 1]


accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)


metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric("Accuracy", f"{accuracy:.3f}")

metric2.metric("Precision", f"{precision:.3f}")

metric3.metric("Recall", f"{recall:.3f}")

metric4.metric("F1 Score", f"{f1:.3f}")


# ROC AUC

try:

    roc_auc = roc_auc_score(y_test, y_probability)

    st.metric("ROC-AUC Score", f"{roc_auc:.3f}")

except ValueError:

    st.warning("ROC-AUC could not be calculated.")


# Confusion Matrix

st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()

ax.imshow(cm)

ax.set_xlabel("Predicted")

ax.set_ylabel("Actual")

ax.set_xticks([0, 1])

ax.set_yticks([0, 1])


for i in range(2):

    for j in range(2):

        ax.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


st.pyplot(fig)

plt.close(fig)


# Classification Report

with st.expander("Classification Report"):

    report = classification_report(

        y_test,
        y_pred,
        zero_division=0,
        output_dict=True

    )

    st.dataframe(
        pd.DataFrame(report).transpose()
    )


# ============================================================
# 11. PREFERRED STYLE MODEL - ONE VS REST
# ============================================================

st.header("6. Preferred Style Prediction (One-vs-Rest)")


X_style_train, X_style_test, y_style_train, y_style_test = train_test_split(

    X,
    y_style,
    test_size=0.20,
    random_state=42,
    stratify=y_style

)


style_model = Pipeline(steps=[

    ("preprocessor", preprocessor),

    ("classifier", OneVsRestClassifier(

        LogisticRegression(
            max_iter=2000,
            random_state=42
        )

    ))

])


# Train Style Model

with st.spinner("Training One-vs-Rest style classifier..."):

    style_model.fit(X_style_train, y_style_train)


# Predictions

style_pred = style_model.predict(X_style_test)


# Evaluation

style_accuracy = accuracy_score(
    y_style_test,
    style_pred
)

style_precision = precision_score(

    y_style_test,
    style_pred,
    average="weighted",
    zero_division=0

)

style_recall = recall_score(

    y_style_test,
    style_pred,
    average="weighted",
    zero_division=0

)

style_f1 = f1_score(

    y_style_test,
    style_pred,
    average="weighted",
    zero_division=0

)


style_col1, style_col2, style_col3, style_col4 = st.columns(4)

style_col1.metric("Accuracy", f"{style_accuracy:.3f}")

style_col2.metric("Precision", f"{style_precision:.3f}")

style_col3.metric("Recall", f"{style_recall:.3f}")

style_col4.metric("F1 Score", f"{style_f1:.3f}")


# Style Classification Report

with st.expander("Preferred Style Classification Report"):

    style_report = classification_report(

        y_style_test,
        style_pred,
        zero_division=0,
        output_dict=True

    )

    st.dataframe(
        pd.DataFrame(style_report).transpose()
    )


# ============================================================
# 12. USER PREDICTION INTERFACE
# ============================================================

st.header("7. Try Outfit O'Clock")


left, right = st.columns(2)


with left:

    user_age = st.slider(
        "Age",
        18,
        55,
        25
    )


    user_budget = st.number_input(

        "Your Budget (₹)",

        min_value=500,

        max_value=50000,

        value=5000,

        step=500

    )


    user_occasion = st.selectbox(

        "Occasion",

        ["Wedding", "Party", "Office", "Casual", "Festive"]

    )


    user_comfort = st.slider(

        "Comfort Preference",

        1,
        5,
        3

    )


with right:

    user_weather = st.selectbox(

        "Weather",

        ["Sunny", "Rainy", "Cold", "Hot", "Cloudy"]

    )


    user_trend = st.slider(

        "Trend Score",

        1,
        10,
        7

    )


    user_previous = st.number_input(

        "Previous Purchases",

        min_value=0,

        max_value=50,

        value=3

    )


    user_price = st.number_input(

        "Outfit Price (₹)",

        min_value=500,

        max_value=50000,

        value=4000,

        step=500

    )


# Creating User Input DataFrame

user_data = pd.DataFrame([{

    "Age": user_age,

    "Budget": user_budget,

    "Occasion": user_occasion,

    "Comfort": user_comfort,

    "Weather": user_weather,

    "Trend_Score": user_trend,

    "Previous_Purchases": user_previous,

    "Outfit_Price": user_price

}])


# Prediction Button

if st.button("Predict My Outfit"):

    buy_prediction = best_buy_model.predict(user_data)[0]

    buy_probability = best_buy_model.predict_proba(user_data)[0][1]

    style_prediction = style_model.predict(user_data)[0]


    st.subheader("Your Results")


    if buy_prediction == 1:

        st.success("You are likely to BUY this outfit!")

    else:

        st.warning("You may NOT buy this outfit.")


    st.write(
        "Purchase Probability:",
        f"{buy_probability * 100:.2f}%"
    )


    st.write(
        "Recommended Style:",
        style_prediction
    )


    if user_budget < user_price:

        st.info("This outfit is above your stated budget.")

    else:

        st.info("This outfit is within your stated budget.")


# ============================================================
# 13. SAVE TRAINED MODELS
# ============================================================

st.header("8. Save Trained Models")


if st.button("Save Models"):

    joblib.dump(
        best_buy_model,
        "outfit_buy_model.pkl"
    )

    joblib.dump(
        style_model,
        "outfit_style_model.pkl"
    )

    st.success("Both Models Saved Successfully!")

    st.write("1. outfit_buy_model.pkl")

    st.write("2. outfit_style_model.pkl")


# ============================================================
# PROJECT COMPLETED
# ============================================================

st.caption(
    "Outfit O'Clock | Machine Learning Fashion Recommendation Project"
)
