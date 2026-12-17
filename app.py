# -*- coding: utf-8 -*-
"""
@author: Ayşe Saliha Tekgöz
Course: YBSB3003 - Programming for Data Science Term Project
Dataset: OpenML Eucalyptus Dataset (ID: 188) - https://www.openml.org/d/188
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, confusion_matrix


# ==============================
# Page Configuration
# ==============================
st.set_page_config(
    page_title="Eucalyptus Soil Conservation Classifier",
    layout="wide"
)

st.title("Eucalyptus Tree Selection Against Soil Erosion")
st.write(
    "An interactive data science workflow exploring how environmental site conditions "
    "and tree growth traits determine the soil conservation utility of *Eucalyptus* species."
)


# ==============================
# Constants & Column Definitions
# ==============================
TARGET_COL = "Utility"
CLASS_ORDER = ["none", "low", "average", "good", "best"]

# ID-like and redundant site-code columns excluded from predictive modelling
# (PMCno = seedlot ID, Rep = trial replicate index, Abbrev/Map_Ref/Latitude = site codes already represented by Locality)
EXCLUDED_COLS = ["PMCno", "Rep", "Abbrev", "Map_Ref", "Latitude"]

NUMERIC_PREDICTORS = [
    "Altitude", "Rainfall", "Frosts", "Year",
    "DBH", "Ht", "Surv", "Vig",
    "Ins_res", "Stem_Fm", "Crown_Fm", "Brnch_Fm"
]
CATEGORICAL_PREDICTORS = ["Locality", "Sp"]
ALL_PREDICTORS = CATEGORICAL_PREDICTORS + NUMERIC_PREDICTORS

FEATURE_LABELS = {
    "Locality": "Locality (Region in North Island)",
    "Sp": "Sp (Eucalyptus Species Code)",
    "Altitude": "Altitude (m)",
    "Rainfall": "Annual Rainfall (mm)",
    "Frosts": "Frosts (min temp deg C)",
    "Year": "Year of Planting",
    "DBH": "DBH - Trunk Diameter at Breast Height (cm)",
    "Ht": "Ht - Tree Height (m)",
    "Surv": "Surv - Survival Rate (%)",
    "Vig": "Vig - Tree Vigour Score (0-5)",
    "Ins_res": "Ins_res - Insect Resistance (0-5)",
    "Stem_Fm": "Stem_Fm - Stem Form Score (0-5)",
    "Crown_Fm": "Crown_Fm - Crown Form Score (0-5)",
    "Brnch_Fm": "Brnch_Fm - Branch Form Score (0-5)"
}


# Helper adapted from course material (dataVis.py - addLbls)
def add_bar_labels(ax, y_values):
    for i, val in enumerate(y_values):
        ax.text(i, val, f"{val}", ha="center", va="bottom", fontsize=9)


# ==============================
# Load Dataset
# ==============================
@st.cache_data
def load_data():
    return pd.read_csv("data/eucalyptus.csv")


df_raw = load_data()

# Prepare a copy where the single physically impossible data-entry error (DBH = 42085 cm = 420 m)
# is marked as missing (NaN). Using a fixed physical threshold (> 500 cm) does not learn from the test set.
df_clean_entry = df_raw.copy()
df_clean_entry.loc[df_clean_entry["DBH"] > 500, "DBH"] = np.nan


# ==============================
# Train Leakage-Free Model Pipeline
# ==============================
@st.cache_resource
def build_and_train_model(data):
    X = data[ALL_PREDICTORS].copy()
    y = data[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Pre-processing inside Pipeline + ColumnTransformer (adapted from scikit-learn docs)
    # Fits imputation and one-hot encoding strictly on X_train to prevent data leakage
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_PREDICTORS),
        ("cat", categorical_transformer, CATEGORICAL_PREDICTORS)
    ])

    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    model_pipeline.fit(X_train, y_train)
    y_pred = model_pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    err = 1.0 - acc

    return model_pipeline, X_train, X_test, y_train, y_test, y_pred, acc, err


model, X_train, X_test, y_train, y_test, y_pred, test_acc, test_err = build_and_train_model(df_clean_entry)


@st.cache_data
def run_feature_importance_and_rfe(X_tr, y_tr, X_te, y_te, k_features):
    # Encode categorical features on X_train only so each original predictor gets one clear score/rank
    ord_prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC_PREDICTORS),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
        ]), CATEGORICAL_PREDICTORS)
    ])

    col_names = NUMERIC_PREDICTORS + CATEGORICAL_PREDICTORS
    X_tr_enc = pd.DataFrame(ord_prep.fit_transform(X_tr), columns=col_names)

    # 1. Random Forest Feature Importance (fitted on training set only)
    rf_imp_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_imp_model.fit(X_tr_enc, y_tr)

    # 2. Recursive Feature Elimination - RFE (adapted from featureSelection.py)
    rfe_selector = RFE(
        estimator=RandomForestClassifier(n_estimators=100, random_state=42),
        n_features_to_select=k_features
    )
    rfe_selector.fit(X_tr_enc, y_tr)

    results_df = pd.DataFrame({
        "Feature": col_names,
        "RF_Importance": rf_imp_model.feature_importances_.round(4),
        "RFE_Rank": rfe_selector.ranking_,
        "RFE_Selected": rfe_selector.support_
    }).sort_values(by="RF_Importance", ascending=False).reset_index(drop=True)

    # Compare full model vs selected top-k features using the same leakage-free Pipeline structure
    selected_cols = results_df[results_df["RFE_Selected"]]["Feature"].tolist()
    sel_num = [c for c in selected_cols if c in NUMERIC_PREDICTORS]
    sel_cat = [c for c in selected_cols if c in CATEGORICAL_PREDICTORS]

    transformers = []
    if len(sel_num) > 0:
        transformers.append(("num", SimpleImputer(strategy="median"), sel_num))
    if len(sel_cat) > 0:
        transformers.append((
            "cat",
            Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore"))
            ]),
            sel_cat
        ))

    rfe_pipeline = Pipeline([
        ("preprocessor", ColumnTransformer(transformers)),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    rfe_pipeline.fit(X_tr[selected_cols], y_tr)
    rfe_acc = accuracy_score(y_te, rfe_pipeline.predict(X_te[selected_cols]))

    return results_df, selected_cols, rfe_acc


# ==============================
# Sidebar (Persistent Summary & Model Metrics)
# ==============================
st.sidebar.title("Project Info")
st.sidebar.write("**Student:** Ayşe Saliha Tekgöz")
st.sidebar.write("**Dataset:** OpenML Eucalyptus (ID: 188)")
st.sidebar.write("**Source:** [OpenML Link](https://www.openml.org/d/188)")
st.sidebar.write(f"**Samples:** {df_raw.shape[0]} rows")
st.sidebar.write(f"**Target:** `{TARGET_COL}` (5 classes)")
st.sidebar.write(f"**Predictors Used:** {len(ALL_PREDICTORS)} features")

st.sidebar.markdown("---")
st.sidebar.subheader("Model Performance (Test Set)")
st.sidebar.write("Algorithm: **Random Forest**")
st.sidebar.metric("Test Accuracy", f"{test_acc * 100:.2f}%")
st.sidebar.metric("Test Error Rate (1 - Acc)", f"{test_err * 100:.2f}%")
st.sidebar.caption("Evaluated on a stratified 20% hold-out test set without data leakage.")


# ==============================
# Main Application Tabs
# ==============================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Tab 1 - Data Overview",
    "Tab 2 - Data Visualization",
    "Tab 3 - Data Pre-processing",
    "Tab 4 - Feature Importance & Selection",
    "Tab 5 - Classification Model",
    "Tab 6 - Make a Prediction"
])


# ==============================
# TAB 1: DATA OVERVIEW
# ==============================
with tab1:
    st.header("1. Topic, Dataset & Problem Definition")

    col_info1, col_info2 = st.columns([3, 2])

    with col_info1:
        st.subheader("Why Soil Conservation & Tree Selection Matter Today")
        st.write(
            """
            Hillside soil erosion has become an increasingly urgent environmental problem due to climate change, 
            heavier seasonal rainfall events, and land degradation. Losing fertile topsoil reduces agricultural 
            productivity, damages rural infrastructure, and increases sediment pollution in rivers and reservoirs.

            Planting deep-rooted *Eucalyptus* species on seasonally dry hill country is a practical biological way 
            to stabilize slopes, but different species and seedlots survive and grow very differently depending on 
            local rainfall, frost, and altitude. **Forestry engineers, regional municipalities, watershed managers, 
            and agricultural landowners** can benefit from this classifier by identifying which *Eucalyptus* plantings 
            are likely to deliver `good` or `best` erosion-control utility instead of wasting years on unsuitable trees.
            """
        )

        st.subheader("Dataset Source & Structure")
        st.write(
            """
            - **Dataset Name:** Eucalyptus Soil Conservation Dataset (Bruce Bulloch, 1992)
            - **Source Link:** [OpenML Dataset #188](https://www.openml.org/d/188)
            - **What Each Row Represents:** Each row corresponds to an experimental field-trial plot of a specific 
              *Eucalyptus* species/seedlot planted at a hill-country site in New Zealand's North Island and assessed 
              for its soil conservation value.
            """
        )

    with col_info2:
        st.subheader("Target & Predictive Variables")
        st.write(
            f"""
            - **Target Variable (`{TARGET_COL}`):** Categorical soil-conservation utility rating with 5 classes: 
              `none`, `low`, `average`, `good`, and `best`.
            - **Predictive Variables Used ({len(ALL_PREDICTORS)} attributes):**
              - *Site & Climate:* `Locality`, `Altitude`, `Rainfall`, `Frosts`, `Year`
              - *Species & Growth:* `Sp` (species code), `DBH` (trunk diameter), `Ht` (height), `Surv` (survival %)
              - *Health & Form Scores (0-5):* `Vig` (vigour), `Ins_res` (insect resistance), `Stem_Fm`, `Crown_Fm`, `Brnch_Fm`
            - **Excluded Administrative / ID Columns ({len(EXCLUDED_COLS)}):** `PMCno` (seedlot ID number), `Rep` (replicate number), 
              and duplicate location codes (`Abbrev`, `Map_Ref`, `Latitude`) are excluded from modelling because IDs and 
              redundant site codes do not generalize to new planting decisions.
            """
        )

    st.markdown("---")
    st.subheader("Raw Dataset Preview & Shape")

    c_shape1, c_shape2, c_shape3 = st.columns(3)
    c_shape1.metric("Number of Rows", df_raw.shape[0])
    c_shape2.metric("Total Columns in CSV", df_raw.shape[1])
    c_shape3.metric("Target Classes", df_raw[TARGET_COL].nunique())

    rows_preview = st.slider("Number of rows to preview:", min_value=5, max_value=30, value=10)
    st.dataframe(df_raw.head(rows_preview))

    st.markdown("---")
    col_dt, col_sum = st.columns([1, 2])

    with col_dt:
        st.subheader("Data Types")
        dtypes_table = pd.DataFrame({
            "Column": df_raw.columns,
            "Data Type": df_raw.dtypes.astype(str).values,
            "Role in App": [
                "Target" if c == TARGET_COL else ("Predictor" if c in ALL_PREDICTORS else "Excluded (ID / Site Code)")
                for c in df_raw.columns
            ]
        })
        st.dataframe(dtypes_table, hide_index=True)

    with col_sum:
        st.subheader("Summary Statistics (`describe(include='all')`)")
        summary_all = df_raw.describe(include="all").round(2).fillna("-").astype(str)
        st.dataframe(summary_all)

    st.markdown("---")
    st.subheader("Class Distribution of Target Variable (`Utility`)")

    col_bar, col_counts = st.columns([2, 1])
    class_counts = df_raw[TARGET_COL].value_counts().reindex(CLASS_ORDER)

    with col_bar:
        fig_target, ax_target = plt.subplots(figsize=(7, 4))
        bars = ax_target.bar(
            class_counts.index,
            class_counts.values,
            color=["#d95f5f", "#f0a35e", "#e6d267", "#7bbf7f", "#3b8c6e"],
            edgecolor="black"
        )
        ax_target.set_title("Distribution of Soil Conservation Utility Classes")
        ax_target.set_xlabel("Utility Class")
        ax_target.set_ylabel("Number of Trial Plots")
        add_bar_labels(ax_target, class_counts.values)
        st.pyplot(fig_target)

    with col_counts:
        dist_df = pd.DataFrame({
            "Utility Class": class_counts.index,
            "Count": class_counts.values,
            "Percentage (%)": (class_counts.values / len(df_raw) * 100).round(1)
        })
        st.dataframe(dist_df, hide_index=True)
        st.write(
            "The dataset contains all five ordinal utility categories. `good` (29.1%) and `none` (24.5%) "
            "are the largest groups, while `average` (17.7%), `low` (14.5%), and `best` (14.3%) are smaller "
            "but reasonably balanced, so we use `stratify=y` when splitting the data."
        )


# ==============================
# TAB 2: DATA VISUALIZATION
# ==============================
with tab2:
    st.header("2. Exploratory Data Visualization")
    st.write(
        "Below we explore the numeric predictors using a **Scatter Plot**, a **Box Plot**, and a **Histogram**. "
        "(Note: Row 603 contains a data-entry typo `DBH = 42085 cm`, which is excluded in `DBH` plots so the real "
        "tree diameter range of 0.5-54 cm can be seen clearly.)"
    )

    # --- Chart 1: Scatter Plot ---
    st.markdown("---")
    st.subheader("2.1. Scatter Plot Coloured by Target Class")
    sc_col_plot, sc_col_text = st.columns([3, 2])

    with sc_col_text:
        x_var = st.selectbox("Select X-axis variable:", NUMERIC_PREDICTORS, index=NUMERIC_PREDICTORS.index("Ht"))
        y_var = st.selectbox("Select Y-axis variable:", NUMERIC_PREDICTORS, index=NUMERIC_PREDICTORS.index("DBH"))

        st.markdown("**Interpretation:**")
        st.write(
            """
            This scatter plot displays the relationship between two continuous tree/site measurements across the 
            five `Utility` classes. For the default pair (`Ht` vs `DBH`), we observe a strong positive linear trend 
            (r = 0.77 after removing the single corrupted `42085 cm` entry): taller *Eucalyptus* trees consistently 
            develop wider trunks. More importantly for classification, plots rated `good` and `best` cluster toward 
            the upper-right region (taller and thicker trees), whereas `none` and `low` ratings dominate the 
            lower-left corner, showing that growth size helps separate high-utility plantings from poor ones.
            """
        )

    with sc_col_plot:
        fig_sc, ax_sc = plt.subplots(figsize=(7.5, 4.8))
        sns.scatterplot(
            data=df_clean_entry,
            x=x_var,
            y=y_var,
            hue=TARGET_COL,
            hue_order=CLASS_ORDER,
            palette="viridis",
            alpha=0.8,
            ax=ax_sc
        )
        ax_sc.set_title(f"Scatter Plot: {x_var} vs. {y_var} by Utility Class")
        ax_sc.set_xlabel(FEATURE_LABELS.get(x_var, x_var))
        ax_sc.set_ylabel(FEATURE_LABELS.get(y_var, y_var))
        ax_sc.grid(linestyle="--", alpha=0.4)
        st.pyplot(fig_sc)

    # --- Chart 2: Box Plot ---
    st.markdown("---")
    st.subheader("2.2. Box Plot Across Target Classes")
    bp_col_plot, bp_col_text = st.columns([3, 2])

    with bp_col_text:
        box_var = st.selectbox(
            "Select numeric variable to compare across Utility classes:",
            NUMERIC_PREDICTORS,
            index=NUMERIC_PREDICTORS.index("Vig")
        )
        st.markdown("**Interpretation:**")
        st.write(
            """
            This box plot compares the five-number summary (median, IQR box, whiskers, and outliers) of the selected 
            predictor across the five `Utility` groups. For `Vig` (tree vigour), the median increases step by step 
            across every single class: `1.5` (`none`) -> `2.3` (`low`) -> `3.0` (`average`) -> `3.5` (`good`) -> `4.0` (`best`), 
            and the `none` / `low` boxes barely overlap with the `good` / `best` boxes. Switching to `Surv` (survival rate) 
            also reveals a key rule: `none` plots have a very low median survival (`25%`), whereas `low` through `best` 
            all have `60%-75%` survival, meaning poor survival immediately places a tree into `none`, while vigour and 
            form distinguish the higher classes.
            """
        )

    with bp_col_plot:
        fig_bp, ax_bp = plt.subplots(figsize=(7.5, 4.8))
        sns.boxplot(
            data=df_clean_entry,
            x=TARGET_COL,
            y=box_var,
            hue=TARGET_COL,
            order=CLASS_ORDER,
            hue_order=CLASS_ORDER,
            palette="Set2",
            legend=False,
            ax=ax_bp
        )
        ax_bp.set_title(f"Distribution of {box_var} Across Soil Conservation Utility Classes")
        ax_bp.set_xlabel("Utility Class")
        ax_bp.set_ylabel(FEATURE_LABELS.get(box_var, box_var))
        ax_bp.grid(axis="y", linestyle="--", alpha=0.4)
        st.pyplot(fig_bp)

    # --- Chart 3: Histogram ---
    st.markdown("---")
    st.subheader("2.3. Histogram & Distribution Shape")
    hi_col_plot, hi_col_text = st.columns([3, 2])

    with hi_col_text:
        hist_var = st.selectbox(
            "Select numeric variable for histogram:",
            NUMERIC_PREDICTORS,
            index=NUMERIC_PREDICTORS.index("DBH")
        )
        bins_count = st.slider("Number of histogram bins:", min_value=8, max_value=35, value=18)

        skew_val = df_clean_entry[hist_var].dropna().skew()
        st.write(f"**Observed Skewness (`{hist_var}`):** `{skew_val:.2f}`")
        st.markdown("**Interpretation:**")
        st.write(
            """
            This histogram (with a Kernel Density Estimate curve) shows how values of a single continuous attribute 
            are spread across intervals. For `DBH` (and similarly `Rainfall`), the distribution is moderately 
            **right-skewed** (skewness = 0.98): most trial plots have trunk diameters clustered between 
            8 cm and 22 cm, while a long right tail reaches ~54 cm for fast-growing mature stands. Because several 
            numeric variables are skewed and contain upper-tail outliers, **median imputation** is more reliable 
            than mean imputation when filling missing values in Tab 3.
            """
        )

    with hi_col_plot:
        fig_hi, ax_hi = plt.subplots(figsize=(7.5, 4.5))
        sns.histplot(
            data=df_clean_entry,
            x=hist_var,
            bins=bins_count,
            kde=True,
            color="teal",
            edgecolor="black",
            ax=ax_hi
        )
        ax_hi.set_title(f"Histogram of {hist_var} (with KDE)")
        ax_hi.set_xlabel(FEATURE_LABELS.get(hist_var, hist_var))
        ax_hi.set_ylabel("Frequency")
        ax_hi.grid(axis="y", linestyle="--", alpha=0.4)
        st.pyplot(fig_hi)


# ==============================
# TAB 3: DATA PRE-PROCESSING
# ==============================
with tab3:
    st.header("3. Data Pre-processing & Scale Check")
    st.info(
        "**Note on Data Leakage:** In this tab, pre-processing steps are demonstrated on the dataset so we can "
        "inspect 'before vs. after' tables and correlations. For actual modelling in Tab 5 and predictions in Tab 6, "
        "all data-dependent transformations (`SimpleImputer` and `OneHotEncoder`) are fitted **strictly on the "
        "training set (`X_train`) inside a scikit-learn `Pipeline`**."
    )

    # --- Technique 1: Cleaning Impossible Value & Missing Value Imputation ---
    st.subheader("3.1. Missing Value Detection, Anomaly Cleaning & Imputation")
    st.write(
        """
        **Why this step is needed:**
        1. **Impossible Data-Entry Error in `DBH`:** Inspecting `df.describe()` in Tab 1 revealed a maximum `DBH` of 
           `42085.0 cm` (420.85 meters wide!) at row index `603`, even though the tree height is `17.05 m` and all 
           other trees have `DBH` between `0.58` and `53.86 cm`. This is a clear decimal/recording error, so we treat 
           physically impossible trunk diameters (`DBH > 500 cm`) as missing (`NaN`).
        2. **Missing Field Measurements:** As noted in the OpenML documentation, when a species died out or was not 
           recorded in one replicate at sites such as Morea Station, measurements like `Surv` (94 missing) and `Vig`, 
           `Ins_res`, `Stem_Fm`, `Crown_Fm`, `Brnch_Fm` (69 missing each) were left blank. Since scikit-learn models 
           cannot train on `NaN` values and dropping ~13% of the rows would lose valuable trial data, we impute 
           numeric columns with the **median** (robust against skewed distributions like `DBH` and `Rainfall`) and 
           categorical columns with the **most frequent category (mode)**.
        """
    )

    # Build demonstration imputed dataframe
    df_demo_imputed = df_clean_entry[ALL_PREDICTORS].copy()
    for col in NUMERIC_PREDICTORS:
        df_demo_imputed[col] = df_demo_imputed[col].fillna(df_demo_imputed[col].median())
    for col in CATEGORICAL_PREDICTORS:
        df_demo_imputed[col] = df_demo_imputed[col].fillna(df_demo_imputed[col].mode().iloc[0])

    imp_col1, imp_col2 = st.columns(2)

    with imp_col1:
        st.markdown("**Before Imputation (Missing Counts & Row 603 Anomaly):**")
        missing_before_after = pd.DataFrame({
            "Predictor": ALL_PREDICTORS,
            "Raw Missing": df_raw[ALL_PREDICTORS].isnull().sum().values,
            "Missing (After DBH Typo -> NaN)": df_clean_entry[ALL_PREDICTORS].isnull().sum().values,
            "After Median/Mode Imputation": df_demo_imputed.isnull().sum().values
        })
        st.dataframe(missing_before_after, hide_index=True)

    with imp_col2:
        st.markdown("**Before vs. After Preview on Rows with Missing / Corrupted Values:**")
        sample_indices = [603, 17, 18, 28, 29]
        st.caption("Before (Raw data - notice row 603 `DBH = 42085.0` and `NaN` entries):")
        st.dataframe(df_raw.loc[sample_indices, ["Sp", "DBH", "Ht", "Surv", "Vig", "Crown_Fm"]])

        st.caption("After Cleaning & Median Imputation:")
        st.dataframe(df_demo_imputed.loc[sample_indices, ["Sp", "DBH", "Ht", "Surv", "Vig", "Crown_Fm"]])

    # --- Technique 2: Correlation Analysis & Heatmap ---
    st.markdown("---")
    st.subheader("3.2. Correlation Analysis of Numeric Variables (Seaborn Heatmap)")

    corr_col_plot, corr_col_text = st.columns([3, 2])

    corr_raw_dbh_ht = df_raw["DBH"].corr(df_raw["Ht"])
    corr_clean_matrix = df_clean_entry[NUMERIC_PREDICTORS].corr()
    corr_clean_dbh_ht = corr_clean_matrix.loc["DBH", "Ht"]

    with corr_col_plot:
        fig_hm, ax_hm = plt.subplots(figsize=(9, 6.5))
        sns.heatmap(
            corr_clean_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            linewidths=0.5,
            square=True,
            ax=ax_hm
        )
        ax_hm.set_title("Pearson Correlation Heatmap of Numeric Predictors")
        st.pyplot(fig_hm)

    with corr_col_text:
        st.markdown("**Why we check correlations & What we observe:**")
        st.write(
            f"""
            1. **Before vs. After Cleaning `DBH`:** In the raw uncleaned file, the single `DBH = 42085` outlier 
               distorted the Pearson correlation between `DBH` and `Ht` down to **`{corr_raw_dbh_ht:.2f}`**. After 
               converting that corrupted value to `NaN`, the true biological correlation jumps to **`{corr_clean_dbh_ht:.2f}`**!
            2. **Strongly Related Growth Pairs:** Tree height (`Ht`) is strongly correlated with trunk diameter 
               `DBH` (`0.77`) and vigour `Vig` (`0.59`), while `Vig` also correlates moderately with insect resistance 
               `Ins_res` (`0.52`).
            3. **Redundant Form Variables:** The three visual form scores - `Stem_Fm` & `Crown_Fm` (`0.72`), 
               `Crown_Fm` & `Brnch_Fm` (`0.70`), and `Stem_Fm` & `Brnch_Fm` (`0.56`) - show high positive correlation. 
               This indicates partial redundancy, which explains why Recursive Feature Elimination (RFE) in Tab 4 can 
               drop `Brnch_Fm` without hurting classification accuracy.
            """
        )

    # --- Technique 3: Categorical Variable Encoding ---
    st.markdown("---")
    st.subheader("3.3. Encoding of Categorical Predictors (`Locality` and `Sp`)")
    st.write(
        """
        **Why this step is needed:** `Locality` (8 geographic regions) and `Sp` (27 *Eucalyptus* species codes) are 
        nominal categorical variables with no natural numeric ordering. Machine learning estimators in scikit-learn 
        require numeric matrices, so we apply **One-Hot Encoding** (`OneHotEncoder(handle_unknown='ignore')` inside 
        our `Pipeline`, demonstrated below with `pd.get_dummies`). Using `handle_unknown='ignore'` ensures that if an 
        unseen category ever appears during testing, the encoder safely outputs zeros instead of crashing.
        """
    )

    enc_col1, enc_col2 = st.columns(2)
    with enc_col1:
        st.markdown("**Before Encoding (Categorical Columns Preview):**")
        st.write(f"Shape of categorical subset: `{df_demo_imputed[CATEGORICAL_PREDICTORS].shape}`")
        st.dataframe(df_demo_imputed[CATEGORICAL_PREDICTORS].head(6))

    with enc_col2:
        df_ohe_demo = pd.get_dummies(df_demo_imputed[CATEGORICAL_PREDICTORS], dtype=int)
        st.markdown("**After One-Hot Encoding (Binary Dummy Columns Preview):**")
        st.write(f"Shape after One-Hot Encoding: `{df_ohe_demo.shape}` (8 localities + 27 species = 35 binary columns)")
        st.dataframe(df_ohe_demo.iloc[:6, :8])

    # --- Scale Check ---
    st.markdown("---")
    st.subheader("3.4. Scale Check & Normalization Decision")

    scale_col1, scale_col2 = st.columns([3, 2])
    with scale_col1:
        scale_summary = df_clean_entry[NUMERIC_PREDICTORS].agg(["min", "median", "mean", "max", "std"]).T.round(2)
        scale_summary["Range (Max - Min)"] = (scale_summary["max"] - scale_summary["min"]).round(2)
        st.dataframe(scale_summary)

    with scale_col2:
        st.markdown("**Decision: Normalization is NOT applied in our final model**")
        st.write(
            """
            **Reason:** Examining the table on the left shows that our numeric attributes have very different 
            scales - for example, `Year` is around `1980-1986`, `Rainfall` is between `850-1750 mm`, `Altitude` is 
            `70-300 m`, and `Surv` is `1.5-100%`, whereas tree form and vigour scores (`Vig`, `Stem_Fm`, `Crown_Fm`) 
            only range from `0` to `5`.

            If we used a distance-based model like **k-Nearest Neighbors (k-NN)**, `Rainfall` and `Altitude` 
            would dominate the distance calculations, so `StandardScaler` or `MinMaxScaler` would be required. 
            However, we selected **Random Forest (`RandomForestClassifier`)** in Tab 5. Because decision trees split 
            one feature at a time using threshold rules (Gini impurity), tree-based models are not affected by feature 
            scales, so normalization is not needed in our pipeline.
            """
        )


# ==============================
# TAB 4: FEATURE IMPORTANCE & SELECTION
# ==============================
with tab4:
    st.header("4. Feature Importance & Feature Selection")
    st.write(
        """
        To see which predictive variables contribute most to predicting `Utility`, we apply two feature selection 
        methods from class **only on the training set (`X_train`, 588 rows)** to prevent data leakage:
        1. **Embedded Method - Random Forest Feature Importance (`feature_importances_`):** Measures how much each 
           feature reduces Gini impurity across the 100 trees. It fits our mixed numeric and categorical dataset well.
        2. **Wrapper Method - Recursive Feature Elimination (`RFE`):** Repeatedly trains a Random Forest and removes 
           the weakest feature step by step until the top-k features remain.
        """
    )

    k_select = st.slider(
        "Select number of top features (k) for RFE comparison:",
        min_value=5,
        max_value=len(ALL_PREDICTORS),
        value=8
    )

    fi_df, rfe_selected_cols, rfe_test_acc = run_feature_importance_and_rfe(
        X_train, y_train, X_test, y_test, k_select
    )

    fi_col_chart, fi_col_table = st.columns([3, 2])

    with fi_col_chart:
        fig_fi, ax_fi = plt.subplots(figsize=(8, 5.2))
        bar_colors = ["#2b8cbe" if sel else "#bdbdbd" for sel in fi_df["RFE_Selected"]]
        ax_fi.barh(fi_df["Feature"][::-1], fi_df["RF_Importance"][::-1], color=bar_colors[::-1], edgecolor="black")
        ax_fi.set_title(f"Random Forest Feature Importances on Training Set (Blue = Top-{k_select} RFE Selected)")
        ax_fi.set_xlabel("Gini Importance Score")
        ax_fi.set_ylabel("Predictive Variable")
        ax_fi.grid(axis="x", linestyle="--", alpha=0.4)
        st.pyplot(fig_fi)

    with fi_col_table:
        st.markdown("**Sorted Feature Ranking (Training Set):**")
        st.dataframe(fi_df, hide_index=True)

    st.markdown("---")
    comp_col1, comp_col2 = st.columns([2, 3])

    with comp_col1:
        st.subheader("Feature Selection Accuracy Check")
        acc_comp_df = pd.DataFrame({
            "Feature Set": [f"All {len(ALL_PREDICTORS)} Predictors", f"Top-{k_select} RFE Predictors"],
            "Test Accuracy (%)": [round(test_acc * 100, 2), round(rfe_test_acc * 100, 2)],
            "Test Error Rate (%)": [round(test_err * 100, 2), round((1 - rfe_test_acc) * 100, 2)]
        })
        st.dataframe(acc_comp_df, hide_index=True)
        st.caption(f"RFE Top-{k_select} features: `{', '.join(rfe_selected_cols)}`")

    with comp_col2:
        st.subheader("Interpretation of the Ranking & Note on PCA")
        st.write(
            """
            - **Most Important Predictors:** Both Random Forest importance and RFE show that **`Vig` (tree vigour)** 
              is the strongest predictor (~17.8% importance), followed by **`Ht` (height)**, **`DBH` (trunk diameter)**, 
              **`Surv` (survival rate)**, **`Crown_Fm`**, and **`Stem_Fm`**. This makes sense for soil erosion control 
              and matches our Tab 2 charts: trees must survive on the hillside, grow strong trunks/roots, and form a 
              healthy canopy to protect the soil.
            - **Least Important / Redundant Predictors:** **`Frosts`** (~1.2%) and **`Altitude`** (~3.6%) have the lowest 
              scores because frost values in this dataset only take two close values (`-3` and `-2` deg C). Also, RFE 
              removes `Brnch_Fm` early while keeping `Crown_Fm` and `Stem_Fm`, which matches our Tab 3 heatmap where 
              these three form variables were strongly correlated (`r = 0.70-0.72`).
            - **Why PCA Was Not Used:** Our dataset has 14 predictors (not hundreds of columns), and combining original 
              tree traits into principal components (`PC1`, `PC2`) makes the features harder to interpret without helping 
              a tree-based model. Since all 14 features give slightly better test accuracy (`64.86%` vs `63.51%` for Top-8), 
              we keep the 14 predictors in our final model.
            """
        )


# ==============================
# TAB 5: CLASSIFICATION MODEL
# ==============================
with tab5:
    st.header("5. Classification Model (Random Forest Pipeline)")

    mod_col_main, mod_col_metrics = st.columns([3, 2])

    with mod_col_main:
        st.subheader("Model Design & Leakage-Free Training Setup")
        st.write(
            """
            - **Train / Test Split:** `80%` Training set (`588` rows) and `20%` Test set (`148` rows), using 
              `random_state=42` and `stratify=y` so all 5 `Utility` classes keep their proportions.
            - **Why We Chose Random Forest (`RandomForestClassifier`):**
              1. Our dataset mixes continuous variables (`Ht`, `DBH`, `Surv`, `Rainfall`), 0-5 ratings (`Vig`, `Crown_Fm`), 
                 and one-hot encoded categories (`Locality`, `Sp`). Random Forest handles mixed feature types and non-linear 
                 patterns better than k-NN.
              2. Training `100` decision trees (`n_estimators=100`) reduces variance (overfitting) compared to a single tree.
              3. As explained in our **Tab 3 Scale Check**, Random Forest is not sensitive to different feature scales, 
                 so normalization is not needed.
            - **No Data Leakage:** All pre-processing steps (`SimpleImputer` and `OneHotEncoder`) are placed inside a 
              `ColumnTransformer` and scikit-learn `Pipeline`. Calling `model.fit(X_train, y_train)` learns medians, 
              modes, and category lists **only from `X_train`** and applies them unchanged to `X_test` and Tab 6 inputs.
            """
        )

        with st.expander("View Leakage-Free Pipeline Structure Used in Code"):
            st.code(
                """X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), NUMERIC_PREDICTORS),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), CATEGORICAL_PREDICTORS)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)""",
                language="python"
            )

    with mod_col_metrics:
        st.subheader("Test Set Performance")
        m_c1, m_c2 = st.columns(2)
        m_c1.metric("Accuracy (Test Set)", f"{test_acc * 100:.2f}%")
        m_c2.metric("Error Rate (1 - Acc)", f"{test_err * 100:.2f}%")

        st.write(
            f"""
            On the unseen 148-plot test set, the model achieves **{test_acc * 100:.2f}% accuracy** 
            (error rate: **{test_err * 100:.2f}%**) across **5 classes** (where random guessing would yield ~20%, 
            and always predicting the majority class `good` would only yield 29.1%).
            """
        )

        # Confusion Matrix plot
        cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
        fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.2))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_ORDER,
            yticklabels=CLASS_ORDER,
            ax=ax_cm
        )
        ax_cm.set_title("Confusion Matrix on Test Set")
        ax_cm.set_xlabel("Predicted Utility Class")
        ax_cm.set_ylabel("Actual Utility Class")
        st.pyplot(fig_cm)
        st.caption(
            "Most misclassifications occur between adjacent ordinal levels (e.g., `good` vs `best` or `average` vs `good`), "
            "while `none` plots are separated with high reliability."
        )


# ==============================
# TAB 6: MAKE A PREDICTION
# ==============================
with tab6:
    st.header("6. Make a Soil Conservation Utility Prediction")
    st.write(
        "Enter the site conditions and *Eucalyptus* growth/form measurements below. When you click **Predict Utility**, "
        "your input is passed directly to the trained `Pipeline` (`model.predict()`), applying the exact same "
        "training-set pre-processing steps without data leakage."
    )

    pred_form_col, pred_result_col = st.columns([3, 2])

    with pred_form_col:
        with st.form("prediction_form"):
            st.subheader("Enter Site & Tree Characteristics")
            f_col1, f_col2 = st.columns(2)

            locality_options = sorted(df_raw["Locality"].dropna().unique().tolist())
            sp_options = sorted(df_raw["Sp"].dropna().unique().tolist())

            with f_col1:
                in_locality = st.selectbox("Locality (Region):", locality_options, index=0)
                in_sp = st.selectbox(
                    "Eucalyptus Species Code (Sp):",
                    sp_options,
                    index=sp_options.index("re") if "re" in sp_options else 0
                )
                in_altitude = st.number_input("Altitude (m):", min_value=50, max_value=600, value=160, step=10)
                in_rainfall = st.number_input("Annual Rainfall (mm):", min_value=500, max_value=2500, value=1080, step=25)
                in_frosts = st.selectbox("Minimum Frosts (deg C):", [-3, -2], index=0)
                in_year = st.slider("Year of Planting:", min_value=1980, max_value=1986, value=1982)
                in_surv = st.slider("Survival Rate - Surv (%):", min_value=0.0, max_value=100.0, value=75.0, step=1.0)

            with f_col2:
                in_dbh = st.number_input("Trunk Diameter - DBH (cm):", min_value=0.5, max_value=80.0, value=16.5, step=0.5)
                in_ht = st.number_input("Tree Height - Ht (m):", min_value=1.0, max_value=30.0, value=10.5, step=0.5)
                in_vig = st.slider("Vigour Score - Vig (0-5):", min_value=0.5, max_value=5.0, value=3.5, step=0.1)
                in_ins = st.slider("Insect Resistance - Ins_res (0-5):", min_value=0.0, max_value=5.0, value=3.0, step=0.1)
                in_stem = st.slider("Stem Form - Stem_Fm (0-5):", min_value=0.0, max_value=5.0, value=3.2, step=0.1)
                in_crown = st.slider("Crown Form - Crown_Fm (0-5):", min_value=0.0, max_value=5.0, value=3.5, step=0.1)
                in_brnch = st.slider("Branch Form - Brnch_Fm (0-5):", min_value=0.0, max_value=5.0, value=3.0, step=0.1)

            submitted = st.form_submit_button("Predict Soil Conservation Utility")

    with pred_result_col:
        st.subheader("Model Reliability & Prediction Output")
        r_m1, r_m2 = st.columns(2)
        r_m1.metric("Model Test Accuracy", f"{test_acc * 100:.2f}%")
        r_m2.metric("Model Test Error", f"{test_err * 100:.2f}%")

        if submitted:
            user_input_df = pd.DataFrame([{
                "Locality": in_locality,
                "Sp": in_sp,
                "Altitude": in_altitude,
                "Rainfall": in_rainfall,
                "Frosts": in_frosts,
                "Year": in_year,
                "DBH": in_dbh,
                "Ht": in_ht,
                "Surv": in_surv,
                "Vig": in_vig,
                "Ins_res": in_ins,
                "Stem_Fm": in_stem,
                "Crown_Fm": in_crown,
                "Brnch_Fm": in_brnch
            }])

            pred_class = model.predict(user_input_df)[0]
            pred_probs = model.predict_proba(user_input_df)[0]
            model_classes = list(model.classes_)

            prob_map = {cls: pred_probs[model_classes.index(cls)] for cls in CLASS_ORDER}

            if pred_class in ["good", "best"]:
                st.success(f"Predicted Soil Conservation Utility: **{pred_class.upper()}**")
            elif pred_class == "average":
                st.info(f"Predicted Soil Conservation Utility: **{pred_class.upper()}**")
            else:
                st.warning(f"Predicted Soil Conservation Utility: **{pred_class.upper()}**")

            st.markdown("**Predicted Class Probabilities:**")
            prob_df = pd.DataFrame({
                "Utility Class": CLASS_ORDER,
                "Probability (%)": [round(prob_map[c] * 100, 1) for c in CLASS_ORDER]
            })
            st.dataframe(prob_df, hide_index=True)

            fig_pr, ax_pr = plt.subplots(figsize=(5.5, 3.2))
            ax_pr.bar(
                prob_df["Utility Class"],
                prob_df["Probability (%)"],
                color=["#d95f5f", "#f0a35e", "#e6d267", "#7bbf7f", "#3b8c6e"],
                edgecolor="black"
            )
            ax_pr.set_ylim(0, 105)
            ax_pr.set_ylabel("Probability (%)")
            ax_pr.set_title("Random Forest Class Probability Distribution")
            add_bar_labels(ax_pr, prob_df["Probability (%)"].values)
            st.pyplot(fig_pr)
        else:
            st.info("Adjust the parameters on the left and click **Predict Soil Conservation Utility** to see the prediction and class probabilities.")
