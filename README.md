# Eucalyptus Tree Selection Against Soil Erosion (Streamlit App)

- **Course:** YBSB3003 - Programming for Data Science
- **Student Name:** Ayşe Saliha Tekgöz
- **Student Number:** 0515230008
- **GitHub Repository:** [https://github.com/aysetekgoz/datascienceproject](https://github.com/aysetekgoz/datascienceproject)
- **Deployed Streamlit App:** [https://datascienceproject-soilerosion.streamlit.app/](https://datascienceproject-soilerosion.streamlit.app/)

---

## 1. Project Overview

Soil erosion on seasonally dry hillsides threatens agricultural land, water quality, and rural roads. Planting suitable *Eucalyptus* species is a practical biological method for slope stabilization, as long as the selected trees can survive and grow well under local climate conditions.

This Streamlit app covers the complete classification workflow from the course:
1. **Tab 1 - Data Overview:** Problem motivation, dataset preview, shape, data types, summary statistics (`describe(include='all')`), and target class counts.
2. **Tab 2 - Data Visualization:** Scatter Plot, Box Plot across target classes, and Histogram (with KDE), each with a short interpretation.
3. **Tab 3 - Data Pre-processing:** Cleaning an obvious `DBH` data-entry error (`42085 cm`), missing value imputation (median/mode), Pearson correlation heatmap, categorical encoding (`OneHotEncoder`), and a scale check explaining why normalization is not needed for Random Forest.
4. **Tab 4 - Feature Importance & Selection:** Random Forest feature importance and Recursive Feature Elimination (`RFE`) fitted on the training set only, plus top-k vs. full feature accuracy comparison.
5. **Tab 5 - Classification Model:** Leakage-free `RandomForestClassifier` inside a scikit-learn `Pipeline` + `ColumnTransformer` evaluated on a stratified 80/20 train-test split.
6. **Tab 6 - Make a Prediction:** User input form that passes site and tree values through the same trained pipeline to predict the `Utility` class and class probabilities.

---

## 2. Dataset Description & Source

- **Dataset Name:** Eucalyptus Soil Conservation (`eucalyptus`, OpenML ID: 188)
- **Original Creator:** Bruce Bulloch (1992), New Zealand Forest Research Institute
- **Source Link:** [https://www.openml.org/d/188](https://www.openml.org/d/188)
- **License:** Publicly available open dataset on OpenML (from the WEKA Agricultural Datasets collection).
- **Size:** 736 rows (experimental field trial plots in New Zealand's North Island) and 20 columns.
- **Target Variable:** `Utility` - 5-class categorical soil conservation rating (`none`, `low`, `average`, `good`, `best`).
- **Predictors Used (14 features):** `Locality`, `Sp`, `Altitude`, `Rainfall`, `Frosts`, `Year`, `DBH`, `Ht`, `Surv`, `Vig`, `Ins_res`, `Stem_Fm`, `Crown_Fm`, `Brnch_Fm`. (ID and duplicate site-code columns `PMCno`, `Rep`, `Abbrev`, `Map_Ref`, and `Latitude` are excluded from modelling.)

---

## 3. Project Files

- `app.py`: Streamlit web application
- `requirements.txt`: Python packages needed to run and deploy the app
- `data/eucalyptus.csv`: Dataset file downloaded from OpenML
- `README.md`: Project documentation, references, and AI use statement

---

## 4. How to Run Locally

1. Clone the repository and open the project folder:
   ```bash
   git clone https://github.com/aysetekgoz/datascienceproject.git
   cd datascienceproject
   ```
2. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

---

## 5. References

1. Bulloch, B. T. (1992). Eucalyptus Species Selection for Soil Conservation in Seasonally Dry Hill Country - Twelfth Year Assessment. *New Zealand Journal of Forestry Science*, 21(1), 10-31.
2. Thomson, K., & McQueen, R. J. (1996). *Machine Learning Applied to Fourteen Agricultural Datasets*. University of Waikato Research Report.
3. OpenML Dataset Repository - Eucalyptus Dataset (ID: 188): https://www.openml.org/d/188
4. Kartal, E. (2026). *YBSB3003 Programming for Data Science Lecture Notes and Lab Examples* (Data Visualization, Data Pre-processing, Feature Selection, Building Interactive Web Apps with Python), Istanbul University, MIS Department.
5. Scikit-learn Documentation - Pipelines and Composite Estimators (`Pipeline`, `ColumnTransformer`): https://scikit-learn.org/stable/modules/compose.html
6. Streamlit Documentation (`st.tabs`, `st.columns`, `st.form`, `st.cache_data`, `st.cache_resource`): https://docs.streamlit.io

---

## 6. AI Use Statement

In accordance with the course academic integrity rules, **Claude** and **Gemini** were used strictly as helper tools during the development of this project:

- **Tools used:** Claude and Gemini
- **Which parts they were used for:**
  1. *Dataset & domain terminology:* Clarifying forestry trial abbreviations in the OpenML documentation (such as `DBH`, `PMCno`, `Vig`, and `Ins_res`) while deciding which columns are meaningful predictors and which ones are trial IDs or duplicate site codes (`PMCno`, `Rep`, `Abbrev`, `Map_Ref`, `Latitude`).
  2. *Mixed-type `Pipeline` structure (Tab 4 & Tab 5):* Understanding how to combine `SimpleImputer` and `OneHotEncoder(handle_unknown="ignore")` inside `ColumnTransformer` and `Pipeline` (since the example in the project sheet only had numeric columns without missing values) to prevent data leakage.
  3. *Streamlit caching & form components (Tab 6):* Learning how `st.form` and `st.form_submit_button` stop the page from re-running on every slider change, and understanding the difference between `@st.cache_data` and `@st.cache_resource` mentioned in the project tips.
  4. *Debugging errors and warnings:* Understanding the cause of a PyArrow mixed-type conversion error when passing `df.describe(include="all")` into `st.dataframe()`, and fixing a Seaborn deprecation warning (`Passing palette without assigning hue`) in `sns.boxplot`.
  5. *English proofreading:* Checking grammar and wording clarity in my English explanations after interpreting the charts and model outputs myself.
- **How I checked the outputs:**
  - I checked all missing value counts, correlation numbers, and the row 603 data-entry error (`DBH = 42085.0`) directly in Python using `df.describe()`, `df.isnull().sum()`, and `.corr()` on `eucalyptus.csv`.
  - I compared the code structure against our class examples and the official `scikit-learn` and `Streamlit` documentation to make sure I understood every function used.
  - I ran the app locally (`streamlit run app.py`) and tested different low-survival and high-vigour inputs in Tab 6 to verify that the predicted classes and probabilities matched the patterns seen in our visualizations.
