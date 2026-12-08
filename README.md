# Bot Account Detection on Social Platforms

An end-to-end Machine Learning and Network Analysis system built to detect automated and bot-controlled accounts on social media platforms. This project analyzes profile characteristics, temporal posting patterns, NLP text metrics, and shared-hashtag interaction networks to assign interpretable **0–100 Bot Risk Scores** and detect coordinated account groups.

---

## Project Objectives & Features
* **Account Data Cleaning:** Standardizes timestamps, formats profile metadata, handles missing hashtag entries, and removes duplicate records across 50,000 social media accounts.
* **User Behavior & Posting Pattern Analysis:** Explores posting hour distributions, follower-to-engagement ratios, and verification differences between human and bot accounts.
* **Multi-Dimensional Feature Engineering:**
  * *Temporal & Profile:* Account age, odd-hour posting flags (12 AM – 5 AM), username length, and numeric digit counts.
  * *Behavioral:* Total engagement (retweets + mentions) and engagement-per-follower ratios.
  * *NLP:* Tweet character length, word count, and TF-IDF content rarity/repetition scores.
  * *Graph / Network:* Shared-location frequency and NetworkX graph node degree based on shared hashtag clusters.
* **Supervised Classification & Imbalance Handling:** Trains Logistic Regression and Random Forest models using `SMOTE` oversampling and evaluates performance using **Precision, Recall, F1-Score, and PR-AUC**.
* **Risk Scoring & Coordinated Group Detection:** Outputs a 0–100 risk score, human-readable red-flag indicators for every account, and identifies coordinated hashtag campaigns.
* **Interactive Monitoring Dashboard:** Built with **Streamlit** to filter high-risk accounts, simulate live account risk scores, and inspect coordinated group activity.

---

## Repository Structure

```text
Bot-Account-Detection-on-Social-Platforms/
├── data/
│   ├── bot_detection_data.csv          # Raw dataset (50,000 accounts)
│   ├── cleaned_bot_data.csv            # Output from Notebook 01
│   ├── featured_bot_data.csv           # Output from Notebook 03
│   └── scored_accounts.csv             # Final risk-scored dataset from Notebook 05
├── models/
│   ├── bot_classifier.pkl              # Trained Random Forest classifier
│   └── scaler.pkl                      # Fitted StandardScaler
├── notebooks/
│   ├── 01_data_cleaning.ipynb          # Step 1: Data loading & cleaning
│   ├── 02_eda_behavior_analysis.ipynb  # Step 2: Exploratory behavior & timing analysis
│   ├── 03_feature_engineering.ipynb    # Step 3: Temporal, behavioral, NLP & graph features
│   ├── 04_model_training_eval.ipynb    # Step 4: Model training, SMOTE & PR-AUC evaluation
│   └── 05_risk_scoring_groups.ipynb    # Step 5: Risk scoring, indicators & group detection
├── app.py                              # Step 6: Streamlit monitoring dashboard
├── requirements.txt                    # Python dependencies
└── README.md                           # Project documentation
```

---

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/rutva-m-ptl/Bot-Account-Detection-on-Social-Platforms.git
cd Bot-Account-Detection-on-Social-Platforms
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Jupyter Notebooks (Step-by-Step)
Launch Jupyter Notebook and execute the files inside `notebooks/` in numerical order (`01` through `05`) to generate the cleaned data, engineered features, trained models, and final risk scores:
```bash
jupyter notebook
```

### 4. Launch the Streamlit Dashboard
Once the notebooks have generated the saved model (`models/bot_classifier.pkl`) and scored dataset (`data/scored_accounts.csv`), start the web dashboard:
```bash
streamlit run app.py
```

---

## Evaluation Metrics & Output
* **Model Evaluation:** Precision, Recall, F1-Score, and Precision-Recall Area Under Curve (**PR-AUC**).
* **Risk Categorization:**
  * **High Risk (`70 - 100`):** Strong automated signals (e.g., odd-hour bursts, numeric username patterns, abnormal engagement ratios, shared hashtag clusters).
  * **Medium Risk (`40 - 69`):** Mixed behavioral indicators requiring review.
  * **Low Risk (`0 - 39`):** Consistent with genuine user activity.

---

## Tech Stack
* **Language:** Python 3
* **Data & ML:** Pandas, NumPy, Scikit-Learn, Imbalanced-Learn (SMOTE), Joblib
* **Graph & NLP:** NetworkX, TF-IDF Vectorizer
* **Visualization & Web App:** Matplotlib, Seaborn, Streamlit