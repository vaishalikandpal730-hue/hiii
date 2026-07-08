# 🛡️ SentinelPay — AI-Powered Digital Payment Fraud Detection

A Streamlit console that wraps a Decision Tree fraud-detection model in a
dark, SOC-dashboard-style UI: live single-transaction scoring, batch CSV
screening, an analytics overview, and model performance insights.

## 1. Project structure

```
fraud-detection-app/
├── app.py                                    # Streamlit app (all pages)
├── Digital_Payment_Fraud_Detection_Dataset.csv
├── requirements.txt
├── .streamlit/config.toml                    # dark theme colors
└── .gitignore
```

The model is trained **inside the app** on startup (and cached with
`st.cache_resource`, so it only trains once per server session — not on
every click). You don't need to ship a separate `.pkl` file, which avoids
scikit-learn version-mismatch errors between your notebook and Streamlit
Cloud.

## 2. Run it locally

```bash
cd fraud-detection-app
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

It opens at `http://localhost:8501`.

## 3. Push to GitHub

```bash
cd fraud-detection-app
git init
git add .
git commit -m "SentinelPay: AI fraud detection dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

## 4. Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with your GitHub account.
2. Click **"New app"**.
3. Pick your repo, branch `main`, and set **Main file path** to `app.py`.
4. Click **Deploy**. First build takes 1–2 minutes.
5. You'll get a public URL like `https://<something>.streamlit.app` — put
   that link at the top of your GitHub repo's README and in your resume/portfolio.

## 5. What makes it look "cybersecurity-grade" (and how to push it further)

The app already includes:
- **Dark SOC-console theme** (near-black background, neon green/blue accents,
  monospace touches) — the visual language security dashboards (SIEMs, fraud
  consoles) actually use, instead of default light Streamlit.
- **A risk gauge** (green → amber → red) for single-transaction scoring,
  so a verdict reads instantly instead of as a plain number.
- **KPI cards** on the overview page (transactions scanned, fraud rate,
  average ticket size) — the "mission control" feel.
- **Batch screening** with row-highlighting for flagged transactions and a
  CSV export, so it behaves like a tool an analyst would actually use.
- **Model Insights tab** with confusion matrix, feature importance, and a
  full classification report — this is what makes it read as an ML project,
  not just a form.

Ideas to push it further, roughly in order of effort:
| Effort | Idea |
|---|---|
| 5 min | Swap the 🛡️ emoji favicon for a custom PNG/SVG logo (`st.set_page_config(page_icon="logo.png")`) |
| 15 min | Add a short GIF/screen-recording of the app to the top of your GitHub README (huge for recruiters skimming repos) |
| 15 min | Add your name/college/LinkedIn in the sidebar footer |
| 30 min | Add a "recent alerts" feed on the Overview page — sample the last N flagged rows from the dataset into a scrolling table |
| 1 hr+ | Swap Decision Tree for a Random Forest/XGBoost + SHAP values for "why was this flagged" explanations per transaction — very strong for a cybersecurity/ML portfolio piece |

## 6. ⚠️ Honest note on model quality

I kept your original pipeline (Decision Tree, same features, same
preprocessing) but added `class_weight="balanced"`. Worth knowing before
you present this: on this dataset the fraud class is only ~6.5% of rows,
and even with balancing the model's **precision/recall on the fraud class
is quite low** — it's mostly picking up noise rather than a strong fraud
signal (this looks like a synthetically generated dataset without a very
learnable pattern). The UI reports these numbers honestly on the "Model
Insights" tab rather than hiding them.

For a stronger project (and a good "future work" slide if this is for
college submission), consider:
- Trying `RandomForestClassifier` or `GradientBoostingClassifier`
- Using SMOTE/oversampling on the training set for the minority class
- Tuning `max_depth`/`min_samples_leaf` via cross-validation
- Checking correlation between features and `fraud_label` — if it's near
  zero everywhere, the labels may be randomly assigned in the source data

None of this blocks you from shipping the UI — the app runs fine and the
"Live Transaction Check" / "Batch Scan" flows work correctly either way.
