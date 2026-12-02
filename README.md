# Association Rule Analytics Dashboard

A Streamlit project demonstrating the four learning parts in the BIDM Section 6 material:
1. Core metrics: Support, Confidence and Lift, including an interactive calculator.
2. Mining algorithms: Apriori and FP-Growth, frequent itemsets, closed/maximal patterns and association rules.
3. Practice Lab: short knowledge-check questions and a dataset preview.
4. Market visuals + Python: product support chart, lift heatmap, relationship network and business recommendations.

## Run locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Upload your own dataset
Upload a CSV with one row per product in a transaction. Required columns:
- `transaction_id`
- `item`

Example:
```csv
transaction_id,item
T001,Python Basics
T001,Data Science
T002,SQL Guide
T002,Notebook
```
The app also recognizes common alternatives such as `order_id`/`product`.

## Publish on GitHub
1. Create a new **public** GitHub repository.
2. Upload `app.py`, `requirements.txt`, `README.md`, and `sample_transactions.csv`.
3. Commit the files to the main branch.

## Deploy on Streamlit Community Cloud
1. Sign in at https://share.streamlit.io/ using GitHub.
2. Choose **Create app**.
3. Select your repository, branch (`main`) and main file path (`app.py`).
4. Click **Deploy**.
5. When deployment finishes, copy the generated `*.streamlit.app` URL. This is the Live Deployment link.

## Notes
- This is an educational prototype, not a production fraud/business decision system.
- Association rules show relationships, not causation.
- For a fair comparison, run Apriori and FP-Growth with the same support threshold.
