# DewMatch 💧
*Match your skin with the science inside every bottle.*

A skincare recommender using TF-IDF ingredient similarity, K-Means clustering and review keyword analysis.

## Run locally (Python 3.10+)
```bash
cd dewmatch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python prepare_data.py --demo    # synthetic sample data
streamlit run app.py
```

## Use your own data
Indian dataset (prices in ₹, ingredients column required):
```bash
python prepare_data.py --input data/nykaa.csv --reviews data/nykaa_reviews.csv
```
`--reviews` is optional. If your column names differ, add them to `load_indian`.

Sephora files in `data/` (converted prices are not Indian retail prices):
```bash
python prepare_data.py --usd-rate RATE   # today's rupees per US dollar
```
Outputs are `data/processed_products.csv` and `models/top_similar.json`.

## Deploy to Streamlit Community Cloud
1. Run `prepare_data.py` locally.
2. Push the project to GitHub, with the contents of `dewmatch/` at the repository root. Include `.streamlit/` and both output files. `.gitignore` excludes the raw CSVs.
3. At share.streamlit.io, choose **Create app**, select the repository and branch, set the main file to `app.py`, and deploy.

If the output files are missing, the app builds demo data on startup.

## How to read the results
- Similarity reflects ingredient names, not concentrations, formulation quality or effect.
- "Sensitive" is not a skin type in the Sephora reviews. It is inferred from text mentioning "sensitive skin".
- Review themes are frequent distinctive words, not a full sentiment model. "Not sticky" can surface as "sticky".
- Skin type filtering uses ratings from reviewers of that type, so products without such reviews are hidden.
- Dupes are filtered from each product's 15 closest matches, so strict filters can leave fewer results.
- Always check the current ingredient label and patch test. This is not medical advice.
