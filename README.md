# 💧 DewMatch

> *Match your skin with the science inside every bottle.*

**DewMatch** is a boutique, NLP-powered skincare recommender built specifically for Indian skincare shoppers. It turns complex INCI ingredient labels into clear, actionable insights—helping users find science-backed dupes in INR (`₹`), decode 1,499+ ingredients, check for active ingredient clashes, and build an AM/PM routine.

### 🌐 Live Demo

**[dewmatch.streamlit.app](https://dewmatch.streamlit.app/)**

---

## 📸 Screenshots

| Landing Page | How It Works |
| :---: | :---: |
| ![Landing Page](screenshots/landing%20page.png) | ![How It Works](screenshots/how%20it%20works.png) |

| Product Search & Explore | Dupe Battle |
| :---: | :---: |
| ![Product Search](screenshots/product%20search.png) | ![Dupe Battle](screenshots/dupe%20battle.png) |

| Decode the Bottle | My Vanity Shelf |
| :---: | :---: |
| ![Decode the Bottle](screenshots/decode%20the%20bottle.png) | ![My Vanity Shelf](screenshots/vanity%20shelf.png) |

| Dupe Savings Swapper |
| :---: |
| ![Dupe Savings](screenshots/dupe%20savings.png) |

---

## ✨ Features

* **Editorial Landing Page:** Full-bleed frosted glass aesthetic with custom inline SVG skincare stickers, smooth CSS motion (`prefers-reduced-motion` friendly), and a blush/periwinkle/lavender palette.
* **Glow Twins & Dupe Finder:** Uses **TF-IDF vectorization** and **cosine similarity** on ingredient lists to rank the closest formula matches. Includes a **Cheaper Dupes Only** toggle to calculate exact savings in `₹` and direct shopping links.
* **Dupe Battle:** Side-by-side comparison of any two products showing ingredient overlap, shared actives, unique ingredients, skin-type rating charts, and exact `₹` savings.
* **Scan Any Label:** Paste the ingredient list from *any* skincare bottle (even if it's not in the catalog) to get color-coded badges (**Actives**, **Hydrators**, **Potential Irritants/Fragrance**), comedogenic flags, and the top 3 closest matching products in the DewMatch catalog.
* **Decode the Bottle (Ingredient Library):** Searchable and filterable encyclopedia of **1,499 INCI ingredients** with safety and function flags (`Active`, `Fungal-Acne Trigger`, `Fragrance`, `EU Allergen`, `Pregnancy Caution`, `Comedogenic 0–5`).
* **My Shelf (AM/PM Routine Builder):**
  * **Auto-Sorting Layering Order Guide:** Organizes saved products from thinnest to thickest (*Cleanser → Toner/Essence → Water-based Serum → Treatment/Retinol → Eye Cream → Moisturizer → Sunscreen → Lip Care*) with wait-time tips.
  * **Active Ingredient Conflict Checker:** Flags known clashes (e.g., *retinoid + AHA/BHA*, *retinoid + vitamin C*, *benzoyl peroxide + retinoid*).
  * **Dupe Savings Swapper:** Calculates total routine cost in `₹` and suggests cheaper, similar swaps with one-click replacement.
  * **Exportable Routine Card:** Download a clean, printable HTML summary of your AM/PM routine.
* **Ingredient Clusters & Review Tea:** Visualizes the product catalog in 2D using **K-Means clustering** and **PCA**, alongside review sentiment themes and skin-type ratings.
* **India-Focused Seasonal Toggle:** Prioritizes lightweight gels and matte sunscreens during *Humid Summer / Monsoon* and ceramide/barrier creams during *Dry Winter*.

---

## 🛠️ Tech Stack

* **Frontend & App Framework:** [Streamlit](https://streamlit.io/) + Custom CSS / Inline SVG
* **Data Processing:** Python, Pandas
* **Machine Learning / NLP:** Scikit-Learn (`TfidfVectorizer`, Cosine Similarity, K-Means, PCA)
* **Data Visualization:** Plotly Express & Graph Objects
* **Imaging:** Pillow (PIL)

---

## 📂 Project Structure

```text
DewMatch/
├── app.py                          # Main Streamlit application
├── prepare_data.py                 # Data preprocessing & ML artifact generator
├── requirements.txt                # Python dependencies
├── assets/
│   └── hero_aura.png               # Landing page hero background
├── screenshots/                    # App screenshots for GitHub README
├── data/
│   ├── processed_products.csv      # Cleaned catalog with clusters & PCA coordinates
│   ├── Skinpro - Skinpro (3).csv   # Real Indian skincare products & shopping URLs
│   └── ingredient-flags.csv        # 1,499 INCI ingredients with safety/function flags
└── models/
    └── top_similar.json            # Precomputed cosine similarity lookup
```

---

## 🚀 Run Locally

1. **Clone the repository:**

   ```bash
   git clone https://github.com/prabhnoor-kaur-nitj/DewMatch.git
   cd DewMatch
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Rebuild processed data & similarity artifacts:**

   ```bash
   python prepare_data.py --demo
   ```

4. **Launch the app:**

   ```bash
   streamlit run app.py
   ```

---

## 📝 Data & Disclaimer

* **Ingredient Flags:** Powered by `ingredient-flags.csv` (1,499 INCI ingredients tailored to Indian skincare).
* **Product Catalog:** Enriched with `Skinpro - Skinpro (3).csv` for real Indian skincare product names, concerns, photos, and shopping links. Some demo prices and ratings are approximate/illustrative.
* **Medical Disclaimer:** DewMatch compares ingredient names—not concentrations or clinical performance. Always check the retailer's label, patch test new products, and consult a dermatologist for medical advice.