"""DewMatch offline pipeline. Usage: python prepare_data.py --demo | --input FILE [--reviews FILE] | --usd-rate RATE"""
import argparse, json, re
from urllib.parse import quote_plus
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

ROOT = Path(__file__).parent
DATA, MODELS = ROOT / "data", ROOT / "models"
SKINS = ["dry", "oily", "combination", "normal", "sensitive"]
STOP = list(ENGLISH_STOP_WORDS | set("skin product products use used using really just like love im ive dont "
            "didnt doesnt face feel feels did does got good great bad tried try day make makes made".split()))
THEMES = {
    "Hydration & Humectants": ["glycerin", "hyaluron", "butylene glycol", "propanediol", "betaine", "trehalose"],
    "Exfoliating Acids": ["glycolic", "lactic acid", "salicylic", "mandelic", "gluconolactone"],
    "Barrier Repair": ["ceramide", "cholesterol", "phytosphingosine", "panthenol"],
    "Brightening & Antioxidants": ["ascorb", "niacinamide", "arbutin", "tocopherol", "ferulic"],
    "Retinoids & Peptides": ["retin", "peptide", "bakuchiol"],
    "Rich Emollients & Oils": ["butter", "seed oil", "fruit oil", "squalane", "caprylic"],
    "Sun Protection": ["zinc oxide", "titanium dioxide", "avobenzone", "octocrylene", "homosalate"],
    "Cleansing Surfactants": ["cocoyl", "cocamidopropyl", "glucoside", "sulfonate", "laureth sulfate"],
}

def tokenize(raw):
    """Turn a messy Sephora ingredient string into clean, unique ingredient names."""
    if not isinstance(raw, str):
        return []
    text = re.sub(r"(['\"])[^'\"]*:\s*\1", ",", raw.lower())    # set headers such as 'Cream:'
    text = re.sub(r"\([^()]*\)|\*|\+", " ", text)
    text = re.sub(r"[\[\]{}'\"]", ",", text)
    out = []
    for part in re.split(r",(?!\d)|;|•|\.\s|\n", text):
        t = re.sub(r"\s+", " ", part).strip(" .-_")
        if not 2 < len(t) <= 60 or ":" in t or part.strip().startswith("-"):
            continue
        if re.match(r"(water|aqua|eau)\b", t):
            t = "water"
        elif re.match(r"(parfum|fragrance)\b", t):
            t = "fragrance"
        out.append(t)
    return list(dict.fromkeys(out))

def aggregate_reviews(chunks):
    """Stream review chunks into per-product stats while keeping memory small."""
    totals, texts = [], {}
    for c in chunks:
        c = c.dropna(subset=["product_id", "rating"]).copy()
        body = c["review_text"].fillna("").astype(str)
        c["n"] = 1
        c["rating_sum"] = c["rating"]
        c["positive"] = (c["rating"] >= 4).astype(int)
        c["negative"] = (c["rating"] <= 2).astype(int)
        c["rec_n"] = c["is_recommended"].notna().astype(int)
        c["rec"] = c["is_recommended"].fillna(0)
        stype = c["skin_type"].astype(str).str.lower()
        for s in SKINS:
            # Sephora has no "sensitive" skin_type, so detect it from the review text.
            mask = body.str.contains("sensitive skin", case=False) if s == "sensitive" else stype.eq(s)
            c[f"n_{s}"] = mask.astype(int)
            c[f"sum_{s}"] = c["rating"].where(mask, 0)
        cols = ["n", "rating_sum", "positive", "negative", "rec_n", "rec"] + [f"{a}_{s}" for a in ("n", "sum") for s in SKINS]
        totals.append(c.groupby("product_id")[cols].sum())
        for pid, rating, t in zip(c["product_id"], c["rating"], body):
            if t and rating != 3:
                bucket = texts.setdefault(pid, ([], []))[0 if rating >= 4 else 1]
                if len(bucket) < 150:
                    bucket.append(t[:600])
    if not totals:
        return pd.DataFrame(columns=["product_id"])
    g = pd.concat(totals).groupby(level=0).sum()
    res = pd.DataFrame(index=g.index)
    res["n_reviews"] = g["n"]
    res["review_rating"] = g["rating_sum"] / g["n"]
    res["pct_recommend"] = 100 * g["rec"] / g["rec_n"].replace(0, np.nan)
    res["pct_positive"] = 100 * g["positive"] / g["n"]
    res["pct_negative"] = 100 * g["negative"] / g["n"]
    for s in SKINS:
        res[f"n_{s}"] = g[f"n_{s}"]
        res[f"rating_{s}"] = g[f"sum_{s}"] / g[f"n_{s}"].replace(0, np.nan)
    for i, col in enumerate(["pos_keywords", "neg_keywords"]):
        docs = pd.Series({p: " . ".join(b[i]) for p, b in texts.items() if b[i]}, dtype=object)
        res[col] = ""
        if docs.empty:
            continue
        vec = TfidfVectorizer(stop_words=STOP, ngram_range=(1, 2), max_features=8000, sublinear_tf=True,
                              token_pattern=r"(?u)\b[a-z]{3,}\b")
        X = vec.fit_transform(docs)
        words = vec.get_feature_names_out()
        for row, pid in enumerate(docs.index):
            r = X[row]
            res.loc[pid, col] = "|".join(words[j] for j in r.indices[np.argsort(r.data)[::-1][:8]])
    return res.rename_axis("product_id").reset_index()

def load_sephora(usd_rate):
    path = DATA / "product_info.csv"
    if not path.exists():
        raise SystemExit("data/product_info.csv not found. Add the Kaggle files or run with --demo.")
    p = pd.read_csv(path, low_memory=False)
    p = p[p["primary_category"].astype(str).str.lower().str.replace(" ", "") == "skincare"].copy()
    p["price_inr"] = (pd.to_numeric(p["price_usd"], errors="coerce") * usd_rate).round()
    ids = set(p["product_id"])
    cols = {"product_id", "rating", "is_recommended", "skin_type", "review_text"}

    def chunks():
        for f in sorted(DATA.glob("reviews_*.csv")):
            print("Reading", f.name)
            for c in pd.read_csv(f, usecols=lambda x: x in cols, chunksize=50_000, low_memory=False):
                yield c.reindex(columns=list(cols))[lambda d: d["product_id"].isin(ids)]
    return p, aggregate_reviews(chunks())

def pick(d, *names, default=np.nan):
    """Return the first column whose name matches, ignoring case, spaces and underscores."""
    norm = {re.sub(r"[^a-z]", "", c.lower()): c for c in d.columns}
    for n in names:
        if n in norm:
            return d[norm[n]]
    return pd.Series(default, index=d.index)

def number(x):
    """Parse values such as '₹1,299' or 'Rs. 499'."""
    found = x.astype(str).str.extract(r"(\d[\d,]*(?:\.\d+)?)")[0]
    return pd.to_numeric(found.str.replace(",", ""), errors="coerce")

def load_indian(path, review_path=None):
    """Load a Nykaa / Purplle / Amazon India style CSV. Prices must already be in rupees."""
    d = pd.read_csv(path, low_memory=False)
    p = pd.DataFrame(index=d.index)
    p["product_name"] = pick(d, "productname", "name", "producttitle", "title")
    p["brand_name"] = pick(d, "brandname", "brand")
    p["price_inr"] = number(pick(d, "priceinr", "saleprice", "discountedprice", "sellingprice", "price", "mrp"))
    p["rating"] = number(pick(d, "rating", "productrating", "avgrating", "averagerating"))
    p["secondary_category"] = pick(d, "secondarycategory", "category", "producttype")
    p["tertiary_category"] = pick(d, "tertiarycategory", "subcategory", "producttype", "category")
    p["ingredients"] = pick(d, "ingredients", "ingredient", "ingredientlist")
    p["buy_url"] = pick(d, "url", "producturl", "link", "buyurl")
    p["product_id"] = pick(d, "productid", "id", "asin", "sku", default=None).fillna(pd.Series(d.index, index=d.index)).astype(str)
    p = p.dropna(subset=["product_name", "ingredients"])
    text = p["secondary_category"].astype(str) + " " + p["tertiary_category"].astype(str) + " " + p["product_name"].astype(str)
    p = p[~text.str.contains(r"shampoo|conditioner|hair|lipstick|mascara|foundation|perfume|nail", case=False)]
    if p.empty:
        raise SystemExit("No skincare rows with a product name and ingredients. Check the CSV columns.")

    chunks = []
    if review_path:
        r = pd.read_csv(review_path, low_memory=False)
        ids = pick(r, "productid", "asin", "sku", default=None)
        if ids.isna().all():
            lookup = dict(zip(p["product_name"], p["product_id"]))
            ids = pick(r, "productname", "producttitle", "name").map(lookup)
        c = pd.DataFrame({"product_id": ids.astype(str),
            "rating": number(pick(r, "rating", "reviewrating", "stars")),
            "review_text": pick(r, "reviewtext", "review", "reviewcontent", "text", default=""),
            "skin_type": pick(r, "skintype"),
            "is_recommended": pd.to_numeric(pick(r, "isrecommended", "recommended"), errors="coerce")})
        chunks = [c[c["product_id"].isin(p["product_id"])]]
    return p, aggregate_reviews(chunks)

# brand | product | approx. price in ₹ | category | subcategory | illustrative key ingredients
CATALOG = """
Minimalist|10% Niacinamide Face Serum|599|Treatments|Serum|Niacinamide, Zinc PCA, Aloe Barbadensis Leaf Juice
Minimalist|2% Salicylic Acid Face Serum|549|Treatments|Serum|Salicylic Acid, Butylene Glycol, Propanediol
Minimalist|10% Vitamin C Face Serum|699|Treatments|Serum|Ethyl Ascorbic Acid, Centella Asiatica Extract, Propanediol
Minimalist|SPF 50 Sunscreen|399|Sunscreen|Face Sunscreen|Zinc Oxide, Octocrylene, Niacinamide
Plum|Green Tea Pore Cleansing Face Wash|345|Cleansers|Face Wash|Camellia Sinensis Leaf Extract, Glycolic Acid, Cocamidopropyl Betaine
Plum|Green Tea Alcohol-Free Toner|390|Treatments|Toner|Camellia Sinensis Leaf Extract, Glycolic Acid, Witch Hazel Extract
Plum|E-Luminence Deep Moisturizing Creme|575|Moisturizers|Cream|Tocopherol, Shea Butter, Sunflower Seed Oil
Dot & Key|Watermelon Cooling Sunscreen SPF 50|445|Sunscreen|Face Sunscreen|Zinc Oxide, Avobenzone, Watermelon Extract, Sodium Hyaluronate
Dot & Key|Barrier Repair Ceramide Moisturizer|445|Moisturizers|Cream|Ceramide NP, Sodium Hyaluronate, Panthenol
Dot & Key|Vitamin C + E Moisturizer|495|Moisturizers|Cream|Ethyl Ascorbic Acid, Tocopherol, Niacinamide
The Derma Co|1% Hyaluronic Sunscreen Aqua Gel|499|Sunscreen|Face Sunscreen|Zinc Oxide, Octocrylene, Sodium Hyaluronate
The Derma Co|2% Salicylic Acid Face Wash|349|Cleansers|Face Wash|Salicylic Acid, Cocamidopropyl Betaine, Coco-Glucoside
The Derma Co|10% Niacinamide Serum|549|Treatments|Serum|Niacinamide, Zinc PCA, Propanediol
Cetaphil India|Gentle Skin Cleanser|355|Cleansers|Face Wash|Niacinamide, Panthenol, Cocamidopropyl Betaine
Cetaphil India|Moisturising Cream|575|Moisturizers|Cream|Sweet Almond Seed Oil, Niacinamide, Panthenol, Tocopherol
Simple|Kind To Skin Refreshing Face Wash|325|Cleansers|Face Wash|Panthenol, Cocamidopropyl Betaine, Tocopherol
Simple|Hydrating Light Moisturiser|415|Moisturizers|Lotion|Panthenol, Tocopherol, Caprylic/Capric Triglyceride
Neutrogena|Hydro Boost Water Gel|999|Moisturizers|Gel|Sodium Hyaluronate, Dimethicone, Trehalose
Neutrogena|Oil-Free Acne Wash|649|Cleansers|Face Wash|Salicylic Acid, Cocamidopropyl Betaine, Sodium Laureth Sulfate
Cosrx|Advanced Snail 96 Mucin Essence|1450|Treatments|Essence|Snail Secretion Filtrate, Sodium Hyaluronate, Betaine, Panthenol
Cosrx|Low pH Good Morning Gel Cleanser|750|Cleansers|Face Wash|Tea Tree Leaf Oil, Cocamidopropyl Betaine, Betaine Salicylate
Cosrx|AHA/BHA Clarifying Toner|1150|Treatments|Toner|Glycolic Acid, Betaine Salicylate, Willow Bark Water
Laneige|Water Sleeping Mask|2400|Moisturizers|Sleeping Mask|Trehalose, Sodium Hyaluronate, Squalane, Fragrance
Laneige|Cream Skin Refiner|2300|Treatments|Toner|Camellia Sinensis Leaf Water, Ceramide NP, Betaine
Clinique|Moisture Surge 100H|3400|Moisturizers|Gel|Sodium Hyaluronate, Trehalose, Aloe Barbadensis Leaf Water
Clinique|Dramatically Different Moisturizing Gel|3100|Moisturizers|Gel|Butylene Glycol, Sodium Hyaluronate, Urea
Forest Essentials|Light Day Lotion Lavender & Neroli|1875|Moisturizers|Lotion|Sweet Almond Seed Oil, Aloe Vera Extract, Lavender Oil, Neroli Oil
Forest Essentials|Soundarya Radiance Cream|4500|Moisturizers|Cream|Cow Ghee, Saffron Extract, Sweet Almond Seed Oil, Shea Butter
Kama Ayurveda|Kumkumadi Miraculous Beauty Fluid|2995|Treatments|Face Oil|Sesame Seed Oil, Saffron Extract, Sandalwood Oil
Re'equil|Ultra Matte Dry Touch Sunscreen SPF 50|695|Sunscreen|Face Sunscreen|Zinc Oxide, Titanium Dioxide, Octocrylene, Silica
Re'equil|Ceramide & Hyaluronic Acid Moisturiser|415|Moisturizers|Cream|Ceramide NP, Sodium Hyaluronate, Cholesterol
Fixderma|Shadow SPF 50+ Gel|499|Sunscreen|Face Sunscreen|Titanium Dioxide, Avobenzone, Octocrylene, Silica
Fixderma|Salyzap Face Gel|325|Treatments|Gel|Salicylic Acid, Lactic Acid, Zinc PCA
Foxtale|0.15% Retinol Night Serum|599|Treatments|Serum|Retinol, Squalane, Palmitoyl Tripeptide-1
Foxtale|Hydrating Moisturizer with Ceramides|445|Moisturizers|Cream|Ceramide NP, Sodium Hyaluronate, Niacinamide
Aqualogica|Glow+ Dewy Sunscreen SPF 50|449|Sunscreen|Face Sunscreen|Avobenzone, Octocrylene, Papaya Extract, Ethyl Ascorbic Acid
Aqualogica|Hydrate+ Silky Sunscreen SPF 50|249|Sunscreen|Face Sunscreen|Avobenzone, Octocrylene, Coconut Water, Sodium Hyaluronate
Bioderma|Sensibio H2O Micellar Water|1199|Cleansers|Micellar Water|PEG-6 Caprylic/Capric Glycerides, Cucumber Fruit Extract, Mannitol
Bioderma|Sebium Foaming Gel|1150|Cleansers|Face Wash|Sodium Cocoamphoacetate, Sodium Laureth Sulfate, Zinc Sulfate
Minimalist|2% Alpha Arbutin Serum|549|Treatments|Serum|Alpha Arbutin, Sodium Hyaluronate, Propanediol
Minimalist|0.3% Retinol Face Serum|599|Treatments|Serum|Retinol, Squalane, Tocopherol
Minimalist|Hyaluronic Acid 2% + B5 Serum|599|Treatments|Serum|Sodium Hyaluronate, Panthenol, Propanediol
Minimalist|5% Lactic Acid Peeling Serum|599|Treatments|Chemical Exfoliant|Lactic Acid, Sodium Hyaluronate, Propanediol
The Derma Co|Vitamin C Face Serum|599|Treatments|Serum|Ethyl Ascorbic Acid, Sodium Hyaluronate, Tocopherol
Plum|15% Vitamin C Face Serum|720|Treatments|Serum|L-Ascorbic Acid, Sodium Hyaluronate, Tocopherol
Dot & Key|Cica Niacinamide Cooling Gel|495|Moisturizers|Gel Cream|Centella Asiatica Extract, Niacinamide, Sodium Hyaluronate
Foxtale|10% Vitamin C Serum|599|Treatments|Serum|Ethyl Ascorbic Acid, Niacinamide, Ferulic Acid
Dr. Sheth's|Centella & Hyaluronic Sunscreen Gel SPF 50|499|Sunscreen|Face Sunscreen|Centella Asiatica Extract, Sodium Hyaluronate, Octocrylene, Avobenzone
Dr. Sheth's|Ceramide & Vitamin C Moisturizer|599|Moisturizers|Gel Cream|Ceramide NP, Ethyl Ascorbic Acid, Sodium Hyaluronate
Deconstruct|2% Salicylic Acid Serum|449|Treatments|Serum|Salicylic Acid, Niacinamide, Propanediol
Deconstruct|Daily Sunscreen Gel SPF 50|499|Sunscreen|Face Sunscreen|Octocrylene, Avobenzone, Niacinamide
Suganda|10% Niacinamide Face Serum|449|Treatments|Serum|Niacinamide, Zinc PCA, Propanediol
Conscious Chemist|Hydrating Sunscreen SPF 50|499|Sunscreen|Face Sunscreen|Sodium Hyaluronate, Octocrylene, Avobenzone
CeraVe India|Foaming Facial Cleanser|1099|Cleansers|Face Wash|Niacinamide, Ceramide NP, Ceramide AP, Cholesterol, Sodium Hyaluronate, Cocamidopropyl Hydroxysultaine
CeraVe India|Moisturising Lotion|1250|Moisturizers|Lotion|Ceramide NP, Ceramide AP, Cholesterol, Phytosphingosine, Sodium Hyaluronate
Beauty of Joseon|Relief Sun Rice + Probiotics SPF 50+|1450|Sunscreen|Face Sunscreen|Oryza Sativa Bran Extract, Niacinamide, Octocrylene
Beauty of Joseon|Glow Serum Propolis + Niacinamide|1450|Treatments|Serum|Niacinamide, Propolis Extract, Panthenol
Beauty of Joseon|Radiance Cleansing Balm|1450|Cleansers|Cleansing Oil|Caprylic/Capric Triglyceride, Tocopherol, Squalane
Klairs|Supple Preparation Facial Toner|1500|Treatments|Toner|Sodium Hyaluronate, Panthenol, Betaine
Klairs|Freshly Juiced Vitamin Drop|1600|Treatments|Serum|Ascorbic Acid, Tocopherol, Sodium Hyaluronate
Innisfree|Green Tea Seed Serum|1900|Treatments|Serum|Camellia Sinensis Leaf Extract, Sodium Hyaluronate, Betaine
Innisfree|Super Volcanic Pore Clay Mask|1400|Masks & Exfoliants|Clay Mask|Kaolin, Bentonite, Glycerin
Laneige|Lip Sleeping Mask|1950|Eye & Lip Care|Lip Mask|Shea Butter, Squalane, Tocopherol
Neutrogena|Hydro Boost Eye Gel-Cream|1099|Eye & Lip Care|Eye Cream|Sodium Hyaluronate, Glycerin, Dimethicone
Re'equil|Sheer Zinc Mineral Sunscreen SPF 50|750|Sunscreen|Mineral Sunscreen|Zinc Oxide, Titanium Dioxide, Niacinamide
Simple|Kind To Skin Micellar Water|399|Cleansers|Micellar Water|Panthenol, Glycerin, Tocopherol
Neutrogena|Ultra Sheer Dry-Touch Sunscreen SPF 50+|599|Sunscreen|Face Sunscreen|Avobenzone, Homosalate, Octocrylene
Minimalist|Salicylic Acid 2% Face Cleanser|349|Cleansers & Face Washes|Gel Cleanser|Salicylic Acid, Cocamidopropyl Betaine, Coco-Glucoside
Cetaphil India|Oily Skin Cleanser|420|Cleansers & Face Washes|Gel Cleanser|Sodium Laureth Sulfate, Panthenol, Tocopherol
Neutrogena|Deep Clean Foaming Facial Cleanser|449|Cleansers & Face Washes|Foaming Cleanser|Cocamidopropyl Betaine, Sodium Laureth Sulfate, Glycerin
CeraVe India|Hydrating Facial Cleanser|1099|Cleansers & Face Washes|Gentle Cream Cleanser|Ceramide NP, Ceramide AP, Cholesterol, Sodium Hyaluronate
Re'equil|Ceramide & Hyaluronic Acid Gentle Cleanser|349|Cleansers & Face Washes|Gentle Cream Cleanser|Ceramide NP, Sodium Hyaluronate, Panthenol, Coco-Glucoside
Cosrx|Hyaluronic Acid Hydra Power Essence|1199|Toners & Essences|Hydrating Toner & Essence|Sodium Hyaluronate, Betaine, Panthenol
Paula's Choice|Skin Perfecting 2% BHA Liquid Exfoliant|3300|Toners & Essences|Exfoliating AHA/BHA Toner|Salicylic Acid, Camellia Sinensis Leaf Extract, Methylpropanediol
The Ordinary|Glycolic Acid 7% Toning Solution|1100|Toners & Essences|Exfoliating AHA/BHA Toner|Glycolic Acid, Aloe Barbadensis Leaf Juice, Glycerin
Cosrx|Centella Water Alcohol-Free Toner|1100|Toners & Essences|Soothing Cica Toner|Centella Asiatica Extract, Betaine, Panthenol
Mamaearth|Rose Water Toner|249|Toners & Essences|Soothing Cica Toner|Rosa Damascena Flower Water, Glycerin, Panthenol
Skin1004|Madagascar Centella Toning Toner|1500|Toners & Essences|Soothing Cica Toner|Centella Asiatica Extract, Betaine, Panthenol
Purito|Centella Unscented Toner|1200|Toners & Essences|Soothing Cica Toner|Centella Asiatica Extract, Sodium Hyaluronate, Panthenol
The Derma Co|2% Salicylic Acid Serum|549|Serums & Treatments|Salicylic Acid Serum|Salicylic Acid, Niacinamide, Propanediol
The Derma Co|0.3% Retinol Serum|599|Serums & Treatments|Retinol Serum|Retinol, Squalane, Tocopherol
The Ordinary|Retinol 0.5% in Squalane|1250|Serums & Treatments|Retinol Serum|Retinol, Squalane, Caprylic/Capric Triglyceride
The Ordinary|Alpha Arbutin 2% + Hyaluronic Acid|1000|Serums & Treatments|Pigmentation Serum|Alpha Arbutin, Sodium Hyaluronate, Glycerin
Deconstruct|Tranexamic Acid 2% Serum|499|Serums & Treatments|Pigmentation Serum|Tranexamic Acid, Niacinamide, Propanediol
Dr. Sheth's|Kojic Acid Brightening Serum|549|Serums & Treatments|Pigmentation Serum|Kojic Acid, Alpha Arbutin, Sodium Hyaluronate
The Derma Co|1% Hyaluronic Acid Serum|499|Serums & Treatments|Hyaluronic Acid Serum|Sodium Hyaluronate, Panthenol, Propanediol
L'Oreal Paris|Revitalift Hyaluronic Acid Serum|999|Serums & Treatments|Hyaluronic Acid Serum|Sodium Hyaluronate, Glycerin, Dimethicone
Minimalist|Multi-Peptide Serum|699|Serums & Treatments|Peptide & Snail Mucin Serum|Palmitoyl Tripeptide-1, Acetyl Hexapeptide-8, Sodium Hyaluronate
Cosrx|The 6 Peptide Skin Booster Serum|1500|Serums & Treatments|Peptide & Snail Mucin Serum|Acetyl Hexapeptide-8, Palmitoyl Tripeptide-1, Betaine
The Ordinary|Multi-Peptide + HA Serum|1700|Serums & Treatments|Peptide & Snail Mucin Serum|Palmitoyl Tripeptide-1, Sodium Hyaluronate, Glycerin
Mizon|Snail Repair Intensive Ampoule|1699|Serums & Treatments|Peptide & Snail Mucin Serum|Snail Secretion Filtrate, Panthenol, Sodium Hyaluronate
Olay|Regenerist Micro-Sculpting Night Cream|1399|Moisturizers & Gel Creams|Sleeping & Night Cream|Niacinamide, Palmitoyl Pentapeptide-4, Glycerin
Kiehl's|Midnight Recovery Cream|4200|Moisturizers & Gel Creams|Sleeping & Night Cream|Squalane, Lavandula Angustifolia Oil, Glycerin
Neutrogena|Rapid Wrinkle Repair Night Cream|1599|Moisturizers & Gel Creams|Sleeping & Night Cream|Retinol, Sodium Hyaluronate, Glycerin
Ponds|Age Miracle Night Cream|849|Moisturizers & Gel Creams|Sleeping & Night Cream|Retinol, Niacinamide, Dimethicone
Dot & Key|Vitamin C + E Super Bright Sunscreen SPF 50|495|Sunscreens|Dewy & Glow|Ethyl Ascorbic Acid, Tocopherol, Octocrylene, Avobenzone
Foxtale|Glow Sunscreen SPF 50|499|Sunscreens|Dewy & Glow|Niacinamide, Octocrylene, Avobenzone, Sodium Hyaluronate
Isntree|Hyaluronic Acid Watery Sun Gel SPF 50+|1200|Sunscreens|Dewy & Glow|Sodium Hyaluronate, Octocrylene, Avobenzone
Bioderma|Photoderm Mineral SPF 50+|1850|Sunscreens|Mineral & Sensitive|Zinc Oxide, Titanium Dioxide, Squalane
Conscious Chemist|Mineral Sunscreen SPF 50|549|Sunscreens|Mineral & Sensitive|Zinc Oxide, Titanium Dioxide, Niacinamide
Bioderma|Photoderm Tinted SPF 50+|1800|Sunscreens|Tinted SPF|Zinc Oxide, Titanium Dioxide, Iron Oxides
La Roche-Posay|Anthelios UVMune 400 Tinted SPF 50+|2300|Sunscreens|Tinted SPF|Titanium Dioxide, Iron Oxides, Glycerin
Fixderma|Shadow Tinted SPF 50+ Cream|599|Sunscreens|Tinted SPF|Titanium Dioxide, Iron Oxides, Octocrylene
Sugar|Hello Sunshine Tinted Sunscreen SPF 50|599|Sunscreens|Tinted SPF|Zinc Oxide, Iron Oxides, Tocopherol
Minimalist|Caffeine 5% + PGA Under Eye Serum|549|Eye & Lip Care|Eye Creams & Serums|Caffeine, Polyglutamic Acid, Propanediol
Clinique|All About Eyes|3500|Eye & Lip Care|Eye Creams & Serums|Caffeine, Sodium Hyaluronate, Glycerin
Dot & Key|Watermelon Under Eye Cream|495|Eye & Lip Care|Eye Creams & Serums|Sodium Hyaluronate, Caffeine, Niacinamide
Nivea|Original Care Lip Balm|180|Eye & Lip Care|Lip Balms & Sleeping Masks|Shea Butter, Tocopherol, Squalane
Vaseline|Lip Therapy Rosy Lips|199|Eye & Lip Care|Lip Balms & Sleeping Masks|Tocopherol, Squalane, Shea Butter
Laneige|Lip Glowy Balm|1950|Eye & Lip Care|Lip Balms & Sleeping Masks|Shea Butter, Squalane, Tocopherol
L'Oreal Paris|Pure Clay Mask Purify & Mattify|599|Masks & Exfoliants|Clay Masks|Kaolin, Glycerin, Salicylic Acid
Aztec Secret|Indian Healing Clay Mask|1199|Masks & Exfoliants|Clay Masks|Bentonite, Kaolin
Kiehl's|Rare Earth Deep Pore Cleansing Masque|3300|Masks & Exfoliants|Clay Masks|Kaolin, Bentonite, Glycerin
The Ordinary|AHA 30% + BHA 2% Peeling Solution|1200|Masks & Exfoliants|Chemical Exfoliants & Peels|Glycolic Acid, Lactic Acid, Salicylic Acid
Cosrx|AHA 7 Whitehead Power Liquid|1100|Masks & Exfoliants|Chemical Exfoliants & Peels|Glycolic Acid, Lactic Acid, Betaine
Paula's Choice|Skin Perfecting 8% AHA Gel|3400|Masks & Exfoliants|Chemical Exfoliants & Peels|Glycolic Acid, Aloe Barbadensis Leaf Juice, Glycerin
Laneige|Cica Sleeping Mask|2300|Masks & Exfoliants|Hydrating & Overnight Masks|Centella Asiatica Extract, Squalane, Sodium Hyaluronate
Cosrx|Ultimate Nourishing Rice Overnight Spa Mask|1500|Masks & Exfoliants|Hydrating & Overnight Masks|Oryza Sativa Bran Extract, Niacinamide, Betaine
Clinique|Moisture Surge Overnight Mask|3400|Masks & Exfoliants|Hydrating & Overnight Masks|Sodium Hyaluronate, Trehalose, Squalane
"""

def search_url(brand, name):
    return "https://www.nykaa.com/search/result/?q=" + quote_plus(f"{brand} {name}")

SUBCATS = {
    "Cleansers & Face Washes": ["Gel Cleanser", "Foaming Cleanser", "Gentle Cream Cleanser", "Micellar & Oil Cleanser"],
    "Toners & Essences": ["Hydrating Toner & Essence", "Exfoliating AHA/BHA Toner", "Soothing Cica Toner"],
    "Serums & Treatments": ["Vitamin C Serum", "Niacinamide Serum", "Salicylic Acid Serum", "Retinol Serum", "Pigmentation Serum",
                            "Hyaluronic Acid Serum", "Peptide & Snail Mucin Serum"],
    "Moisturizers & Gel Creams": ["Gel & Oil-Free", "Barrier Repair & Ceramide", "Rich Cream & Oil", "Sleeping & Night Cream"],
    "Sunscreens": ["Dewy & Glow", "Matte & Oil-Free", "Mineral & Sensitive", "Tinted SPF"],
    "Eye & Lip Care": ["Eye Creams & Serums", "Lip Balms & Sleeping Masks"],
    "Masks & Exfoliants": ["Clay Masks", "Chemical Exfoliants & Peels", "Hydrating & Overnight Masks"],
}
NOBASE = ("Face Oil", "Toner", "Cleansing Oil", "Lip Mask", "Lip Balms & Sleeping Masks")

def refine(cat, name, sub, actives):
    """Map a loose subcategory label to one of the fixed subcategories. Exact labels pass through."""
    if sub in SUBCATS.get(cat, []):
        return sub
    t = f"{name} {sub} {actives}".lower()
    has = lambda *keys: any(k in t for k in keys)
    opts = SUBCATS[cat]
    if cat == "Cleansers & Face Washes":
        return opts[3] if has("micellar", "cleansing") else opts[1] if has("foaming", "laureth sulfate", "cocoyl") \
            else opts[2] if has("ceramide", "kind to skin", "gentle skin", "cream") else opts[0]
    if cat == "Toners & Essences":
        return opts[1] if has("glycolic", "salicylic", "lactic", "aha") else opts[2] if has("centella", "rosa damascena", "rose water", "witch hazel") else opts[0]
    if cat == "Serums & Treatments":
        for i, keys in [(0, ("ascorb",)), (3, ("retinol", "bakuchiol")), (2, ("salicylic",)), (4, ("arbutin", "kojic", "tranexamic", "azelaic")),
                        (1, ("niacinamide",)), (6, ("peptide", "snail")), (5, ("hyaluron",))]:
            if has(*keys):
                return opts[i]
        return opts[5]
    if cat == "Moisturizers & Gel Creams":
        return opts[3] if has("sleeping", "night") else opts[1] if has("ceramide", "barrier") else opts[0] if has("gel", "oil-free") else opts[2]
    if cat == "Sunscreens":
        return opts[3] if has("tinted") else opts[0] if has("dewy", "glow") else \
            opts[2] if has("mineral") or ("zinc oxide" in t and "titanium dioxide" in t) else opts[1]
    if cat == "Eye & Lip Care":
        return opts[1] if has("lip") else opts[0]
    return opts[1] if has("peel", "exfoliant") else opts[0] if has("clay") else opts[2]

def final_cat(cat, sub):
    if sub == "Face Oil":
        return "Moisturizers & Gel Creams"
    if sub in ("Toner", "Essence"):
        return "Toners & Essences"
    if sub in ("Sleeping Mask", "Clay Mask", "Chemical Exfoliant"):
        return "Masks & Exfoliants"
    return {"Treatments": "Serums & Treatments", "Sunscreen": "Sunscreens", "Cleansers": "Cleansers & Face Washes",
            "Moisturizers": "Moisturizers & Gel Creams"}.get(cat, cat)

def make_demo():
    """Real product names with illustrative ingredients and SYNTHETIC ratings and reviews."""
    rng = np.random.default_rng(42)
    products, reviews = [], []
    for i, line in enumerate(CATALOG.strip().splitlines()):
        brand, name, price, cat, sub, actives = line.split("|")
        pid, quality = f"D{i:02d}", rng.uniform(3.7, 4.5)
        base = "" if sub in NOBASE else "Water, Glycerin, "
        cat = final_cat(cat, sub)
        sub = refine(cat, name, sub, actives)
        products.append(dict(product_id=pid, product_name=name, brand_name=brand, price_inr=int(price),
            rating=round(quality, 1), secondary_category=cat, tertiary_category=sub, ingredients=base + actives, buy_url=search_url(brand, name)))
        for _ in range(60):
            r = int(np.clip(round(rng.normal(quality, 1)), 1, 5))
            text = rng.choice(["Lightweight texture that absorbs quickly, comfortable in humid weather.",
                               "Gentle and smooth on my sensitive skin, nice soft finish."] if r >= 4 else
                              ["Sticky in humid weather and caused breakouts.",
                               "Stinging and redness on my sensitive skin, greasy finish."])
            reviews.append(dict(product_id=pid, rating=r, is_recommended=int(r >= 4),
                                skin_type=rng.choice(SKINS[:4]), review_text=text))
    return pd.DataFrame(products), aggregate_reviews([pd.DataFrame(reviews)])

BRANDS = ["The Derma Co", "Dot & Key", "Dr. Sheth's", "Dr.Sheth's", "Forest Essentials", "Kama Ayurveda", "Conscious Chemist", "Beauty of Joseon",
          "La Roche-Posay", "Paula's Choice", "The Ordinary", "The True Therapy", "La Pink", "Re'equil", "Cetaphil", "CeraVe", "Minimalist", "Plum",
          "Simple", "Neutrogena", "Cosrx", "Laneige", "Clinique", "Fixderma", "Foxtale", "Aqualogica", "Bioderma", "Deconstruct", "Suganda", "Mamaearth",
          "Himalaya", "Mcaffeine", "Dermabay", "Tattvalogy", "Ethiglo", "Tvaksh", "Pratha", "BeBodywise", "MFine", "Nivea", "Ponds", "Olay", "Lakme", "Biotique", "Sebamed", "Venusia"]

def name_key(text):
    """Order-free word set, so only the same words (ignoring size and filler) count as a match."""
    t = re.sub(r"\d+\s*(ml|gm|g)\b", " ", str(text).lower().replace("moisturiser", "moisturizer"))
    return frozenset(re.findall(r"[a-z0-9]+", t)) - {"the", "face", "with", "and", "for"}

def infer_category(name):
    t = name.lower()
    for cat, pattern in [("Cleansers & Face Washes", r"face ?wash|cleans|micellar"), ("Sunscreens", r"spf|sun ?screen|sun ?block|\bsun\b"),
                         ("Masks & Exfoliants", r"mask|peel|exfoli|scrub|multani|clay"), ("Eye & Lip Care", r"\beyes?\b|\blips?\b"),
                         ("Toners & Essences", r"toner|essence|\bmist\b|rose ?water"), ("Serums & Treatments", r"serum|ampoule|drops"),
                         ("Moisturizers & Gel Creams", r"moist|cream|creme|lotion|gel\b|face oil")]:
        if re.search(pattern, t):
            return cat, refine(cat, name, "", "")
    return "Other", "Unsorted"

def tags(value):
    return "|".join(dict.fromkeys(x.strip().capitalize() for x in str(value).split(",") if x.strip() and x.strip().lower() != "nan"))

def add_skinpro(out):
    """Attach real links, photos and tags to matching products; append the rest without inventing data."""
    for c in ["pic_url", "skin_tags", "concern_tags"]:
        out[c] = ""
    files = sorted(DATA.glob("Skinpro*.csv"))
    if not files:
        print("Note: no data/Skinpro*.csv found, so the catalog was not enriched.")
        return out
    index = {}
    for i, r in out.iterrows():
        index[name_key(f"{r.brand_name} {r.product_name}")] = i
        index.setdefault(name_key(r.product_name), i)
    new, matched = {}, 0
    for n, r in pd.read_csv(files[0]).iterrows():
        full = " ".join(str(r["Product"]).replace("\\n", " ").split())
        url, pic = [str(r[c]).strip() if str(r[c]).startswith("http") else "" for c in ("product_url", "product_pic")]
        info = {"pic_url": pic, "skin_tags": tags(r["Skin type"]), "concern_tags": tags(r["Concern"])}
        key = name_key(full)
        if key in index:
            i, matched = index[key], matched + 1
            for c, v in info.items():
                out.loc[i, c] = v
            if url:
                out.loc[i, "buy_url"] = url
            continue
        brand = next((b for b in BRANDS if full.lower().startswith(b.lower())), "Brand not listed")
        name = full[len(brand):].strip(" -|") if full.lower().startswith(brand.lower()) else full
        cat, sub = infer_category(full)
        new[key] = dict(info, product_id=f"SP{n:03d}", product_name=name or full, brand_name=brand, secondary_category=cat,
                        tertiary_category=sub, ingredients="", cluster_label="Ingredients not listed", cluster_terms="",
                        buy_url=url or search_url("", full).replace("?q=+", "?q="), rating_imputed=False, price_imputed=False, has_reviews=False)
    print(f"Skinpro: {matched} matched, {len(new)} added.")
    out = pd.concat([out, pd.DataFrame(new.values())], ignore_index=True) if new else out
    out["retailer"] = out["buy_url"].str.extract(r"//(?:www\.)?([^./]+)")[0].str.title()
    return out

def build(p, stats):
    for c in ["brand_name", "secondary_category", "tertiary_category"]:
        p[c] = p.get(c, pd.Series(index=p.index, dtype=object)).fillna("Other" if "cat" in c else "Unknown")
    p["tokens"] = p["ingredients"].apply(tokenize)
    p = p[p["tokens"].str.len() >= 3].drop_duplicates("product_id").reset_index(drop=True)
    links = p["buy_url"] if "buy_url" in p else pd.Series(index=p.index, dtype=object)
    p["buy_url"] = links.where(links.astype(str).str.startswith("http"), [search_url(b, n) for b, n in zip(p["brand_name"], p["product_name"])])
    p["retailer"] = p["buy_url"].str.extract(r"//(?:www\.)?([^./]+)")[0].str.title()
    for c in ["price_inr", "rating"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p["rating_imputed"] = p["rating"].isna()
    p["price_imputed"] = p["price_inr"].isna()
    p["price_inr"] = p["price_inr"].fillna(p.groupby("secondary_category")["price_inr"].transform("median")).fillna(p["price_inr"].median())
    p["rating"] = p["rating"].fillna(p["rating"].median()).fillna(0)

    vec = TfidfVectorizer(analyzer=lambda tokens: tokens)
    X = vec.fit_transform(p["tokens"])
    terms, ids = vec.get_feature_names_out(), p["product_id"].tolist()

    similar = {}
    for start in range(0, X.shape[0], 500):   # batches avoid a full N x N matrix
        S = (X[start:start + 500] @ X.T).toarray()
        for k, row in enumerate(S):
            row[start + k] = -1
            top = np.argsort(row)[::-1][:15]
            similar[ids[start + k]] = [[ids[j], round(float(row[j]), 4)] for j in top if row[j] > 0]

    km = KMeans(n_clusters=min(7, len(p)), n_init=10, random_state=42).fit(X)
    labels, top_terms, used = {}, {}, set()
    for c, center in enumerate(km.cluster_centers_):
        names = [terms[j] for j in np.argsort(center)[::-1][:40] if terms[j] not in ("water", "phenoxyethanol")]
        score = {t: sum(center[j] for j, w in enumerate(terms) if any(k in w for k in keys)) / len(keys) ** 0.5
                 for t, keys in THEMES.items()}
        free = [t for t in sorted(score, key=score.get, reverse=True) if t not in used and score[t] > 0]
        labels[c] = free[0] if free else f"{names[0].title()} Blend {c + 1}"
        used.add(labels[c])
        top_terms[c] = "|".join(names[:8])
    xy = TruncatedSVD(n_components=2, random_state=42).fit_transform(X)
    p["cluster"], p["x"], p["y"] = km.labels_, xy[:, 0], xy[:, 1]
    p["cluster_label"] = p["cluster"].map(labels)
    p["cluster_terms"] = p["cluster"].map(top_terms)
    p["ingredients"] = p["tokens"].str.join("|")

    keep = ["product_id", "product_name", "brand_name", "price_inr", "rating", "rating_imputed",
            "secondary_category", "tertiary_category", "ingredients", "cluster", "cluster_label",
            "cluster_terms", "x", "y", "buy_url", "retailer", "price_imputed"]
    out = p[keep].merge(stats, on="product_id", how="left")
    review_cols = ["n_reviews", "review_rating", "pct_recommend", "pct_positive", "pct_negative",
                   "pos_keywords", "neg_keywords"] + [f"{a}_{s}" for a in ("n", "rating") for s in SKINS]
    for c in review_cols:
        if c not in out:
            out[c] = np.nan
    out["has_reviews"] = out["n_reviews"].fillna(0) > 0
    DATA.mkdir(exist_ok=True)
    out = add_skinpro(out)
    MODELS.mkdir(exist_ok=True)
    counts = out.groupby(["secondary_category", "tertiary_category"]).size()
    thin = [f"{a} / {b} ({n})" for (a, b), n in counts.items() if n < 4]
    if thin:
        print("Note: fewer than 4 products in: " + "; ".join(thin))
    out.to_csv(DATA / "processed_products.csv", index=False)
    (MODELS / "top_similar.json").write_text(json.dumps(similar, separators=(",", ":")))
    print(f"Saved {len(out)} products.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true", help="build the Indian sample catalog")
    ap.add_argument("--input", help="Indian product CSV (Nykaa, Purplle, Amazon India)")
    ap.add_argument("--reviews", help="optional review CSV for --input")
    ap.add_argument("--usd-rate", type=float, help="rupees per US dollar, required for Sephora files")
    args = ap.parse_args()
    if args.demo:
        build(*make_demo())
    elif args.input:
        build(*load_indian(args.input, args.reviews))
    elif args.usd_rate:
        build(*load_sephora(args.usd_rate))
    else:
        ap.error("choose --demo, --input FILE, or --usd-rate RATE for Sephora files")
