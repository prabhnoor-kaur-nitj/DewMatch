import base64, json, re, subprocess, sys
from urllib.parse import quote
from datetime import date
from io import BytesIO
from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as pgo
import streamlit as st

st.set_page_config(page_title="DewMatch — Skincare Recommender", page_icon="💧", layout="wide")
ROOT = Path(__file__).parent
CSV, SIM = ROOT / "data" / "processed_products.csv", ROOT / "models" / "top_similar.json"
SKINS = ["Dry", "Oily", "Combination", "Normal", "Sensitive"]

# name: (ingredient matches, what it does, best for, when to use)
GLOSSARY = {
    "Niacinamide": (["niacinamide"], "Supports the barrier, helps with oil and uneven tone.", "All, especially oily", "AM and PM"),
    "Salicylic Acid": (["salicylic", "betaine salicylate"], "Oil-soluble BHA that clears inside pores.", "Oily, acne-prone", "AM or PM, with daily sunscreen"),
    "Glycolic Acid": (["glycolic"], "AHA that exfoliates the surface for glow.", "Normal, dull, combination", "Best at PM, sunscreen next day"),
    "Lactic Acid": (["lactic acid"], "Gentler hydrating AHA.", "Dry, dull", "Best at PM, sunscreen next day"),
    "Retinol": (["retinol", "retinal", "retinyl"], "Vitamin A for texture, fine lines and breakouts.", "Most; start slowly. Avoid in pregnancy", "PM only"),
    "Ethyl Ascorbic Acid": (["ascorb"], "Stable vitamin C for brightness and antioxidant care.", "Dull, pigmented", "AM preferred"),
    "Alpha Arbutin": (["arbutin"], "Helps fade the look of dark spots.", "Pigmented, all types", "AM and PM"),
    "Kojic Acid": (["kojic"], "Targets excess pigment; can irritate.", "Pigmented, not very sensitive", "PM preferred, sunscreen daily"),
    "Azelaic Acid": (["azelaic"], "Calms redness, helps acne marks.", "Acne-prone, sensitive", "AM and PM"),
    "Hyaluronic Acid": (["hyaluron"], "Humectant that holds water in the skin.", "All, especially dry", "AM and PM"),
    "Ceramides": (["ceramide"], "Lipids that reinforce the skin barrier.", "Dry, sensitive", "AM and PM"),
    "Centella Asiatica": (["centella"], "Soothing botanical extract.", "Sensitive, irritated", "AM and PM"),
    "Panthenol": (["panthenol"], "Hydrates and calms.", "All", "AM and PM"),
    "Benzoyl Peroxide": (["benzoyl peroxide"], "Targets acne-causing bacteria.", "Acne-prone", "AM or PM, can bleach fabric"),
    "Copper Peptides": (["copper peptide", "copper tripeptide"], "Peptides used for firmness and repair.", "Mature, normal", "AM or PM, away from strong acids"),
    "Peptides": (["peptide"], "Support a firmer, smoother look.", "All", "AM and PM"),
    "Sunscreen Filters": (["zinc oxide", "titanium dioxide", "avobenzone", "octocrylene"], "Protect against UV damage.", "All", "AM, reapply outdoors"),
}
INGREDIENT_DATA = """Niacinamide|niacinamide|Barrier & Tone|Vitamin B3 that supports the skin barrier, helps balance oil and evens tone.|All Skin|Oil Control,Dark Spots,Acne & Pores|AM & PM
Salicylic Acid (BHA)|salicylic;betaine salicylate|Exfoliant|Oil-soluble acid that clears dead cells and oil from inside pores.|Oily,Combination|Acne & Pores,Oil Control|AM & PM
Glycolic Acid (AHA)|glycolic|Exfoliant|Small acid that loosens surface dead cells for smoother, brighter skin. Use sunscreen daily.|Combination,Oily|Dullness,Dark Spots,Fine Lines|PM
Lactic Acid (AHA)|lactic acid|Exfoliant|A gentler AHA that exfoliates while helping skin hold water.|Dry,Combination|Dullness,Dehydration|PM
Mandelic Acid|mandelic|Exfoliant|A larger, slower-penetrating AHA that is milder on skin.|Sensitive,Oily|Acne & Pores,Dark Spots,Dullness|PM
Hyaluronic Acid|hyaluron|Humectant|Pulls water into the top layer of skin for a plump, hydrated feel.|All Skin|Dehydration,Fine Lines|AM & PM
Polyglutamic Acid|polyglutamic|Humectant|A large humectant that forms a light hydrating film on skin.|All Skin|Dehydration|AM & PM
Panthenol (Vitamin B5)|panthenol|Humectant & Soothing|Hydrates and calms, and helps the barrier recover.|All Skin|Dehydration,Redness & Barrier|AM & PM
Ceramides|ceramide|Barrier Repair|Skin-identical lipids that seal in moisture and reinforce the barrier.|Dry,Sensitive|Redness & Barrier,Dehydration|AM & PM
Squalane|squalane|Emollient|A light, non-greasy oil that softens skin and slows water loss.|Dry,Sensitive,Combination|Dehydration,Redness & Barrier|AM & PM
Snail Mucin|snail|Hydrating Repair|A hydrating filtrate used to soften skin and support recovery from marks.|Dry,Combination|Dehydration,Dullness|AM & PM
Centella Asiatica (Cica)|centella|Soothing Active|A botanical that calms redness and supports skin repair.|Sensitive,Oily|Redness & Barrier,Acne & Pores|AM & PM
Rice Ferment|rice ferment;oryza sativa;galactomyces|Brightening & Hydrating|Fermented rice extracts that soften skin and add glow.|Dry,Combination|Dullness,Dehydration|AM & PM
Green Tea Extract|camellia sinensis|Antioxidant|Polyphenols that calm skin and help defend against environmental stress.|Oily,Sensitive|Oil Control,Redness & Barrier|AM & PM
Licorice Root Extract|licorice;glycyrrhiz|Brightening Active|A soothing botanical used to even tone.|Sensitive,Combination|Dark Spots,Redness & Barrier|AM & PM
Alpha Arbutin|arbutin|Brightening Active|Slows pigment production to fade spots gradually.|All Skin|Dark Spots,Dullness|AM & PM
Kojic Acid|kojic|Brightening Active|A pigment inhibitor for stubborn spots. Can irritate, so patch test.|Oily,Combination|Dark Spots|PM
Tranexamic Acid|tranexamic|Brightening Active|Helps fade stubborn pigmentation such as melasma and post-acne marks.|All Skin|Dark Spots,Dullness|AM & PM
Azelaic Acid|azelaic|Multi-Tasker|Calms redness, unclogs pores and fades post-acne marks.|Oily,Sensitive|Acne & Pores,Redness & Barrier,Dark Spots|AM & PM
Vitamin C (L-Ascorbic Acid)|l-ascorbic|Antioxidant|The classic vitamin C: brightens and protects, but can sting at low pH.|Oily,Combination|Dullness,Dark Spots,Fine Lines|AM
Ethyl Ascorbic Acid|ethyl ascorbic|Antioxidant|A stable, gentler vitamin C derivative for brightness.|All Skin|Dullness,Dark Spots|AM
Retinol|retinol;retinal;retinyl|Retinoid|Vitamin A that speeds cell turnover to smooth texture and fine lines. Avoid in pregnancy.|Oily,Dry,Combination|Fine Lines,Acne & Pores,Dark Spots|PM
Bakuchiol|bakuchiol|Retinol Alternative|A plant-derived alternative that is usually gentler than retinol.|Sensitive,Dry|Fine Lines,Dark Spots|AM & PM
Peptides|peptide|Anti-Aging|Short amino acid chains that help skin look firmer and smoother.|All Skin|Fine Lines|AM & PM
Zinc PCA|zinc pca|Oil Regulator|A zinc salt that helps balance sebum and the look of pores.|Oily,Combination|Oil Control,Acne & Pores|AM & PM
Benzoyl Peroxide|benzoyl peroxide|Acne Treatment|Targets acne bacteria. Can dry skin and bleach fabric.|Oily|Acne & Pores|AM & PM"""
INGS = []
for _line in INGREDIENT_DATA.splitlines():
    _n, _k, _c, _d, _sk, _fx, _t = _line.split("|")
    INGS.append((_n, _k.split(";"), _c, _d, _sk.split(","), _fx.split(","), _t))
ACTIVE_KEYS = sorted({k for v in GLOSSARY.values() for k in v[0]} | {k for e in INGS for k in e[1]})
CONCERNS = {
    "Acne / Oily": ["salicylic", "betaine salicylate", "niacinamide", "zinc pca", "tea tree", "benzoyl", "azelaic"],
    "Pigmentation / Dark Spots": ["niacinamide", "arbutin", "kojic", "ascorb", "azelaic"],
    "Dryness / Barrier": ["ceramide", "hyaluron", "panthenol", "squalane", "shea", "cholesterol"],
    "Dullness / Glow": ["ascorb", "glycolic", "lactic acid", "saffron", "papaya", "niacinamide"],
    "Sun Protection": GLOSSARY["Sunscreen Filters"][0],
}
CLASH_GROUPS = {
    "retinoid": GLOSSARY["Retinol"][0], "AHA/BHA": ["glycolic", "lactic acid", "mandelic", "salicylic", "betaine salicylate"],
    "vitamin C": ["ascorb"], "benzoyl peroxide": ["benzoyl peroxide"], "copper peptides": GLOSSARY["Copper Peptides"][0],
}
CLASHES = [
    ("retinoid", "AHA/BHA", "Together they can irritate. Alternate nights."),
    ("retinoid", "vitamin C", "Use Vitamin C in AM and Retinol in PM."),
    ("retinoid", "benzoyl peroxide", "Use benzoyl peroxide in AM and the retinoid in PM."),
    ("copper peptides", "AHA/BHA", "Use them at different times or on alternate days."),
    ("copper peptides", "vitamin C", "Use Vitamin C in AM and copper peptides in PM."),
]

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
.stApp, .stApp p, .stApp label, .stApp input, .stApp li {font-family:'Plus Jakarta Sans',sans-serif}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {font-family:'Playfair Display',Georgia,serif;color:#9E2A63}
.banner{background:linear-gradient(120deg,#FBEFF2,#F6DCE6);border-radius:24px;padding:1.6rem 2rem;margin-bottom:1rem}
.banner h1{margin:0;padding:0;font-size:2.8rem}
.card{background:#fff;border:1px solid #F2DCE3;border-radius:16px;padding:1rem 1.2rem;margin:.6rem 0 .3rem;box-shadow:0 6px 18px rgba(111,44,72,.08)}
.brand{font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;color:#9B5872}
.name{font-weight:700;font-size:1.1rem;margin:.1rem 0 .3rem}
.price{font-weight:700;font-size:1.1rem;margin-right:.5rem}
.pill{display:inline-block;background:#FFF9FA;border:1px solid #F2DCE3;border-radius:99px;padding:.12rem .65rem;margin:.2rem .25rem 0 0;font-size:.78rem;color:#2E2528}
.active{background:#EBDDF0;border-color:#C9A7D4}.shared{background:#F7D3DF;border-color:#E5A3B9}
.star{background:#FFF0E3}.cluster{background:#6F2C48;color:#fff}
.buy{display:inline-block;background:#6F2C48;color:#fff !important;border-radius:99px;padding:.12rem .8rem;margin-left:.4rem;font-size:.78rem;text-decoration:none}
</style>""", unsafe_allow_html=True)

@st.cache_data
def load(stamp):
    df = pd.read_csv(CSV, dtype={"product_id": str})
    for c in ["pos_keywords", "neg_keywords", "ingredients", "cluster_terms", "pic_url", "skin_tags", "concern_tags"]:
        if c not in df:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)
    return df, json.loads(SIM.read_text())

if not (CSV.exists() and SIM.exists()):
    with st.spinner("Building demo data..."):
        subprocess.run([sys.executable, str(ROOT / "prepare_data.py"), "--demo"], check=True)
df, similar = load(CSV.stat().st_mtime)
if "price_imputed" not in pd.read_csv(CSV, nrows=0) and df["product_id"].str.match(r"D\d{2,}$").any():
    subprocess.run([sys.executable, str(ROOT / "prepare_data.py"), "--demo"], check=True)
    st.cache_data.clear()
    df, similar = load(CSV.stat().st_mtime)
if "price_inr" not in df or "buy_url" not in df:
    st.error("The processed data is out of date. Run python prepare_data.py --demo (or your own data) again.")
    st.stop()

def inr(x):
    return "Price not listed" if pd.isna(x) else f"₹{x:,.0f}"

def buy_label(r):
    return "Buy on Nykaa ↗" if r.retailer == "Nykaa" else "Buy ↗"

def price_text(r):
    approx = str(r.product_id).startswith("D") or r.get("price_imputed") == True
    return ("≈ " if approx and pd.notna(r.price_inr) else "") + inr(r.price_inr)

def thumb(url):
    blank = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 40 40'%3E%3Ctext x='20' y='27' font-size='20' text-anchor='middle'%3E%F0%9F%A7%B4%3C/text%3E%3C/svg%3E"
    layers = [quote(url, safe=":/?&=%+,;@!-._~#")] if url.startswith("http") else []
    style = ",".join(f"url(&quot;{escape(u)}&quot;)" for u in layers + [blank])
    return f'<div class="thumb" role="img" aria-label="Product photo" style="background-image:{style}"></div>'

# ---------- Ingredient flags ----------
FLAG_FILE = ROOT / "data" / "ingredient-flags.csv"
FLAG_COLS = {"Active": "is_active", "Fungal-Acne Trigger": "fa_trigger", "Fragrance": "fragrance",
             "EU Allergen": "eu_allergen", "Pregnancy Caution": "pregnancy_caution"}

def ing_key(name):
    return " ".join(re.sub(r"[/\-]", " ", str(name).lower()).split())

@st.cache_data
def load_flags(stamp):
    f = pd.read_csv(FLAG_FILE)
    f["function"] = f["function"].fillna("Function not listed")
    f["alcohol_type"] = f["alcohol_type"].fillna("")
    return f.sort_values("product_count", ascending=False).reset_index(drop=True)

flags = load_flags(FLAG_FILE.stat().st_mtime) if FLAG_FILE.exists() else None
FLAG_LOOKUP = {}
if flags is not None:
    for row in flags.to_dict("records"):
        for n in (row["inci_name"], row["display_name"]):
            FLAG_LOOKUP.setdefault(ing_key(n), row)

def flag_pills(row):
    out = "".join(f'<span class="pill f{i}">{label}</span>' for i, (label, c) in enumerate(FLAG_COLS.items()) if row[c] == 1)
    if pd.notna(row["comedogenic"]):
        out += f'<span class="pill f5">Comedogenic {int(row["comedogenic"])}/5</span>'
    if row["alcohol_type"]:
        out += f'<span class="pill">{escape(row["alcohol_type"].title())} alcohol</span>'
    return out

def matches(ingredient, keys):
    return any(k in ingredient for k in keys)

def items(r):
    return [i for i in r.ingredients.split("|") if i and i != "water"]

def pills(values, cls=""):
    return "".join(f'<span class="pill {cls}">{escape(str(v).title())}</span>' for v in values)

def ing_pills(values, shared=()):
    out = ""
    for v in values:
        tip = next((f"{e[0]}: {e[3]}" for e in INGS if matches(v, e[1])), "")
        cls = "shared" if v in shared else "active" if matches(v, ACTIVE_KEYS) else ""
        out += f'<span class="pill {cls}" title="{escape(tip, quote=True)}">{escape(v.title())}</span>'
    return out

# ---------- State, persistence and page order ----------
SEASONS = ["Humid Summer / Monsoon", "Dry Winter"]
PAGE_ORDER = ["Home", "Explore", "How it works", "Ingredients", "My Shelf"]
SLUG = {"Home": "home", "Explore": "explore", "How it works": "how", "Ingredients": "ingredients", "My Shelf": "shelf"}
STATE_FILE = ROOT / "data" / "user_state.json"
LOCAL_STORE = not str(ROOT).startswith("/mount/src")   # on Community Cloud one file would be shared by every visitor
ss = st.session_state
DEFAULTS = {"p_cats": [], "p_subs": [], "p_skin": "All", "p_price": (100, 5000), "p_rating": 0.0, "p_excl": [],
            "p_custom": "", "p_concern": list(CONCERNS)[0], "p_qskin": "Dry", "p_budget": 1000, "p_search": "", "p_pick": "", "p_tskin": [], "p_tconcern": [],
            "p_season": "Dry Winter" if date.today().month in (11, 12, 1, 2) else "Humid Summer / Monsoon"}

def slots_for(r):
    own = items(r)
    text = f"{r.secondary_category} {r.tertiary_category} {r.product_name}".lower()
    if "sunscreen" in text or "spf" in text or any("ascorb" in i for i in own):
        return ["AM"]
    if any(matches(i, CLASH_GROUPS["retinoid"] + ["glycolic", "lactic acid"]) for i in own):
        return ["PM"]
    return ["AM", "PM"]

def boot():
    if "active_page" in ss:
        return
    saved = {}
    if LOCAL_STORE and STATE_FILE.exists():
        try:
            saved = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
    q, rows = st.query_params, df.set_index("product_id", drop=False)
    stored = saved.get("shelf") if isinstance(saved.get("shelf"), dict) else {}
    ids = [i for i in q["shelf"].split(",") if i] if "shelf" in q else list(stored)
    ss["shelf"] = {i: stored.get(i) or slots_for(rows.loc[i]) for i in ids if i in rows.index}
    page = {v: k for k, v in SLUG.items()}.get(q["page"]) if "page" in q else saved.get("page")
    ss["active_page"] = page if page in PAGE_ORDER else "Home"
    for k, v in DEFAULTS.items():
        ss[k] = saved.get(k, v)
    try:
        ss["p_price"] = tuple(int(x) for x in ss["p_price"])[:2]
        ss["p_budget"], ss["p_rating"] = int(ss["p_budget"]), float(ss["p_rating"])
    except (TypeError, ValueError):
        ss["p_price"], ss["p_budget"], ss["p_rating"] = (100, 5000), 1000, 0.0
    if len(ss["p_price"]) != 2:
        ss["p_price"] = (100, 5000)
    if ss["p_concern"] not in CONCERNS:
        ss["p_concern"] = DEFAULTS["p_concern"]
    if ss["p_skin"] not in ["All"] + SKINS:
        ss["p_skin"] = "All"
    if ss["p_qskin"] not in SKINS:
        ss["p_qskin"] = "Dry"
    if ss["p_season"] not in SEASONS:
        ss["p_season"] = DEFAULTS["p_season"]

def persist():
    ids = ",".join(ss.get("shelf", {}))
    q, slug = st.query_params, SLUG[ss["active_page"]]
    if q.get("shelf") != ids:
        q["shelf"] = ids
    if q.get("page") != slug:
        q["page"] = slug
    if LOCAL_STORE:
        text = json.dumps({"shelf": ss.get("shelf", {}), "page": ss["active_page"], **{k: ss.get(k) for k in DEFAULTS}},
                          ensure_ascii=False, indent=1)
        if ss.get("_saved") != text:
            try:
                STATE_FILE.parent.mkdir(exist_ok=True)
                STATE_FILE.write_text(text, encoding="utf-8")
            except OSError:
                pass
            ss["_saved"] = text

def keep(name):
    def save():
        w_key = f"w_{name}"
        if w_key in ss:
            ss[f"p_{name}"] = ss[w_key]
    return save

def cats_changed():
    if "w_cats" in ss:
        ss["p_cats"] = ss["w_cats"]
    ss.pop("w_subs", None)

def clear_filters():
    for k in ("p_cats", "p_subs", "p_skin", "p_price", "p_rating", "p_excl", "p_custom", "p_tskin", "p_tconcern", "p_search", "p_pick"):
        ss[k] = list(DEFAULTS[k]) if isinstance(DEFAULTS[k], list) else DEFAULTS[k]
    for k in ("w_cats", "w_subs", "w_skin", "w_price", "w_rating", "w_excl", "w_custom", "w_tskin", "w_tconcern", "w_search", "w_pick"):
        ss.pop(k, None)

def go(name):
    ss["active_page"] = name
    st.query_params["page"] = SLUG[name]

def back_next(pos):
    i = PAGE_ORDER.index(ss["active_page"])
    if pos == "bottom":
        st.markdown('<div class="wave"></div>', unsafe_allow_html=True)
    a, _, b = st.columns([1, 6, 1])
    a.button("← Back", key=f"back_{pos}", on_click=go, args=(PAGE_ORDER[max(i - 1, 0)],), disabled=i == 0)
    b.button("Next →", key=f"next_{pos}", on_click=go, args=(PAGE_ORDER[min(i + 1, len(PAGE_ORDER) - 1)],), disabled=i == len(PAGE_ORDER) - 1)
    if pos == "top":
        st.markdown('<div class="wave"></div>', unsafe_allow_html=True)

THEME_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,600;0,700;1,600;1,700&display=swap');
.stApp{background:radial-gradient(circle at 12% 8%,#F6EEFF 0,transparent 38%),radial-gradient(circle at 92% 18%,#FFF7E6 0,transparent 34%),
radial-gradient(#F3D3E5 1.2px,transparent 1.7px) 0 0/26px 26px,#FFF3F8}
.stApp,.stApp p,.stApp label,.stApp input,.stApp li,.stApp button{font-family:'Plus Jakarta Sans',sans-serif}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{font-family:'Playfair Display',serif;font-style:italic;color:#9E2A63}
[data-testid="stSidebar"]{background:#F6EEFF;border-right:2px dotted #E9CEF5}
.banner{background:linear-gradient(120deg,#FFF3F8,#F6EEFF 55%,#FFF7E6);border:1.5px solid #E9CEF5}
.card,.glass{background:rgba(255,255,255,.88);border:1.5px solid #E9CEF5;border-radius:22px;transition:transform .25s,box-shadow .25s}
.card:hover,.glass:hover{transform:translateY(-4px);box-shadow:0 12px 28px rgba(217,75,135,.24)}
.pill,.dot,.fx{background:#F6EEFF;border-color:#E9CEF5}.active{background:#FFE3F0;border-color:#F3B4D0}
.shared{background:#FFF7E6;border-color:#F2D49B}.cluster{background:#D94B87;color:#fff}
.buy{background:#D94B87}.suit{background:#FFF7E6}
.stApp button[data-testid^="stBaseButton"]{border-radius:99px;font-weight:700}
.stApp [class*="st-key-nav_"] [data-testid="stBaseButton-primary"]{background:#D94B87;color:#fff;border:0;border-radius:99px}
.stApp [class*="st-key-nav_"] [data-testid="stBaseButton-secondary"]:hover{background:#FFE3F0}
.wave{height:14px;margin:.4rem 0 .8rem;background:radial-gradient(circle at 10px -3px,transparent 10px,#E9CEF5 11px,#E9CEF5 12px,transparent 13px) 0 0/20px 14px repeat-x}
.bar{height:8px;background:#F6EEFF;border-radius:9px;margin:.4rem 0}.bar i{display:block;height:100%;border-radius:9px;background:linear-gradient(90deg,#F6A9C6,#D94B87)}
.sparkle{position:fixed;font-size:1.4rem;opacity:.45;pointer-events:none;z-index:1;animation:drift 6s ease-in-out infinite}
@keyframes drift{50%{transform:translateY(-14px) rotate(8deg)}}
@media (prefers-reduced-motion:reduce){.sparkle{animation:none}.card,.glass{transition:none}}
.stApp p,.stApp label,.stApp li,.card,.glass{color:#3B2335}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p,.stApp input::placeholder,.stApp textarea::placeholder{color:#7A5B6E !important}
.stApp button[data-testid="stBaseButton-secondary"]{background:#FBEBF2;border:1px solid #E9CEF5}
.stApp button[data-testid="stBaseButton-secondary"] p{color:#4A1E3A}
.stApp button[data-testid="stBaseButton-primary"],.stApp [class*="st-key-nav_"] [data-testid="stBaseButton-primary"]{background:#9E2A63}
.stApp button[data-testid="stBaseButton-primary"] p{color:#fff}
.stApp [class*="st-key-nav_"] [data-testid="stBaseButton-secondary"]{background:transparent;border:0}
.stApp button[data-baseweb="tab"] p{color:#3B2335;font-weight:600}
.stApp button[data-baseweb="tab"][aria-selected="true"] p{color:#9E2A63}
.card,.glass{background:rgba(255,255,255,.82);backdrop-filter:blur(12px);border:1px solid #F0D5E4}
.stApp [data-testid="stDataFrame"],.stApp [data-testid="stExpander"] details{background:rgba(255,255,255,.82);border:1px solid #F0D5E4;border-radius:16px;overflow:hidden}
.pill{font-weight:600}.thumb{height:170px;background-color:#fff;background-position:center;background-repeat:no-repeat;background-size:contain;border-radius:14px;margin-bottom:.6rem}
.f0{background:#FFE3F0}.f1{background:#FFF0D6}.f2{background:#F1E4FF}.f3{background:#FDE2E2}.f4{background:#DFF0FB}.f5{background:#E4F5E6}.irritant{background:#FDE2E2;border-color:#E9A0A0}.hydrator{background:#E3F1FB;border-color:#AFD0EA}
.stApp a.buy{font-weight:700;padding:.25rem .9rem}.stApp a.buy:hover{background:#9E2A63}
</style>"""
SPARKLES = "".join(f'<span class="sparkle" style="top:{t}%;left:{l}%;animation-delay:{d}s">{e}</span>'
                   for t, l, d, e in [(12, 3, 0, "✨"), (30, 95, 1, "🌸"), (62, 2, 2, "🫧"), (80, 94, .5, "🎀"), (92, 45, 1.5, "💖")])

# ---------- Navigation and info pages ----------
NAV_CSS = """<style>
.stApp [class*="st-key-nav_"] [data-testid="stBaseButton-secondary"]{background:transparent;border:0;color:#45476B}
.stApp [class*="st-key-nav_"] [data-testid="stBaseButton-primary"]{background:transparent;border:0;border-bottom:2px solid #D87093;border-radius:0;color:#6F2C48}
.glass{background:rgba(255,255,255,.78);border:1px solid #E3E4F3;border-radius:18px;padding:1.2rem;margin:.5rem 0;box-shadow:0 10px 30px rgba(87,89,140,.12)}
.tag{display:inline-block;background:#EEF0FA;color:#4C4F86;border-radius:6px;padding:.1rem .5rem;font-size:.7rem;letter-spacing:.06em;text-transform:uppercase;font-weight:700}
.suit{background:#FBEFF2;border-radius:10px;padding:.5rem .7rem;margin:.6rem 0}
.suit small{display:block;font-size:.65rem;letter-spacing:.14em;color:#9B5872;font-weight:700}
.dot{display:inline-block;background:#fff;border:1px solid #E5A3B9;border-radius:99px;padding:0 .55rem;font-size:.72rem;margin:.15rem .2rem 0 0}
.fx{display:inline-block;background:#EBEEFA;border-radius:99px;padding:.1rem .6rem;font-size:.75rem;margin:.15rem .2rem 0 0}
.step{font-size:.75rem;letter-spacing:.14em;color:#9B5872;font-weight:700}
</style>"""

def nav():
    page = ss["active_page"]
    st.markdown(NAV_CSS, unsafe_allow_html=True)
    if page != "Home":
        st.markdown(THEME_CSS + SPARKLES, unsafe_allow_html=True)
    if page != "Explore":
        st.markdown("<style>[data-testid=stSidebar],[data-testid=stSidebarCollapsedControl],[data-testid=stExpandSidebarButton]{display:none}</style>",
                    unsafe_allow_html=True)
    with st.container(key="nav"):
        cols = st.columns([2, 1, 1.4, 1.3, 1.7, 2.2], vertical_alignment="center")
        cols[0].markdown('<svg width="22" height="22" viewBox="0 0 22 22" fill="#D94B87" aria-hidden="true"><circle cx="11" cy="4" r="3.5"/>'
                         '<circle cx="4" cy="11" r="3.5"/><circle cx="18" cy="11" r="3.5"/><circle cx="11" cy="18" r="3.5"/></svg> <b>DewMatch</b>',
                         unsafe_allow_html=True)
        tabs = [("Explore", "Explore"), ("How it works", "How it works"), ("Ingredients", "Ingredients"),
                (f"🎀 My Shelf ({len(ss.get('shelf', {}))})", "My Shelf")]
        for col, (label, target) in zip(cols[1:5], tabs):
            with col:
                st.button(label, key=f"nav_{SLUG[target]}", type="primary" if page == target else "secondary", on_click=go, args=(target,))
        with cols[5]:
            label, target = ("LAUNCH APP ↓", "Explore") if page == "Home" else ("🏠 Home", "Home")
            st.button(label, key="cta", on_click=go, args=(target,))

def how_page():
    st.header("How DewMatch works ✨")
    steps = [("STEP 1", "Set your skin profile & preferences", "In Explore, use the sidebar to pick a skin type, category and subcategory, set your ₹ budget (₹5,000 includes anything higher) and a minimum rating, and exclude ingredients such as fragrance or drying alcohol."),
             ("STEP 2", "Pick a product & find science-backed dupes", "Each ingredient list becomes a TF-IDF vector, so rare ingredients count for more than common ones like water and glycerin. Products are ranked by cosine similarity. Switch on Cheaper Dupes Only to see how many ₹ you could save."),
             ("STEP 3", "Analyze reviews & ingredient clusters", "Review Insights shows ratings by skin type and recurring words in positive and negative reviews. Ingredient Clusters groups products with K-Means and plots them in 2D, so similar formulas sit close together."),
             ("STEP 4", "Build & check your AM/PM shelf", "Press Add to My Shelf on any card. My Shelf sorts items into AM and PM, totals their ₹ value and checks for known clashes such as retinol with AHA/BHA or vitamin C, and benzoyl peroxide with retinol.")]
    cols = st.columns(2)
    for i, (tag, title, body) in enumerate(steps):
        with cols[i % 2]:
            st.markdown(f'<div class="glass"><div class="step">{tag}</div><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)
    st.caption("Similarity compares ingredient names, not concentrations or how a product performs. This is not medical advice.")
    st.button("Ready to glow? Start Exploring Products →", key="how_cta", type="primary", on_click=go, args=("Explore",))

CONCERN_TAGS = ["Acne & Pores", "Dark Spots", "Dehydration", "Fine Lines", "Redness & Barrier", "Dullness", "Oil Control"]

def chips(label, options, key):
    if hasattr(st, "pills"):
        return st.pills(label, options, selection_mode="multi", key=key, label_visibility="collapsed") or []
    return st.multiselect(label, options, key=key, label_visibility="collapsed")

def ingredients_page():
    st.header("Decode the Bottle 🔍")
    q = st.text_input("Search ingredients", placeholder="e.g. brightening, retinol, dry").strip().lower()
    st.caption("Skin type")
    skins = chips("Skin type", ["Oily", "Dry", "Combination", "Sensitive"], "ing_skin")
    st.caption("Concern")
    concerns = chips("Concern", CONCERN_TAGS, "ing_fx")
    shown = [e for e in INGS if (not q or q in " ".join([e[0], e[2], e[3]] + e[4] + e[5]).lower())
             and (not skins or any(x in e[4] or "All Skin" in e[4] for x in skins))
             and (not concerns or any(x in e[5] for x in concerns))]
    if flags is None:
        st.error("Add ingredient-flags.csv to the data folder to load the full ingredient library.")
        return
    a, b = st.columns(2)
    funcs = a.multiselect("Function", sorted(flags["function"].unique()), key="ing_func")
    wanted = b.multiselect("Flags (must have all)", list(FLAG_COLS) + ["Comedogenic rating"], key="ing_flags")
    view = flags
    if q:
        view = view[(view["inci_name"] + " " + view["display_name"] + " " + view["function"]).str.lower().str.contains(q, regex=False)]
    if funcs:
        view = view[view["function"].isin(funcs)]
    for w in wanted:
        view = view[view["comedogenic"].notna()] if w == "Comedogenic rating" else view[view[FLAG_COLS[w]] == 1]
    if skins or concerns:
        keys = [k for e in shown for k in e[1]]
        view = view[view["inci_name"].map(lambda n: matches(n.lower(), keys)).astype(bool)]
    st.write(f"{len(view)} of {len(flags)} ingredients")
    st.caption("Flags come from your dataset; a missing badge does not prove an ingredient is safe. Skin type and concern chips cover hero actives only.")
    pages = max(1, (len(view) + 23) // 24)
    page_no = st.number_input(f"Page (1–{pages})", 1, pages, 1, key=f"ing_page_{pages}")
    cols = st.columns(2)
    for i, row in enumerate(view.iloc[(page_no - 1) * 24:page_no * 24].to_dict("records")):
        hero = next((e for e in INGS if matches(row["inci_name"].lower(), e[1])), None)
        extra = ""
        if hero:
            dots = "".join(f'<span class="dot">{x}</span>' for x in hero[4])
            extra = f'<div class="suit"><small>SUITABLE FOR</small>{dots}</div><p>{escape(hero[3])}</p>'
        with cols[i % 2]:
            st.markdown(f'<div class="glass"><b>{escape(row["display_name"])}</b><p>{escape(row["function"])}</p>{flag_pills(row)}{extra}</div>', unsafe_allow_html=True)
    if view.empty:
        st.info("No ingredient matches those filters.")

# ---------- Landing page ----------
LANDING_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600&family=Playfair+Display:ital,wght@1,600;1,700&display=swap');
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stExpandSidebarButton"],[data-testid="stHeader"]{display:none}
.stApp{background:radial-gradient(circle at 12% 48%,rgba(229,139,176,.85) 0,rgba(246,169,198,.55) 18%,transparent 42%),
radial-gradient(circle at 88% 12%,#BDD6E8 0,transparent 45%),radial-gradient(circle at 45% 105%,#A7A9D8 0,transparent 60%),
radial-gradient(circle at 100% 80%,#C8CBE8 0,transparent 45%),#F7F6FA}
.stApp [data-testid="stMainBlockContainer"],.stApp .block-container{max-width:100%;padding:0 3vw 2rem}
.stApp .st-key-nav,.stApp .st-key-hero{border-bottom:1px solid rgba(255,255,255,.75);position:relative;padding:1rem 0}
.st-key-nav::after,.st-key-hero::after{content:"";position:absolute;bottom:-4px;left:32%;width:7px;height:7px;border-radius:50%;background:#fff}
.st-key-hero::before{content:"";position:absolute;top:0;bottom:0;left:74%;width:1px;background:rgba(255,255,255,.55)}
.stApp button{font-family:'Plus Jakarta Sans',sans-serif}
.st-key-nav button{background:transparent;border:0;color:#45476B}
.stApp .st-key-cta button{background:#fff;border-radius:2px;color:#1F2033;width:100%}
.st-key-cta button p,.st-key-start button p{font-weight:600;letter-spacing:.08em;font-size:.8rem}
.st-key-start{display:flex;justify-content:center;align-items:center;padding-top:8vw}
.stApp .st-key-start button{width:165px;height:165px;border-radius:50%;background:#fff;color:#1F2033;border:0;box-shadow:0 18px 50px rgba(87,89,140,.3);transition:transform .25s}
.stApp .st-key-start button:hover{transform:scale(1.06)}
.stApp .l-hero{font-family:'Plus Jakarta Sans',sans-serif;font-weight:300;text-transform:uppercase;font-size:clamp(2.2rem,6.4vw,6.8rem);line-height:1.12;letter-spacing:-.025em;padding:5vh 0}
.l-hero div:nth-child(1){color:#777AAB;padding-left:14%}
.l-hero div:nth-child(2){color:#fff;text-shadow:0 2px 24px rgba(72,74,125,.4)}
.l-hero div:nth-child(3){color:#666899;text-align:right;padding-right:4%}
.l-copy{color:#fff;text-shadow:0 1px 12px rgba(60,62,110,.65);padding-top:1rem}
.l-blurb{max-width:19rem;font-size:1rem;border-bottom:1px solid rgba(255,255,255,.8);padding-bottom:1.6rem}
.l-stat{font-size:4.5rem;font-weight:300;line-height:1.2}
.l-card{background:rgba(255,255,255,.72);backdrop-filter:blur(16px);border:1px solid #fff;border-radius:18px;padding:1.2rem;margin-top:1rem;min-height:330px;color:#282942;box-shadow:0 14px 40px rgba(87,89,140,.16)}
.l-frost{background:rgba(255,255,255,.4)}
.l-big{font-size:2.8rem;font-weight:300}
.l-pill{display:inline-block;background:#FBE3ED;border-radius:99px;padding:.3rem .8rem;font-size:.8rem}
.l-mini{background:#fff;border-radius:12px;padding:.7rem .9rem;margin-top:.7rem;font-size:.86rem}
</style>"""

def enter_button(label, key):
    st.button(label, key=key, on_click=go, args=("Explore",))

HERO_IMAGE = ROOT / "assets" / "hero_aura.png"

@st.cache_data
def hero_data_uri(stamp):
    """Embed the hero image as a base64 data URI, shrunk so every rerun stays light."""
    raw, mime = HERO_IMAGE.read_bytes(), "image/png"
    try:
        from PIL import Image
        img = Image.open(HERO_IMAGE).convert("RGB")
        img.thumbnail((1920, 1200))
        buf = BytesIO()
        img.save(buf, "JPEG", quality=85, optimize=True)
        raw, mime = buf.getvalue(), "image/jpeg"
    except Exception:
        pass
    return f"data:{mime};base64," + base64.b64encode(raw).decode()

def hero_css():
    if not HERO_IMAGE.exists():
        return ""   # falls back to the gradient background
    uri = hero_data_uri(HERO_IMAGE.stat().st_mtime)
    return ("<style>:root{--veil:rgba(132,134,190,.26)}"
            ".stApp{background:url(" + uri + ") left center/cover no-repeat fixed;isolation:isolate}"
            ".stApp::before{content:'';position:fixed;top:0;right:0;width:52%;height:100%;z-index:-1;pointer-events:none;"
            "background:linear-gradient(90deg,transparent,var(--veil) 35%);backdrop-filter:blur(7px);-webkit-backdrop-filter:blur(7px)}"
            ".l-hero div:nth-child(2){text-shadow:0 2px 28px rgba(60,62,115,.65)}</style>")

def sticker(body):
    return f'<svg width="64" height="64" viewBox="0 0 80 80" aria-hidden="true"><g stroke="#fff" stroke-width="6" stroke-linejoin="round" paint-order="stroke">{body}</g></svg>'

STICKERS = [  # top %, left %, size px, seconds, delay, drawing
    (22, 2, 84, 6, 0, '<rect x="34" y="6" width="12" height="18" rx="6" fill="#C9A7E0"/><rect x="30" y="22" width="20" height="10" rx="2" fill="#9E2A63"/><rect x="22" y="30" width="36" height="44" rx="11" fill="#F9C4D8"/><rect x="29" y="45" width="22" height="15" rx="4" fill="#FFF7E6"/>'),
    (68, 1, 80, 7, 1.2, '<rect x="14" y="36" width="52" height="34" rx="12" fill="#D8C7F2"/><rect x="11" y="24" width="58" height="16" rx="7" fill="#F6A9C6"/><circle cx="40" cy="54" r="8" fill="#FFF7E6"/>'),
    (17, 93, 86, 8, .5, '<path d="M22 12H58L52 60H28Z" fill="#FFE3A8"/><rect x="28" y="60" width="24" height="14" rx="4" fill="#F29BB9"/><circle cx="40" cy="34" r="9" fill="#FFB86B"/>'),
    (48, 94, 66, 5, 2, '<path d="M32 8L38 30L60 36L38 42L32 64L26 42L4 36L26 30Z" fill="#FFD66E"/><path d="M62 46L65 58L77 61L65 64L62 76L59 64L47 61L59 58Z" fill="#F6A9C6"/>'),
    (83, 92, 82, 6.5, .8, '<path d="M30 8C44 30 52 40 52 52a22 22 0 0 1-44 0C8 40 16 30 30 8Z" fill="#BFE3F5"/><circle cx="64" cy="28" r="11" fill="#D9F0FB"/><circle cx="66" cy="55" r="7" fill="#BFE3F5"/>'),
    (87, 3, 76, 7.5, 1.7, '<path d="M38 36C20 14 6 20 8 36S24 54 38 44ZM42 36C60 14 74 20 72 36S56 54 42 44Z" fill="#F49AC0"/><path d="M35 44L22 70L34 66L40 74L42 46ZM45 44L58 70L46 66L40 74L38 46Z" fill="#E877A8"/><circle cx="40" cy="40" r="8" fill="#9E2A63"/>'),
]

def stickers():
    return "".join(f'<span class="sticker" style="top:{t}%;left:{l}%;animation-duration:{d}s;animation-delay:-{g}s">{sticker(b)}</span>'
                   for t, l, _, d, g, b in STICKERS)

MOTION_CSS = """<style>
.stApp .l-hero,.stApp .st-key-nav b{font-family:'Playfair Display',serif;font-style:italic;text-transform:none;font-weight:600}
.sticker{position:fixed;width:64px;height:64px;z-index:5;pointer-events:none;filter:drop-shadow(0 7px 9px rgba(90,40,75,.28));animation:float ease-in-out infinite}
.sticker svg{width:100%;height:100%;display:block}
@keyframes float{0%,100%{transform:translateY(0) rotate(-6deg)}50%{transform:translateY(-16px) rotate(6deg)}}
@keyframes fadeInUp{from{opacity:0;transform:translateY(26px)}to{opacity:1;transform:none}}
@keyframes glow{0%{box-shadow:0 0 0 0 rgba(217,75,135,.55)}100%{box-shadow:0 0 0 26px rgba(217,75,135,0)}}
.l-hero div,.l-copy,.l-card,.st-key-start{animation:fadeInUp .8s ease-out backwards}
.l-hero div:nth-child(2){animation-delay:.12s}.l-hero div:nth-child(3){animation-delay:.24s}.st-key-start{animation-delay:.35s}
.l-copy{animation-delay:.45s}.l-card{animation-delay:.55s;transition:transform .25s,box-shadow .25s}
.l-card:hover{transform:translateY(-4px) scale(1.01);box-shadow:0 18px 44px rgba(158,42,99,.3)}
.stApp .st-key-start button{animation:glow 2.2s ease-out infinite}
.stApp [class*="st-key-nav_"] button{transition:transform .2s,text-shadow .2s}
.stApp [class*="st-key-nav_"] button:hover{transform:scale(1.07);text-shadow:0 0 12px #F6A9C6}
@media (max-width:700px){.sticker{width:44px;height:44px;opacity:.75}}
@media (prefers-reduced-motion:reduce){.sticker,.l-hero div,.l-copy,.l-card,.st-key-start,.stApp .st-key-start button{animation:none!important}.l-card,.stApp button{transition:none!important}}
</style>"""

def landing_page():
    css = re.sub(r"</?style>", "", LANDING_CSS + hero_css() + MOTION_CSS)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    st.markdown(stickers(), unsafe_allow_html=True)
    nav()
    back_next("top")
    with st.container(key="hero"):
        left, right = st.columns([3.4, 1])
        left.markdown('<div class="l-hero"><div>Science where</div><div>your skincare</div><div>meets AI</div></div>', unsafe_allow_html=True)
        with right:
            enter_button("START MATCHING", "start")

    tops = [v[0][1] for v in similar.values() if v]
    average = 100 * sum(tops) / len(tops) if tops else 0
    price_of = dict(zip(df["product_id"], df["price_inr"]))
    saving = max((price_of[k] - price_of[j] for k, v in similar.items() if k in price_of
                  for j, score in v[:5] if j in price_of and score >= 0.3), default=0)
    count = f"{len(df) // 10 * 10}+" if len(df) >= 10 else str(len(df))

    rows = ""
    for i, (a, b, x) in enumerate([("Dry", "Hyd.", 168), ("Oil", "Mat.", 112), ("Sen", "Clm.", 145)]):
        y = 18 + i * 32
        rows += (f'<text x="0" y="{y + 4}">{a}</text><line x1="34" x2="206" y1="{y}" y2="{y}" stroke="#D9DAEC"/>'
                 f'<circle cx="{x}" cy="{y}" r="12" fill="#F6A9C6" opacity=".35"/><circle cx="{x}" cy="{y}" r="5" fill="#E58BB0"/>'
                 f'<text x="214" y="{y + 4}">{b}</text>')
    pill = f"✦ Dupes priced up to {inr(saving)} less" if saving > 0 else "✦ Find similar formulas"
    minis = ""
    for brand in ["Minimalist", "Aqualogica"]:
        found = df[df["brand_name"] == brand]
        r = (found if len(found) else df).iloc[0]
        minis += (f'<div class="l-mini"><b>{escape(str(r.brand_name))}</b> · {inr(r.price_inr)}<br>'
                  f'{escape(str(r.product_name))}</div>')

    copy, match, preview = st.columns([1.5, 1.2, 1.2])
    copy.markdown('<div class="l-copy"><div class="l-blurb">Turn ingredient labels into clear insights with NLP &amp; clustering.</div>'
                  f'<div class="l-stat">{count}</div><div>Indian skincare formulas</div></div>', unsafe_allow_html=True)
    match.markdown(f'<div class="l-card">Formula similarity<div class="l-big">{average:.1f}%</div><small>Average closest match</small>'
                   f'<svg viewBox="0 0 245 100" width="100%" font-size="11" fill="#666899" role="img" aria-label="Illustrative skin needs graphic">{rows}</svg>'
                   f'<span class="l-pill">{pill}</span></div>', unsafe_allow_html=True)
    preview.markdown('<div class="l-card l-frost">Wherever you shop, DewMatch is here ↗'
                     f'<div class="l-mini">🔍 Find a similar formula</div>{minis}</div>', unsafe_allow_html=True)
    if df["product_id"].str.match(r"D\d{2,}$").any():
        st.caption("Demo data: prices and ingredients are approximate and illustrative. The skin needs graphic is decorative.")
    back_next("bottom")

boot()
persist()
page = ss["active_page"]
if page == "Home":
    landing_page()
    st.stop()
nav()
back_next("top")
if page == "How it works":
    how_page()
    back_next("bottom")
    st.stop()
if page == "Ingredients":
    ingredients_page()
    back_next("bottom")
    st.stop()

all_actives = {i for text in df["ingredients"] for i in text.split("|") if matches(i, ACTIVE_KEYS)}
stats = [f"{len(df)} products", f"{df['brand_name'].nunique()} brands",
         f"{len(all_actives)} active ingredients indexed", f"Average price {inr(df['price_inr'].mean())}"]
st.markdown('<div class="banner"><h1>DewMatch</h1><p><i>Match your skin with the science inside every bottle.</i></p>'
            + "".join(f'<span class="pill">{s}</span>' for s in stats) + "</div>", unsafe_allow_html=True)
if df["product_id"].str.match(r"D\d{2,}$").any():
    with st.expander("About this demo data"):
        st.write("Product names are real. Prices are approximate, ingredient lists are partial and illustrative, "
                 "and ratings and reviews are made up. Check the price and ingredient label on the retailer's page before buying, layering or avoiding an ingredient.")

by_id = df.set_index("product_id", drop=False)
names = {r.product_id: f"{r.brand_name}: {r.product_name}" for r in df.itertuples()}
ordered = sorted(df[df["ingredients"] != ""]["product_id"], key=names.get)
shelf = st.session_state.setdefault("shelf", {})

# ---------- Shelf helpers ----------
def step_of(r):
    text = f"{r.secondary_category} {r.tertiary_category} {r.product_name}".lower()
    moist = matches(text, ["moisturi", "cream", "lotion", "mask", "face oil"])
    if matches(text, ["sunscreen", "spf", "sunblock"]):
        return 7
    if matches(text, ["cleans", "face wash", "micellar"]):
        return 1
    if matches(text, ["lip balm", "lip mask", "lip sleeping", "lip glowy", "lip care", "lip oil"]):
        return 8
    if re.search(r"\beyes?\b", text):
        return 5
    if matches(text, ["toner", "essence", "mist"]):
        return 2
    own = items(r)
    if any(matches(i, CLASH_GROUPS["retinoid"] + ["benzoyl peroxide"]) for i in own) or matches(f"{r.tertiary_category} {r.product_name}".lower(), ["treatment", "peel", "exfolia"]) \
            or (not moist and any(matches(i, ["glycolic", "lactic acid", "mandelic"]) for i in own)):
        return 4
    return 6 if moist else 3

STEPS = {1: "Cleanser", 2: "Toner / Essence", 3: "Water-based Serum", 4: "Treatment / Retinol", 5: "Eye Cream", 6: "Moisturizer", 7: "Sunscreen", 8: "Lip Care"}
TIPS = {1: "Pat skin until just damp.", 2: "Let it sink in for about 30 sec.", 3: "Wait 30–60 sec before the next layer.",
        4: "Apply to dry skin; wait a few minutes.", 5: "Dab gently; wait 30 sec.", 6: "Wait 2–3 min before sunscreen or bed.",
        7: "Last AM step. Wait 15 min before sun; reapply every 2 hours.", 8: "Apply as needed to seal in moisture."}

def season_fit(r):
    step, text = step_of(r), f"{r.tertiary_category} {r.product_name} {r.ingredients}".lower()
    if ss["p_season"] == SEASONS[0]:
        good, bad = ["gel", "oil-free", "oil free", "matte", "mattif", "lightweight", "salicylic", "zinc"], ["butter", "rich", "balm", "petrolatum"]
    else:
        good, bad = ["ceramide", "barrier", "rich", "hydrat", "shea", "squalane", "butter", "cream"], ["matte", "mattif", "foaming"]
    fit = max(-2, min(2, matches(text, bad) * -1 + sum(k in text for k in good)))
    return fit if step in (1, 6, 7) else fit * .5

PRESETS = {"fragrance / parfum": ["fragrance", "parfum"], "drying alcohol": ["=alcohol", "alcohol denat", "sd alcohol", "=ethanol", "isopropyl alcohol"],
           "sulfates": ["lauryl sulfate", "laureth sulfate", "coco-sulfate", "coco sulfate"], "retinoids": GLOSSARY["Retinol"][0]}

def has_banned(text, banned):
    return any(i == b[1:] if b.startswith("=") else b in i for b in banned for i in text.split("|"))

def find_swaps():
    banned = [t for c in ss["p_excl"] for t in PRESETS.get(c, [])] + [t.strip().lower() for t in ss["p_custom"].split(",") if t.strip()]
    used, swaps = set(shelf), []
    for p in shelf:
        old = by_id.loc[p]
        for j, score in sorted(similar.get(p, []), key=lambda x: -x[1]):
            if j in used or j not in by_id.index or score < 0.3:
                continue
            new = by_id.loc[j]
            if new.price_inr < old.price_inr and step_of(new) == step_of(old) and not has_banned(new.ingredients, banned):
                swaps.append((p, j, score, old.price_inr - new.price_inr))
                used.add(j)
                break
    return swaps

def swap(old, new):
    shelf[new] = shelf.pop(old)
    ss.pop(f"slot_{old}", None)
    ss.pop(f"slot_{new}", None)

def export_html(routines, warnings, total):
    body = f"<h1>My DewMatch Routine</h1><p>{date.today():%d %B %Y} · Total shelf cost: <b>{inr(total)}</b></p>"
    for slot, routine in routines.items():
        rows = "".join(f"<li><b>{STEPS[step_of(r)]}:</b> {escape(names[r.product_id])} ({inr(r.price_inr)})<br><small>{TIPS[step_of(r)]}</small></li>" for r in routine)
        body += f"<h2>{slot} routine</h2><ol>{rows or '<li>Nothing saved yet.</li>'}</ol>"
    notes = "".join(f"<li>{escape(w.replace('**', ''))}</li>" for w in warnings) or "<li>No known clashes found in the listed ingredients.</li>"
    return ('<!doctype html><meta charset="utf-8"><title>My DewMatch Routine</title><style>body{font:15px/1.5 Segoe UI,sans-serif;color:#3B2335;max-width:640px;margin:2rem auto;padding:1.5rem;border:2px solid #F0D5E4;border-radius:20px}'
            'h1,h2{font-family:Georgia,serif;color:#9E2A63}li{margin:.5rem 0}small{color:#7A5B6E}@media print{body{border:0;margin:0}}</style>'
            f"{body}<h2>Conflict warnings</h2><ul>{notes}</ul><p><small>A basic guide, not medical advice. Patch test first.</small></p>")

def add(pid):
    shelf.setdefault(pid, slots_for(by_id.loc[pid]))
    st.toast("Added to your vanity shelf! 🎀✨")

def remove(pid):
    shelf.pop(pid, None)
    st.session_state.pop(f"slot_{pid}", None)

def add_button(pid, where):
    saved = pid in shelf
    st.button("💖 On your shelf" if saved else "🎀 Add to Vanity Shelf", key=f"add_{where}_{pid}",
              on_click=add, args=(pid,), disabled=saved)

def card(r, where, extra="", shared=()):
    stars = "Not rated" if pd.isna(r.rating) else f"★ {r.rating:.1f}" + (" sample" if str(r.product_id).startswith("D") else " est." if r.rating_imputed == True else "")
    tag_html = "".join(f'<span class="pill">{escape(t)}</span>' for t in f"{r.skin_tags}|{r.concern_tags}".split("|") if t)
    listed = ing_pills(items(r)[:10], shared) or "<small>Ingredients not available</small>"
    st.markdown(f'<div class="card">{thumb(r.pic_url)}<div class="brand">{escape(str(r.brand_name))}</div>'
                f'<div class="name">{escape(str(r.product_name))}</div><span class="price">{price_text(r)}</span>'
                f'<span class="pill star">{stars}</span>{pills([r.cluster_label], "cluster")}'
                f'<a class="buy" href="{escape(str(r.buy_url), quote=True)}" target="_blank" rel="noopener">{buy_label(r)}</a>'
                f'{extra}<div>{tag_html}</div><div>{listed}</div></div>', unsafe_allow_html=True)
    add_button(r.product_id, where)

def shelf_page():
    st.subheader("Your Vanity Shelf 🎀")
    for gone in [p for p in shelf if p not in by_id.index]:
        remove(gone)
    if not shelf:
        st.markdown('<div class="glass" style="text-align:center">🫧 🎀 🫧<h4>Your vanity shelf is feeling lonely</h4>Tap 🎀 Add to Vanity Shelf on any product and it will appear here.</div>', unsafe_allow_html=True)
    else:
        total = by_id.loc[list(shelf), "price_inr"].sum()
        st.metric("Total routine cost", inr(total))
        unpriced = int(by_id.loc[list(shelf), "price_inr"].isna().sum())
        unlisted = int((by_id.loc[list(shelf), "ingredients"] == "").sum())
        if unpriced or unlisted:
            st.info(f"Not in the total (no price): {unpriced}. Not checked for clashes (no ingredients): {unlisted}.")
        st.markdown("#### Your shelf")
        for p in list(shelf):
            a, b, c = st.columns([3, 2, 1])
            a.markdown(f"{names[p]} ({inr(by_id.loc[p].price_inr)}) · [{buy_label(by_id.loc[p])}]({by_id.loc[p].buy_url})")
            key = f"slot_{p}"
            if key not in st.session_state:
                st.session_state[key] = shelf[p]
            shelf[p] = b.multiselect("When", ["AM", "PM"], key=key, label_visibility="collapsed")
            c.button("Remove", key=f"rm_{p}", on_click=remove, args=(p,))
        warnings, routines = [], {}
        for col, slot in zip(st.columns(2), ["AM", "PM"]):
            routine = sorted((by_id.loc[p] for p, s in shelf.items() if slot in s), key=step_of)
            routines[slot] = routine
            col.markdown(f"#### {slot} routine")
            for r in routine:
                col.markdown(f"**{STEPS[step_of(r)]}:** {escape(names[r.product_id])}")
                col.caption(TIPS[step_of(r)])
            if not routine:
                col.caption("Nothing here yet.")
            elif slot == "AM" and not any(step_of(r) == 7 for r in routine):
                col.info("Add a sunscreen to finish your morning routine.")
            groups = {g: {r.product_id for r in routine if any(matches(i, k) for i in items(r))}
                      for g, k in CLASH_GROUPS.items()}
            for x, y, advice in CLASHES:
                if any(i != j for i in groups[x] for j in groups[y]):
                    warnings.append(f"**{slot}: {x} + {y}.** {advice}")
            if slot == "AM" and groups["retinoid"]:
                warnings.append("**Retinoid in AM.** Move it to PM.")
        st.markdown("#### Active ingredient check")
        for w in warnings:
            st.error(w, icon="🌸")
        if not warnings:
            if not unlisted:
                st.success("No known clashes found in the listed ingredients.")
            else:
                st.warning("No clashes found among listed ingredients, but some products could not be checked.")
        st.caption("A basic guide, not medical advice. Partial ingredient lists can hide clashes. Patch test first.")
        st.markdown("#### Dupe savings")
        if st.button("Find Cheaper Routine Swaps", type="primary"):
            ss["show_swaps"] = True
        if ss.get("show_swaps"):
            swaps = find_swaps()
            if swaps:
                st.success(f"You could save {inr(sum(x[3] for x in swaps))} by swapping {len(swaps)} item{'s' if len(swaps) > 1 else ''}!")
            else:
                st.info("No cheaper close match for your saved items.")
            for old, new, score, saved in swaps:
                a, b = st.columns([4, 1])
                a.markdown(f"{names[old]} → **{names[new]}** · {score:.0%} similar · save {inr(saved)} · [Check label ↗]({by_id.loc[new].buy_url})")
                b.button("Swap", key=f"swap_{old}", on_click=swap, args=(old, new))
        st.download_button("Export My Routine", export_html(routines, warnings, total), "dewmatch_routine.html", "text/html")
        st.caption("Open the downloaded file in a browser and press Ctrl+P to print it.")


if page == "My Shelf":
    shelf_page()
    persist()
    back_next("bottom")
    st.stop()

# ---------- Sidebar ----------
sb = st.sidebar
sb.button("← Back to Home", on_click=go, args=("Home",))
sb.header("Your preferences")
sb.radio("Season", SEASONS, index=SEASONS.index(ss["p_season"]), key="w_season", on_change=keep("season"))
cat_options = sorted(df["secondary_category"].unique())
cats = sb.multiselect("Category", cat_options, default=[c for c in ss["p_cats"] if c in cat_options], key="w_cats", on_change=cats_changed)
pool = df[df["secondary_category"].isin(cats)] if cats else df
sub_options = sorted(pool["tertiary_category"].unique())
subs = sb.multiselect("Subcategory", sub_options, default=[c for c in ss["p_subs"] if c in sub_options], key="w_subs", on_change=keep("subs"))
skin = sb.selectbox("Skin type", ["All"] + SKINS, index=(["All"] + SKINS).index(ss["p_skin"]), key="w_skin", on_change=keep("skin"))
price = sb.slider("Price (₹)", 100, 5000, ss["p_price"], step=50, format="₹%d", key="w_price", on_change=keep("price"),
                  help="The top setting, ₹5,000, includes everything above it.")
min_rating = sb.slider("Minimum rating", 0.0, 5.0, ss["p_rating"], 0.1, key="w_rating", on_change=keep("rating"))
tag_pick = {}
for key, col, label in [("tskin", "skin_tags", "Skin type tags"), ("tconcern", "concern_tags", "Concern tags")]:
    opts = sorted({t for v in df[col] for t in v.split("|") if t})
    tag_pick[col] = sb.multiselect(label, opts, default=[x for x in ss[f"p_{key}"] if x in opts], key=f"w_{key}", on_change=keep(key))
chosen = sb.multiselect("Exclude ingredients", list(PRESETS), default=[x for x in ss["p_excl"] if x in PRESETS], key="w_excl", on_change=keep("excl"))
custom = sb.text_input("Also exclude (comma separated)", value=ss["p_custom"], key="w_custom", on_change=keep("custom"))
sb.button("Clear filters", key="clear_sidebar", on_click=clear_filters)
banned = [t for c in chosen for t in PRESETS[c]] + [t.strip().lower() for t in custom.split(",") if t.strip()]

def allowed(text):
    return bool(text or not banned) and not has_banned(text, banned)

def exclude(d):
    return d[d["ingredients"].map(allowed).astype(bool)]

def apply_filters(d):
    top = float("inf") if price[1] >= 5000 else price[1]
    d = d[d["price_inr"].between(0 if price[0] <= 100 else price[0], top) | (d["price_inr"].isna() & (price == (100, 5000)))]
    for c, wanted in tag_pick.items():
        if wanted:
            d = d[d[c].map(lambda v: bool(set(wanted) & set(v.split("|")))).astype(bool)]
    if cats:
        d = d[d["secondary_category"].isin(cats)]
    if subs:
        d = d[d["tertiary_category"].isin(subs)]
    col = "rating" if skin == "All" else f"rating_{skin.lower()}"
    unrated = d["rating"].isna() & (min_rating == 0) & ((skin == "All") | d["skin_tags"].str.contains(skin, regex=False))
    return exclude(d[(d[col] >= min_rating) | unrated])

# ---------- Quick match ----------
with st.expander("✨ Quick skin-profile match"):
    a, b, c = st.columns(3)
    concern = a.selectbox("Primary concern", list(CONCERNS), index=list(CONCERNS).index(ss["p_concern"]), key="w_concern", on_change=keep("concern"))
    my_skin = b.selectbox("Your skin type", SKINS, index=SKINS.index(ss["p_qskin"]), key="w_qskin", on_change=keep("qskin"))
    budget = c.number_input("Max budget (₹)", 100, 20000, ss["p_budget"], 50, key="w_budget", on_change=keep("budget"))
    m = exclude(df[df["price_inr"] <= budget]).copy()
    if concern == "Sun Protection":
        m = m[[step_of(r) == 7 for r in m.itertuples()]]
    m["hits"] = [sum(any(k in i for i in items(r)) for k in CONCERNS[concern]) for r in m.itertuples()]
    m["fit"] = m[f"rating_{my_skin.lower()}"].fillna(m["rating"]) + [0.2 * season_fit(r) for r in m.itertuples()]
    top3 = m[m["hits"] > 0].sort_values(["hits", "fit", "price_inr"], ascending=[False, False, True]).head(3)
    if top3.empty:
        st.info("No match. Try a higher budget or fewer excluded ingredients.")
    else:
        for col, r in zip(st.columns(3), top3.itertuples()):
            with col:
                card(r, "quick")
        st.caption("Ranked by matching ingredients, then rating from your skin type. Sidebar exclusions apply.")

HYDRATORS = ["glycerin", "hyaluron", "panthenol", "squalane", "ceramide", "betaine", "urea", "aloe", "trehalose", "sodium pca", "shea", "glycol"]
IRRITANTS = ["fragrance", "parfum", "alcohol denat", "sd alcohol", "=alcohol", "=ethanol", "limonene", "linalool", "citronellol", "geraniol", "essential oil",
             "menthol", "peppermint", "lavender", "citrus", "lauryl sulfate", "methylisothiazolinone"]
COMEDOGENIC = ["isopropyl myristate", "isopropyl palmitate", "coconut oil", "cocos nucifera", "cocoa butter", "theobroma cacao", "wheat germ",
               "algae extract", "lanolin", "laureth-4", "myristyl myristate"]

@st.cache_resource
def label_index(stamp):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer=lambda t: [i for i in t.split("|") if i and i != "water"])
    return vec, vec.fit_transform(df["ingredients"])

def parse_label(text):
    text = re.sub(r"^\W*(full\s+)?ingredients?\s*[:\-]", "", text.strip().lower())
    parts = (re.sub(r"\([^)]*\)|[*.]+$", "", p).strip() for p in re.split(r",(?!\d)|[;\n•|]", text))
    return list(dict.fromkeys("water" if p in ("aqua", "eau") else p for p in parts if p))

with st.expander("🔬 Scan any label"):
    found_list = parse_label(st.text_area("Paste an ingredient list", key="scan_text", placeholder="Aqua, Glycerin, Niacinamide, Parfum..."))
    if found_list:
        groups = {"Actives": [], "Hydrators": [], "Potential Irritants/Fragrance": [], "Other": []}
        known, clog = [], []
        for i in found_list:
            row = FLAG_LOOKUP.get(ing_key(i))
            f = row or {}
            if row:
                known.append(row)
            if has_banned(i, IRRITANTS) or f.get("fragrance") == 1 or f.get("eu_allergen") == 1 or f.get("alcohol_type") == "drying":
                g = "Potential Irritants/Fragrance"
            elif matches(i, HYDRATORS) or matches(f.get("function", "").lower(), ["humectant", "hydrat"]):
                g = "Hydrators"
            else:
                g = "Actives" if f.get("is_active") == 1 or matches(i, ACTIVE_KEYS) else "Other"
            groups[g].append(i)
            if f.get("comedogenic", 0) >= 3 or (pd.isna(f.get("comedogenic", float("nan"))) and matches(i, COMEDOGENIC)):
                clog.append(i)
        for (g, values), cls in zip(groups.items(), ["active", "hydrator", "irritant", ""]):
            if values:
                st.markdown(f"**{g}**<br>{pills(values, cls)}", unsafe_allow_html=True)
        if clog:
            st.warning("May clog pores for some skin: " + escape(", ".join(clog).title()))
        if flags is not None:
            st.markdown(f"**Ingredient flags** ({len(known)} of {len(found_list)} found in the flags list)")
            st.markdown("".join(f'<div class="glass"><b>{escape(r["display_name"])}</b> · {escape(r["function"])}<br>{flag_pills(r)}</div>' for r in known), unsafe_allow_html=True)
            missing = [i for i in found_list if ing_key(i) not in FLAG_LOOKUP]
            if missing:
                st.caption("Not in the flags list, so not assessed: " + escape(", ".join(missing)))
        vec, matrix = label_index(CSV.stat().st_mtime)
        sims = (matrix @ vec.transform(["|".join(found_list)]).T).toarray().ravel()
        best = [k for k in sims.argsort()[::-1][:3] if sims[k] > 0]
        if not best:
            st.info("No catalog product shares these ingredients. Check that they are separated by commas.")
        else:
            st.markdown("**Closest catalog matches**")
            for col, k in zip(st.columns(3), best):
                with col:
                    card(df.iloc[k], "scan", f" <b>{sims[k]:.0%} similar</b>")
        st.caption("Flags are general guidance from ingredient names, not a safety verdict.")

def search_filter(d):
    term = ss.get("p_search", "").strip().lower()
    if not term:
        return d
    hay = (d["brand_name"].astype(str) + " " + d["product_name"].astype(str) + " " + d["ingredients"].str.replace("|", " ")).str.lower()
    return d[hay.str.contains(term, regex=False)]

search_col, pick_col = st.columns([2, 3])
search_col.text_input("Search", value=ss["p_search"], placeholder="Search brand, product, or ingredient...", key="w_search", on_change=keep("search"))
matched = search_filter(apply_filters(df))
options = sorted(matched[matched["ingredients"] != ""]["product_id"], key=names.get)
if matched.empty:
    st.markdown('<div class="glass" style="text-align:center">🫧 🎀 🫧<h4>No glow twins match yet</h4>'
                'Nothing fits your filters and search. Loosen them or start fresh.</div>', unsafe_allow_html=True)
    st.button("Clear Filters", key="clear_empty", type="primary", on_click=clear_filters)
    back_next("bottom")
    st.stop()
if not options:
    options = sorted(df[df["ingredients"] != ""]["product_id"], key=names.get)
    st.caption("Your filtered products have no ingredient lists, so the picker shows the full formula catalog. See Explore Catalog for your matches.")
ss["w_pick"] = ss["w_pick"] if ss.get("w_pick") in options else ss["p_pick"] if ss["p_pick"] in options else options[0]
pid = pick_col.selectbox("Find your glow twin: pick a product", options, format_func=names.get, key="w_pick", on_change=keep("pick"))
ss["p_pick"] = pid
pick_col.caption(f"{len(matched)} products match your filters and search.")
sel = by_id.loc[pid]
ranked = [i for i, _ in similar.get(pid, []) if i in by_id.index]
t1, t2, t3, t4, t6 = st.tabs(["💖 Glow Twins & Dupes", "Review Tea ☕", "Ingredient Clusters", "Explore Catalog", "Dupe Battle"])

with t1:
    card(sel, "selected")
    a, b = st.columns(2)
    n = a.slider("Matches to show", 5, 10, 5)
    cheaper = b.toggle("Cheaper Dupes Only (lower ₹ price)")
    scores = dict(similar.get(pid, []))
    found = apply_filters(df[df["product_id"].isin(scores)])
    if cheaper:
        found = found[found["price_inr"] < sel.price_inr]
    found = found.assign(score=found["product_id"].map(scores).astype(float))
    found = found.assign(order=found["score"] + [0.02 * season_fit(r) for r in found.itertuples()]).sort_values("order", ascending=False).head(n)
    if found.empty:
        st.info("No matches in the 15 closest products. Try loosening the sidebar filters.")
    for r in found.itertuples():
        saving = sel.price_inr - r.price_inr
        extra = f' <b>{r.score:.0%} similar</b>' + (f" · <b>Save {inr(saving)}</b>" if saving > 0 else "") + f'<div class="bar"><i style="width:{r.score:.0%}"></i></div>'
        card(r, "dupe", extra, set(items(sel)))
    st.caption("Pink: shared with your product. Plum: active. Similarity ignores concentrations and performance.")

with t2:
    st.subheader(names[pid])
    if not sel.has_reviews:
        st.info("No review data for this product.")
    else:
        m = st.columns(4)
        m[0].metric("Reviews analyzed", f"{int(sel.n_reviews):,}")
        m[1].metric("Would recommend", "n/a" if pd.isna(sel.pct_recommend) else f"{sel.pct_recommend:.0f}%")
        m[2].metric("Positive (4–5 ★)", f"{sel.pct_positive:.0f}%")
        m[3].metric("Negative (1–2 ★)", f"{sel.pct_negative:.0f}%")
        rows = [{"Skin type": s, "Average rating": sel[f"rating_{s.lower()}"], "Reviews": int(sel[f"n_{s.lower()}"])}
                for s in SKINS if sel[f"n_{s.lower()}"] > 0]
        if rows:
            st.plotly_chart(px.bar(pd.DataFrame(rows), x="Skin type", y="Average rating", hover_data=["Reviews"],
                                   range_y=[0, 5], color_discrete_sequence=["#D87093"]), key="reviews_chart")
        st.caption("Sensitive is inferred from reviews that mention “sensitive skin”.")
        for col, title, field in zip(st.columns(2), ["Themes in positive reviews", "Themes in negative reviews"], ["pos_keywords", "neg_keywords"]):
            col.markdown(f"**{title}**")
            col.markdown(pills([w for w in sel[field].split("|") if w]) or "Not enough reviews.", unsafe_allow_html=True)

with t3:
    fig = px.scatter(df[df["x"].notna()], x="x", y="y", color="cluster_label", hover_name="product_name",
                     hover_data={"brand_name": True, "price_inr": ":,.0f", "x": False, "y": False},
                     labels={"cluster_label": "Cluster", "price_inr": "Price (₹)", "brand_name": "Brand"},
                     color_discrete_sequence=px.colors.qualitative.Safe)
    fig.add_trace(pgo.Scatter(x=[sel.x], y=[sel.y], mode="markers", name="Selected",
                             marker=dict(symbol="star", size=20, color="#2E2528")))
    fig.update_layout(height=580, xaxis_title="Ingredient dimension 1", yaxis_title="Ingredient dimension 2")
    st.plotly_chart(fig, key="cluster_chart")
    for r in df.dropna(subset=["cluster"]).drop_duplicates("cluster").sort_values("cluster").itertuples():
        st.markdown(f"**{escape(r.cluster_label)}**<br>{pills(r.cluster_terms.split('|'))}", unsafe_allow_html=True)

with t4:
    view = search_filter(apply_filters(df))
    base = view["rating" if skin == "All" else f"rating_{skin.lower()}"]
    view = view.assign(order=base + [0.15 * season_fit(r) for r in view.itertuples()]).sort_values("order", ascending=False)
    st.write(f"{len(view)} products match your filters.")
    st.caption("Sample-catalog prices are approximate and their ratings are made up.")
    LABELS = {"brand_name": "Brand", "product_name": "Product", "secondary_category": "Category", "tertiary_category": "Subcategory",
              "price_inr": "Price (₹)", "rating": "Rating (★)", "cluster_label": "Formula Type", "rating_dry": "Dry Skin Rating",
              "rating_oily": "Oily Skin Rating", "rating_combination": "Combo Skin Rating", "rating_normal": "Normal Skin Rating",
              "rating_sensitive": "Sensitive Skin Rating", "skin_tags": "Skin Types", "concern_tags": "Concerns"}
    cols = ["brand_name", "product_name", "secondary_category", "tertiary_category", "price_inr", "rating", "cluster_label", "skin_tags", "concern_tags"]
    if skin != "All":
        cols.append(f"rating_{skin.lower()}")
    shown = view[cols].replace({"skin_tags": r"\|", "concern_tags": r"\|"}, ", ", regex=True)
    formats = {"price_inr": inr, "rating": "{:.1f}", **{c: "{:.1f}" for c in cols if c.startswith("rating_")}}
    st.dataframe(shown.style.format(formats, na_rep="Not listed"), hide_index=True, column_config={c: LABELS[c] for c in cols})
    st.download_button("Download these results", shown.rename(columns=LABELS).to_csv(index=False), "dewmatch_results.csv", "text/csv")
    if not view.empty:
        pick_id = st.selectbox("Save a product from these results", view["product_id"].tolist(), format_func=names.get)
        add_button(pick_id, "catalog")

with t6:
    st.session_state.setdefault("battle_a", ordered[0])
    st.session_state.setdefault("battle_b", ordered[min(1, len(ordered) - 1)])

    def load_dupe(first, second):
        st.session_state.update(battle_a=first, battle_b=second)

    if ranked:
        st.button("Compare selected product with its top dupe", on_click=load_dupe, args=(pid, ranked[0]))
    a, b = st.columns(2)
    one = by_id.loc[a.selectbox("Product A", ordered, format_func=names.get, key="battle_a")]
    two = by_id.loc[b.selectbox("Product B", ordered, format_func=names.get, key="battle_b")]
    if one.product_id == two.product_id:
        st.info("Pick two different products.")
    else:
        with a:
            card(one, "battle_a")
        with b:
            card(two, "battle_b")
        low, high = sorted([one, two], key=lambda r: r.price_inr)
        diff = high.price_inr - low.price_inr
        if diff:
            st.subheader(f"Save {inr(diff)} · {diff / high.price_inr:.0%} cheaper with {low.product_name}")
        else:
            st.subheader("Both cost the same")
        first, second = set(items(one)), set(items(two))
        shared = first & second
        overlap = len(shared) / max(len(first | second), 1)
        st.progress(overlap, text=f"Ingredient overlap: {overlap:.0%} (excluding water)")
        st.markdown("**Shared actives**")
        st.markdown(ing_pills(sorted(i for i in shared if matches(i, ACTIVE_KEYS))) or "None listed.", unsafe_allow_html=True)
        for col, r, only in zip(st.columns(2), [one, two], [first - second, second - first]):
            col.markdown(f"**Only in {escape(r.product_name)}**")
            col.markdown(ing_pills(sorted(only)) or "Nothing unique.", unsafe_allow_html=True)
        chart = pd.DataFrame([{"Skin type": s, "Product": names[r.product_id], "Rating": r[f"rating_{s.lower()}"]}
                              for r in (one, two) for s in SKINS])
        st.plotly_chart(px.bar(chart, x="Skin type", y="Rating", color="Product", barmode="group", range_y=[0, 5],
                               color_discrete_sequence=["#D87093", "#6F2C48"]), key="battle_chart")
back_next("bottom")
