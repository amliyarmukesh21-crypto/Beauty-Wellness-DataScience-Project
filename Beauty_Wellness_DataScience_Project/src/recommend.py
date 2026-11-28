"""Content-based beauty/wellness product recommender using TF-IDF + cosine similarity."""
from pathlib import Path
import argparse
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "beauty_wellness_products_demo.csv"

def load_data():
    df = pd.read_csv(DATA)
    required = ["product_id", "product_name", "category", "description", "attributes"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df = df.drop_duplicates(subset=["product_id"]).copy()
    for col in ["product_name", "category", "description", "attributes", "brand"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    df["combined_text"] = (
        df["product_name"] + " " + df["category"] + " " +
        df["description"] + " " + df["attributes"]
    )
    return df

def get_recommendations(df, product_id=None, product_name=None, top_n=5):
    if product_id:
        matches = df.index[df["product_id"].astype(str).str.lower() == product_id.lower()].tolist()
    elif product_name:
        matches = df.index[df["product_name"].str.lower() == product_name.lower()].tolist()
        if not matches:
            matches = df.index[df["product_name"].str.contains(product_name, case=False, na=False)].tolist()
    else:
        raise ValueError("Provide --product_id or --product_name.")
    if not matches:
        raise ValueError("No matching product found. Check the product ID or name.")
    query_idx = matches[0]

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(df["combined_text"])
    scores = cosine_similarity(matrix[query_idx], matrix).flatten()

    ranked = scores.argsort()[::-1]
    ranked = [i for i in ranked if i != query_idx][:top_n]
    result = df.iloc[ranked][["product_id", "product_name", "category", "brand", "price_inr", "rating"]].copy()
    result["similarity_score"] = [round(float(scores[i]), 3) for i in ranked]
    return df.iloc[query_idx], result

def main():
    parser = argparse.ArgumentParser(description="Recommend similar beauty and wellness products.")
    parser.add_argument("--product_id", help="Product ID, e.g. P001")
    parser.add_argument("--product_name", help="Exact or partial product name")
    parser.add_argument("--top_n", type=int, default=5, help="Number of recommendations")
    args = parser.parse_args()
    if args.top_n < 1:
        parser.error("--top_n must be at least 1")

    df = load_data()
    selected, recs = get_recommendations(
        df, product_id=args.product_id, product_name=args.product_name, top_n=args.top_n
    )
    print("\nSELECTED PRODUCT")
    print(f"{selected['product_id']} | {selected['product_name']} | {selected['category']}")
    print("\nTOP RECOMMENDATIONS")
    print(recs.to_string(index=False))
    print("\nNote: similarity measures text similarity only; it is not a medical or effectiveness assessment.")

if __name__ == "__main__":
    main()
