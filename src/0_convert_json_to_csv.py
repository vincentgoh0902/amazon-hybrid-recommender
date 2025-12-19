import pandas as pd
import gzip
import json
import os
from tqdm import tqdm

# --- CONFIGURATION ---
# Using relative paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # root of project
DATA_DIR = os.path.join(BASE_DIR, "data")
IMPORT_DIR = os.path.join(BASE_DIR, "import") # for neo4j import

# Input files
META_FILE = os.path.join(DATA_DIR, "meta_Electronics.json.gz")
REVIEWS_FILE = os.path.join(DATA_DIR, "Electronics_5.json.gz")

# Output files
PRODUCTS_CSV = os.path.join(IMPORT_DIR, "products.csv")
USERS_CSV = os.path.join(IMPORT_DIR, "users.csv")
RELATIONSHIPS_CSV = os.path.join(IMPORT_DIR, "relationships.csv")

def ensure_dirs():
    if not os.path.exists(IMPORT_DIR):
        os.makedirs(IMPORT_DIR)
        print(f"Created folder: {IMPORT_DIR}")

def process_products():
    print("\n1. Processing Products (Nodes)...")
    data = []

    count = 0
    with gzip.open(META_FILE, 'rb') as f:
        for line in tqdm(f, desc="Reading Metadata"):
            obj = json.loads(line)
            
            # Clean the price (remove $ sign if present)
            price = obj.get('price', '0').replace('$', '').replace(',', '')
            try:
                price = float(price)
            except:
                price = 0.0 # invalid price

            data.append({
                'asin': obj.get('asin'),
                'title': obj.get('title', 'Unknown Product'),
                'price': price,
                'categories': str(obj.get('categories', [])[0]) if obj.get('categories') else "Unknown"
            })
            
            count += 1
            if count > 50000: break # processing 50k products for speed, remove to process all

    df = pd.DataFrame(data)
    df.drop_duplicates(subset='asin', inplace=True)
    df.to_csv(PRODUCTS_CSV, index=False)
    print(f"Saved {len(df)} products to {PRODUCTS_CSV}")
    return set(df['asin'].unique()) # Return set of valid Product IDs

def process_reviews(valid_product_ids):
    print("\n2. Processing Reviews (Relationships)...")
    data_reviews = []
    users = set()
    
    count = 0
    with gzip.open(REVIEWS_FILE, 'rb') as f:
        for line in tqdm(f, desc="Reading Reviews"):
            obj = json.loads(line)
            
            # Only keep review if the product actually exists in our products.csv
            if obj.get('asin') in valid_product_ids:
                data_reviews.append({
                    'reviewerID': obj.get('reviewerID'),
                    'asin': obj.get('asin'),
                    'rating': obj.get('overall', 0),
                    'timestamp': obj.get('unixReviewTime')
                })
                users.add(obj.get('reviewerID'))
            
            count += 1
            if count > 100000: break # processing 100k reviews for speed, remove to process all

    # Save Relationships
    df_reviews = pd.DataFrame(data_reviews)
    df_reviews.to_csv(RELATIONSHIPS_CSV, index=False)
    print(f"Saved {len(df_reviews)} relationships to {RELATIONSHIPS_CSV}")

    # Save Unique Users
    df_users = pd.DataFrame(list(users), columns=['reviewerID'])
    df_users.to_csv(USERS_CSV, index=False)
    print(f"Saved {len(df_users)} unique users to {USERS_CSV}")

if __name__ == "__main__":
    ensure_dirs()
    if not os.path.exists(META_FILE) or not os.path.exists(REVIEWS_FILE):
        print(f"ERROR: Files not found in {DATA_DIR}")
        print("Please download 'meta_Electronics.json.gz' and 'Electronics_5.json.gz' first.")
    else:
        valid_ids = process_products()
        process_reviews(valid_ids)
        print("\nDONE! CSV files are ready in the 'import' folder.")