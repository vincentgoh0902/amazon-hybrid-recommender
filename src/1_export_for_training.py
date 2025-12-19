import torch
from neo4j import GraphDatabase
from torch_geometric.data import Data
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from dotenv import load_dotenv

# --- CONFIGURATION ---
# Load environment variables
load_dotenv()

# Get the absolute path of the project Root (one level up from this script)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) # .../graph-ecommerce-recommender/src
ROOT_DIR = os.path.dirname(SCRIPT_DIR)                  # .../graph-ecommerce-recommender

# Set paths relative to Root
DATA_DIR = os.path.join(ROOT_DIR, "data")
SAVE_PATH = os.path.join(DATA_DIR, "graph_data.pt")

# Path for the mapping CSV
MAPPING_PATH = os.path.join(DATA_DIR, "product_mapping.csv")

# Database Configs
URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
USER = os.getenv("NEO4J_USER", "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
AUTH = (USER, PASSWORD)

def export_graph():
    print("1. Connecting to Neo4j...")
    try:
        driver = GraphDatabase.driver(URI, auth=AUTH)
        driver.verify_connectivity() 
    except Exception as e:
        print(f"Connection Failed: {e}")
        print("Check your .env file and ensure Neo4j is running.")
        return

    # --- QUERY: 3-Core Filtering + Fetch Titles ---
    query = """
    MATCH (u:User)-[:REVIEWED]->(p:Product)
    WITH u, count(p) as user_reviews
    WHERE user_reviews >= 3
    MATCH (u)-[:REVIEWED]->(p:Product)
    WITH p, count(u) as product_reviews, collect(u) as users
    WHERE product_reviews >= 3
    UNWIND users as u
    MATCH (u)-[:REVIEWED]->(p)
    RETURN u.id as user_id, p.id as product_id, p.title as product_title
    """
    
    with driver.session() as session:
        result = session.run(query)
        data_list = [r.data() for r in result]
        df = pd.DataFrame(data_list)
    
    if df.empty:
        print("No data found! Did you run the import script?")
        driver.close()
        return

    print(f"   Fetched {len(df)} interactions.")
    driver.close()

    # 2. Encode IDs to Integers
    print("2. Encoding IDs...")
    user_encoder = LabelEncoder()
    product_encoder = LabelEncoder()

    # Sort values to ensure reproducibility
    df.sort_values(by=['user_id', 'product_id'], inplace=True)

    df['user_idx'] = user_encoder.fit_transform(df['user_id'])
    df['product_idx'] = product_encoder.fit_transform(df['product_id'])

    # --- Save Product Mapping ---
    print(f"3. Saving Product Mapping to {MAPPING_PATH}...")
    # We drop duplicates to get a unique list of products: [Index, ID, Title]
    product_mapping = df[['product_idx', 'product_id', 'product_title']].drop_duplicates().sort_values('product_idx')
    product_mapping.to_csv(MAPPING_PATH, index=False)
    print(f"   Saved {len(product_mapping)} unique products.")

    # 4. Create Edge Index
    src = torch.tensor(df['user_idx'].values, dtype=torch.long)
    dst = torch.tensor(df['product_idx'].values, dtype=torch.long)
    
    # Bipartite Shift: Shift product IDs so they don't overlap with User IDs
    # Users are 0 to N-1
    # Products are N to N+M-1
    num_users = len(user_encoder.classes_)
    num_products = len(product_encoder.classes_)
    
    dst = dst + num_users 
    
    edge_index = torch.stack([src, dst], dim=0)

    # 5. Create PyTorch Data Object
    data = Data(edge_index=edge_index)
    data.num_users = num_users
    data.num_products = num_products
    # Explicitly set num_nodes to avoid PyTorch warnings later
    data.num_nodes = num_users + num_products
    
    print("4. Saving to PyTorch format...")
    torch.save(data, SAVE_PATH)
    print(f"Graph saved to {SAVE_PATH}")
    print(f" - Users: {num_users}")
    print(f" - Products: {num_products}")
    print(f" - Total Nodes: {data.num_nodes}")

if __name__ == "__main__":
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    export_graph()




