import pandas as pd
import torch
import os
from sentence_transformers import SentenceTransformer

# --- CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) 
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data")

MAPPING_PATH = os.path.join(DATA_DIR, "product_mapping.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "content_features.pt")

# MODEL CHOICE: 'all-MiniLM-L6-v2' 
# Fast and accurate for e-commerce titles
MODEL_NAME = 'all-MiniLM-L6-v2'

def encode_titles():
    print(f"1. Loading Mapping from {MAPPING_PATH}...")
    if not os.path.exists(MAPPING_PATH):
        print("Error: Mapping file not found. Run 1_export_for_training.py first.")
        return
        
    df = pd.read_csv(MAPPING_PATH)
    
    # Sort by product_idx to ensure alignment with LightGCN
    df = df.sort_values('product_idx')
    
    # Fill missing titles
    df['product_title'] = df['product_title'].fillna("Unknown Product")
    
    titles = df['product_title'].tolist()
    print(f"   Loaded {len(titles)} product titles.")

    print(f"2. Loading BERT Model ({MODEL_NAME})...")
    model = SentenceTransformer(MODEL_NAME)
    
    print("3. Encoding Titles (This takes ~30 seconds)...")
    # Convert text to vectors
    embeddings = model.encode(titles, convert_to_tensor=True, show_progress_bar=True)
    
    print(f"   Shape: {embeddings.shape}") 
    
    print(f"4. Saving to {OUTPUT_PATH}...")
    torch.save(embeddings, OUTPUT_PATH)
    print("Done! Content features saved.")

if __name__ == "__main__":
    encode_titles()