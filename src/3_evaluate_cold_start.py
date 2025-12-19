import torch
import torch.nn.functional as F
from torch_geometric.nn import LightGCN
from torch_geometric.transforms import RandomLinkSplit
import os
import random
import numpy as np
from tqdm import tqdm

# --- CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) 
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(ROOT_DIR, "data", "graph_data.pt")
MODEL_PATH = os.path.join(ROOT_DIR, "models", "recommender_hybrid_bert.pth")
EMBEDDING_SIZE = 384
K_NEIGHBORS = 10  # We check if the target is in the top 10

# --- REPRODUCIBILITY (CRITICAL) ---
# Must match the seed used in training to get the same test set!
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

set_seed(42)

def evaluate_hit_rate():
    print("1. Loading Data...")
    if not os.path.exists(DATA_PATH) or not os.path.exists(MODEL_PATH):
        print("❌ Error: Missing files.")
        return

    # Load Full Data
    data = torch.load(DATA_PATH, weights_only=False)
    data.num_nodes = data.num_users + data.num_products
    
    # Re-create the Train/Val/Test Split (Same as Training)
    transform = RandomLinkSplit(
        is_undirected=False, 
        add_negative_train_samples=False,
        num_val=0.1, 
        num_test=0.1,
        neg_sampling_ratio=0.0 # We only care about positive edges for this test
    )
    train_data, val_data, test_data = transform(data)
    
    # Load Model
    device = torch.device('cpu')
    model = LightGCN(num_nodes=data.num_nodes, embedding_dim=EMBEDDING_SIZE, num_layers=4).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    print("2. Generating Embeddings...")
    with torch.no_grad():
        # Get embeddings for ALL nodes
        all_embeddings = model.get_embedding(data.edge_index)
        # Extract just the product embeddings
        product_embeddings = all_embeddings[data.num_users:] 
    
    print(f"3. Running 'Next Item' Simulation (K={K_NEIGHBORS})...")
    
    hits = 0
    total_test_cases = 0
    
    # We iterate through the TEST set edges. 
    # Each edge represents a (User, Product) interaction that was hidden from training.
    # We want to see if we could have predicted this product based on the user's OTHER purchases.
    
    test_edges = test_data.edge_label_index
    # Format: [ [UserIDs], [ProductIDs] ]
    # ProductIDs in the edge_index are shifted by num_users, so we adjust back for lookups
    
    # Group interactions by User
    user_history = {}
    
    # Fill history from TRAINING data (What we already knew about the user)
    train_users = train_data.edge_index[0].tolist()
    train_items = (train_data.edge_index[1] - data.num_users).tolist()
    
    for u, i in zip(train_users, train_items):
        if u not in user_history: user_history[u] = []
        user_history[u].append(i)

    # Evaluate on TEST edges
    test_users = test_edges[0].tolist()
    test_items = (test_edges[1] - data.num_users).tolist()
    
    # To save time, we sample 1000 random test cases if the set is huge
    indices = list(range(len(test_users)))
    if len(indices) > 1000:
        indices = random.sample(indices, 1000)
        
    for idx in tqdm(indices, desc="Evaluating"):
        user_id = test_users[idx]
        target_item_idx = test_items[idx] # The item they ACTUALLY bought (Hidden)
        
        # Check if user has history in training set
        history = user_history.get(user_id, [])
        
        if not history:
            continue # Pure cold start (0 history) - can't evaluate Item-to-Item here
            
        # SIMULATION:
        # Pick the user's LAST purchase from history as the "Anchor"
        # (We assume they searched for this item)
        anchor_item_idx = history[-1]
        
        # Calculate Similarity between Anchor and ALL products
        anchor_emb = product_embeddings[anchor_item_idx]
        scores = F.cosine_similarity(anchor_emb.unsqueeze(0), product_embeddings)
        
        # Mask the anchor itself (so we don't recommend the input)
        scores[anchor_item_idx] = -1.0
        
        # Get Top K
        _, top_indices = torch.topk(scores, k=K_NEIGHBORS)
        
        # HIT? Is the Target Item in the Top K recommendations?
        if target_item_idx in top_indices.tolist():
            hits += 1
            
        total_test_cases += 1
        
    if total_test_cases == 0:
        print("Warning: No valid test cases found.")
        return

    hit_rate = hits / total_test_cases
    print("-" * 50)
    print(f"RESULTS (Hit Rate @ {K_NEIGHBORS})")
    print("-" * 50)
    print(f"Total Simulations: {total_test_cases}")
    print(f"Successful Predictions: {hits}")
    print(f"Hit Rate: {hit_rate:.4f} ({hit_rate*100:.2f}%)")
    print("-" * 50)
    print("Interpretation: In {:.2f}% of cases, the item a user bought next\nwas in the top {} recommendations of their previous purchase.".format(hit_rate*100, K_NEIGHBORS))

if __name__ == "__main__":
    evaluate_hit_rate()