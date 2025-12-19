from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import torch
import torch.nn.functional as F
from torch_geometric.nn import LightGCN
from sentence_transformers import SentenceTransformer
import pandas as pd
import os

# --- CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) 
ROOT_DIR = os.path.dirname(SCRIPT_DIR)

# Paths
DATA_PATH = os.path.join(ROOT_DIR, "data", "graph_data.pt")
MODEL_PATH = os.path.join(ROOT_DIR, "models", "recommender_hybrid_bert.pth")
PRODUCTS_CSV = os.path.join(ROOT_DIR, "data", "product_mapping.csv")
CONTENT_PATH = os.path.join(ROOT_DIR, "data", "content_features.pt")

EMBEDDING_SIZE = 384
NUM_LAYERS = 4

# Global State
model = None
data = None
product_map = {}
bert_model = None
product_features = None
product_embeddings_gcn = None 

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, data, product_map, bert_model, product_features, product_embeddings_gcn
    print("Loading artifacts...")
    
    # Define CPU device explicitly for Docker
    device = torch.device('cpu')

    # 1. Load Graph Data & LightGCN Model
    data = torch.load(DATA_PATH, map_location=device, weights_only=False)
    
    model = LightGCN(num_nodes=data.num_nodes, embedding_dim=EMBEDDING_SIZE, num_layers=NUM_LAYERS).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    
    # 2. Pre-compute LightGCN Product Embeddings (For the Pivot)
    print("   Computing Graph Embeddings...")
    with torch.no_grad():
        all_embeddings = model.get_embedding(data.edge_index)
        product_embeddings_gcn = all_embeddings[data.num_users:] 
    
    # 3. Load Product Metadata
    df = pd.read_csv(PRODUCTS_CSV)
    product_map = df.set_index('product_idx').T.to_dict()
    
    # 4. Load BERT & Content Features
    print("   Loading BERT...")
    bert_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    product_features = torch.load(CONTENT_PATH, map_location=device, weights_only=False)
    
    print("System Ready!")
    yield
    print("Shutting down...")

app = FastAPI(title="Hybrid Recommender API", lifespan=lifespan)

# Recommendation Endpoints
@app.get("/recommend/{user_id}")
def recommend(user_id: int, k: int = 5):
    if user_id >= data.num_users:
        raise HTTPException(status_code=404, detail="User not found")
        
    with torch.no_grad():
        z = model.get_embedding(data.edge_index)
        user_emb = z[user_id]
        product_embs = z[data.num_users:]
        
        # Calculate scores
        scores = (user_emb @ product_embs.t()).sigmoid()
        
        # Retrieve history
        user_indices = data.edge_index[0]
        product_indices = data.edge_index[1] - data.num_users
        
        # Find indices where this user interacted
        history_mask = (user_indices == user_id)
        history_product_ids = product_indices[history_mask]
        
        # Get history details
        history_list = []
        for pid in history_product_ids.tolist()[:10]: # Limit to 10
            info = product_map.get(pid, {})
            history_list.append({
                "product_id": str(info.get('product_id', 'N/A')),
                "title": str(info.get('product_title', 'Unknown')),
            })
            
        # Set scores of history items to -1 so they aren't recommended again
        scores[history_product_ids] = -1.0
        
        top_scores, top_indices = torch.topk(scores, k=k)
        
    recs_response = []
    for idx, score in zip(top_indices.tolist(), top_scores.tolist()):
        info = product_map.get(idx, {})
        recs_response.append({
            "product_id": str(info.get('product_id', 'N/A')),
            "title": str(info.get('product_title', 'Unknown')),
            "score": float(score),
            # Friendly text
            "display_reason": "Recommended based on your purchase history",
            # Technical text
            "algorithm": "Collaborative Filtering (LightGCN)"
        })
        
    # Return both history and recommendations
    return {
        "user_id": user_id, 
        "history": history_list,
        "recommendations": recs_response
    }

# Search Endpoint (Cold Start)
@app.get("/search")
def search_products(query: str, k: int = 5):
    if not query:
        return {"recommendations": []}
        
    with torch.no_grad():
        # A. BERT Step
        query_emb = bert_model.encode(query, convert_to_tensor=True)
        bert_scores = F.cosine_similarity(query_emb.unsqueeze(0), product_features)
        
        best_match_idx = torch.argmax(bert_scores).item()
        best_match_score = bert_scores[best_match_idx].item()
        
        best_match_info = product_map.get(best_match_idx, {})
        best_match_title = best_match_info.get('product_title', 'Unknown')
        
        # B. Pivot Step
        anchor_gcn_emb = product_embeddings_gcn[best_match_idx]
        gcn_scores = F.cosine_similarity(anchor_gcn_emb.unsqueeze(0), product_embeddings_gcn)
        
        gcn_scores[best_match_idx] = -1.0
        top_scores, top_indices = torch.topk(gcn_scores, k=k)
        
    recs_response = []
    
    # Use actual best match score from BERT for first recommendation
    recs_response.append({
        "product_id": str(best_match_info.get('product_id', 'N/A')),
        "title": f"{best_match_title}", 
        "score": float(best_match_score), 
        "display_reason": f"Best match for your search '{query}'",
        "algorithm": "Semantic Search (BERT)"
    })
    
    for idx, score in zip(top_indices.tolist(), top_scores.tolist()):
        info = product_map.get(idx, {})
        recs_response.append({
            "product_id": str(info.get('product_id', 'N/A')),
            "title": str(info.get('product_title', 'Unknown')),
            "score": float(score),
            "display_reason": f"Customers who bought '{best_match_title}' also bought this",
            "algorithm": "Graph Pivot (LightGCN)"
        })
        
    return {"query": query, "recommendations": recs_response}