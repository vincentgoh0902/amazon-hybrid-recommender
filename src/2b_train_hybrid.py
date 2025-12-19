import torch
from torch_geometric.data import Data
from torch_geometric.nn import LightGCN
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.utils import negative_sampling
from sklearn.metrics import roc_auc_score
import os
import random
import numpy as np

# --- REPRODUCIBILITY SETUP ---
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42) # standard seed

# --- CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) 
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(ROOT_DIR, "data", "graph_data.pt")
CONTENT_PATH = os.path.join(ROOT_DIR, "data", "content_features.pt")

# SAVED MODEL PATH
MODEL_SAVE_PATH = os.path.join(ROOT_DIR, "models", "recommender_hybrid_bert.pth")

# --- HYBRID HYPERPARAMETERS ---
EPOCHS = 400 # 20 -> 100 -> 300 -> 400          
LR = 0.005 # Slightly lower LR since we are fine-tuning, not starting from scratch
EMBEDDING_SIZE = 384 # Matches BERT output (MiniLM is 384 dims)

def train():
    print("1. Loading Data & BERT Features...")
    if not os.path.exists(DATA_PATH) or not os.path.exists(CONTENT_PATH):
        print("Error: Files not found. Run previous scripts first.")
        return
        
    data = torch.load(DATA_PATH, weights_only=False)
    data.num_nodes = data.num_users + data.num_products
    
    # Load BERT Embeddings [807, 384]
    bert_features = torch.load(CONTENT_PATH, weights_only=False)
    print(f"   Loaded BERT features shape: {bert_features.shape}")
    
    # Split Data
    transform = RandomLinkSplit(
        is_undirected=False, 
        add_negative_train_samples=False,
        num_val=0.1, 
        num_test=0.1,
        neg_sampling_ratio=1.0
    )
    train_data, val_data, test_data = transform(data)
    
    # Device Configuration
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        print("   Accelerated with Apple Metal (MPS)")
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    # Initialise Model
    model = LightGCN(
        num_nodes=data.num_nodes, 
        embedding_dim=EMBEDDING_SIZE, 
        num_layers=4 # 3 -> 4 layers for deeper learning
    ).to(device)
    
    # --- HYBRID INJECTION ---
    print("2. Injecting BERT Knowledge into Graph Model...")
    with torch.no_grad():
        # The embedding matrix is size [Total_Nodes, 384]
        # Rows 0 to num_users-1 are Users.
        # Rows num_users to End are Products.
        
        # Overwrite the Product section with BERT features
        # Move bert_features to the same device as the model
        model.embedding.weight[data.num_users : data.num_nodes] = bert_features.to(device)
        
    print("   Injection Complete. Products now have semantic understanding.")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5) # Added weight decay
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.9) # gamma = 0.5 -> 0.9
    train_edge_index = train_data.edge_index.to(device) 

    print(f"3. Starting Hybrid Training ({EPOCHS} epochs)...")
    print("-" * 95)
    print(f"{'Epoch':^10} | {'Loss':^10} | {'Val AUC':^10} | {'Test AUC':^10} | {'LR':^10}")
    print("-" * 95)
    
    best_val_auc = 0
    
    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        
        # A. Forward Pass
        z = model.get_embedding(train_edge_index)
        
        # B. Negative Sampling
        pos_edge_index = train_data.edge_label_index.to(device)
        neg_edge_index = negative_sampling(
            edge_index=train_edge_index, 
            num_nodes=data.num_nodes,
            num_neg_samples=pos_edge_index.size(1),
            method='sparse'
        )
        
        # C. Loss Calculation
        pos_out = (z[pos_edge_index[0]] * z[pos_edge_index[1]]).sum(dim=-1)
        neg_out = (z[neg_edge_index[0]] * z[neg_edge_index[1]]).sum(dim=-1)
        loss = -torch.log(torch.sigmoid(pos_out - neg_out) + 1e-15).mean()
        
        loss.backward()
        optimizer.step()
        
        # D. Evaluation
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                z = model.get_embedding(train_edge_index)
                
                # Validation score
                val_edges = val_data.edge_label_index.to(device)
                val_labels = val_data.edge_label.cpu().numpy()
                val_scores = (z[val_edges[0]] * z[val_edges[1]]).sum(dim=-1).sigmoid().cpu().numpy()
                val_auc = roc_auc_score(val_labels, val_scores)
                
                # Test score
                test_edges = test_data.edge_label_index.to(device)
                test_labels = test_data.edge_label.cpu().numpy()
                test_scores = (z[test_edges[0]] * z[test_edges[1]]).sum(dim=-1).sigmoid().cpu().numpy()
                test_auc = roc_auc_score(test_labels, test_scores)
                
                current_lr = scheduler.get_last_lr()[0]
                print(f"{epoch+1:^10} | {loss:.4f}     | {val_auc:.4f}     | {test_auc:.4f}     | {current_lr:.5f}")
                
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    torch.save(model.state_dict(), MODEL_SAVE_PATH)
        
        scheduler.step()

    print("-" * 95)
    print(f"Hybrid Model saved to {MODEL_SAVE_PATH}")
    print(f"FINAL TEST METRIC: AUC = {test_auc:.4f}")

if __name__ == "__main__":
    train()
