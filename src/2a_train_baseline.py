import torch
from torch_geometric.data import Data
from torch_geometric.nn import LightGCN
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.utils import negative_sampling
from sklearn.metrics import roc_auc_score
import os

# --- CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) 
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(ROOT_DIR, "data", "graph_data.pt")

# Change save path for further optimised model
MODEL_SAVE_PATH = os.path.join(ROOT_DIR, "models", "recommender_optimised_v3.pth")

# --- TUNED HYPERPARAMETERS ---
EPOCHS = 300 # 20 -> 100 -> 300
LR = 0.01 
EMBEDDING_SIZE = 128 # 64 -> 128

def train():
    print("1. Loading Data...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: File not found at {DATA_PATH}")
        return
        
    data = torch.load(DATA_PATH, weights_only=False)
    data.num_nodes = data.num_users + data.num_products
    
    # Split: 80% Train, 10% Val, 10% Test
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
    
    # Initialise model
    model = LightGCN(
        num_nodes=data.num_nodes, 
        embedding_dim=EMBEDDING_SIZE, 
        num_layers=3
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    # --- Learning Rate Scheduler ---
    # Every 50 epochs, cut the learning rate in half.
    # This allows fine-tuning in later epochs.
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    train_edge_index = train_data.edge_index.to(device) 

    print(f"2. Starting Optimized Training ({EPOCHS} epochs)...")
    print("-" * 95)
    print(f"{'Epoch':^10} | {'Loss':^10} | {'Val AUC':^10} | {'Test AUC':^10} | {'LR':^10}")
    print("-" * 95)
    
    best_val_auc = 0
    
    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        
        # A. Forward Pass (Training View)
        z = model.get_embedding(train_edge_index)

        # B. Negative Sampling (Dynamic)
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
                
                # Save best model based on VALIDATION score (not Test)
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    torch.save(model.state_dict(), MODEL_SAVE_PATH)
        
        # Step the scheduler
        scheduler.step()

    print("-" * 95)
    print(f"Training Complete. Best Model saved to {MODEL_SAVE_PATH}")
    print(f"FINAL TEST METRIC: AUC = {test_auc:.4f}")

if __name__ == "__main__":
    train()

