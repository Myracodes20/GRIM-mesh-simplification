"""
train_importance_gnn.py - Train category-conditioned GATv2 to predict vertex importance.
Uses custom QEM collapse order as pseudo-labels.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Dataset, DataLoader
from torch_geometric.nn import GATv2Conv
import trimesh
from pathlib import Path
from tqdm import tqdm

# Import your custom QEM simplifier (adjust name if needed)
from custom_qem_fixed import CustomQEMSimplifier

# ------------------------------------------------------------
# 1. Mesh to Graph conversion with features
# ------------------------------------------------------------
def compute_vertex_normals(vertices, faces):
    """Compute vertex normals using trimesh."""
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return mesh.vertex_normals

def compute_vertex_curvature(vertices, faces):
    """Approximate mean curvature."""
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    try:
        curvature = mesh.curvature
        return curvature.reshape(-1, 1)
    except:
        return np.zeros((len(vertices), 1))

def mesh_to_graph(mesh, include_normals=True, include_curvature=True):
    """Convert trimesh to PyG Data object."""
    vertices = mesh.vertices
    faces = mesh.faces
    
    features = [vertices]  # (x, y, z)
    if include_normals:
        normals = compute_vertex_normals(vertices, faces)
        features.append(normals)
    if include_curvature:
        curvature = compute_vertex_curvature(vertices, faces)
        features.append(curvature)
    
    x = np.hstack(features) if len(features) > 1 else features[0]
    
    # Build edge_index (undirected)
    edges = set()
    for f in faces:
        for i in range(3):
            v0, v1 = f[i], f[(i+1)%3]
            edges.add((min(v0, v1), max(v0, v1)))
    edge_index = torch.tensor(list(edges), dtype=torch.long).t().contiguous()
    
    return Data(x=torch.tensor(x, dtype=torch.float),
                edge_index=edge_index,
                pos=torch.tensor(vertices, dtype=torch.float))

# ------------------------------------------------------------
# 2. Generate importance labels using custom QEM
# ------------------------------------------------------------
def generate_labels_for_mesh(mesh_path, target_faces=None, force_recompute=False):
    """Generate vertex importance labels for a single mesh using custom QEM."""
    mesh_path = Path(mesh_path)
    label_path = mesh_path.with_suffix('.imp.npy')
    if not force_recompute and label_path.exists():
        return np.load(label_path)
    
    mesh = trimesh.load(str(mesh_path), force='mesh')
    if target_faces is None:
        target_faces = max(10, len(mesh.faces) // 4)  # simplify to 25%
    
    simplifier = CustomQEMSimplifier(mesh.vertices, mesh.faces, importance_func=None)
    verts, faces, collapse_seq = simplifier.simplify(target_faces=target_faces, verbose=False)
    
    # Vertex importance from collapse order (assumes static method or standalone function)
    vertex_imp, _ = CustomQEMSimplifier.compute_importance_from_collapse_sequence(
        mesh.vertices, mesh.faces, collapse_seq
    )
    
    np.save(label_path, vertex_imp)
    return vertex_imp

# ------------------------------------------------------------
# 3. PyTorch Geometric Dataset (corrected __len__ and __getitem__)
# ------------------------------------------------------------
class ModelNetImportanceDataset(Dataset):
    def __init__(self, root_dir, categories=None, max_per_category=None, 
                target_faces=None, force_recompute=False):
        super().__init__()
        self.root_dir = Path(root_dir)
        self.target_faces = target_faces
        self.force_recompute = force_recompute
        
        # Gather .obj files
        all_files = list(self.root_dir.rglob("*.obj"))
        if categories:
            all_files = [f for f in all_files if f.parent.parent.name in categories]
        
        # Limit per category
        if max_per_category:
            limited = []
            for cat in categories:
                cat_files = [f for f in all_files if f.parent.parent.name == cat]
                limited.extend(cat_files[:max_per_category])
            all_files = limited
        
        all_files.sort()
        self.obj_files = all_files
        
        # Build category mapping
        cats = sorted(set(f.parent.parent.name for f in all_files))
        self.cat_to_idx = {cat: i for i, cat in enumerate(cats)}
        self.idx_to_cat = {i: cat for cat, i in self.cat_to_idx.items()}
        
        print(f"Dataset: {len(self.obj_files)} meshes, categories: {cats}")
        print(f"  (max per category: {max_per_category if max_per_category else 'all'})")
    
    def __len__(self):
        return len(self.obj_files)
    
    def __getitem__(self, idx):
        obj_path = self.obj_files[idx]
        category = obj_path.parent.parent.name
        cat_idx = self.cat_to_idx[category]
        
        mesh = trimesh.load(str(obj_path), force='mesh')
        graph = mesh_to_graph(mesh)
        
        importance = generate_labels_for_mesh(obj_path, self.target_faces, self.force_recompute)
        graph.y = torch.tensor(importance, dtype=torch.float)
        graph.category = torch.tensor([cat_idx], dtype=torch.long)
        
        return graph

# ------------------------------------------------------------
# 4. Category-Conditioned GATv2 Model (handles batch=None)
# ------------------------------------------------------------
class CategoryGATv2(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, out_channels=1, 
                num_categories=40, cat_embed_dim=16, heads=4):
        super().__init__()
        self.cat_embedding = nn.Embedding(num_categories, cat_embed_dim)
        self.conv1 = GATv2Conv(in_channels + cat_embed_dim, hidden_channels, heads=heads, concat=True)
        self.conv2 = GATv2Conv(hidden_channels * heads, hidden_channels, heads=1, concat=False)
        self.lin = nn.Linear(hidden_channels, out_channels)
        
    def forward(self, x, edge_index, category_idx, batch=None):
        cat_emb = self.cat_embedding(category_idx)  # (batch_size, cat_embed_dim)
        if batch is not None:
            cat_emb_expanded = cat_emb[batch]
        else:
            # Single graph: expand to all nodes
            cat_emb_expanded = cat_emb.expand(x.size(0), -1)
        x = torch.cat([x, cat_emb_expanded], dim=1)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.1, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = self.lin(x)
        return torch.sigmoid(x).squeeze(-1)

# ------------------------------------------------------------
# 5. Training and evaluation functions
# ------------------------------------------------------------
def train(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.category, data.batch)
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.category, data.batch)
            loss = criterion(out, data.y)
            total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)

# ------------------------------------------------------------
# 6. Main entry point
# ------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='data/processed/ModelNet40')
    parser.add_argument('--categories', nargs='+', default=['chair', 'airplane', 'table'],
                        help='List of categories to use (e.g., chair airplane)')
    parser.add_argument('--max_per_category', type=int, default=100,
                        help='Number of meshes per category (reduce for faster training)')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--force_recompute', action='store_true',
                        help='Recompute QEM labels (otherwise load from cache)')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataset
    dataset = ModelNetImportanceDataset(
        root_dir=args.data_root,
        categories=args.categories,
        max_per_category=args.max_per_category,
        target_faces=None,
        force_recompute=args.force_recompute
    )
    
    # Train/val split
    n = len(dataset)
    indices = np.random.permutation(n)
    train_idx = indices[:int(0.8*n)]
    val_idx = indices[int(0.8*n):]
    
    train_dataset = torch.utils.data.Subset(dataset, train_idx)
    val_dataset = torch.utils.data.Subset(dataset, val_idx)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Model
    sample = dataset[0]
    in_channels = sample.x.size(1)
    num_cats = len(dataset.cat_to_idx)
    model = CategoryGATv2(in_channels=in_channels, hidden_channels=64, out_channels=1,
                        num_categories=num_cats, cat_embed_dim=16, heads=4).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    print(f"Training on {len(train_dataset)} meshes, validating on {len(val_dataset)}")
    best_val_loss = float('inf')
    for epoch in range(1, args.epochs+1):
        train_loss = train(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch:03d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_importance_model.pth')
            print("  -> saved best model")
    
    print("Training complete.")