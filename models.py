import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv, global_mean_pool

class SpatialDualAttentionGraph(nn.Module):
    """
    Computes spatial attention over the hand graph at a single frame.
    Uses PyG TransformerConv to handle node (joint) and edge (bone) attributes.
    """
    def __init__(self, in_channels, out_channels, edge_dim, heads=4):
        super(SpatialDualAttentionGraph, self).__init__()
        # TransformerConv naturally computes joint-to-joint attention, 
        # and incorporates joint-to-edge attention if edge_attr is provided!
        self.conv = TransformerConv(
            in_channels=in_channels, 
            out_channels=out_channels // heads, 
            heads=heads, 
            edge_dim=edge_dim,
            dropout=0.1
        )
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x, edge_index, edge_attr):
        res = x
        x = self.conv(x, edge_index, edge_attr)
        x = F.gelu(x)
        if x.shape == res.shape:
            x = x + res
        x = self.norm(x)
        return x

class TemporalAttention(nn.Module):
    """
    Captures temporal progression across frames for each joint using a standard Transformer.
    """
    def __init__(self, d_model, heads=4, num_layers=2):
        super(TemporalAttention, self).__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, batch_first=True, dropout=0.1
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        # x is (Batch * Joints, Frames, d_model) -> reshape handles the joint temporal tracking
        return self.encoder(x)

class SingleHandSTGT(nn.Module):
    """
    Spatial-Temporal Graph Transformer for a single hand (Left or Right).
    """
    def __init__(self, in_channels=2, edge_dim=2, hidden_dim=64, num_frames=30, num_joints=21):
        super(SingleHandSTGT, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_joints = num_joints
        
        # Initial projection
        self.node_proj = nn.Linear(in_channels, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        
        # Spatial Block
        self.spatial_attn1 = SpatialDualAttentionGraph(hidden_dim, hidden_dim, hidden_dim)
        self.spatial_attn2 = SpatialDualAttentionGraph(hidden_dim, hidden_dim, hidden_dim)
        
        # Temporal Block
        self.temporal_attn = TemporalAttention(d_model=hidden_dim, heads=4, num_layers=2)
        
        # Dimensionality Reduction
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x, edge_index, edge_attr):
        """
        x: (Batch, Frames, Joints, Features) -> 2D is 2 features (X, Y)
        edge_index: (2, NumEdges)
        edge_attr: (Batch, Frames, NumEdges, Edge_Features)
        """
        B, T, V, C = x.shape
        x = self.node_proj(x)
        edge_attr = self.edge_proj(edge_attr)
        
        # --- Spatial Phase ---
        # Flatten Batch and Frames to process as independent graphs
        x_spatial = x.view(B * T * V, self.hidden_dim)
        # Note: In PyG, we do a batched graph, but since the skeleton is fixed, 
        # we can just repeat edge_index or process in a loop. For simplicity of pure pytorch:
        # We reshape and apply pseudo-batched edges. (A custom collate or batched edge logic is standard).
        # We'll use a simplified loop over B and T for exact bone matching if PyG batched data isn't used.
        # But assuming PyG `Data` Batching is passed in, we can process all at once.
        # Below is a PyG compatible flattening assuming x is (N, C) where N = B*T*V.
        
        # We assume edge_index is already batched appropriately to size (2, Number of batched edges)
        # and edge_attr is (Number of batched edges, Edge_Features).
        x_spatial = self.spatial_attn1(x_spatial, edge_index, edge_attr)
        x_spatial = self.spatial_attn2(x_spatial, edge_index, edge_attr)
        
        # --- Temporal Phase ---
        # Reshape to (Batch * Joints, Frames, hidden_dim)
        x_temp = x_spatial.view(B, T, V, self.hidden_dim)
        x_temp = x_temp.permute(0, 2, 1, 3).contiguous().view(B * V, T, self.hidden_dim)
        
        x_temp = self.temporal_attn(x_temp) # (B*V, T, hidden_dim)
        
        # Reconstruct to pool spatially & temporally
        x_out = x_temp.view(B, V, T, self.hidden_dim)
        # Global mean pool across joints (V) and frames (T)
        x_out = x_out.mean(dim=(1, 2)) # (B, hidden_dim)
        return x_out


class SiameseCrossHandFusion(nn.Module):
    def __init__(self, hidden_dim=64, out_dim=256):
        super(SiameseCrossHandFusion, self).__init__()
        # The cross-attention evaluates relationships between left and right hands
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, left_feat, right_feat, left_mask=None, right_mask=None):
        """
        left_feat: (Batch, hidden_dim) or None
        right_feat: (Batch, hidden_dim) or None
        """
        B = left_feat.shape[0] if left_feat is not None else right_feat.shape[0]
        device = left_feat.device if left_feat is not None else right_feat.device
        
        # Handle Missing Hands by substituting zeros.
        if left_feat is None or left_mask is None:
            left_feat = torch.zeros(B, left_feat.shape[-1] if left_feat is not None else right_feat.shape[-1], device=device)
        if right_feat is None or right_mask is None:
            right_feat = torch.zeros(B, right_feat.shape[-1] if right_feat is not None else left_feat.shape[-1], device=device)

        # Extend dims for MultiheadAttention seq length = 1
        left_feat_seq = left_feat.unsqueeze(1)
        right_feat_seq = right_feat.unsqueeze(1)
        
        # Cross Attention: Left queries Right, Right queries Left
        left_attended, _ = self.cross_attn(query=left_feat_seq, key=right_feat_seq, value=right_feat_seq)
        right_attended, _ = self.cross_attn(query=right_feat_seq, key=left_feat_seq, value=left_feat_seq)
        
        left_attended = left_attended.squeeze(1)
        right_attended = right_attended.squeeze(1)
        
        # Fusion
        fused = torch.cat([left_attended, right_attended], dim=-1)
        return self.mlp(fused)

class SiameseGestureNet(nn.Module):
    """
    Full Architecture
    """
    def __init__(self, in_channels=2, edge_dim=2, hidden_dim=64, out_dim=256, num_frames=30, num_joints=21):
        super(SiameseGestureNet, self).__init__()
        # Shared Weights ST-GT
        self.st_gt = SingleHandSTGT(in_channels, edge_dim, hidden_dim, num_frames, num_joints)
        # Fusion Layer
        self.fusion = SiameseCrossHandFusion(hidden_dim, out_dim)

    def forward(self, left_data, right_data):
        """
        data format dict with keys: x, edge_index, edge_attr, mask
        If hand is missing, left_data can be None or mask indicates False
        """
        left_feat = None
        right_feat = None
        
        left_mask = left_data.get('mask', None) if left_data else None
        right_mask = right_data.get('mask', None) if right_data else None

        if left_data is not None and (left_mask is None or left_mask.any()):
            left_feat = self.st_gt(left_data['x'], left_data['edge_index'], left_data['edge_attr'])
            
        if right_data is not None and (right_mask is None or right_mask.any()):
            # Using the SAME st_gt (Shared Weights)
            right_feat = self.st_gt(right_data['x'], right_data['edge_index'], right_data['edge_attr'])
            
        final_embedding = self.fusion(left_feat, right_feat, left_mask, right_mask)
        # Arcface expects L2 normalized embeddings
        final_embedding = F.normalize(final_embedding, p=2, dim=1)
        
        return final_embedding

if __name__ == "__main__":
    def get_dummy_data(B=2, T=30, V=21):
        x = torch.randn(B, T, V, 2)
        # Create a simple line graph for edges (e.g., 20 edges)
        edges = []
        for i in range(V-1):
            edges.append([i, i+1])
            edges.append([i+1, i])
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        
        # Batch the edge index for B and T
        batched_edge_index = []
        node_offset = 0
        for _ in range(B * T):
            batched_edge_index.append(edge_index + node_offset)
            node_offset += V
        batched_edge_index = torch.cat(batched_edge_index, dim=1)
        
        # Batched Edge attributes
        num_total_edges = batched_edge_index.shape[1]
        edge_attr = torch.randn(num_total_edges, 2)
        
        return {
            'x': x,
            'edge_index': batched_edge_index,
            'edge_attr': edge_attr,
            'mask': torch.ones(B, dtype=torch.bool)
        }

    valid_net = SiameseGestureNet()
    left = get_dummy_data()
    right = get_dummy_data()
    out = valid_net(left, right)
    print(f"Output embedding shape: {out.shape}") # Expected: [2, 256]
