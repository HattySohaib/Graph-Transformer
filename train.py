import torch
from torch.utils.data import DataLoader, random_split
from torch import optim
from tqdm import tqdm
import numpy as np

# PyTorch Metric Learning
from pytorch_metric_learning import losses
from pytorch_metric_learning.samplers import MPerClassSampler
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator

from models import SiameseGestureNet
from dataset import DHG14Dataset

def custom_collate(batch):
    """
    Collate function to handle the dictionary structure for identical missing hands.
    Normally we would batch Graph Data using `torch_geometric.data.Batch`, 
    but for this simplified pure PyTorch/batched-edge representation, we stack the tensors.
    """
    lefts = []
    rights = []
    labels = []
    
    for item in batch:
        lefts.append(item['left'])
        rights.append(item['right'])
        labels.append(item['label'])
        
    labels = torch.stack(labels)
    
    def process_hand(hand_batch):
        # hand_batch is a list of either dicts or None
        masks = [h['mask'] if h is not None else torch.tensor(False, dtype=torch.bool) for h in hand_batch]
        masks = torch.stack(masks)
        
        # If all hands in batch are missing, return None
        if not masks.any():
            return None
            
        x_list = []
        edge_index_list = []
        edge_attr_list = []
        
        # Determine V and T from a valid hand
        valid_h = next(h for h in hand_batch if h is not None)
        T, V, _ = valid_h['x'].shape
        
        offset = 0
        for i, h in enumerate(hand_batch):
            if h is not None:
                x_list.append(h['x'])
                # Shift edge_index to avoid cross-batch linking
                edge_index_list.append(h['edge_index'] + offset)
                edge_attr_list.append(h['edge_attr'])
                # The total nodes added for this batch item = T * V
                offset += T * V
            else:
                # Append blank data that will be masked out anyway just to keep batch dimensions uniform
                # Though our fusion net substitutes `zeros` for missing hands.
                # So we can just skip it here and reconstruct at output if we tracked indices, but it's easier 
                # to just append zeros.
                x_list.append(torch.zeros(valid_h['x'].shape))
                edge_index_list.append(torch.zeros(valid_h['edge_index'].shape, dtype=torch.long) + offset)
                edge_attr_list.append(torch.zeros(valid_h['edge_attr'].shape))
                offset += T * V
                
        return {
            'x': torch.stack(x_list),
            'edge_index': torch.cat(edge_index_list, dim=1),
            'edge_attr': torch.cat(edge_attr_list, dim=0),
            'mask': masks
        }

    left_batch = process_hand(lefts)
    right_batch = process_hand(rights)
    
    return left_batch, right_batch, labels

def train_and_eval():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Dataset Initialization
    # Generates synthetic fallback DHG-14 structured 2.5D dummy data.
    full_dataset = DHG14Dataset(num_classes=14)
    print(f"Total dummy samples generated: {len(full_dataset)}")
    
    # Train/Val Split (80/20)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])
    
    # Extract labels for the sampler
    train_labels = [full_dataset.samples[idx]['label'] for idx in train_ds.indices]
    
    # MPerClassSampler guarantees 'm' samples per class in a batch, ideal for metric/episodic learning.
    train_sampler = MPerClassSampler(train_labels, m=4, length_before_new_iter=len(train_ds))
    
    # Dataloaders
    train_loader = DataLoader(
        train_ds, batch_size=16, sampler=train_sampler, collate_fn=custom_collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=16, shuffle=False, collate_fn=custom_collate
    )
    
    # 2. Model Initialization
    # Dual Attention Siamese Graph Transformer
    model = SiameseGestureNet(in_channels=2, edge_dim=2, hidden_dim=64, out_dim=256).to(device)
    
    # 3. ArcFace Loss Initialization
    # margin=28.6 degrees, scale=64 are common defaults
    num_classes = 14
    loss_fn = losses.ArcFaceLoss(num_classes=num_classes, embedding_size=256, margin=28.6, scale=64).to(device)
    
    optimizer = optim.AdamW(list(model.parameters()) + list(loss_fn.parameters()), lr=1e-3)
    
    # Calculator for evaluation
    accuracy_calculator = AccuracyCalculator(include=("precision_at_1", "mean_average_precision"))
    
    best_map = 0.0
    epochs = 5
    
    print("\n--- Starting Training ---")
    for epoch in range(epochs):
        model.train()
        loss_fn.train()
        total_loss = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for left_data, right_data, labels in loop:
            labels = labels.to(device)
            # Move data to device
            if left_data:
                left_data = {k: v.to(device) for k, v in left_data.items()}
            if right_data:
                right_data = {k: v.to(device) for k, v in right_data.items()}
                
            optimizer.zero_grad()
            
            # Forward pass provides L2 normalized embeddings
            embeddings = model(left_data, right_data)
            
            # ArcFace Loss calculation
            loss = loss_fn(embeddings, labels)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            loop.set_postfix({'loss': loss.item()})
            
        avg_train_loss = total_loss / len(train_loader)
        
        # Validation Phase
        print("Running Validation...")
        model.eval()
        loss_fn.eval()
        
        val_embeddings = []
        val_labels = []
        
        with torch.no_grad():
            for left_data, right_data, labels in val_loader:
                if left_data:
                    left_data = {k: v.to(device) for k, v in left_data.items()}
                if right_data:
                    right_data = {k: v.to(device) for k, v in right_data.items()}
                    
                embeddings = model(left_data, right_data)
                
                val_embeddings.append(embeddings.cpu())
                val_labels.append(labels.cpu())
                
        val_embeddings = torch.cat(val_embeddings, dim=0)
        val_labels = torch.cat(val_labels, dim=0)
        
        # Calculate metric learning accuracies
        accuracies = accuracy_calculator.get_accuracy(
            query=val_embeddings,
            reference=val_embeddings,
            query_labels=val_labels,
            reference_labels=val_labels,
            ref_includes_query=True
        )
        
        map_val = accuracies["mean_average_precision"]
        p1_val = accuracies["precision_at_1"]
        
        print(f"Epoch {epoch+1} Results -> Train Loss: {avg_train_loss:.4f} | Val mAP: {map_val:.4f} | Val P@1: {p1_val:.4f}")
        
        if map_val > best_map:
            best_map = map_val
            print(f"New Best mAP! Saving model...")
            torch.save(model.state_dict(), 'best_gesture_net.pth')
            
    print("\n--- Training Complete ---")
    print(f"Best Validation mAP: {best_map:.4f}")

if __name__ == '__main__':
    train_and_eval()
