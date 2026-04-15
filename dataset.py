import os
import torch
from torch.utils.data import Dataset
import numpy as np

class DHG14Dataset(Dataset):
    """
    Dataset loader for DHG-14/28 (SHREC 2017) or custom MediaPipe skeletal data.
    Automatically handles dropping depth (Z) for 2D, and calculates structural properties.
    If actual data not found, will generate dummy data for testing code correctness.
    """
    def __init__(self, data_dir='data', split='train', num_classes=14, synthetic_fallback=True):
        self.data_dir = data_dir
        self.split = split
        self.num_classes = num_classes
        self.samples = []
        
        # In a real scenario, we parse the DHG-14 structure:
        # e.g., gesture_{1..14}/finger_{1..2}/subject_{1..28}/essai_{1..5}/skeleton_world.txt
        
        self._load_or_synthesize(synthetic_fallback)
        self._build_kinematic_tree()

    def _build_kinematic_tree(self):
        # 22 joints standard for DHG or 21 for MediaPipe. 
        # Using 21 for MediaPipe compatibility.
        V = 21
        self.edges = []
        # Thumb, Index, Middle, Ring, Pinky
        fingers = [[0,1,2,3,4], [0,5,6,7,8], [0,9,10,11,12], [0,13,14,15,16], [0,17,18,19,20]]
        for finger in fingers:
            for i in range(len(finger)-1):
                self.edges.append([finger[i], finger[i+1]])
                self.edges.append([finger[i+1], finger[i]]) # undirected
        self.edge_index = torch.tensor(self.edges, dtype=torch.long).t().contiguous()

    def _load_or_synthesize(self, fallback):
        # We look for the standard DHG-14 structure:
        # data/gesture_1/finger_1/subject_1/essai_1/skeleton_image.txt
        dhg_path = os.path.join(self.data_dir, 'DHG')
        
        if os.path.exists(dhg_path) and len(os.listdir(dhg_path)) > 0:
            print(f"Discovered DHG path: {dhg_path}. Loading real dataset...")
            # Walk structure
            for gesture_dir in os.listdir(dhg_path):
                if not gesture_dir.startswith('gesture_'): continue
                label = int(gesture_dir.split('_')[1]) - 1 # 0 to 13
                g_path = os.path.join(dhg_path, gesture_dir)
                
                for finger_dir in os.listdir(g_path):
                    f_path = os.path.join(g_path, finger_dir)
                    for subject_dir in os.listdir(f_path):
                        s_path = os.path.join(f_path, subject_dir)
                        for essai_dir in os.listdir(s_path):
                            e_path = os.path.join(s_path, essai_dir)
                            
                            # Using skeleton_image.txt for 2D coords
                            txt_file = os.path.join(e_path, 'skeleton_image.txt')
                            if not os.path.exists(txt_file): continue
                            
                            with open(txt_file, 'r') as f:
                                # SHREC lines are: x1 y1 x2 y2 ... x22 y22 
                                frames_data = []
                                for line in f.readlines():
                                    line_np = line.strip()
                                    if not line_np: continue
                                    vals = np.array([float(v) for v in line_np.split()])
                                    # 22 joints * 2 coords = 44 float sequence
                                    coords = vals.reshape(22, 2)
                                    # Drop the extra joint to match MediaPipe 21 setup (e.g. drop the wrist or palm base)
                                    coords = coords[:21, :] 
                                    frames_data.append(coords)
                            
                            if len(frames_data) == 0: continue
                            frames_data = np.array(frames_data)
                            
                            # For single hand evaluation, we push it to the right hand and leave left hand None
                            self.samples.append({
                                'left': None,
                                'right': frames_data, # (T, 21, 2)
                                'label': label
                            })
            print(f"Successfully loaded {len(self.samples)} real samples.")
            
        if len(self.samples) == 0 and fallback:
            print("No real DHG data found or accessible! Falling back to synthetic array generation...")
            num_samples = 100 if self.split == 'train' else 30
            for _ in range(num_samples):
                label = np.random.randint(0, self.num_classes)
                frames = np.random.randint(25, 40)
                has_left = np.random.rand() > 0.3
                left_coords = np.random.randn(frames, 21, 2) if has_left else None
                has_right = np.random.rand() > 0.3 if has_left else True
                right_coords = np.random.randn(frames, 21, 2) if has_right else None
                self.samples.append({'left': left_coords, 'right': right_coords, 'label': label})

    def pad_sequence(self, x, target_frames=30):
        # x is (Frames, 21, 2)
        frames = x.shape[0]
        if frames >= target_frames:
            # Subsample or crop
            # Here we just take the first target_frames
            step = frames / target_frames
            indices = np.arange(0, frames, step).astype(int)[:target_frames]
            return x[indices]
        else:
            # Pad with zeros
            pad = np.zeros((target_frames - frames, 21, 2))
            return np.concatenate([x, pad], axis=0)

    def extract_edge_features(self, x):
        # x: (T, V, 2)
        # Returns batched edge_index and edge_attr
        T, V, C = x.shape
        batched_edge_index = []
        node_offset = 0
        edge_attr = []

        # We must construct a completely flat graph for the T dimension (B is handled by DataLoader collate later)
        # Actually, let's keep edge_index per item, and collate function will batch it!
        # But wait, PyG's DataLoader expects Data objects. 
        # We will manually batch edges in `train.py` or output T * NumEdges here.
        for t in range(T):
            batched_edge_index.append(self.edge_index + node_offset)
            # Edge attr: distance or differences
            for u, v in self.edges:
                diff = x[t, v] - x[t, u]
                edge_attr.append(diff)
            node_offset += V
            
        batched_edge_index = torch.cat(batched_edge_index, dim=1)
        edge_attr = torch.tensor(np.array(edge_attr), dtype=torch.float32)
        return batched_edge_index, edge_attr

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        out_left = None
        out_right = None

        if item['left'] is not None:
            l_pad = self.pad_sequence(item['left'], 30)
            edge_idx, edge_attr = self.extract_edge_features(l_pad)
            out_left = {
                'x': torch.tensor(l_pad, dtype=torch.float32),
                'edge_index': edge_idx,
                'edge_attr': edge_attr,
                'mask': torch.tensor(True, dtype=torch.bool)
            }
        
        if item['right'] is not None:
            r_pad = self.pad_sequence(item['right'], 30)
            edge_idx, edge_attr = self.extract_edge_features(r_pad)
            out_right = {
                'x': torch.tensor(r_pad, dtype=torch.float32),
                'edge_index': edge_idx,
                'edge_attr': edge_attr,
                'mask': torch.tensor(True, dtype=torch.bool)
            }
            
        return {
            'left': out_left,
            'right': out_right,
            'label': torch.tensor(item['label'], dtype=torch.long)
        }
