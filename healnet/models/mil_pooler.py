import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

class GatedAttentionPooling(nn.Module):
    """
    Gated attention mechanism for MIL
    """
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.V = nn.Linear(input_dim, hidden_dim) # feature transformation
        self.U = nn.Linear(input_dim, hidden_dim) # gating mechanism
        self.w = nn.Linear(hidden_dim, 1) # cal logits
        self.dropout = nn.Dropout(p=0.25)

    def forward(self, h):
        tanh_val = torch.tanh(self.V(h))
        sigm_val = torch.sigmoid(self.U(h))

        gated_out = tanh_val * sigm_val 
        gated_out = self.dropout(gated_out)

        scores = self.w(gated_out)
        weights = F.softmax(scores, dim=0)
        aggregate_feature = torch.sum(weights * h, dim=0, keepdim=True)

        return aggregate_feature, weights


class SingleMIL(nn.Module):
    """ Single MIL for each modality """
    def __init__(self, input_dim: int, hidden_dims: List[int]):
        """
        Args:
            input_dim (int): The dimension of input
            hidden_dims (List): The dimensions of linear layers
        """
        super().__init__()

        self.patch_attention = GatedAttentionPooling(input_dim)

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(p=0.3))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())

        self.mlp = nn.Sequential(*layers)

    def forward(self, patient_images: List[torch.Tensor]):
        """
        Args:
            bag_features (List[torch.Tensor]): all instances of 1 modality for one patient

        Return:
            max_prob (float): highest survival probability among all instances
            max_features (feature_dim, ): the feature of the selected instance
        """
        if len(patient_images) == 0:
            return None, None, None

        image_embeds = []
        device = next(self.parameters()).device

        # In dataset loaders, missing tensors are padded to [1, 768]. If we are here, we might just have 1 element anyway.
        for img in patient_images:
            img = img.to(device)
            # if img is 1D somehow, make it 2D
            if img.dim() == 1:
                img = img.unsqueeze(0)
            compressed_img, _ = self.patch_attention(img)
            image_embeds.append(compressed_img)

        bag_features = torch.cat(image_embeds, dim=0)
        instances_probs = self.mlp(bag_features)

        max_ids = torch.argmax(instances_probs)
        max_probs = instances_probs[max_ids]
        max_features = bag_features[max_ids]

        return max_probs, max_features, max_ids
