"""
Test-only evaluation script for HEALNet.
Loads a saved checkpoint and evaluates on the test split, saving results to a JSON file.
"""

import os
import sys
import json
import argparse
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, balanced_accuracy_score
from torch.utils.data import DataLoader

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from healnet.models import HealNet
from healnet.utils import Config, flatten_config
from healnet.etl.mmist_loaders import MMISTDataset, custom_collate

from box import Box


def load_test_data(config, dataset, sources, batch_size=16):
    """Load only the test split."""
    test_dataset = MMISTDataset(config, dataset=dataset, split='test', sources=sources)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        collate_fn=custom_collate
    )
    return test_loader


def build_model(config, test_loader, sources, device):
    """Build model architecture from config (matching main.py logic)."""
    next_batch = next(iter(test_loader))
    feat = next_batch[0]
    
    num_sources = len(sources)
    input_channels = []
    input_axes = []
    
    for i in range(num_sources):
        f = feat[i]
        if isinstance(f, list):
            dim = 768
        elif len(f[0].shape) == 2:
            dim = f[0].shape[1]
        else:
            dim = f[0].shape[1]
        input_channels.append(dim)
        input_axes.append(1)
    
    output_dims = int(config["model_params.output_dims"])
    
    model = HealNet(
        n_modalities=num_sources,
        channel_dims=input_channels,
        num_spatial_axes=input_axes,
        out_dims=output_dims,
        num_freq_bands=config["model_params.num_freq_bands"],
        depth=config["model_params.depth"],
        max_freq=config["model_params.max_freq"],
        l_c=config["model_params.num_latents"],
        l_d=config["model_params.latent_dim"],
        cross_dim_head=config["model_params.cross_dim_head"],
        latent_dim_head=config["model_params.latent_dim_head"],
        x_heads=config["model_params.cross_heads"],
        l_heads=config["model_params.latent_heads"],
        attn_dropout=config["model_params.attn_dropout"],
        ff_dropout=config["model_params.ff_dropout"],
        weight_tie_layers=config["model_params.weight_tie_layers"],
        fourier_encode_data=config["model_params.fourier_encode_data"],
        self_per_cross_attn=config["model_params.self_per_cross_attn"],
        final_classifier_head=True,
        snn=config["model_params.snn"],
        sources=sources,
    )
    model.float()
    model.to(device)
    return model


def evaluate_test(model, test_loader, device):
    """Run evaluation on the test set and return metrics."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    
    all_preds = []
    all_labels = []
    total_loss = 0.0
    
    with torch.no_grad():
        for batch, (features, label, missing_mask) in enumerate(tqdm(test_loader, desc="Testing")):
            features = [feat.to(device) if isinstance(feat, torch.Tensor) else feat for feat in features]
            label = label.to(device)
            missing_mask = missing_mask.to(device)
            
            logits = model.forward(features, missing_mask=missing_mask)
            loss = loss_fn(logits, label)
            
            total_loss += loss.item()
            all_preds.append(torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy())
            all_labels.append(label.detach().cpu().numpy())
    
    total_loss /= len(test_loader)
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    pred_classes = (preds > 0.5).astype(int)
    
    try:
        auc = roc_auc_score(labels, preds)
    except Exception:
        auc = 0.5
    
    acc = accuracy_score(labels, pred_classes)
    f1 = f1_score(labels, pred_classes, zero_division=0)
    bacc = balanced_accuracy_score(labels, pred_classes)
    
    metrics = {
        "test_loss": float(round(total_loss, 6)),
        "test_auc": float(round(auc, 6)),
        "test_acc": float(round(acc, 6)),
        "test_f1": float(round(f1, 6)),
        "test_bacc": float(round(bacc, 6)),
        "n_test_samples": int(len(labels)),
        "n_positive": int(labels.sum()),
        "n_negative": int(len(labels) - labels.sum()),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Test HEALNet with a saved checkpoint")
    parser.add_argument("--config_path", type=str, required=True, help="Path to config YAML file")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (mmist/synapse)")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to best checkpoint .pt file")
    parser.add_argument("--output_dir", type=str, default=".", help="Base output directory")
    parser.add_argument("--result_file", type=str, required=True, help="Path to save JSON results")
    args = parser.parse_args()
    
    # Load config
    config = Config(args.config_path).read()
    config = flatten_config(config)
    sources = config.sources
    sources_tag = "_".join(sources)
    
    print(f"=" * 60)
    print(f"Testing: {args.dataset} -> {' '.join(sources)}")
    print(f"Checkpoint: {args.checkpoint_path}")
    print(f"=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load test data
    print("Loading test data...")
    test_loader = load_test_data(config, dataset=args.dataset, sources=sources,
                                  batch_size=config["train_loop.batch_size"])
    print(f"Test set: {len(test_loader.dataset)} samples, {len(test_loader)} batches")
    
    # Build model architecture
    print("Building model...")
    model = build_model(config, test_loader, sources, device)
    
    # Load checkpoint weights
    print(f"Loading checkpoint from {args.checkpoint_path}...")
    checkpoint_weights = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint_weights)
    print("Checkpoint loaded successfully.")
    
    # Evaluate
    print("Running test evaluation...")
    metrics = evaluate_test(model, test_loader, device)
    
    # Add metadata
    metrics["dataset"] = args.dataset
    metrics["sources"] = " ".join(sources)
    metrics["sources_tag"] = sources_tag
    metrics["checkpoint_path"] = args.checkpoint_path
    metrics["status"] = "SUCCESS"
    
    # Print results
    print(f"\n{'='*60}")
    print(f"TEST RESULTS: {args.dataset} -> {' '.join(sources)}")
    print(f"{'='*60}")
    print(f"  AUC:  {metrics['test_auc']:.4f}")
    print(f"  ACC:  {metrics['test_acc']:.4f}")
    print(f"  F1:   {metrics['test_f1']:.4f}")
    print(f"  BACC: {metrics['test_bacc']:.4f}")
    print(f"  Loss: {metrics['test_loss']:.4f}")
    print(f"  Samples: {metrics['n_test_samples']} (pos={metrics['n_positive']}, neg={metrics['n_negative']})")
    print(f"{'='*60}")
    
    # Save results
    os.makedirs(os.path.dirname(args.result_file), exist_ok=True)
    with open(args.result_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Results saved to {args.result_file}")
    
    # Also save to the logs directory
    log_dir = os.path.join(args.output_dir, "logs", args.dataset)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{sources_tag}_test_results.log")
    with open(log_file, "w") as f:
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Sources: {' '.join(sources)}\n")
        f.write(f"Checkpoint: {args.checkpoint_path}\n")
        f.write(f"\n")
        f.write(f"Test AUC:  {metrics['test_auc']:.6f}\n")
        f.write(f"Test ACC:  {metrics['test_acc']:.6f}\n")
        f.write(f"Test F1:   {metrics['test_f1']:.6f}\n")
        f.write(f"Test BACC: {metrics['test_bacc']:.6f}\n")
        f.write(f"Test Loss: {metrics['test_loss']:.6f}\n")
        f.write(f"Samples:   {metrics['n_test_samples']} (pos={metrics['n_positive']}, neg={metrics['n_negative']})\n")
    print(f"Log saved to {log_file}")


if __name__ == "__main__":
    main()
