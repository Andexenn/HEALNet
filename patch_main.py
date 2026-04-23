import re

with open("healnet/main.py", "r") as f:
    content = f.read()

# 1. Imports
imports = """
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from healnet.etl.mmist_loaders import MMISTDataset, custom_collate
import json
"""
content = content.replace("from healnet.etl import TCGADataset", "from healnet.etl import TCGADataset\n" + imports)

# 2. Add train_classification_fold and evaluate_classification_epoch
classification_funcs = """
    def train_classification_fold(self, model, train_data, test_data, val_data, fold, gc=16, **kwargs):
        print(f"Training classification model using {self.config.model}")
        optimizer = optim.Adam(model.parameters(), lr=self.config["optimizer.lr"])
        scheduler = optim.lr_scheduler.OneCycleLR(optimizer=optimizer,
                                                  max_lr=self.config["optimizer.max_lr"],
                                                  epochs=self.config["train_loop.epochs"],
                                                  steps_per_epoch=max(1, len(train_data)))

        early_stopping = EarlyStopping(patience=self.config["train_loop.patience"], mode="max", verbose=True)
        loss_fn = nn.CrossEntropyLoss()
        
        # Determine best checkpoint path
        import os
        checkpoint_dir = os.path.join(self.args.output_dir, "checkpoint", self.dataset, "_".join(self.sources)) if hasattr(self.args, "output_dir") else "checkpoint"
        os.makedirs(checkpoint_dir, exist_ok=True)
        best_model_path = os.path.join(checkpoint_dir, f"best_model_fold_{fold}.pt")

        for epoch in range(1, self.config["train_loop.epochs"]+1):
            print(f"Epoch {epoch}")
            train_loss = 0.0
            preds, labels = [], []
            model.train()

            for batch, (features, label, missing_mask) in enumerate(tqdm(train_data)):
                features = [feat.to(self.device) if isinstance(feat, torch.Tensor) else feat for feat in features]
                label = label.to(self.device)
                missing_mask = missing_mask.to(self.device)

                optimizer.zero_grad()
                logits = model.forward(features, missing_mask=missing_mask)
                loss = loss_fn(logits, label)
                
                loss_val = loss.item()
                train_loss += loss_val
                
                loss = loss / gc
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                
                preds.append(torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy())
                labels.append(label.detach().cpu().numpy())

            train_loss /= len(train_data)
            preds = np.concatenate(preds)
            labels = np.concatenate(labels)
            pred_classes = (preds > 0.5).astype(int)
            
            try:
                auc = roc_auc_score(labels, preds)
            except:
                auc = 0.5
            acc = accuracy_score(labels, pred_classes)
            f1 = f1_score(labels, pred_classes, zero_division=0)
            
            print(f'Epoch: {epoch}, train_loss: {train_loss:.4f}, train_auc: {auc:.4f}, train_acc: {acc:.4f}')

            print(f"Running validation")
            val_loss, val_metrics = self.evaluate_classification_epoch(epoch, model, val_data)
            print(f'Epoch: {epoch}, val_loss: {val_loss:.4f}, val_auc: {val_metrics["auc"]:.4f}')

            # Use val_auc as the early stopping criterion
            if early_stopping.step(val_metrics["auc"], model):
                print(f"Early stopping at epoch {epoch}")
                model = early_stopping.load_best_weights(model)
                break
                
            # Optional: save current best model based on validation metrics inside early stopping or here manually
            # if val_metrics["auc"] >= early_stopping.best_score:
            #     torch.save(model.state_dict(), best_model_path)

        # Force save best model after training completes
        try:
            torch.save(early_stopping.best_model_weights, best_model_path)
            model.load_state_dict(early_stopping.best_model_weights)
        except Exception as e:
            print(f"Failed to save best model: {e}")

        print(f"Running test set evaluation")
        test_loss, test_metrics = self.evaluate_classification_epoch(epoch, model, test_data)
        print(f'Epoch: {epoch}, test_loss: {test_loss:.4f}, test_auc: {test_metrics["auc"]:.4f}')

        return model, train_loss, {"auc": auc, "acc": acc, "f1": f1}, val_loss, val_metrics, test_loss, test_metrics, None

    def evaluate_classification_epoch(self, epoch, model, test_data):
        model.eval()
        val_loss = 0.0
        preds, labels = [], []
        loss_fn = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for batch, (features, label, missing_mask) in enumerate(tqdm(test_data)):
                features = [feat.to(self.device) if isinstance(feat, torch.Tensor) else feat for feat in features]
                label = label.to(self.device)
                missing_mask = missing_mask.to(self.device)

                logits = model.forward(features, missing_mask=missing_mask)
                loss = loss_fn(logits, label)
                
                val_loss += loss.item()
                preds.append(torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy())
                labels.append(label.detach().cpu().numpy())
                
        val_loss /= len(test_data)
        preds = np.concatenate(preds)
        labels = np.concatenate(labels)
        pred_classes = (preds > 0.5).astype(int)
        
        try:
            auc = roc_auc_score(labels, preds)
        except:
            auc = 0.5
        acc = accuracy_score(labels, pred_classes)
        f1 = f1_score(labels, pred_classes, zero_division=0)
        
        return val_loss, {"auc": auc, "acc": acc, "f1": f1}
"""
content = re.sub(r'    def _calc_class_weights\(self, train\):', classification_funcs + r'\n    def _calc_class_weights(self, train):', content)

# 3. Patch load_data
load_data_patch = """
        if getattr(self.args, "mode", None) == "classification":
            train = MMISTDataset(self.config, dataset=self.config.dataset, split='train', sources=self.sources)
            val = MMISTDataset(self.config, dataset=self.config.dataset, split='val', sources=self.sources)
            test = MMISTDataset(self.config, dataset=self.config.dataset, split='test', sources=self.sources)
            
            # If val is empty, just split train
            if len(val) == 0:
                print("Validation split empty, taking 15% from train...")
                train, val = torch.utils.data.random_split(train, [int(0.85*len(train)), len(train)-int(0.85*len(train))])

            train_data = DataLoader(train, batch_size=self.config["train_loop.batch_size"], shuffle=True,
                                    num_workers=8, pin_memory=True, collate_fn=custom_collate)
            val_data = DataLoader(val, batch_size=self.config["train_loop.batch_size"], shuffle=False,
                                  num_workers=8, pin_memory=True, collate_fn=custom_collate)
            test_data = DataLoader(test, batch_size=self.config["train_loop.batch_size"], shuffle=False,
                                   num_workers=8, pin_memory=True, collate_fn=custom_collate)
            self.class_weights = None
            return train_data, val_data, test_data
            
"""
content = re.sub(r'    def load_data\(self, fold: int = None\) -> tuple:\n', r'    def load_data(self, fold: int = None) -> tuple:\n' + load_data_patch, content)

# 4. Patch main() inside Pipeline
main_patch = """
            if self.args.mode == "classification":
                model, _, train_metrics, _, val_metrics, _, test_metrics, missing_performance = self.train_classification_fold(model, train_data, val_data, test_data, fold=fold)
                train_c_indeces.append(train_metrics["auc"])
                val_c_indeces.append(val_metrics["auc"])
                test_c_indeces.append(test_metrics["auc"])
                
                # Setup logs directory
                log_dir_path = os.path.join(self.args.output_dir, "logs", self.dataset) if hasattr(self.args, "output_dir") else "logs"
                os.makedirs(log_dir_path, exist_ok=True)
                log_file = os.path.join(log_dir_path, f"{'_'.join(self.sources)}.log")
                with open(log_file, "w") as f:
                   f.write(f"Test AUC: {test_metrics['auc']}\\n")
                   f.write(f"Test ACC: {test_metrics['acc']}\\n")
                   f.write(f"Test F1:  {test_metrics['f1']}\\n")
                   f.write(json.dumps(test_metrics))
            else:
                model, _, train_c_index, _, val_c_index, _, test_c_index, missing_performance = self.train_survival_fold(model, train_data, val_data, test_data, fold=fold)
                train_c_indeces.append(train_c_index)
                val_c_indeces.append(val_c_index)
                test_c_indeces.append(test_c_index)
"""
content = re.sub(r'            model, _, train_c_index, _, val_c_index, _, test_c_index, missing_performance = self\.train_survival_fold\(model, train_data, val_data, test_data, fold=fold\)\n\s+train_c_indeces\.append\(train_c_index\)\n\s+val_c_indeces\.append\(val_c_index\)\n\s+test_c_indeces\.append\(test_c_index\)', main_patch, content)

# 5. Add mode definition in argparse
mode_patch = r'choices=\["single_run", "sweep", "run_plan", "reg_ablation", "classification"\]'
content = re.sub(r'choices=\["single_run", "sweep", "run_plan", "reg_ablation"\]', mode_patch, content)

content = content.replace('parser.add_argument("--datasets"', 'parser.add_argument("--output_dir", type=str, default=".", help="Base output directory")\n    parser.add_argument("--datasets"')

with open("healnet/main.py", "w") as f:
    f.write(content)
