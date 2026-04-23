import os
import glob
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
import logging

logger = logging.getLogger(__name__)


class MMISTDataset(Dataset):
    """
    Unified dataset loader for both MMIST and SYNAPSE datasets.
    Handles per-patient file indexing, missing modalities, and genomics CSV loading.
    """

    def __init__(self, config, dataset='mmist', split='train', sources=None):
        self.config = config
        self.dataset_name = dataset.lower()
        self.split = split.lower()
        self.sources = sources if sources else ['WSI', 'Clinical']

        self.data_root = '/mmlab_students/storageStudents/nguyenvd/UIT2024_medicare/RunBaseline/HEALNet/feat'

        if self.dataset_name == 'mmist':
            self.feat_dir = os.path.join(self.data_root, 'feat-MMIST')
            self.csv_path = os.path.join(self.feat_dir, 'master_dataset.csv')
            self.label_col = 'vital_status_12'
        else:  # synapse
            self.feat_dir = os.path.join(self.data_root, 'feat-SYNAPSE')
            self.csv_path = os.path.join(self.feat_dir, 'cleaned_split_dataset.csv')
            self.label_col = 'label'

        # Load main CSV
        self.df = pd.read_csv(self.csv_path)

        # Normalize column names
        self._normalize_columns()

        # Filter by split
        if 'split' in self.df.columns:
            self.df = self.df[self.df['split'].str.lower() == self.split].reset_index(drop=True)

        # Get unique patients
        self.patient_df = self.df.drop_duplicates(subset=['case_id']).reset_index(drop=True)

        # Load Genomics data if needed (stored as a separate CSV, not .pt files)
        self.genomics_data = None
        if 'Genomics' in self.sources:
            self._load_genomics()

        # Build per-patient file index
        self.patient_files = self._index_files()

        logger.info(f"[{self.dataset_name}/{self.split}] Loaded {len(self.patient_df)} patients, "
                     f"sources={self.sources}")

    def _normalize_columns(self):
        """Normalize CSV columns across MMIST and SYNAPSE formats."""
        col_map = {}
        cols_lower = {c.lower(): c for c in self.df.columns}

        # case_id normalization
        if 'case_id' not in self.df.columns:
            if 'dmp_pt_id' in self.df.columns:
                col_map['dmp_pt_id'] = 'case_id'
            elif 'slide_id' in self.df.columns:
                col_map['slide_id'] = 'case_id'

        # Split normalization
        if 'Split' in self.df.columns:
            col_map['Split'] = 'split'

        if col_map:
            self.df = self.df.rename(columns=col_map)

        # For SYNAPSE: if there's no Modality/file_name columns, we build them from directory scanning
        if 'Modality' not in self.df.columns:
            self._build_synapse_modality_info()

    def _build_synapse_modality_info(self):
        """
        For SYNAPSE, the CSV has no Modality/file_name columns.
        We scan the feature directories and match by slide_id or case_id.
        Build a new expanded dataframe with rows per (patient, modality, file).
        """
        expanded_rows = []
        for _, row in self.df.iterrows():
            case_id = row['case_id']
            split_val = row.get('split', 'train')
            label = row.get(self.label_col, 0)

            # Also try slide_id for file matching
            slide_id = str(row.get('slide_id', '')) if 'slide_id' in row.index else ''

            for mod in ['WSI', 'CT', 'MRI', 'Clinical']:
                mod_dir = os.path.join(self.feat_dir, mod, split_val)
                if not os.path.isdir(mod_dir):
                    continue

                # Try to find files matching this patient
                candidates = []
                for fname in os.listdir(mod_dir):
                    if not fname.endswith('.pt'):
                        continue
                    base = fname.replace('.pt', '')
                    if base == str(case_id) or base == slide_id:
                        candidates.append(fname)

                for fname in candidates:
                    expanded_rows.append({
                        'case_id': case_id,
                        'file_name': fname,
                        'Modality': mod,
                        'split': split_val,
                        self.label_col: label,
                    })

            # Also add a dummy row so the patient still appears even with no files
            if not any(r['case_id'] == case_id for r in expanded_rows):
                expanded_rows.append({
                    'case_id': case_id,
                    'file_name': '',
                    'Modality': '',
                    'split': split_val,
                    self.label_col: label,
                })

        if expanded_rows:
            self.df = pd.DataFrame(expanded_rows)
        # Keep the label column
        if self.label_col not in self.df.columns and 'label' in self.df.columns:
            self.label_col = 'label'

    def _load_genomics(self):
        """Load genomics features from a CSV file (not .pt files)."""
        genomics_path = os.path.join(self.feat_dir, 'Genomics.csv')
        if not os.path.exists(genomics_path):
            # Try alternate path
            genomics_path = os.path.join(
                '/mmlab_students/storageStudents/nguyenvd/UIT2024_medicare/ExtractFeature/feature/Genomics',
                'MMIST' if self.dataset_name == 'mmist' else 'SYNAPSE',
                'genomic.csv'
            )

        if os.path.exists(genomics_path):
            gdf = pd.read_csv(genomics_path)
            # Expect first column to be case_id, rest are features
            id_col = gdf.columns[0]
            feature_cols = gdf.columns[1:]
            self.genomics_data = {}
            for _, row in gdf.iterrows():
                cid = str(row[id_col])
                feat = torch.tensor(row[feature_cols].values.astype(np.float32)).unsqueeze(0)
                self.genomics_data[cid] = feat
            logger.info(f"Loaded genomics for {len(self.genomics_data)} patients from {genomics_path}")
        else:
            logger.warning(f"Genomics CSV not found at {genomics_path}")
            self.genomics_data = {}

    def _index_files(self):
        """Build mapping: case_id -> {modality: [file_paths]}"""
        patient_files = {}
        for _, row in self.patient_df.iterrows():
            cid = row['case_id']
            patient_files[cid] = {mod: [] for mod in self.sources}

        # Populate from the (possibly expanded) dataframe
        for _, row in self.df.iterrows():
            cid = row['case_id']
            mod = row.get('Modality', '')
            split_dir = row.get('split', self.split)
            fname = row.get('file_name', '')

            if not mod or not fname or mod not in self.sources or cid not in patient_files:
                continue

            path = os.path.join(self.feat_dir, mod, split_dir, fname)
            if not os.path.exists(path) and not path.endswith('.pt'):
                path += '.pt'
            if os.path.exists(path):
                patient_files[cid][mod].append(path)

        return patient_files

    def _safe_load_tensor(self, path):
        try:
            f = torch.load(path, map_location='cpu', weights_only=False)
            if isinstance(f, dict):
                for v in f.values():
                    if isinstance(v, (torch.Tensor, np.ndarray)):
                        f = v
                        break
            if isinstance(f, np.ndarray):
                f = torch.from_numpy(f).float()
            if not isinstance(f, torch.Tensor):
                f = torch.tensor(f).float()
            if f.dim() == 1:
                f = f.unsqueeze(0)
            return f.float()
        except Exception as e:
            logger.warning(f"Failed to load {path}: {e}")
            return None

    def __len__(self):
        return len(self.patient_df)

    def __getitem__(self, idx):
        row = self.patient_df.iloc[idx]
        case_id = row['case_id']
        label = int(row[self.label_col])

        tensors = []
        missing_mask = []

        for mod in self.sources:
            if mod == 'Genomics':
                # Load from pre-parsed genomics dict
                if self.genomics_data and str(case_id) in self.genomics_data:
                    tensors.append(self.genomics_data[str(case_id)])
                    missing_mask.append(True)
                else:
                    tensors.append(None)
                    missing_mask.append(False)
                continue

            files = self.patient_files.get(case_id, {}).get(mod, [])
            if len(files) == 0:
                tensors.append(None)
                missing_mask.append(False)
            else:
                if mod in ['CT', 'MRI']:
                    loaded_scans = [self._safe_load_tensor(p) for p in files]
                    loaded_scans = [t for t in loaded_scans if t is not None]
                    if len(loaded_scans) == 0:
                        tensors.append(None)
                        missing_mask.append(False)
                    else:
                        tensors.append(loaded_scans)
                        missing_mask.append(True)
                else:
                    # Clinical, WSI -> single tensor
                    loaded = [self._safe_load_tensor(p) for p in files]
                    loaded = [t for t in loaded if t is not None]
                    if len(loaded) == 0:
                        tensors.append(None)
                        missing_mask.append(False)
                    else:
                        tensors.append(torch.cat(loaded, dim=0))
                        missing_mask.append(True)

        return tensors, label, missing_mask


def custom_collate(batch):
    """
    Custom collate function that handles:
    - Tensor modalities: pad to max sequence length and stack
    - List modalities (CT/MRI): keep as list-of-lists
    - None/missing modalities: create zero-filled placeholders
    """
    num_modalities = len(batch[0][0])
    collated_tensors = []
    labels = []
    missing_masks = []

    # Detect feature dims and types per modality
    mod_info = []
    for i in range(num_modalities):
        is_list_type = False
        max_tokens = 0
        feat_dim = 768  # default fallback
        for item in batch:
            t = item[0][i]
            if t is not None:
                if isinstance(t, list):
                    is_list_type = True
                    if len(t) > 0 and t[0] is not None:
                        feat_dim = t[0].shape[-1]
                elif isinstance(t, torch.Tensor):
                    max_tokens = max(max_tokens, t.shape[0])
                    feat_dim = t.shape[-1]
        mod_info.append({
            'is_list': is_list_type,
            'max_tokens': max(max_tokens, 1),
            'feat_dim': feat_dim,
        })

    for i in range(num_modalities):
        info = mod_info[i]
        modality_batch = []

        for item in batch:
            t = item[0][i]
            if t is None:
                if info['is_list']:
                    # Missing CT/MRI: provide a list with a single zero tensor
                    modality_batch.append([torch.zeros((1, info['feat_dim']))])
                else:
                    modality_batch.append(torch.zeros((1, info['feat_dim'])))
            else:
                modality_batch.append(t)

        if not info['is_list']:
            # Pad and stack tensors
            padded = []
            for t in modality_batch:
                if t.shape[0] < info['max_tokens']:
                    diff = info['max_tokens'] - t.shape[0]
                    padded.append(torch.nn.functional.pad(t, (0, 0, 0, diff)))
                else:
                    padded.append(t)
            collated_tensors.append(torch.stack(padded))
        else:
            collated_tensors.append(modality_batch)

    for item in batch:
        labels.append(item[1])
        missing_masks.append(item[2])

    return collated_tensors, torch.tensor(labels), torch.tensor(missing_masks, dtype=torch.bool)
