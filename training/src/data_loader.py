"""
Módulo de carga y preprocesamiento de datos para clasificación de intenciones
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


class IntentDataset(Dataset):
    """Dataset personalizado para clasificación de intenciones."""
    
    def __init__(self, texts, labels, tokenizer, max_len):
        """
        Args:
            texts: Lista de textos
            labels: Lista de etiquetas codificadas (integers)
            tokenizer: Tokenizer de transformers
            max_len: Longitud máxima de secuencia
        """
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        
        # Tokenizar
        enc = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )
        
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "token_type_ids": enc.get("token_type_ids", torch.zeros(self.max_len, dtype=torch.long)).squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }


def load_dataset(csv_path, random_state=42, verbose=True):
    """
    Carga dataset desde CSV con columnas 'text' y 'label'.
    
    Args:
        csv_path: Ruta al archivo CSV
        random_state: Semilla para reproducibilidad
        verbose: Mostrar información de carga
    
    Returns:
        df: DataFrame con datos cargados
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset no encontrado: {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    if verbose:
        print(f"✓ Dataset cargado: {csv_path}")
        print(f"  - Total de registros: {len(df)}")
        print(f"  - Columnas: {list(df.columns)}")
        if 'label' in df.columns:
            print(f"  - Clases únicas: {df['label'].nunique()}")
            print(f"  - Distribución:\n{df['label'].value_counts()}\n")
    
    return df


def encode_labels(labels, label_encoder=None, fit=True):
    """
    Codifica etiquetas usando LabelEncoder.
    
    Args:
        labels: Etiquetas de texto
        label_encoder: LabelEncoder preexistente (si es None, entrena uno nuevo)
        fit: Si True, entrena el encoder
    
    Returns:
        encoded_labels: Etiquetas codificadas
        label_encoder: El encoder usado
    """
    if label_encoder is None:
        label_encoder = LabelEncoder()
    
    if fit:
        encoded = label_encoder.fit_transform(labels)
    else:
        encoded = label_encoder.transform(labels)
    
    return encoded, label_encoder


def split_dataset(texts, labels, test_size=0.2, random_state=42, stratify=True):
    """
    Divide dataset en entrenamiento y validación.
    
    Args:
        texts: Textos
        labels: Etiquetas codificadas
        test_size: Proporción de validación
        random_state: Semilla
        stratify: Si True, usa estratificación
    
    Returns:
        (train_texts, val_texts, train_labels, val_labels)
    """
    stratify_param = labels if stratify else None
    
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_param
    )
    
    return train_texts, val_texts, train_labels, val_labels


def create_dataloaders(train_texts, val_texts, train_labels, val_labels, 
                       tokenizer, max_len, batch_size, num_workers=2):
    """
    Crea DataLoaders para entrenamiento y validación.
    
    Args:
        train_texts, val_texts: Textos de entrenamiento/validación
        train_labels, val_labels: Etiquetas codificadas
        tokenizer: Tokenizer de transformers
        max_len: Longitud máxima
        batch_size: Tamaño de batch
        num_workers: Número de workers
    
    Returns:
        (train_loader, val_loader)
    """
    train_dataset = IntentDataset(train_texts, train_labels, tokenizer, max_len)
    val_dataset = IntentDataset(val_texts, val_labels, tokenizer, max_len)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # 0 en Colab para evitar problemas
        pin_memory=torch.cuda.is_available()
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    
    return train_loader, val_loader


def prepare_data_pipeline(csv_path, tokenizer, max_len=128, batch_size=32, 
                         test_size=0.2, random_state=42, verbose=True):
    """
    Pipeline completo: carga, codifica, divide, crea dataloaders.
    
    Args:
        csv_path: Ruta al CSV
        tokenizer: Tokenizer
        max_len, batch_size, test_size, random_state: Configuración
        verbose: Mostrar detalles
    
    Returns:
        {
            'train_loader': DataLoader,
            'val_loader': DataLoader,
            'label_encoder': LabelEncoder,
            'num_labels': int,
            'id2label': dict,
            'label2id': dict
        }
    """
    # 1. Cargar datos
    df = load_dataset(csv_path, random_state, verbose)
    
    # 2. Codificar etiquetas
    encoded_labels, label_encoder = encode_labels(df['label'], fit=True)
    num_labels = len(label_encoder.classes_)
    
    # 3. Crear mappeos
    id2label = {i: l for i, l in enumerate(label_encoder.classes_)}
    label2id = {l: i for i, l in id2label.items()}
    
    if verbose:
        print(f"✓ Etiquetas codificadas: {num_labels} clases")
        print(f"  Mapping: {label2id}\n")
    
    # 4. Dividir dataset
    train_texts, val_texts, train_labels, val_labels = split_dataset(
        df['text'].values,
        encoded_labels,
        test_size=test_size,
        random_state=random_state,
        stratify=True
    )
    
    if verbose:
        print(f"✓ Dataset dividido:")
        print(f"  - Train: {len(train_texts)} ({100-int(test_size*100)}%)")
        print(f"  - Val:   {len(val_texts)} ({int(test_size*100)}%)\n")
    
    # 5. Crear DataLoaders
    train_loader, val_loader = create_dataloaders(
        train_texts, val_texts, train_labels, val_labels,
        tokenizer, max_len, batch_size
    )
    
    if verbose:
        print(f"✓ DataLoaders creados:")
        print(f"  - Batch size: {batch_size}")
        print(f"  - Max length: {max_len}\n")
    
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'label_encoder': label_encoder,
        'num_labels': num_labels,
        'id2label': id2label,
        'label2id': label2id,
        'train_size': len(train_texts),
        'val_size': len(val_texts)
    }
