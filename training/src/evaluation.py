"""
Módulo de evaluación para clasificación de intenciones
"""

import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from tqdm.auto import tqdm


def evaluate_model(model, data_loader, device, label_encoder=None, verbose=True):
    """
    Evalúa el modelo en un dataset.
    
    Args:
        model: Modelo entrenado
        data_loader: DataLoader de evaluación
        device: torch.device
        label_encoder: LabelEncoder para decodificar predicciones
        verbose: Mostrar detalles
    
    Returns:
        {
            'accuracy': float,
            'predictions': list,
            'ground_truth': list,
            'pred_labels': list,
            'true_labels': list,
            'logits': np.array
        }
    """
    model.eval()
    all_preds = []
    all_logits = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(data_loader, desc="Evaluating") if verbose else data_loader
        for batch in pbar:
            for key in batch:
                batch[key] = batch[key].to(device, non_blocking=True)
            
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = model(**batch)
            
            logits = outputs.logits.cpu().numpy()
            preds = np.argmax(logits, axis=1)
            labels = batch['labels'].cpu().numpy()
            
            all_preds.extend(preds)
            all_logits.append(logits)
            all_labels.extend(labels)
    
    all_logits = np.vstack(all_logits)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Calcular accuracy
    accuracy = accuracy_score(all_labels, all_preds)
    
    # Decodificar si es posible
    pred_labels = all_preds
    true_labels = all_labels
    
    if label_encoder is not None:
        pred_labels = label_encoder.inverse_transform(all_preds)
        true_labels = label_encoder.inverse_transform(all_labels)
    
    if verbose:
        print(f"✓ Accuracy: {accuracy:.4f}")
    
    return {
        'accuracy': accuracy,
        'predictions': all_preds,
        'ground_truth': all_labels,
        'pred_labels': pred_labels,
        'true_labels': true_labels,
        'logits': all_logits
    }


def print_classification_report(y_true, y_pred, label_names=None):
    """
    Imprime reporte de clasificación detallado.
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred: Predicciones
        label_names: Nombres de las clases (opcional)
    """
    print("\n" + "="*70)
    print("CLASSIFICATION REPORT")
    print("="*70)
    print(classification_report(y_true, y_pred, target_names=label_names))
    print("="*70 + "\n")


def print_confusion_matrix(y_true, y_pred, label_names=None):
    """
    Imprime matriz de confusión.
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred: Predicciones
        label_names: Nombres de las clases (opcional)
    """
    cm = confusion_matrix(y_true, y_pred)
    
    print("\n" + "="*70)
    print("CONFUSION MATRIX")
    print("="*70)
    
    if label_names is None:
        label_names = [str(i) for i in range(len(cm))]
    
    # Encabezados
    max_label_len = max(len(str(l)) for l in label_names)
    print(f"{'True / Pred':<{max_label_len + 2}}", end="")
    for name in label_names:
        print(f"{name:>{max_label_len + 2}}", end="")
    print()
    
    # Filas
    for i, true_label in enumerate(label_names):
        print(f"{true_label:<{max_label_len + 2}}", end="")
        for j in range(len(label_names)):
            print(f"{cm[i, j]:>{max_label_len + 2}}", end="")
        print()
    
    print("="*70 + "\n")


def get_precision_recall_f1(y_true, y_pred, labels=None, average='weighted'):
    """
    Calcula precision, recall y F1-score.
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred: Predicciones
        labels: Índices de clases (None = todas)
        average: Tipo de promedio ('weighted', 'macro', 'micro')
    
    Returns:
        (precision, recall, f1, support)
    """
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=average, zero_division=0
    )
    
    return precision, recall, f1, support


def evaluate_and_report(model, val_loader, device, label_encoder=None):
    """
    Evaluación completa con reportes.
    
    Args:
        model: Modelo entrenado
        val_loader: DataLoader de validación
        device: torch.device
        label_encoder: LabelEncoder
    
    Returns:
        Diccionario con resultados
    """
    # Evaluar
    results = evaluate_model(model, val_loader, device, label_encoder, verbose=True)
    
    # Reportes
    y_true_names = results['true_labels']
    y_pred_names = results['pred_labels']
    
    # Classification report
    print_classification_report(results['ground_truth'], results['predictions'])
    
    # Confusion matrix
    label_names = label_encoder.classes_ if label_encoder else None
    print_confusion_matrix(results['ground_truth'], results['predictions'], label_names)
    
    # Precision, Recall, F1
    precision, recall, f1, _ = get_precision_recall_f1(
        results['ground_truth'], results['predictions'], average='weighted'
    )
    
    print(f"Weighted Metrics:")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}\n")
    
    return {
        **results,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }
