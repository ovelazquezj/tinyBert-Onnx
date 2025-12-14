"""
Módulo de inferencia para clasificación de intenciones
"""

import torch
import numpy as np


class IntentClassifier:
    """Clasificador de intenciones para inferencia."""
    
    def __init__(self, model, tokenizer, label_encoder, device, max_len=128):
        """
        Args:
            model: Modelo entrenado
            tokenizer: Tokenizer
            label_encoder: LabelEncoder para decodificar predicciones
            device: torch.device
            max_len: Longitud máxima de secuencia
        """
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.label_encoder = label_encoder
        self.device = device
        self.max_len = max_len
        self.model.eval()
    
    def predict(self, text, return_confidence=False):
        """
        Realiza predicción en un texto.
        
        Args:
            text: Texto de entrada
            return_confidence: Si True, retorna scores de confianza
        
        Returns:
            {
                'prediction': str,
                'prediction_id': int,
                'confidence': float (si return_confidence=True)
            }
        """
        # Tokenizar
        enc = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )
        
        # Mover al dispositivo
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        token_type_ids = enc.get("token_type_ids", torch.zeros_like(input_ids)).to(self.device)
        
        # Forward pass
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
        
        logits = outputs.logits[0].cpu().numpy()
        pred_id = np.argmax(logits)
        pred_label = self.label_encoder.inverse_transform([pred_id])[0]
        confidence = float(np.max(torch.nn.functional.softmax(
            torch.tensor(logits), dim=-1).numpy()))
        
        result = {
            'prediction': pred_label,
            'prediction_id': int(pred_id),
        }
        
        if return_confidence:
            result['confidence'] = confidence
        
        return result
    
    def predict_batch(self, texts, return_confidence=False):
        """
        Realiza predicción en lote.
        
        Args:
            texts: Lista de textos
            return_confidence: Si True, retorna scores de confianza
        
        Returns:
            Lista de predicciones
        """
        enc = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )
        
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        token_type_ids = enc.get("token_type_ids", torch.zeros_like(input_ids)).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
        
        logits = outputs.logits.cpu().numpy()
        pred_ids = np.argmax(logits, axis=1)
        pred_labels = self.label_encoder.inverse_transform(pred_ids)
        
        results = []
        for i, (pred_id, pred_label) in enumerate(zip(pred_ids, pred_labels)):
            result = {
                'prediction': pred_label,
                'prediction_id': int(pred_id),
            }
            
            if return_confidence:
                confidence = float(np.max(torch.nn.functional.softmax(
                    torch.tensor(logits[i]), dim=-1).numpy()))
                result['confidence'] = confidence
            
            results.append(result)
        
        return results
    
    def predict_with_top_k(self, text, k=3):
        """
        Predicción retornando top-k clases.
        
        Args:
            text: Texto de entrada
            k: Número de top predicciones
        
        Returns:
            {
                'top_predictions': [
                    {'label': str, 'confidence': float},
                    ...
                ]
            }
        """
        enc = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )
        
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        token_type_ids = enc.get("token_type_ids", torch.zeros_like(input_ids)).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
        
        logits = outputs.logits[0].cpu().numpy()
        probs = torch.nn.functional.softmax(torch.tensor(logits), dim=-1).numpy()
        
        # Top-k
        top_k_ids = np.argsort(probs)[-k:][::-1]
        top_predictions = []
        
        for pred_id in top_k_ids:
            pred_label = self.label_encoder.inverse_transform([pred_id])[0]
            confidence = float(probs[pred_id])
            top_predictions.append({
                'label': pred_label,
                'confidence': confidence
            })
        
        return {
            'top_predictions': top_predictions
        }


def batch_inference(model, tokenizer, label_encoder, device, texts, 
                   max_len=128, batch_size=32):
    """
    Inferencia eficiente en lote.
    
    Args:
        model, tokenizer, label_encoder, device: Componentes del modelo
        texts: Lista de textos
        max_len: Longitud máxima
        batch_size: Tamaño de batch
    
    Returns:
        Lista de predicciones
    """
    classifier = IntentClassifier(model, tokenizer, label_encoder, device, max_len)
    
    all_predictions = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        preds = classifier.predict_batch(batch_texts, return_confidence=True)
        all_predictions.extend(preds)
    
    return all_predictions
