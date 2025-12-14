"""
Script principal: Entrenamiento completo de TinyBERT para clasificación de intenciones en español

Uso:
    python main.py --dataset path/to/dataset.csv --output-dir ./outputs

"""

import os
import json
import argparse
import random
import numpy as np
import torch
import joblib
from datetime import datetime

from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config import *
from data_loader import prepare_data_pipeline
from training import IntentClassifierTrainer
from evaluation import evaluate_and_report
from inference import IntentClassifier
from export_onnx import export_pipeline


def set_seed(seed):
    """Configura semilla para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_artifacts(output_dir, model, tokenizer, label_encoder, id2label, config):
    """Guarda artefactos del modelo."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Label encoder
    joblib.dump(label_encoder, os.path.join(output_dir, "label_encoder.pkl"))
    print(f"✓ Guardado: label_encoder.pkl")
    
    # Tokenizer
    tokenizer.save_pretrained(os.path.join(output_dir, "tokenizer"))
    print(f"✓ Guardado: tokenizer/")
    
    # Model config
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, "w") as f:
        f.write(model.config.to_json_string())
    print(f"✓ Guardado: config.json")
    
    # id2label mapping
    id2label_path = os.path.join(output_dir, "id2label.json")
    with open(id2label_path, "w") as f:
        json.dump({int(k): v for k, v in id2label.items()}, f, indent=2)
    print(f"✓ Guardado: id2label.json")
    
    # Model weights
    model_path = os.path.join(output_dir, "best_tinybert_cls.pt")
    torch.save(model.state_dict(), model_path)
    print(f"✓ Guardado: best_tinybert_cls.pt")


def main(args):
    """Flujo principal de entrenamiento."""
    
    print(f"\n{'='*70}")
    print("TinyBERT Spanish Intent Classification")
    print(f"{'='*70}\n")
    
    # Reproducibilidad
    set_seed(SEED)
    
    # Crear directorios
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # ========================================================================
    # 1. CARGAR TOKENIZER
    # ========================================================================
    print(f"{'='*70}")
    print("1. CARGANDO TOKENIZER")
    print(f"{'='*70}\n")
    
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    print(f"✓ Tokenizer cargado: {TOKENIZER_NAME}\n")
    
    # ========================================================================
    # 2. PREPARAR DATOS
    # ========================================================================
    print(f"{'='*70}")
    print("2. PREPARANDO DATOS")
    print(f"{'='*70}\n")
    
    dataset_path = args.dataset if args.dataset else DATASET_PATH_SMALL
    if not dataset_path:
        raise ValueError("Dataset no especificado. Usa: --dataset path/to/dataset.csv")
    
    data_info = prepare_data_pipeline(
        csv_path=dataset_path,
        tokenizer=tokenizer,
        max_len=MAX_LEN,
        batch_size=BATCH_SIZE,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        verbose=True
    )
    
    train_loader = data_info['train_loader']
    val_loader = data_info['val_loader']
    label_encoder = data_info['label_encoder']
    num_labels = data_info['num_labels']
    id2label = data_info['id2label']
    label2id = data_info['label2id']
    
    # ========================================================================
    # 3. CARGAR MODELO
    # ========================================================================
    print(f"{'='*70}")
    print("3. CARGANDO MODELO")
    print(f"{'='*70}\n")
    
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels
    )
    model.config.id2label = id2label
    model.config.label2id = label2id
    
    print(f"✓ Modelo cargado: {MODEL_NAME}")
    print(f"  Parámetros: {model.num_parameters():,}")
    print(f"  Clases: {num_labels}\n")
    
    # ========================================================================
    # 4. ENTRENAR
    # ========================================================================
    print(f"{'='*70}")
    print("4. ENTRENAMIENTO")
    print(f"{'='*70}\n")
    
    trainer = IntentClassifierTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS,
        warmup_steps=WARMUP_STEPS,
        checkpoint_dir=MODEL_CHECKPOINT_DIR,
        early_stopping_patience=3
    )
    
    best_epoch, best_val_loss = trainer.train(save_interval=SAVE_INTERVAL)
    
    # Cargar mejor modelo
    trainer.load_best_checkpoint()
    
    # ========================================================================
    # 5. EVALUAR
    # ========================================================================
    print(f"{'='*70}")
    print("5. EVALUACIÓN")
    print(f"{'='*70}\n")
    
    eval_results = evaluate_and_report(model, val_loader, DEVICE, label_encoder)
    
    # ========================================================================
    # 6. GUARDAR ARTEFACTOS
    # ========================================================================
    print(f"{'='*70}")
    print("6. GUARDANDO ARTEFACTOS")
    print(f"{'='*70}\n")
    
    save_artifacts(OUTPUT_DIR, model, tokenizer, label_encoder, id2label, model.config)
    
    # ========================================================================
    # 7. EXPORTAR A ONNX (OPCIONAL)
    # ========================================================================
    if args.export_onnx:
        print(f"{'='*70}")
        print("7. EXPORTANDO A ONNX")
        print(f"{'='*70}\n")
        
        onnx_paths = export_pipeline(model, tokenizer, DEVICE, OUTPUT_DIR, MAX_LEN)
        print(f"✓ Modelos ONNX exportados a: {OUTPUT_DIR}")
    
    # ========================================================================
    # 8. PRUEBAS DE INFERENCIA (OPCIONAL)
    # ========================================================================
    if args.test_inference:
        print(f"{'='*70}")
        print("8. PRUEBAS DE INFERENCIA")
        print(f"{'='*70}\n")
        
        classifier = IntentClassifier(model, tokenizer, label_encoder, DEVICE, MAX_LEN)
        
        # Textos de prueba
        test_texts = [
            "Oye, ¿El atorvastatina me puede causar falta de sueño?",
            "Programa un recordatorio el jueves a las 10 am",
            "Manda WhatsApp a la familia",
        ]
        
        print("Predicciones de prueba:\n")
        for text in test_texts:
            pred = classifier.predict(text, return_confidence=True)
            print(f"Texto: {text}")
            print(f"Predicción: {pred['prediction']}")
            print(f"Confianza: {pred['confidence']:.4f}\n")
    
    # ========================================================================
    # RESUMEN FINAL
    # ========================================================================
    print(f"{'='*70}")
    print("RESUMEN FINAL")
    print(f"{'='*70}\n")
    
    print(f"Entrenamiento completado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Mejor epoch: {best_epoch + 1}")
    print(f"Best val_loss: {best_val_loss:.4f}")
    print(f"Accuracy en validación: {eval_results['accuracy']:.4f}")
    print(f"F1-Score: {eval_results['f1']:.4f}")
    print(f"\nArtefactos guardados en: {OUTPUT_DIR}")
    print(f"{'='*70}\n")


def parse_arguments():
    """Parsea argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Entrenamiento de TinyBERT para clasificación de intenciones en español"
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Ruta al archivo CSV del dataset (columnas: 'text', 'label')"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default=OUTPUT_DIR,
        help="Directorio de salida para artefactos"
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=f"Número de épocas (default: {EPOCHS})"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Tamaño de batch (default: {BATCH_SIZE})"
    )
    
    parser.add_argument(
        "--lr",
        type=float,
        default=LEARNING_RATE,
        help=f"Learning rate (default: {LEARNING_RATE})"
    )
    
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Exportar modelo a ONNX después del entrenamiento"
    )
    
    parser.add_argument(
        "--test-inference",
        action="store_true",
        help="Ejecutar pruebas de inferencia después del entrenamiento"
    )
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    
    # Actualizar config si se proporciona
    if args.output_dir:
        OUTPUT_DIR = args.output_dir
    if args.epochs:
        EPOCHS = args.epochs
    if args.batch_size:
        BATCH_SIZE = args.batch_size
    if args.lr:
        LEARNING_RATE = args.lr
    
    main(args)
