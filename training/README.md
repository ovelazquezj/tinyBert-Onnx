# Training Pipeline

Complete modular pipeline for training TinyBERT models for Spanish intent classification.

## Overview

This directory contains all scripts and configuration for training TinyBERT (Spanish) on intent classification tasks. The pipeline implements K-Fold 5-stratified cross-validation with data augmentation for robust model training.

## Directory Structure

```
training/
├── README.md                              (this file)
├── config/
│   └── training_config.yaml              (hyperparameters and configuration)
├── data/
│   ├── dataset_sara_intents_naturales.csv (training dataset - 2334 documents)
│   └── README_data.md                    (dataset description and structure)
├── src/
│   ├── train.py                          (main training script)
│   ├── evaluate.py                       (evaluation and metrics)
│   ├── preprocess.py                     (data preprocessing and augmentation)
│   ├── inference.py                      (local inference testing)
│   └── utils.py                          (utility functions)
└── results/
    ├── SUMMARY_RQ0.md                    (comparative training results)
    ├── RQ0_ANALYSIS.md                   (detailed performance analysis)
    └── BITACORA_SESSION_2025_12_14.md   (session notes and decisions)
```

## Requirements

- Python 3.11+
- conda/mamba
- 8GB RAM (tested on RPI4)
- GPU optional (training works on CPU, slower)

## Installation

### 1. Create Conda Environment

```bash
cd ..  # Go to project root
conda env create -f environment.yml
conda activate tinybert-onnx
```

### 2. Verify Installation

```bash
python --version              # Should show: Python 3.11.x
python -c "import torch; print(torch.__version__)"
python -c "import transformers; print(transformers.__version__)"
python -c "import onnx; print('ONNX OK')"
```

## Quick Start

### Training

```bash
cd training
python src/train.py \
  --config config/training_config.yaml \
  --data data/dataset_sara_intents_naturales.csv \
  --output ../inference/model/
```

### Evaluation

```bash
python src/evaluate.py \
  --model ../inference/model/tinybert_intents_quant.onnx \
  --data data/dataset_sara_intents_naturales.csv
```

### Local Inference Testing

```bash
python src/inference.py \
  --model ../inference/model/tinybert_intents_quant.onnx \
  --text "¿Qué medicamentos debo tomar?"
```

## Configuration

All hyperparameters are defined in `config/training_config.yaml`:

```yaml
# Model Configuration
model_name: "mrm8488/spanish-TinyBERT-betito"
max_length: 128

# Training Parameters
batch_size: 16
epochs: 3
learning_rate: 2e-5
warmup_steps: 100
weight_decay: 0.01

# Validation
validation_split: 0.15
k_fold: 5

# Data Augmentation
augmentation_enabled: true
augmentation_multiplier: 2

# Export
export_onnx: true
quantize: true
```

For detailed explanations, see `config/training_config.yaml`.

## Training Methodology

### K-Fold 5-Stratified Cross-Validation

The training pipeline implements robust cross-validation:

1. **Data Division**: Dataset split into 5 folds, preserving class distribution
2. **Augmentation**: 2-3 synthetic variants generated per example
3. **Training**: 5 separate models (one per fold)
4. **Evaluation**: Metrics averaged across folds with standard deviation
5. **Export**: Best model exported to ONNX (FP32 + INT8 quantized)

```
Original Dataset (2334 docs)
    ↓
[Fold 1] [Fold 2] [Fold 3] [Fold 4] [Fold 5]
    ↓        ↓        ↓        ↓        ↓
 Train   Train    Train   Train   Train
 Model   Model    Model   Model   Model
    ↓        ↓        ↓        ↓        ↓
         Evaluate & Average Metrics
              ↓
    Export Best ONNX Model
```

### Data Augmentation

For each training example, 2-3 augmentation strategies are applied:
- Synonym replacement (using WordNet or similar)
- Paraphrase generation
- Syntactic variations
- Token shuffling (with probability)

This increases training set size from 2334 → ~5,000-7,000 examples, improving robustness.

## Dataset Information

**Location**: `data/dataset_sara_intents_naturales.csv`  
**Format**: CSV with two columns - `text` and `label`  
**Size**: 2334 documents  
**Classes**: 10 intent categories  
**Class Balance**: Imbalanced (ratio 3.69:1)

For detailed dataset information, see `data/README_data.md`.

## Scripts Overview

### train.py
Main training script that:
- Loads configuration from YAML
- Reads and preprocesses data
- Implements K-Fold cross-validation
- Trains TinyBERT model
- Evaluates on validation set
- Exports to ONNX format

**Usage**:
```bash
python src/train.py \
  --config config/training_config.yaml \
  --data data/dataset_sara_intents_naturales.csv \
  --output ../inference/model/
```

**Output**:
- `tinybert_intents.onnx` (FP32, ~50MB)
- `tinybert_intents_quant.onnx` (INT8, ~13MB)
- `label_encoder.pkl`
- `id2label.json`
- `tokenizer/` (with vocab, config, etc)
- `results/metrics.csv`

### evaluate.py
Evaluation script that:
- Loads trained ONNX model
- Runs on validation/test set
- Computes metrics (accuracy, precision, recall, F1)
- Generates classification report
- Creates confusion matrix visualization

**Usage**:
```bash
python src/evaluate.py \
  --model ../inference/model/tinybert_intents_quant.onnx \
  --data data/dataset_sara_intents_naturales.csv
```

### preprocess.py
Data preprocessing module with:
- CSV loading and validation
- Text normalization
- Label encoding/decoding
- Train-test splitting
- Data augmentation functions

**Can be imported or run standalone**:
```bash
python src/preprocess.py --data data/dataset_sara_intents_naturales.csv
```

### inference.py
Local inference testing script for:
- Loading trained models
- Tokenizing input text
- Running inference
- Displaying predictions and confidence scores

**Usage**:
```bash
python src/inference.py \
  --model ../inference/model/tinybert_intents_quant.onnx \
  --text "Example query"
```

### utils.py
Utility functions including:
- Configuration loading
- Logging setup
- Metric computation
- File I/O helpers
- Visualization functions

## Results (RQ0)

### Training Dataset: 2334 Documents

**Overall Metrics**:
- Accuracy: 91.74%
- Weighted F1: 0.92
- Macro F1: 0.92

**Per-Class Performance**:
- Perfect (F1=1.0): 4 classes
- Excellent (F1≥0.90): 6 classes total
- Good (F1≥0.80): 9 classes total
- Weak (F1<0.80): 1 class (medicine-related)

**Model Sizes**:
- FP32: 50MB
- INT8: 13MB (74% reduction)

**Inference Latency (RPI4)**:
- FP32: ~150ms per prediction
- INT8: ~100ms per prediction

**Memory Usage (RPI4)**:
- FP32: ~300MB peak
- INT8: ~200MB peak

## Troubleshooting

### Common Issues

#### ModuleNotFoundError: No module named 'transformers'

**Solution**:
```bash
conda activate tinybert-onnx
pip install transformers==4.43.4
```

#### CUDA out of memory

**Solutions**:
1. Reduce `batch_size` in config.yaml (e.g., 16 → 8)
2. Add gradient accumulation steps
3. Use CPU-only training (already configured)

```yaml
batch_size: 8
gradient_accumulation_steps: 2
```

#### CSV encoding errors

**Solution**: Ensure CSV file is UTF-8 encoded
```bash
iconv -f ISO-8859-1 -t UTF-8 dataset.csv -o dataset_utf8.csv
```

#### Training very slow on RPI4

**Expected**: Training on RPI4 (CPU) is slow. Use GPU if available:
```yaml
device: "cuda"  # if GPU available
device: "cpu"   # default (RPI4)
```

#### ONNX export fails

**Solution**: Ensure model was trained successfully
```bash
python src/train.py --config config/training_config.yaml
# Check for tinybert_intents.onnx in ../inference/model/
```

## Advanced Topics

### Custom Augmentation Strategies

Edit `config/training_config.yaml`:
```yaml
augmentation:
  strategies:
    - synonym_replacement: 0.3
    - back_translation: 0.2
    - paraphrase: 0.5
    - token_shuffle: 0.1
```

### Using GPU for Faster Training

Modify PyTorch installation in `environment.yml`:
```yaml
# Replace pytorch::pytorch::cpuonly with:
- pytorch::pytorch
- pytorch::cudatoolkit=11.8
```

### K-Fold Configuration

Change in `config/training_config.yaml`:
```yaml
k_fold: 5           # Number of folds
stratified: true    # Preserve class distribution
random_state: 42    # Reproducibility
```

## References

- TinyBERT Paper: https://arxiv.org/abs/1909.10341
- Spanish TinyBERT: https://huggingface.co/mrm8488/spanish-TinyBERT-betito
- Transformers Documentation: https://huggingface.co/docs/transformers/

## Next Steps

After training completes:

1. Review results in `results/` directory
2. Copy generated models to `../inference/model/`
3. Run inference API: `cd ../inference && python app.py`
4. Test with: `bash tools/test_clasificador.sh`

---

**Version**: 1.0.0  
**Last Updated**: 2025-12-14  
**Author**: Omar Velázquez