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
│   ├── dataset_sara_intents_balanced.csv  (development dataset - 390 documents)
│   └── README_data.md                    (dataset description and structure)
├── src/
│   ├── main.py                           ( MAIN ENTRY POINT - orchestrator script)
│   ├── config.py                         (configuration utilities and constants)
│   ├── data_loader.py                    (data loading and preprocessing)
│   ├── training.py                       (core training logic - IntentClassifierTrainer)
│   ├── evaluation.py                     (evaluation and metrics computation)
│   ├── inference.py                      (inference utilities and IntentClassifier)
│   └── export_onnx.py                    (ONNX export pipeline - FP32 + INT8)
└── results/
    ├── SUMMARY_RQ0.md                    (comparative training results)
    ├── RQ0_ANALYSIS.md                   (detailed performance analysis)
    ├── metrics.csv                       (per-class metrics from training)
    └── training_log.txt                  (training execution log)
```

**Key Changes from Previous Structure**:
-  `train.py` → `main.py` (complete pipeline orchestrator)
-  Added: `config.py`, `data_loader.py`, `export_onnx.py`
-  Replaced: `preprocess.py`, `utils.py` with modular design
-  Added both datasets (production + development)

## Datasets Available

This project includes **two datasets** for different training scenarios:

### Production Dataset (RECOMMENDED) ⭐
**File**: `data/dataset_sara_intents_naturales.csv`
- **Size**: 2334 documents
- **Classes**: 10 intent categories
- **Accuracy**: 91.74% (RQ0 validated)
- **Use Case**: Production models, robust deployment
- **Status**: READY FOR PRODUCTION

### Development Dataset (Testing Only)
**File**: `data/dataset_sara_intents_balanced.csv`
- **Size**: 390 documents
- **Classes**: 13 intent categories (balanced, 30 docs/class)
- **Accuracy**: 83% (baseline)
- **Use Case**: Quick testing, development iteration
- **Status**: For comparative analysis (see RQ0 results)

### Why Production Dataset (2334 docs)?

The RQ0 experiment revealed:
-  Accuracy improved from 83% → 91.74% (+8.74%)
-  ALL failed classes fixed (2 classes with F1=0 became fully working)
-  90% of classes achieve F1≥0.80 (production-ready)
-  Natural class distribution (more realistic)

The smaller dataset with 13 classes had critical issues that made it unsuitable for production.

**Default Configuration**: `config/training_config.yaml` uses the production dataset (2334 docs).

For dataset details, see `data/README_data.md`.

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

### Training (Production Dataset - Recommended) 

```bash
cd training

# Use main.py - Complete training pipeline
python src/main.py \
  --dataset data/dataset_sara_intents_naturales.csv \
  --config config/training_config.yaml \
  --output-dir ../inference/model/
```

This single command will:
1. Load and prepare data
2. Implement K-Fold 5-stratified cross-validation
3. Train TinyBERT model
4. Evaluate on validation set
5. Export to ONNX (FP32 + INT8)
6. Generate comprehensive metrics and reports

### Training (Development Dataset - Testing Only)

```bash
cd training

python src/main.py \
  --dataset data/dataset_sara_intents_balanced.csv \
  --config config/training_config.yaml \
  --output-dir ../inference/model/
```

Note: Development dataset is for quick iteration. Use production dataset for final models.

### Evaluation

Evaluation is automatically performed during the training pipeline in main.py.

However, to evaluate independently:

```bash
python src/evaluation.py \
  --model ../inference/model/tinybert_intents_quant.onnx \
  --dataset data/dataset_sara_intents_naturales.csv
```

Or import and use programmatically:

```python
from src.evaluation import evaluate_and_report
metrics = evaluate_and_report(model, test_loader)
print(metrics)
```

### Local Inference Testing

Test trained models locally before deploying to inference API:

```bash
python src/inference.py \
  --model ../inference/model/tinybert_intents_quant.onnx \
  --text "¿Qué medicamentos debo tomar?"
```

Or use programmatically:

```python
from src.inference import IntentClassifier
classifier = IntentClassifier("../inference/model/tinybert_intents_quant.onnx")
result = classifier.predict("¿Qué medicamentos debo tomar?")
print(f"Intent: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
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

## Training Scripts Overview

All scripts are located in `src/` directory and work together as a complete pipeline.

### main.py  **MAIN ENTRY POINT**

**Main orchestrator script** that:
- Parses command-line arguments
- Loads configuration from YAML
- Initializes data pipeline
- Runs training loop using IntentClassifierTrainer
- Evaluates results
- Exports models to ONNX (FP32 + INT8)
- Generates comprehensive reports

**Usage** (Recommended):
```bash
python src/main.py \
  --dataset data/dataset_sara_intents_naturales.csv \
  --config config/training_config.yaml \
  --output-dir ../inference/model/
```

**Output**:
- `../inference/model/tinybert_intents.onnx` (FP32, ~50MB)
- `../inference/model/tinybert_intents_quant.onnx` (INT8, ~13MB)
- `../inference/model/label_encoder.pkl`
- `../inference/model/id2label.json`
- `../inference/model/tokenizer/` (complete)
- `results/metrics.csv`
- `results/training_log.txt`

### config.py
Configuration utilities module:
- Constants and hyperparameter definitions
- Model configuration
- Data paths and settings
- Training parameters

**Used by**: main.py, training.py, data_loader.py

### data_loader.py
Data loading and preprocessing module:
- CSV loading and validation
- Text normalization and cleaning
- Label encoding/decoding
- K-Fold stratified splitting
- Data augmentation pipeline
- Tokenization using Spanish TinyBERT tokenizer

**Key Classes**:
- `DataPipeline` - Handles all data operations
- `IntentDataset` - PyTorch Dataset wrapper

**Used by**: main.py, training.py

### training.py
Core training logic module:
- IntentClassifierTrainer class
- Training loop with epoch management
- Validation and checkpointing
- Early stopping implementation
- Learning rate scheduling
- Loss computation with class weighting

**Key Classes**:
- `IntentClassifierTrainer` - Handles model training

**Used by**: main.py

### evaluation.py
Evaluation and metrics computation:
- Accuracy, precision, recall, F1 scores
- Per-class performance metrics
- Confusion matrix generation
- Classification reports
- Visualization functions

**Key Functions**:
- `evaluate_and_report()` - Complete evaluation pipeline
- `compute_metrics()` - Metric calculation
- `generate_confusion_matrix()` - Visualization

**Used by**: main.py

### inference.py
Inference utilities and testing:
- IntentClassifier class for predictions
- Confidence score computation
- Batch inference support
- Model loading utilities

**Key Classes**:
- `IntentClassifier` - Inference wrapper

**Used by**: main.py, evaluation.py, testing

### export_onnx.py
ONNX model export pipeline:
- Export PyTorch model to ONNX (FP32)
- Dynamic quantization to INT8
- Model validation
- Tokenizer saving
- Label mappings saving

**Key Functions**:
- `export_pipeline()` - Complete export workflow
- `quantize_onnx()` - INT8 quantization
- `validate_onnx_model()` - Model validation

**Used by**: main.py

---

## Training Pipeline Data Flow

```
main.py (ENTRY POINT)
    ↓
config.py (Load configuration)
    ↓
data_loader.py (Prepare data: load, augment, split)
    ↓
training.py (Train IntentClassifierTrainer)
    ↓
evaluation.py (Evaluate on validation set)
    ↓
export_onnx.py (Export to ONNX FP32 + INT8)
    ↓
Results: Models, metrics, reports
```

---

## Module Dependencies

```
main.py
├── config.py
├── data_loader.py (depends on config.py)
├── training.py (depends on config.py, data_loader.py)
├── evaluation.py (depends on config.py)
├── inference.py (depends on config.py)
└── export_onnx.py (depends on config.py, inference.py)
```

All modules share:
- Configuration from `config.py`
- Data utilities from `data_loader.py`
- Inference utilities from `inference.py`

---

## Alternative Usage (If Running Scripts Individually)

While **main.py is recommended**, you can run individual steps:

### Step 1: Data Preparation Only
```bash
python -c "from src.data_loader import prepare_data_pipeline; prepare_data_pipeline('data/dataset_sara_intents_naturales.csv')"
```

### Step 2: Training Only
```bash
# Requires data already prepared
from src.training import IntentClassifierTrainer
trainer = IntentClassifierTrainer(model, train_loader, val_loader, device)
trainer.train(epochs=3)
```

### Step 3: Evaluation Only
```bash
python -c "from src.evaluation import evaluate_and_report; evaluate_and_report(model, test_loader)"
```

### Step 4: Export Only
```bash
python -c "from src.export_onnx import export_pipeline; export_pipeline(model, '../inference/model/')"
```

**Note**: Use main.py for complete, reproducible pipeline execution.

## Results (RQ0 - Production Dataset: 2334 documents)

### Training Dataset: 2334 Documents with K-Fold 5-Stratified Validation

**Overall Metrics**:
- Accuracy: 91.74% 
- Weighted F1: 0.92
- Macro F1: 0.92

**Performance Summary**:
- Perfect (F1=1.0): 4 classes
- Excellent (F1≥0.90): 6 classes total
- Good (F1≥0.80): 9 classes total (90% of all classes)
- Weak (F1<0.80): 1 class (medicine-related, under-represented)

**Comparison with Development Dataset (390 docs, 13 classes)**:
- Small dataset: 83% accuracy, 2 failed classes
- Production dataset: 91.74% accuracy, 0 failed classes
- Improvement: +8.74% accuracy, 100% class coverage

**Model Sizes**:
- FP32: 50MB
- INT8 Quantized: 13MB (74% reduction)

**Inference Latency (RPI4, Cortex A72)**:
- FP32: ~150ms per prediction
- INT8 Quantized: ~100ms per prediction (27% faster)

**Memory Usage (RPI4)**:
- FP32: ~300MB peak
- INT8 Quantized: ~200MB peak (33% less memory)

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

### Dataset Not Found

**Solution**: Ensure both CSV files are in `data/` directory:
```bash
ls -lh data/
# Should show:
# dataset_sara_intents_naturales.csv (2334 docs, ~1.2 MB)
# dataset_sara_intents_balanced.csv (390 docs, ~200 KB)
```

To switch datasets, edit `config/training_config.yaml`:
```yaml
data:
  dataset_path: "data/dataset_sara_intents_naturales.csv"  # Production (default)
  # OR
  dataset_path: "data/dataset_sara_intents_balanced.csv"  # Development (testing)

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

After training completes successfully:

1. **Verify Results**:
   - Check `results/metrics.csv` for per-class performance
   - Expected accuracy: ~91.74% (if using production dataset)
   - Expect 9/10 classes with F1≥0.80

2. **Review Generated Models**:
   - `../inference/model/tinybert_intents.onnx` (FP32, ~50MB)
   - `../inference/model/tinybert_intents_quant.onnx` (INT8, ~13MB)
   - `../inference/model/tokenizer/` (vocabulary)
   - `../inference/model/label_encoder.pkl` (class mapping)

3. **Deploy to Inference API**:
   ```bash
   cd ../inference
   python app.py
   ```

4. **Test Inference**:
   ```bash
   bash tools/test_clasificador.sh
   ```

5. **Benchmark Performance**:
   ```bash
   python tools/benchmark.py --model quant
   ```

**Note**: Use production dataset (`dataset_sara_intents_naturales.csv`) for deployment. Use development dataset only for quick testing/iteration.

---

**Version**: 1.0.0  
**Last Updated**: 2025-12-14  
**Author**: Omar Velázquez