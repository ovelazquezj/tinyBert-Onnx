# tinyBert-Onnx

**An open-source implementation of TinyBERT for Spanish intent classification optimized for edge inference on Raspberry Pi 4 using ONNX.**

##  Overview

tinyBert-Onnx is a complete, end-to-end solution for training and deploying Spanish language intent classification models using TinyBERT. This project focuses on:

-  **Training**: Modular pipeline with K-Fold 5-stratified cross-validation and data augmentation
-  **Inference**: FastAPI REST API with ONNX Runtime for real-time predictions
-  **Edge Deployment**: Optimized for resource-constrained devices (RPI4, Jetson Orin NX)
-  **Spanish Language**: Using `mrm8488/spanish-TinyBERT-betito` for Spanish NLP tasks

## Project Goals

This implementation addresses the challenge of deploying large language models on edge devices with limited resources:

- **Model Compression**: TinyBERT distillation reduces model size from BERT (110M parameters) to TinyBERT (4M parameters)
- **Quantization**: INT8 quantization further reduces model size to 13MB for fast inference
- **Production Ready**: FastAPI wrapper with health checks, monitoring, and flexible configuration
- **Reproducible**: Complete documentation, exact versions, K-Fold validation methodology

## Directory Structure

```
tinyBert-Onnx/
├── training/          # Model training pipeline
│   ├── src/          # Training scripts (train.py, evaluate.py, etc)
│   ├── config/       # Hyperparameter configuration
│   ├── data/         # Training datasets
│   ├── results/      # Training results and analysis
│   └── README.md     # Training documentation
│
├── inference/        # Production inference API
│   ├── app.py        # FastAPI server
│   ├── model/        # ONNX models and tokenizers
│   ├── tools/        # Testing and benchmarking scripts
│   ├── logs/         # Runtime logs
│   └── README.md     # Inference documentation
│
├── environment.yml   # Conda environment (shared)
├── README.md         # This file
└── .gitignore
```

## Key References

### TinyBERT Literature
- **Original TinyBERT Paper**: [TinyBERT: Distilling BERT for Natural Language Understanding](https://arxiv.org/abs/1909.10341)
  - Huawei Noah's Ark Lab (2020)
  - Knowledge distillation approach for model compression
  
- **GitHub Repository**: https://github.com/huawei-noah/TinyBERT
  - Official implementation and pre-trained models

### Spanish TinyBERT Model
- **Model Card**: [mrm8488/spanish-TinyBERT-betito](https://huggingface.co/mrm8488/spanish-TinyBERT-betito)
  - Spanish-language fine-tuned TinyBERT
  - 4M parameters
  - Optimal for Spanish NLP tasks

### ONNX Runtime
- **ONNX Runtime Documentation**: https://onnxruntime.ai/
- **ONNX Format Specification**: https://onnx.ai/
- **Edge Inference**: Optimized CPU execution on ARM64 (RPI4, Jetson)

### Related Work
- **Knowledge Distillation**: [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) - Hinton et al. (2015)
- **Model Quantization**: [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic Only Inference](https://arxiv.org/abs/1806.08342) - Jacob et al. (2018)

## Quick Start

### Training Phase
```bash
cd training
conda env create -f ../environment.yml
conda activate tinybert-onnx
python src/train.py --config config/training_config.yaml --output ../inference/model/
```

### Inference Phase
```bash
cd inference
conda activate tinybert-onnx
python app.py
```

### Test
```bash
cd inference/tools
bash test_clasificador.sh
```

## Results (RQ0 Experiment)

- **Accuracy**: 91.74%
- **Weighted F1**: 0.92
- **Macro F1**: 0.92
- **Classes with F1≥0.80**: 9/10 (90%)
- **Model Size**: 13MB (INT8 quantized)
- **Latency (RPI4)**: ~100ms per prediction
- **Memory Peak**: ~200MB (RPI4, Cortex A72)

## Components

### Training (`training/`)
Complete modular pipeline for training TinyBERT models:
- Data preprocessing and augmentation
- K-Fold 5-stratified cross-validation
- Model training with PyTorch
- Evaluation metrics and analysis
- ONNX export (FP32 + INT8 quantized)

### Inference (`inference/`)
Production-ready REST API for inference:
- FastAPI server with configurable endpoints
- ONNX Runtime CPU inference
- Support for dual models (FP32 and INT8)
- Health checks and monitoring
- Comprehensive test suite

## Requirements

- Python 3.11+
- conda or mamba
- 500MB disk space
- 8GB RAM (RPI4 tested)

## Supported Hardware

-  Raspberry Pi 4 (8GB RAM, Cortex A72)

##  Documentation Structure

This project includes comprehensive documentation:

1. **README.md** (this file) - General project overview and architecture
2. **training/README.md** - Training pipeline, configuration, and usage
3. **inference/README.md** - API documentation, deployment, and integration
4. **training/results/BITACORA_SESION_2025_12_14.md** - Complete session notes and technical decisions
5. **training/results/SUMMARY_RQ0.md** - Comparative analysis of training runs
6. **training/results/RQ0_ANALYSIS.md** - Detailed performance analysis and recommendations
7. **training/data/README_data.md** - Dataset description and structure

##  License

MIT License - See LICENSE file for details

## 👤 Authors & Contributors

**Lead Developer**: Omar Velázquez ([@ovelazquezj](https://github.com/ovelazquezj))

This implementation focuses on a distributed modular architecture for natural language processing on edge devices with limited resources.

##  Citation

If you use this implementation in your research or production systems, please cite:

```bibtex
@software{tinybert_onnx_2025,
  title = {tinyBert-Onnx: Spanish TinyBERT for Edge Inference on Raspberry Pi 4},
  author = {Velázquez, Omar},
  year = {2025},
  url = {https://github.com/ovelazquezj/tinyBert-Onnx},
  note = {Open-source implementation for distributed NLP inference}
}
```

##  Acknowledgments

- **Huawei Noah's Ark Lab** for TinyBERT and knowledge distillation techniques
- **mrm8488** for Spanish TinyBERT model adaptation
- **ONNX Runtime team** for optimized edge inference framework
- **FastAPI team** for robust REST API framework
- **Raspberry Pi Foundation** for accessible edge computing hardware

##  Additional Resources

- [TinyBERT Distillation Guide](https://github.com/huawei-noah/TinyBERT)
- [ONNX Runtime Performance Tuning](https://onnxruntime.ai/docs/performance/)
- [Raspberry Pi 4 Setup Guide](https://www.raspberrypi.com/documentation/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Knowledge Distillation for NLP](https://huggingface.co/docs/transformers/training)

##  Contributing

Contributions are welcome! Areas for enhancement:

- Additional language support
- Model optimization techniques
- Hardware support (new edge devices)
- Performance improvements
- Documentation improvements

##  Contact & Support

For issues, questions, or feature requests:
- Open an issue on GitHub
- Contact: Omar Velázquez

##  Project Status

- **Version**: 1.0.0
- **Last Updated**: 2025-12-14
- **Status**: Active Development
- **Stability**: Production Ready (Training + Inference)

---

