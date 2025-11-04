# Deep Learning-Based Temperature Prediction for Industrial Water Cooling Systems: A Hybrid CNN-MLP Approach

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

## Overview

This repository presents a deep learning-based temperature prediction system for industrial water cooling processes. The system employs a hybrid CNN+MLP (Convolutional Neural Network + Multi-Layer Perceptron) architecture to predict post-cooling temperature distributions based on pre-cooling temperature fields and process parameters.

## Key Features

- **Hybrid Architecture**: Combines CNN for spatial feature extraction and MLP for process parameter encoding
- **Advanced Training**: Includes batch normalization, residual connections, early stopping, and learning rate scheduling
- **Comprehensive Evaluation**: Multiple metrics (MSE, MAE, R²) with visualization tools
- **Interactive Interface**: Streamlit-based web application for model training, testing, and visualization
- **Automatic Hyperparameter Tuning**: Grid search functionality for optimal parameter selection
- **Real-time Monitoring**: Training progress visualization with loss curves and learning rate tracking

## Architecture

The system consists of three main components:

1. **CNN Branch**: Processes spatial temperature distributions (100×100 grids)
   - 3 convolutional blocks with increasing depth (32→64→128→64 channels)
   - Batch normalization and max pooling for feature extraction

2. **MLP Branch**: Encodes 20 process parameters
   - 3 fully connected layers (128→256→512 neurons)
   - Dropout layers for regularization

3. **Fusion and Upsampling**: Combines features and reconstructs temperature field
   - Spatial broadcasting of parameter features
   - Progressive upsampling to original resolution
   - Residual connection for enhanced gradient flow

## Installation

### Requirements

- Python 3.9+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

### Setup

```bash
# Clone the repository
git clone https://github.com/tsw1111/plate_cooling_predict.git
cd tsw1111

# Install dependencies
pip install -r requirements.txt
```

## Data Format

The system expects data organized in the following structure:

```
data_path/
├── before_tem/          # Pre-cooling temperature fields (.xlsx files, 100×100)
├── after_tem/           # Post-cooling temperature fields (.xlsx files, 100×100)
└── process_parameters/  # Process parameters (.json files, 20 parameters)
```

### Data Specifications

- **Temperature fields**: 100×100 matrices in Excel format
- **Process parameters**: JSON files containing 20 numerical parameters
- **Naming**: Files should have matching IDs (e.g., `sample001.xlsx`, `sample001.json`)

## Usage

### Starting the Application

```bash
streamlit run predict_tem_system.py
```

The web interface will open at `http://localhost:8501`.

### Training a Model

1. Navigate to the "🚀 Model Training" tab
2. Enter your data path
3. Configure hyperparameters:
   - Training epochs: 20-200
   - Batch size: 8-64
   - Learning rate: 1e-5 to 5e-4
   - Weight decay: 1e-5 to 1e-3
4. Click "Start Training"

### Loading and Testing

1. Go to the "📁 Model Loading & Testing" tab
2. Upload a trained `.pt` model file
3. Specify test data path
4. Click "Start Testing" to evaluate performance

### Single Sample Visualization

1. Select the "🔍 Single Sample Visualization" tab
2. Choose a sample ID from your dataset
3. Upload a trained model
4. View predicted vs. actual temperature distributions with residual analysis

### Automatic Hyperparameter Tuning

1. Navigate to the "⚙️ Auto-tuning" tab
2. Configure search space for learning rate and batch size
3. Run grid search
4. Train final model with optimal parameters

## Model Performance

Typical performance metrics on industrial cooling data:

- **MSE**: < 100 (temperature units²)
- **MAE**: < 8 (temperature units)
- **R²**: > 0.95

Note: Actual performance depends on data quality and complexity.

## Technical Details

### Model Components

- **Input**: Pre-cooling temperature field (1×100×100) + 20 process parameters
- **Output**: Post-cooling temperature field (1×100×100)
- **Parameters**: ~2.5M trainable parameters
- **Loss Function**: Combined MSE + MAE loss (α=0.7)

### Training Features

- AdamW optimizer with weight decay
- StepLR learning rate scheduler
- Gradient clipping (max norm=1.0)
- Early stopping (patience=10)
- Train/validation split (80/20)

### Data Preprocessing

- Standard normalization for temperature fields
- Z-score normalization for process parameters
- Automatic statistics computation from training data

## File Structure

```
.
├── predict_tem_system.py    # Main application file
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── TECHNICAL_REPORT.md       # Detailed technical report
├── CITATION.cff              # Citation information
├── LICENSE                   # MIT License
└── examples/                 # Example data 
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{tsw1111,
  title = {Water Cooling Temperature Prediction System},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/tsw1111/plate_cooling_predict.git},
  doi = {https://doi.org/10.5281/zenodo.17519458}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with PyTorch and Streamlit
- Inspired by industrial process optimization research

## Contact

For questions or collaborations:
- Email: tong0211@ahut.edu.cn
- GitHub Issues: [Issues](https://github.com/tsw1111/tsw1111/issues)

## Future Improvements

- [ ] 3D temperature field prediction
- [ ] Transfer learning for different cooling systems
- [ ] Real-time prediction API
- [ ] Integration with IoT sensors
- [ ] Multi-objective optimization

---

**Keywords**: Deep Learning, Industrial Process, Temperature Prediction, CNN, MLP, PyTorch, Streamlit
