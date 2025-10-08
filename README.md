# Comparative Analysis of Key Convolutional Neural Network Architectures

## 🎯 The project objective

This repository provides a practical implementation and comparative analysis of key Convolutional Neural Network (CNN) architectures designed for solving image classification tasks. The primary goal is to systematize and deepen the understanding of the evolution and working principles of modern computer vision models.

## 🛠 Implementation Methodology

All presented architectures are implemented using a **modular approach** based on the **PyTorch** framework, which ensures:

- High code readability
- The ability to modify architectures
- Reusability of functional blocks

## 📊 Architectures Under Investigation

Four landmark architectures were selected for investigation, each representing a pivotal stage in the development of deep learning:

| Architecture     | Key Contribution                                | Features                                                      |
|------------------|-------------------------------------------------|---------------------------------------------------------------|
| **LeNet**        | The first practically applicable CNN            | Laid the foundational principles of computer vision           |
| **AlexNet**      | A breakthrough in the 2012 ImageNet competition | Demonstrated the effectiveness of deep networks and Dropout   |
| **ResNet**       | Residual connections                            | Solved the vanishing gradient problem in deep networks        |
| **EfficientNet** | Balanced scaling                                | Optimal balance between accuracy and computational complexity |

### Detailed description of architectures

#### LeNet
![](data/docs/images/LeNet-5_architecture.png)
- **Historical significance**: One of the first functional convolutional networks
- **Key features**: Architectural simplicity, basic convolutional blocks

#### AlexNet  
![](data/docs/images/AlexNet.jpg)
- **Breakthrough**: Winning the 2012 ImageNet competition by a significant margin
- **Innovations**: Use of ReLU, Dropout, parallel GPUs

#### ResNet
![](data/docs/images/ResNet50.png)
- **Fundamental innovation**: Residual connections
- **Advantage**: The ability to train very deep networks (>100 layers)

#### EfficientNet
![](data/docs/images/EfficientNet.jpg)
- **Modern approach**: Compound scaling of depth, width, and resolution
- **Efficiency**: State-of-the-art results with optimal computational cost

## 🧪 Experimental Section

### Dataset
Training and validation are performed using **ImageNet10** - a derivative dataset of ImageNet containing 10 classes.

### Experimental Plan
1. **Model Training**: Full training cycle on ImageNet10
2. **Comparative Analysis**:
   - Performance (Accuracy)
   - Convergence Speed
   - Computational Efficiency
3. **Results Visualization**: Training curves and metric plots

## 🚀 Quick Start

```bash
# Repository cloning
git clone https://github.com/UgryumovAV/CNNs.git

# Dependency installation
pip install -r requirements.txt

# Starting the training process
python -m src.main --model lenet