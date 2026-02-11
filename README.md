DriveMind AI – Deep Learning for Autonomous Traffic Sign Recognition
Project Overview

This project presents the design, implementation, and evaluation of a deep learning perception module for autonomous driving systems. The system focuses on traffic sign recognition using Convolutional Neural Networks and transfer learning techniques.

The objective is to demonstrate how modern deep learning architectures can be applied to real-world autonomous navigation tasks while ensuring robustness, interpretability, and ethical deployment.

This project was developed as part of Unit 5 – Deep Learning and Neural Networks.

Features

CNN-based traffic sign classification
Transfer learning with ResNet18
Data augmentation and preprocessing
Training and validation learning curves
Confusion matrix evaluation
Grad-CAM interpretability visualisations
Robustness and ethical analysis

Project Structure
src/        training and evaluation scripts
outputs/    results and visualisations
data/       datasets (not included)

Create virtual environment:

python -m venv .venv
.venv\Scripts\activate


Install dependencies:

pip install -r requirements.txt

Training
python src/train.py

Evaluation
python src/eval.py
python src/gradcam.py

Example Results
Learning Curves

Confusion Matrix

Grad-CAM Visualisation

Technologies Used

Python
PyTorch
Torchvision
Matplotlib
Scikit-learn

Author

Student Name
BTEC Unit 5 Assignment