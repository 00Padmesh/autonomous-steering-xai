# autonomous-steering-xai

# End-to-End Autonomous Driving CNN with Explainable AI (Grad-CAM)

![AI Driving Heatmap](ai_driving_heatmap.gif) 
*(Note: Upload your .gif to the repo and make sure the filename matches the one in this bracket!)*

## 📌 The Problem: The "Black Box" of Autonomous Vehicles
Deep learning models are notoriously difficult to interpret. If an autonomous vehicle suddenly turns the steering wheel 48 degrees to the right, safety engineers and regulators need to know **why**. We cannot blindly trust a black-box neural network with human lives; we need mathematical proof that the AI is making decisions based on the actual rules of the road, not random background noise.

## 🚀 The Solution
This project implements the classic **NVIDIA End-to-End Convolutional Neural Network** to predict continuous steering angles directly from raw dashcam pixels. 

To break open the black box, I integrated **Grad-CAM (Gradient-weighted Class Activation Mapping)** to generate real-time thermal heatmaps over the dashcam footage. This Explainable AI (XAI) pipeline visually proves exactly which pixels the network is focusing on to calculate its steering angles.

## 🧠 Model Architecture & XAI Insights
* **The Brain:** Built in PyTorch, the network uses 5 Convolutional layers for feature extraction and 4 Fully Connected layers for regression (outputting a precise steering degree, rather than a classification category).
* **The Eyes (Grad-CAM):** By hooking into the 3rd convolutional layer, the Grad-CAM explainer maps the AI's spatial attention. 
    * **🔴 Red / 🟡 Yellow (High Attention):** The model actively tracks lane boundaries, the curvature of the road, and physical obstacles (like the bumpers of neighboring cars).
    * **🔵 Blue / 🟢 Green (Low Attention):** The model successfully learned to ignore irrelevant background noise, such as trees, the sky, and shadows.

## 🛠️ Tech Stack
* **Deep Learning:** PyTorch, Torchvision
* **Computer Vision:** OpenCV, PIL
* **Explainable AI:** pytorch-grad-cam
* **Data Engineering:** Custom PyTorch DataLoaders mapping 45,000 image paths to continuous float values.

## ⚙️ How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/00Padmesh/autonomous-steering-xai.git](https://github.com/00Padmesh/autonomous-steering-xai.git)

2. Install the required dependencies:
   ```
   pip install torch torchvision opencv-python grad-cam matplotlib

3. Run the 02_train_and_cam.ipynb notebook to train the model from scratch and generate your own XAI video!
   
