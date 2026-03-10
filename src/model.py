import torch
import torch.nn as nn

class NvidiaCNN(nn.Module):
    """
    The famous NVIDIA Convolutional Neural Network for autonomous steering.
    Expects input images of size: (Batch, 3, 66, 200)
    """
    def __init__(self):
        super(NvidiaCNN, self).__init__()
        
        # Phase 1: Feature Extraction (The "Eyes" of the AI)
        self.conv_layers = nn.Sequential(
            # Layer 1: 5x5 kernel, 2x2 stride
            nn.Conv2d(3, 24, kernel_size=5, stride=2),
            nn.ReLU(),
            
            # Layer 2: 5x5 kernel, 2x2 stride
            nn.Conv2d(24, 36, kernel_size=5, stride=2),
            nn.ReLU(),
            
            # Layer 3: 5x5 kernel, 2x2 stride
            nn.Conv2d(36, 48, kernel_size=5, stride=2),
            nn.ReLU(),
            
            # Layer 4: 3x3 kernel, 1x1 stride (No downsampling here)
            nn.Conv2d(48, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            
            # Layer 5: 3x3 kernel, 1x1 stride
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )
        
        # Phase 2: Decision Making (The "Brain" of the AI)
        self.linear_layers = nn.Sequential(
            # Flatten the 2D maps into a 1D vector (64 channels * 1 height * 18 width = 1152)
            nn.Flatten(),
            
            # Fully connected layers narrowing down to a single number
            nn.Linear(1152, 100),
            nn.ReLU(),
            nn.Dropout(p=0.1), # Prevents the AI from memorizing the training data
            
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            
            nn.Linear(50, 10),
            nn.ReLU(),
            
            # Final Output: One single continuous number (Regression)
            nn.Linear(10, 1) 
        )

    def forward(self, x):
        """Passes the image through the network to get the steering angle."""
        x = self.conv_layers(x)
        x = self.linear_layers(x)
        return x
