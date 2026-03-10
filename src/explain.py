import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import RawScoresOutputTarget

class GradCAMExplainer:
    def __init__(self, model):
        self.model = model
        self.model.eval() # Must be in evaluation mode
        
        # We target the very last Convolutional Layer (the 9th item in your conv_layers sequence)
        # This is where the AI has the most complex understanding of the image before flattening it
        self.target_layer = [self.model.conv_layers[-2]]
        
        # Initialize the Grad-CAM engine
        self.cam = GradCAM(model=self.model, target_layers=self.target_layer)

    def generate_heatmap(self, input_tensor, original_image_rgb):
        """
        Takes the PyTorch tensor and the original raw image, 
        and returns a blended heatmap image.
        """
        # We tell Grad-CAM to maximize the raw steering prediction score
        targets = [RawScoresOutputTarget()]
        
        # Generate the raw grayscale heatmap (0 to 1)
        grayscale_cam = self.cam(input_tensor=input_tensor, targets=targets)[0, :]
        
        # The library expects the original image to be scaled between 0 and 1
        normalized_img = original_image_rgb.astype(np.float32) / 255.0
        
        # Blend the heatmap over the original image
        visualization = show_cam_on_image(normalized_img, grayscale_cam, use_rgb=True)
        
        return visualization
