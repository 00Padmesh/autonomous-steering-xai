import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class SteeringDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        """
        Args:
            data_dir (string): Directory with all the images and data.txt.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.data_dir = data_dir
        self.image_paths = []
        self.angles = []
        
        # Parse the data.txt file
        labels_file = os.path.join(data_dir, 'data.txt')
        with open(labels_file, 'r') as f:
            for line in f:
                # Format is: "0.jpg -1.130000"
                img_name, angle = line.strip().split()
                self.image_paths.append(os.path.join(data_dir, img_name))
                # Convert the string angle into a float
                self.angles.append(float(angle))
                
        # If no transform is provided, use the standard NVIDIA preprocessing
        if transform is None:
            self.transform = transforms.Compose([
                # 1. Crop the top half of the image (the sky/trees) and the very bottom (the car hood)
                # The original images are 455x256. We keep the road.
                transforms.Lambda(lambda img: img.crop((0, 100, 455, 256))),
                # 2. Resize to the exact dimensions the NVIDIA CNN expects
                transforms.Resize((66, 200)),
                # 3. Convert the PIL Image to a PyTorch Tensor
                transforms.ToTensor(),
                # 4. Normalize the pixel values (helps the neural network learn faster)
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 1. Load the image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        # 2. Apply the crops and tensor conversions
        if self.transform:
            image = self.transform(image)
            
        # 3. Grab the steering angle and turn it into a PyTorch tensor
        # We wrap it in a list so it has shape (1,) instead of just a scalar
        angle = torch.tensor([self.angles[idx]], dtype=torch.float32)
        
        return image, angle
