import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Setup device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class IrisFeatureExtractor:
    def __init__(self, model_name='resnet50'):
        self.device = device
        
        # Load a pretrained model
        if model_name == 'resnet50':
            # Use weights=ResNet50_Weights.DEFAULT instead of pretrained=True for modern torchvision
            self.model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            # Remove the final classification layer to get raw embeddings (2048 dims)
            self.model = nn.Sequential(*list(self.model.children())[:-1])
        elif model_name == 'mobilenet_v2':
            self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
            self.model = self.model.features
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
        else:
            raise ValueError("Unsupported model name")
            
        self.model = self.model.to(self.device)
        self.model.eval()
        self.model_name = model_name
        
        # Standard ImageNet preprocessing
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225]),
        ])

    def extract_embedding(self, img_path):
        """
        Reads an image, preprocesses it, and extracts a deep feature embedding.
        """
        try:
            # Read image as RGB (OpenCV reads as BGR)
            image = cv2.imread(img_path)
            if image is None:
                return None
                
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(image)
            
            # Preprocess and add batch dimension
            input_tensor = self.preprocess(pil_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                if self.model_name == 'mobilenet_v2':
                    features = self.model(input_tensor)
                    embedding = self.pool(features)
                else:
                    embedding = self.model(input_tensor)
                    
                # Flatten the output to a 1D vector
                embedding = torch.flatten(embedding).cpu().numpy()
                
            return embedding
        except Exception as e:
            print(f"Error extracting features from {img_path}: {e}")
            return None

def compute_cosine_similarity(emb1, emb2):
    """
    Computes Cosine Similarity between two embeddings.
    Returns a value between -1 and 1, where 1 means identical.
    """
    if emb1 is None or emb2 is None:
        return 0.0
    
    dot_product = np.dot(emb1, emb2)
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
        
    return dot_product / (norm1 * norm2)

def compute_cosine_distance(emb1, emb2):
    """
    Computes Cosine Distance (1 - Cosine Similarity).
    Returns a value between 0 and 2. Lower is more similar.
    Used for direct replacement of Hamming Distance.
    """
    similarity = compute_cosine_similarity(emb1, emb2)
    return 1.0 - similarity
