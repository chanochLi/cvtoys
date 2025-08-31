import torch
from PIL import Image
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from cvtoys.features.visualize import feature_cosine_similarity_map

def load_and_preprocess_image(image_path: str) -> tuple[Image.Image, torch.Tensor]:
    """
    Load and preprocess an image for ResNet50.
    
    Args:
        image_path (str): path to the image

    Returns:
        tuple[Image.Image, torch.Tensor]: the origin image and processed image tensor
    """
    # Load image
    img = Image.open(image_path).convert('RGB')
    
    # preprocessing image
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img_tensor = preprocess(img).unsqueeze(0)  # Add batch dimension
    
    return img, img_tensor

if __name__ == "__main__":
    # just get part of the backbone
    model = torch.nn.Sequential(*list(models.resnet50(weights=ResNet50_Weights.DEFAULT).children())[:-4])
    img, img_tensor = load_and_preprocess_image('./images/1.jpg')
    
    with torch.no_grad():
        feature = model(img_tensor)
    
    feature_cosine_similarity_map(feature, save_path='./images/cosine_similarity_map_1.jpg')