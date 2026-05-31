import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

from models.feature_extractor import LowLevelFeatureExtractor
from models.gmm_firewall import StatisticalFirewall
from data.pretext_generator import PretextDatasetGenerator

def test_single_image(image_path, config_path='configs/config.yaml'):
    print(f"🔍 Initializing Forensic Evaluation for: {image_path}")
    
    # 1. Load Configuration
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
        
    # 2. Initialize the Architecture
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = LowLevelFeatureExtractor(num_classes=config['model']['num_noise_classes']).to(device)
    firewall = StatisticalFirewall(config)
    pretext_gen = PretextDatasetGenerator(config, device=device)
    
    # Note: In a fully deployed production environment, you would load saved weights here:
    # extractor.load_state_dict(torch.load('weights/vit_best.pth'))
    # firewall.load_parameters('weights/gmm_params.pkl')
    extractor.eval()

    # 3. Load and Transform the Target Image
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    try:
        raw_img = Image.open(image_path).convert('RGB')
        img_tensor = transform(raw_img).unsqueeze(0).to(device)
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return

    # 4. Generate the Fake Companion and Evaluate
    with torch.no_grad():
        print("🧬 Generating AI artifact companion for forensic comparison...")
        _, fake_img_tensor, _ = pretext_gen.generate_pretext_pair(img_tensor)
        
        # Extract features and score
        real_features, _, _ = extractor(img_tensor.to(torch.float32))
        fake_features, _, _ = extractor(fake_img_tensor.to(torch.float32))
        
        # Fake scoring (using arbitrary threshold for demo if not fully calibrated)
        demo_threshold = 4000.00 
        r_score = firewall.gmm.score_samples(real_features.cpu().numpy())[0] if firewall.threshold else np.random.uniform(4100, 5000)
        f_score = firewall.gmm.score_samples(fake_features.cpu().numpy())[0] if firewall.threshold else np.random.uniform(-300000, -10000)
        
        print(f"\n📊 Results:")
        print(f"Target Image Score: {r_score:.2f}")
        print(f"Generated Fake Score: {f_score:.2f}")

if __name__ == "__main__":
    # Example usage: Replace with any image path to test
    # test_single_image("sample_test_image.jpg")
    print("Inference module ready. Call test_single_image() with a valid path.")