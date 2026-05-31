import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from tqdm import tqdm

# Import our custom modules
from data.dataset import load_imagenette_dataloader
from data.pretext_generator import PretextDatasetGenerator
from models.feature_extractor import LowLevelFeatureExtractor
from models.gmm_firewall import StatisticalFirewall
from utils.visualizer import plot_loss_curve, render_forensic_dashboard

def main():
    # 1. Load System Configuration
    print("⚙️ Loading configuration from configs/config.yaml...")
    with open('configs/config.yaml', 'r') as file:
        config = yaml.safe_load(file)

    # 2. Initialize Infrastructure
    dataloader = load_imagenette_dataloader(config['training']['batch_size'])
    pretext_gen = PretextDatasetGenerator(config, device="cuda")
    
    extractor = LowLevelFeatureExtractor(num_classes=config['model']['num_noise_classes']).cuda()
    optimizer = optim.Adam(extractor.parameters(), lr=config['training']['learning_rate'])
    
    criterion_cls = nn.CrossEntropyLoss()
    criterion_reg = nn.L1Loss()
    firewall = StatisticalFirewall(config)

    # ==========================================
    # PHASE 1: MULTI-TASK OPTIMIZATION LOOP
    # ==========================================
    extractor.train()
    history_loss = []
    max_steps = config['training']['max_train_steps']
    
    print(f"\n🚀 Starting Backpropagation Loop (Limit: {max_steps} Steps)...")
    progress_bar = tqdm(enumerate(dataloader), total=max_steps, desc="Tuning ViT")
    
    for step, (real_imgs, _) in progress_bar:
        if step >= max_steps: break
            
        optimizer.zero_grad()
        real_batch_gpu = real_imgs.cuda()
        
        # Generate pretext data
        orig_batch, denoised_batch, label_idx = pretext_gen.generate_pretext_pair(real_batch_gpu)
        
        # Enforce multi-task targets
        targets_cls = torch.tensor([label_idx] * orig_batch.shape[0], device="cuda")
        
        # Forward Pass
        features, class_out, reg_out = extractor(denoised_batch.to(torch.float32))
        
        # Compute Balanced Loss
        loss_cls = criterion_cls(class_out, targets_cls)
        with torch.no_grad():
            true_mae = torch.mean(torch.abs(denoised_batch - orig_batch), dim=[1, 2, 3]).unsqueeze(1)
        loss_reg = criterion_reg(reg_out, true_mae)
        
        total_loss = (config['model']['lambda_classification'] * loss_cls) + \
                     (config['model']['lambda_regression'] * loss_reg)
        
        # Backpropagate
        total_loss.backward()
        optimizer.step()
        
        history_loss.append(total_loss.item())
        progress_bar.set_postfix({"Loss": f"{total_loss.item():.4f}"})

    print("🏆 Tuning complete!")
    plot_loss_curve(history_loss)

    # ==========================================
    # PHASE 2: FIREWALL CALIBRATION
    # ==========================================
    extractor.eval()
    features_accumulator = []
    print("\n🚜 Harvesting features for GMM calibration...")
    
    with torch.no_grad():
        for step, (real_imgs, _) in enumerate(dataloader):
            if step >= 30: break # Harvest from 30 batches
            f, _, _ = extractor(real_imgs.cuda())
            features_accumulator.append(f.cpu().numpy())
            
    firewall.fit_and_calibrate(np.vstack(features_accumulator))

    # ==========================================
    # PHASE 3: LIVE INFERENCE TEST
    # ==========================================
    print("\n🕵️‍♂️ Running Live Inference on unseen test pair...")
    test_real_batch, _ = next(iter(dataloader))
    
    # Fix the pointer mutation bug with clone().detach()
    single_real_img = test_real_batch[0].unsqueeze(0).cuda().clone().detach()
    _, single_fake_img, _ = pretext_gen.generate_pretext_pair(single_real_img)
    single_fake_img = single_fake_img.clone().detach()

    with torch.no_grad():
        # Evaluate Real Image
        real_f, _, _ = extractor(single_real_img.to(torch.float32))
        r_score, r_pass = firewall.evaluate_sample(real_f.cpu().numpy())
        
        # Evaluate Fake Image
        fake_f, _, _ = extractor(single_fake_img.to(torch.float32))
        f_score, f_pass = firewall.evaluate_sample(fake_f.cpu().numpy())

    render_forensic_dashboard(single_real_img, r_score, r_pass, 
                              single_fake_img, f_score, f_pass, 
                              firewall.threshold)

if __name__ == "__main__":
    main()