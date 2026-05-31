import matplotlib.pyplot as plt
import numpy as np

def plot_loss_curve(losses):
    """Renders the convergence curve of the Multi-Task training loop."""
    plt.figure(figsize=(8, 4))
    plt.plot(losses, label='Multi-Task Loss', color='blue', linewidth=2)
    plt.title('Training Loss Convergence')
    plt.xlabel('Optimization Steps')
    plt.ylabel('Loss Value')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.savefig("training_loss_curve.png", bbox_inches='tight')
    print("📸 Saved loss curve to 'training_loss_curve.png'")
    plt.close() # Closes the figure memory to prevent RAM leaks

def render_forensic_dashboard(real_t, r_score, r_pass, fake_t, f_score, f_pass, threshold):
    """Renders the side-by-side evaluation window for real vs. fake images."""
    
    def to_disp(t):
        # Scale back from PyTorch [-1, 1] bounds to displayable [0, 1] bounds
        t = (t.squeeze(0) * 0.5) + 0.5
        return np.clip(t.cpu().permute(1, 2, 0).numpy().astype(np.float32), 0, 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle("Beyond Generation: Forensic Evaluation Studio", fontsize=14, fontweight='bold', y=1.02)
    
    # Render Real Image Panel
    axes[0].imshow(to_disp(real_t))
    axes[0].axis('off')
    axes[0].set_title(
        f"Target Image #1: {'🟢 PASSED (REAL)' if r_pass else '🚨 FAILED (FAKE)'}\n"
        f"Score: {r_score:.2f} (Fence: {threshold:.2f})", 
        color='green' if r_pass else 'red', fontweight='bold'
    )
    
    # Render Fake Image Panel
    axes[1].imshow(to_disp(fake_t))
    axes[1].axis('off')
    axes[1].set_title(
        f"Target Image #2: {'🟢 PASSED (REAL)' if f_pass else '🚨 FAILED (FAKE)'}\n"
        f"Score: {f_score:.2f} (Fence: {threshold:.2f})", 
        color='green' if f_pass else 'red', fontweight='bold'
    )
    
    plt.tight_layout()
    plt.savefig("forensic_evaluation_dashboard.png", bbox_inches='tight')
    print("📸 Saved evaluation dashboard to 'forensic_evaluation_dashboard.png'")
    plt.close() # Closes the figure memory