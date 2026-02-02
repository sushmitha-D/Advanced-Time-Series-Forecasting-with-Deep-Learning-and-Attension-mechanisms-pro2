import numpy as np
import matplotlib.pyplot as plt

def visualize_attention(weights):
    plt.figure(figsize=(8,4))
    plt.imshow(weights, cmap="viridis", aspect="auto")
    plt.colorbar()
    plt.title("Attention Weight Heatmap")
    plt.xlabel("Time Steps")
    plt.ylabel("Decoder Step")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # dummy attention weights for visualization
    weights = np.random.rand(6, 24)  # horizon=6, input_window=24
    visualize_attention(weights)
