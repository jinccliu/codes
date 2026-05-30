import torch
import matplotlib.pyplot as plt
import numpy as np

def plot_gan_curves(x_smooth, p_data_smooth, p_g_smooth, d_model, title, filename=None):
    """Plots smooth curves for 1D configurations."""
    plt.figure(figsize=(10, 6))
    with torch.no_grad():
        d_smooth = d_model(x_smooth)
    
    plt.plot(x_smooth.numpy(), p_data_smooth.numpy(), 'g-', label='p data Real', linewidth=2)
    if torch.sum(p_g_smooth) > 0:
        plt.plot(x_smooth.numpy(), p_g_smooth.numpy(), 'r-', label='p g Fake', linewidth=2)
    plt.plot(x_smooth.numpy(), d_smooth.numpy(), 'b--', label='D of x Trained Model', linewidth=2)
    
    plt.axhline(0.5, color='black', linewidth=0.8, linestyle=':')
    plt.fill_between(x_smooth.numpy(), 0, d_smooth.numpy(), color='blue', alpha=0.1)
    
    plt.title(title)
    plt.ylim(-0.05, 1.1)
    plt.legend()
    plt.grid(True, alpha=0.3)
    if filename:
        plt.savefig(filename)
        print("Image exported successfully")
    plt.close()

def plot_gan_curves_approx(x_smooth, p_data_smooth, g_model, d_model, title, filename=None):
    """
    Plots 1D curves where discrete G model output is rendered as scatter points,
    with Y-coordinates computed via pure NumPy histogram binning for density normalization.
    """
    plt.figure(figsize=(10, 6))
    
    with torch.no_grad():
        d_smooth = d_model(x_smooth)
        # Generator samples random data points via Monte Carlo method
        fake_samples = g_model.sample_fake(3000).numpy()
        
    # 1. Plot continuous analytical distribution of the real data
    plt.plot(x_smooth.numpy(), p_data_smooth.numpy(), 'g-', label='p data Real', linewidth=2)
    
    # 2. Extract bounding limits from real data space to define static tracking boundaries
    x_min, x_max = x_smooth.min().item(), x_smooth.max().item()
    
    # 3. Compute 1D statistical bin normalization with locked bin widths (No SciPy)
    # The range parameter locks bin width to prevent density explosion during mode collapse
    bins_count = 60
    densities, bin_edges = np.histogram(
        fake_samples, bins=bins_count, density=True, range=[x_min, x_max]
    )
    
    # Locate which spatial bin index each individual discrete fake sample belongs to
    bin_indices = np.digitize(fake_samples, bin_edges) - 1
    
    # SAFETY CLIP: Force out-of-bounds samples into edge bins to display them without overflow
    bin_indices = np.clip(bin_indices, 0, bins_count - 1)
    fake_densities = densities[bin_indices]
    
    # 4. Plot fake data as discrete 1D scatter points at their calculated density heights
    plt.scatter(fake_samples, fake_densities, color='red', alpha=0.25, s=8, 
                label='p g Fake (Discrete Sample Probabilities)')
    
    # 5. Plot continuous confidence profile from the trained Discriminator
    plt.plot(x_smooth.numpy(), d_smooth.numpy(), 'b--', label='D of x Trained Model', linewidth=2)
    
    plt.axhline(0.5, color='black', linewidth=0.8, linestyle=':')
    plt.fill_between(x_smooth.numpy(), 0, d_smooth.numpy(), color='blue', alpha=0.1)
    
    plt.title(title + " (Discrete Point Density Approximation)")
    plt.ylim(-0.05, 1.1)
    plt.xlim(x_min, x_max)  # Enforce matching X-axis viewport
    plt.legend()
    plt.grid(True, alpha=0.3)
    if filename:
        plt.savefig(filename)
        print("1D Point-Density Approximation Image exported successfully")
    plt.close()

def plot_gan_curves_2d_approx(X_grid, Y_grid, p_data_2d, g_model, d_model, title, filename=None):
    """
    Plots a 3D surface plot mapping distribution structures in 2D space, 
    with G model discrete output samples rendered at their calculated 3D probability density heights.
    """
    fig = plt.figure(figsize=(15, 6))
    fig.suptitle(title + " (2D Point Density Matrix Convergence)", fontsize=14)

    grid_points = torch.stack([X_grid.ravel(), Y_grid.ravel()], dim=1)
    with torch.no_grad():
        Z_D = d_model(grid_points).reshape(X_grid.shape).numpy()
        # Draw 1500 samples to establish a clear point cloud structure in 3D space
        z_sample = torch.randn(1500)
        x_fake_samples = g_model(z_sample).numpy()

    X_np, Y_np = X_grid.numpy(), Y_grid.numpy()

    # --- Method 1: 2D Statistical Bin Normalization Calculation ---
    # Utilize np.histogram2d to calculate normalized 2D probability densities (density=True)
    # Range parameters secure the boundaries so that Z heights do not inflate exponentially
    bins_count = 35
    densities, x_edges, y_edges = np.histogram2d(
        x_fake_samples[:, 0], x_fake_samples[:, 1], 
        bins=bins_count, density=True,
        range=[[X_np.min(), X_np.max()], [Y_np.min(), Y_np.max()]]
    )
    
    # Map each fake sample to its corresponding 2D spatial bin coordinates
    x_indices = np.digitize(x_fake_samples[:, 0], x_edges) - 1
    y_indices = np.digitize(x_fake_samples[:, 1], y_edges) - 1
    
    # SAFETY CLIP: Guard against array index exceptions for out-of-boundary generations
    x_indices = np.clip(x_indices, 0, bins_count - 1)
    y_indices = np.clip(y_indices, 0, bins_count - 1)
    
    # Extract the matched density values to serve as the Z-axis coordinate for each point
    z_fake_densities = densities[x_indices, y_indices]
    # ---------------------------------------------------------------

    # Subplot 1: Real Analytical 3D Surface vs Fake Generated 3D Point Cloud Density
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    # Render the smooth green mathematical PDF landscape of real data
    ax1.plot_surface(X_np, Y_np, p_data_2d.numpy(), cmap='YlGn', alpha=0.4, edgecolor='none')
    
    # Inject computed z_fake_densities as the zs layer to project points into 3D space
    ax1.scatter(x_fake_samples[:, 0], x_fake_samples[:, 1], zs=z_fake_densities, 
                c='red', alpha=0.5, s=6, label='Generated 3D Densities')
    
    ax1.set_title("Real Densities Curve p data vs Fake 3D Points")
    ax1.set_zlim(0, 0.15)
    ax1.view_init(elev=28, azim=-50)
    ax1.legend()

    # Subplot 2: Discriminator Topology Surface Topography Map (Kept exactly identical to original)
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    surf = ax2.plot_surface(X_np, Y_np, Z_D, cmap='coolwarm', alpha=0.6, edgecolor='none')
    ax2.set_title("Discriminator Surface Topography Map D of x and y")
    ax2.set_zlim(-0.05, 1.05)
    fig.colorbar(surf, ax=ax2, shrink=0.5, aspect=12)
    ax2.view_init(elev=28, azim=-50)

    plt.tight_layout()
    if filename:
        plt.savefig(filename)
        print("3D Approximation Maps exported successfully")
    plt.close()
