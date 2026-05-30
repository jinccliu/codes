import torch
import torch.optim as optim
import integral
import discriminators
import generators
import data
import visualizer
import time

def calculate_losses(d_model, g_model, mode, **kwargs):
    """
    Core Adversarial Calculus Loss Function.
    Supported Modes:
    - riemann 1d: Both paths evaluated using 1D Riemann Sums.
    - monte carlo 1d: Real path uses Riemann Sum, Fake path uses Monte Carlo expectation.
    - riemann 2d: Real path uses 2D Double Riemann Sum grid, Fake path uses Monte Carlo.
    - monte carlo 2d: Real path switched to Uniform Sampled Monte Carlo Integration.
    """
    epsilon = 1e-8  
    d_loss, g_loss = torch.tensor(0.0), torch.tensor(0.0)
    
    if mode == "riemann_1d":
        x_samples = kwargs['x_samples']
        d_real = d_model(x_samples)
        # --- CODE START ---
        # TODO: Implement D Loss using 1D Riemann Sums over p data train and p g train in kwargs.
        # Use integral.riemann_sum
        # --- CODE END ---
        
    elif mode == "monte_carlo_1d":
        x_samples = kwargs['x_samples']
        d_real = d_model(x_samples)
        loss_real = -integral.riemann_sum(kwargs['p_data_train'] * torch.log(d_real + epsilon), kwargs['delta_x'])
        
        # --- CODE START ---
        # TODO: 1. Sample M points from g model using sample fake.
        # TODO: 2. For D Loss: Detach fake points to isolate gradients, compute d fake, then compute loss fake.
        # TODO: 3. For G Loss: Keep the computation graph connected, compute d fake, then compute g loss.
        # --- CODE END ---
        
    elif mode == "riemann_2d":
        X, Y = kwargs['X_grid'], kwargs['Y_grid']
        grid_points = torch.stack([X.ravel(), Y.ravel()], dim=1)
        d_real = d_model(grid_points).reshape(X.shape)
        p_data_2d = kwargs['p_data_2d']
        
        # --- CODE START ---
        # TODO: Calculate loss real using a Double Riemann Sum with delta A in kwargs.
        # Use integral.riemann_sum
        loss_real = torch.tensor(0.0)
        # --- CODE END ---
        
        M = kwargs['M_samples']
        z = torch.randn(M)
        x_fake = g_model(z)
        
        # --- CODE START ---
        # TODO: Compute loss fake for D by detaching x fake.
        # TODO: Compute g loss for G using the non detached x fake.
        # --- CODE END ---

    elif mode == "monte_carlo_2d":
        data_dist = kwargs['data_dist']
        M = kwargs['M_samples']
        
        # --- CODE START ---
        # TODO: 1. Uniformly sample M coordinate points within bounding box for X and Y.
        # TODO: 2. Query data dist get p data 2d and compute d real on these random coordinates.
        # TODO: 3. Implement monte carlo integration to compute loss real.
        # Should multiply kwargs['total_area']
        loss_real = torch.tensor(0.0)
        # --- CODE END ---
        
        z = torch.randn(M)
        x_fake = g_model(z)
        
        # --- CODE START ---
        # TODO: Compute loss fake for D by detaching x fake.
        # TODO: Compute g loss for G using the non detached x fake.
        # --- CODE END ---

    return d_loss, g_loss

def run_experiment(exp_num):
    data_dist = data.RealDataDistribution()
    x_smooth = torch.linspace(data_dist.x_min, data_dist.x_max, 500)
    p_data_smooth = data_dist.get_p_data_1d(x_smooth)
    
    print("Running Experiment")
    
    if exp_num == 1:
        d_model = discriminators.SingleNeuronD()
        g_model = generators.StaticSinglePeakG()
        optimizer_D = optim.Adam(d_model.parameters(), lr=0.1)
        delta_x = (data_dist.x_max - data_dist.x_min) / 200
        x_samples = torch.linspace(data_dist.x_min, data_dist.x_max - delta_x, 200)
        p_data_train = data_dist.get_p_data_1d(x_samples)
        p_g_train = g_model.get_pdf(x_samples)
        
        for _ in range(1000):
            optimizer_D.zero_grad()
            d_loss, _ = calculate_losses(d_model, g_model, "riemann_1d", x_samples=x_samples, p_data_train=p_data_train, p_g_train=p_g_train, delta_x=delta_x)
            # TODO: After you finish riemann_1d loss calculation, uncomment the following lines for updating
            '''
            d_loss.backward()
            optimizer_D.step()
            '''
            
        p_g_smooth = g_model.get_pdf(x_smooth)
        visualizer.plot_gan_curves(x_smooth, p_data_smooth, p_g_smooth, d_model, "Exp 1 1D Data and Single Neuron D", "exp1_result.png")

    elif exp_num == 2:
        d_model = discriminators.DoubleNeuronD(input_dim=1)
        g_model = generators.StaticSinglePeakG()
        optimizer_D = optim.Adam(d_model.parameters(), lr=0.02)
        delta_x = (data_dist.x_max - data_dist.x_min) / 200
        x_samples = torch.linspace(data_dist.x_min, data_dist.x_max - delta_x, 200)
        p_data_train = data_dist.get_p_data_1d(x_samples)
        p_g_train = g_model.get_pdf(x_samples)
        
        for _ in range(1000):
            optimizer_D.zero_grad()
            d_loss, _ = calculate_losses(d_model, g_model, "riemann_1d", x_samples=x_samples, p_data_train=p_data_train, p_g_train=p_g_train, delta_x=delta_x)
            # TODO: After you finish riemann_1d loss calculation, uncomment the following lines for updating
            '''
            d_loss.backward()
            optimizer_D.step()
            '''
            
        p_g_smooth = g_model.get_pdf(x_smooth)
        visualizer.plot_gan_curves(x_smooth, p_data_smooth, p_g_smooth, d_model, "Exp 2 1D Data and Double Neuron D", "exp2_result.png")

    elif exp_num == 3:
        d_model = discriminators.DoubleNeuronD(input_dim=1)
        g_model = generators.DoubleNeuronG(output_dim=1)
        
        # --- CODE START ---
        # TODO: Create two independent optimizers for D and G.
        optimizer_D = None
        optimizer_G = None
        # --- CODE END ---
        
        delta_x = (data_dist.x_max - data_dist.x_min) / 200
        x_samples = torch.linspace(data_dist.x_min, data_dist.x_max - delta_x, 200)
        p_data_train = data_dist.get_p_data_1d(x_samples)
        
        for _ in range(1000):
            # --- CODE START ---
            # TODO: 1. Update Discriminator: zero grad D, calculate losses, backward d loss, step D.
            # TODO: 2. Update Generator: zero grad G, recalculate losses, backward g loss, step G.
            # Use calculte_losses
            # M_samples: 200
            pass
            # --- CODE END ---
            
        visualizer.plot_gan_curves_approx(x_smooth, p_data_smooth, g_model, d_model, "Exp 3 1D Full GAN Game Equilibrium", "exp3_result.png")

    elif exp_num == 4:
        d_model = discriminators.DoubleNeuronD(input_dim=2)
        g_model = generators.DoubleNeuronG(output_dim=2)
        
        # --- CODE START ---
        # TODO: Create two independent optimizers for D and G.
        optimizer_D = None
        optimizer_G = None
        # --- CODE END ---
        
        ticks = torch.linspace(data_dist.x_min, data_dist.x_max, 200)
        X, Y = torch.meshgrid(ticks, ticks, indexing='ij')
        p_data_2d = data_dist.get_p_data_2d(X, Y)
        delta_v = (ticks[1] - ticks[0]) ** 2
        
        start = time.time()
        for _ in range(1000):
            # --- CODE START ---
            # TODO: Implement standard alternating training for Riemann 2D mode.
            # Use calculte_losses
            # M_samples: 200
            pass
            # --- CODE END ---
        time_riemann = time.time() - start
        print("Double Riemann calculation finished")
        
        start = time.time()
        for _ in range(1000): 
            # --- CODE START ---
            # TODO: Implement standard alternating training for Monte Carlo 2D mode.
            # Use calculte_losses
            # M_samples: 200
            pass
            # --- CODE END ---
        time_mc = time.time() - start
        print("Monte Carlo calculation finished")
        
        ticks_3d = torch.linspace(data_dist.x_min, data_dist.x_max, 50)
        X_3d, Y_3d = torch.meshgrid(ticks_3d, ticks_3d, indexing='ij')
        p_data_2d_3d = data_dist.get_p_data_2d(X_3d, Y_3d)
        visualizer.plot_gan_curves_2d_approx(X_3d, Y_3d, p_data_2d_3d, g_model, d_model, "Exp 4 2D GAN Space Optimization Analysis", "exp4_3d_result.png")

        #TODO: Report and comment the runtimes of time_riemann and time_mc

if __name__ == "__main__":
    for i in range(1, 5):
        run_experiment(i)
    
    #TODO: Report and comment the figures of all experiments
    # BONUS 1: Report: Run the same experiment multiple times without fixing the seed.  
    #          Observe the result difference
    
    # BONUS 2: Report: Increase the sample size (M_samples) or training iterations, 
    #          then rerun the experiments repetitively. 
    #          Analyze whether a larger sample size effectively stabilizes the 
    #          GAN game and smooths the variance.
