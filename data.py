import torch

def get_pdf_1d(x, mu, std):
    """Calculates the PDF values of a 1D Gaussian distribution."""
    return (1.0 / (std * (2.0 * torch.pi)**0.5)) * torch.exp(-0.5 * ((x - mu) / std)**2)

def get_pdf_2d(x, y, mu1, std1, mu2, std2, w1=0.5, w2=0.5):
    """Calculates the PDF values of a 2D Gaussian Mixture Model with double peaks."""
    pdf_peak1 = (1.0 / (2.0 * torch.pi * std1**2)) * torch.exp(-0.5 * (((x - mu1)/std1)**2 + ((y - mu1)/std1)**2))
    pdf_peak2 = (1.0 / (2.0 * torch.pi * std2**2)) * torch.exp(-0.5 * (((x - mu2)/std2)**2 + ((y - mu2)/std2)**2))
    return w1 * pdf_peak1 + w2 * pdf_peak2

class RealDataDistribution:
    """Provides ground truth PDF and analytical settings for 1D and 2D double peak data."""
    def __init__(self):
        self.mu1, self.std1, self.w1 = -3.0, 0.8, 0.5
        self.mu2, self.std2, self.w2 = 3.0, 0.8, 0.5
        self.x_min, self.x_max = -8.0, 8.0
        self.total_area = (self.x_max - self.x_min) * (self.x_max - self.x_min)

    def get_p_data_1d(self, x):
        return self.w1 * get_pdf_1d(x, self.mu1, self.std1) + \
               self.w2 * get_pdf_1d(x, self.mu2, self.std2)

    def get_p_data_2d(self, x, y):
        return get_pdf_2d(x, y, self.mu1, self.std1, self.mu2, self.std2, self.w1, self.w2)
