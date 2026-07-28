import numpy as np
from scipy.ndimage import gaussian_filter

def frequency_to_pattern(low_freq, high_freq, rms_normalized):
    o_min = 1
    o_max = 10
    m = min(10, max(1, round((o_max - o_min) * (low_freq - 16.35) / (246.94 - 16.35) + o_min)))
    n = min(10, max(1, round((o_max - o_min) * (high_freq - 65.41) / (1975.53 - 65.41) + o_min)))
    x = np.linspace(0, 2 * np.pi, 512)
    y = np.linspace(0, 2 * np.pi, 512)
    X, Y = np.meshgrid(x, y)
    Z = rms_normalized * np.sin(m * X) * np.sin(n * Y)
    ripple_shape = np.exp(-((X - np.pi)**2 + (Y - np.pi)**2))
    return Z, ripple_shape