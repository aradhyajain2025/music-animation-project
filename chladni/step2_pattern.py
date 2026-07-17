import numpy as np
from scipy.ndimage import gaussian_filter

def frequency_to_pattern(low_freq, high_freq, rms_normalized, ripple_strength, bandwidth_normalized):
    o_min = 1
    o_max = 10
    # Recalibrated to real octave bounds: bass=C2..B2 (~65-123 Hz), treble=C4..B4 (~262-494 Hz)
    m = min(10, max(1, round((o_max - o_min) * (low_freq - 65.41) / (123.47 - 65.41) + o_min)))
    n = min(10, max(1, round((o_max - o_min) * (high_freq - 261.63) / (493.88 - 261.63) + o_min)))
    print(f"  m={m}, n={n}")
    x = np.linspace(0, 2 * np.pi, 512)
    y = np.linspace(0, 2 * np.pi, 512)
    X, Y = np.meshgrid(x, y)
    Z = rms_normalized * np.sin(m * X) * np.sin(n * Y)
    if ripple_strength > 0:
        ripple = np.exp(-((X - np.pi)**2 + (Y - np.pi)**2))
        Z = Z + ripple * ripple_strength
    Z = gaussian_filter(Z, sigma=bandwidth_normalized)
    return Z