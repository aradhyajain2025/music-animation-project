import numpy as np
import matplotlib.pyplot as plt
def frequency_to_pattern(freq):
    o_min = 1
    o_max = 10
    i_min = 20
    i_max = 20000
    m = (int(freq) - i_min) / (i_max - i_min) * (o_max - o_min) + o_min
    n = (int(freq) - i_min) / (i_max - i_min) * (o_max - o_min) + o_min + 1 # this +1 makes it non-arbitary , we will use librosa from step 3
    if m < 1 or n < 1:
        print("Frequency too low, use frequency above 100Hz")
        return None
    elif m > 200 or n > 200:
        print("Frequency too high, use frequency below 20,000Hz")
        return None
    x = np.linspace(0, 2 * np.pi, 500)
    y = np.linspace(0, 2 * np.pi, 500)
    X, Y = np.meshgrid(x, y)
    Z = np.sin(m * X) * np.sin(n * Y)
    return Z

Z = frequency_to_pattern(440)
plt.imshow(Z, cmap='RdBu', origin='lower')
plt.colorbar()
plt.title("Red Blue description of Sin({}x) * Sin({}y)")
plt.axis('on')
plt.show()