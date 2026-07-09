import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 2 * np.pi, 500)
y = np.linspace(0, 2 * np.pi, 500)

X, Y = np.meshgrid(x, y)

Z = np.sin(2*X) * np.sin(3*Y)

plt.imshow(Z, cmap='RdBu', origin='lower')
plt.colorbar()
plt.title("Red Blue description of Sin(2x) * Sin(3y)")
plt.axis('on')
plt.show()