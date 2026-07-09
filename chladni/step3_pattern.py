import librosa 
import numpy as np
import matplotlib.pyplot as plt
from step2_pattern import frequency_to_pattern
def get_dominant_frequency(file_path):
    y, sr = librosa.load(file_path)
    transform = np.fft.rfft(y)
    frequencies = np.fft.rfftfreq(len(y), 1/sr)
    magnitude = np.abs(transform)
    dominant_index = np.argmax(magnitude)
    dominant_frequency = frequencies[dominant_index]
    return dominant_frequency
freq = get_dominant_frequency(r"C:\Users\nehaj\Downloads\bhoolsong.mp3")
print(f"Dominant frequency: {freq} Hz")
Z = frequency_to_pattern(freq)
sand = 1 - np.abs(Z)
plt.imshow(sand, cmap='bone', origin='lower')
plt.colorbar()
plt.title(f"Chladni pattern for {freq:.1f} Hz")
plt.axis('off')
plt.show()
