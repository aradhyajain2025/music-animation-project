import librosa
import numpy as np
from step2_pattern import frequency_to_pattern
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import os
import glob
os.chdir(r"D:\Music Animation Project\music-animation-project\chladni")
duration = librosa.get_duration(path=r"C:\Users\nehaj\Downloads\bhoolsong full.mp3")
window_size = 2
num_frames = int(duration / window_size)
for i in range(num_frames):
    offset = i * window_size
    y, sr = librosa.load(r"C:\Users\nehaj\Downloads\bhoolsong full.mp3", offset=offset, duration=window_size)
    transform = np.fft.rfft(y)
    frequencies = np.fft.rfftfreq(len(y), 1/sr)
    squared_magnitude = np.abs(y) ** 2
    mean_magnitude = np.mean(squared_magnitude)
    root_mean_square = np.sqrt(mean_magnitude)
    rms_normalized = 0.5 + 0.5 * (root_mean_square / 0.3)
    rms_normalized = min(1.0, rms_normalized)
    magnitude = np.abs(transform)
    mask = frequencies >= 200
    high_freq = frequencies[mask][np.argmax(magnitude[mask])]
    dominant_index = np.argmax(magnitude)
    dominant_frequency = frequencies[dominant_index]
    Z = frequency_to_pattern(dominant_frequency, high_freq, root_mean_square)
    sand = 1 - np.abs(Z)
    plt.imsave(f"frame_{i:04d}.png", sand, cmap='gray')
    print(f"Frame {i+1}: low={dominant_frequency:.1f} Hz, high={high_freq:.1f} Hz")
    print(f"Frame {i+1}: rms={rms_normalized:.4f}")
frame_files = sorted(glob.glob("frame_*.png"))
with imageio.get_writer("output.mp4", fps=2) as writer:
    for frame_file in frame_files:
        image = imageio.imread(frame_file)
        writer.append_data(image)


print("Video saved as output.mp4")
