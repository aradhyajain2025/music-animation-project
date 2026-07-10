import librosa
import numpy as np
from step2_pattern import frequency_to_pattern
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import os
import glob

os.chdir(r"D:\Music Animation Project\music-animation-project\chladni")
duration = librosa.get_duration(path=r"C:\Users\nehaj\Downloads\The 1975 - About You (Official).mp3")
window_size = 0.5
num_frames = int(duration / window_size)

all_rms_values = []

for i in range(num_frames):
    offset = i * window_size
    y, sr = librosa.load(r"C:\Users\nehaj\Downloads\The 1975 - About You (Official).mp3", offset=offset, duration=window_size)
    transform = np.fft.rfft(y)
    frequencies = np.fft.rfftfreq(len(y), 1/sr)
    squared_magnitude = np.abs(y) ** 2
    mean_magnitude = np.mean(squared_magnitude)
    root_mean_square = np.sqrt(mean_magnitude)
    all_rms_values.append(root_mean_square)
    rms_ceiling = 0.35
    rms_normalized = 0.5 + 0.5 * (root_mean_square / rms_ceiling)
    rms_normalized = min(1.0, rms_normalized)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    centroid_frequency = np.mean(spectral_centroid)
    centroid_min = 500
    centroid_max = 4000
    magnitude = np.abs(transform)
    mask = frequencies >= 200
    high_freq = frequencies[mask][np.argmax(magnitude[mask])]
    dominant_index = np.argmax(magnitude)
    dominant_frequency = frequencies[dominant_index]
    Z = frequency_to_pattern(dominant_frequency, high_freq, rms_normalized)
    sand = 1 - np.abs(Z)
    cool_color = np.array([0.2, 0.4, 0.9])
    warm_color = np.array([0.95, 0.5, 0.2])
    centroid_normalized = (centroid_frequency - centroid_min) / (centroid_max - centroid_min)
    centroid_normalized = min(1.0, max(0.0, centroid_normalized))
    mixed_color = (1 - centroid_normalized) * cool_color + centroid_normalized * warm_color
    rgb_image = np.zeros((512, 512, 3))
    for c in range(3):
        rgb_image[:, :, c] = sand * mixed_color[c]
    plt.imsave(f"frame_{i:04d}.png", rgb_image)

    if i % 50 == 0:
        print(f"Frame {i+1}/{num_frames}: rms={root_mean_square:.4f}")

frame_files = sorted(glob.glob("frame_*.png"))
with imageio.get_writer("output.mp4", fps=1 / window_size) as writer:
    for frame_file in frame_files:
        image = imageio.imread(frame_file)
        writer.append_data(image)

print("Video saved as output.mp4")
print(f"Min RMS: {min(all_rms_values):.4f}")
print(f"Max RMS: {max(all_rms_values):.4f}")
print(f"Mean RMS: {np.mean(all_rms_values):.4f}")