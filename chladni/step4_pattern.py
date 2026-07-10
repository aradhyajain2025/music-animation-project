import librosa
import numpy as np
from step2_pattern import frequency_to_pattern
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import os
import glob
os.chdir(r"D:\Music Animation Project\music-animation-project\chladni")
duration = librosa.get_duration(path=r"C:\Users\nehaj\Downloads\bhoolsong.mp3")
window_size = 2
num_frames = int(duration / window_size)
for i in range(num_frames):
    offset = i * window_size
    y, sr = librosa.load(r"C:\Users\nehaj\Downloads\bhoolsong.mp3", offset=offset, duration=window_size)
    transform = np.fft.rfft(y)
    frequencies = np.fft.rfftfreq(len(y), 1/sr)
    magnitude = np.abs(transform)
    dominant_index = np.argmax(magnitude)
    dominant_frequency = frequencies[dominant_index]
    print(f"Frame {i+1}: Dominant frequency: {dominant_frequency} Hz")
    Z = frequency_to_pattern(dominant_frequency)
    sand = 1 - np.abs(Z)
    plt.imsave(f"frame_{i:04d}.png", sand, cmap='gray')

frame_files = sorted(glob.glob("frame_*.png"))
with imageio.get_writer("output.mp4", fps=1) as writer:
    for frame_file in frame_files:
        image = imageio.imread(frame_file)
        writer.append_data(image)

print("Video saved as output.mp4")
print("Frames found:", sorted(glob.glob("frame_*.png")))