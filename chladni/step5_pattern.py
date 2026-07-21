import librosa
import numpy as np
from step2_pattern import frequency_to_pattern
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import os
import glob
import imageio_ffmpeg
import subprocess
from scipy.ndimage import gaussian_filter

os.chdir(r"D:\Music Animation Project\music-animation-project\chladni")
for old_file in glob.glob("frame_*.png"):
    os.remove(old_file)

duration = librosa.get_duration(path=r"C:\Users\nehaj\Downloads\James_Blake_-_Limit_To_Your_Love_(mp3.pm).mp3")
window_size = 0.5
num_frames = int (duration / window_size)
sub_frames_per_window = 5

all_rms_values = []
all_percussive_values = []
all_bandwidth_values = []

y_full, sr_full = librosa.load(r"C:\Users\nehaj\Downloads\James_Blake_-_Limit_To_Your_Love_(mp3.pm).mp3")
y_full_harmonic, y_full_percussive = librosa.effects.hpss(y_full)
onset_times = librosa.onset.onset_detect(y=y_full_percussive, sr=sr_full, units='time')
print(f"Total onsets detected: {len(onset_times)}")
print(f"Song duration: {duration:.1f}s")
print(f"Total frames: {num_frames}")
print(f"Average onsets per frame: {len(onset_times)/num_frames:.2f}")

chroma_window = 2.0
note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
# Octave is now detected dynamically per-frame from the raw dominant frequency
# within each bass/treble band; chroma still supplies note identity. This replaces
# the earlier fixed-octave-2/octave-4 approach, which broke on sub-65Hz-heavy songs
# (confirmed via James Blake / Lil Uzi Vert testing).
# Remaining known limitation: RMS/bandwidth/percussive ceilings are still fixed
# constants calibrated to "About You" — TODO once validated across more songs.
decay_factor = 0.32
previous_ripple_strength = 0.0
previous_Z_steady = np.zeros((512, 512))

for i in range(num_frames):
    t = np.array(onset_times)
    msk = (t >= i * window_size) & (t <= (i + 1) * window_size)
    onset_in_frame = np.any(msk)
    y, sr = librosa.load(r"C:\Users\nehaj\Downloads\James_Blake_-_Limit_To_Your_Love_(mp3.pm).mp3", offset=i * window_size, duration=window_size)
    y_harmonic, y_percussive = librosa.effects.hpss(y)

    # Wider, centered window just for chroma (CQT needs more samples to resolve bass notes reliably)
    chroma_offset = max(0, (i * window_size) - (chroma_window - window_size) / 2)
    y_chroma, sr_chroma = librosa.load(r"C:\Users\nehaj\Downloads\The 1975 - About You (Official).mp3", offset=chroma_offset, duration=chroma_window)
    y_chroma_harmonic, _ = librosa.effects.hpss(y_chroma)
    transform_chroma = np.fft.rfft(y_chroma_harmonic)
    frequencies_chroma = np.fft.rfftfreq(len(y_chroma_harmonic), 1/sr_chroma)
    bass_mask = frequencies_chroma < 200
    treble_mask = frequencies_chroma >= 200
    transform_bass = transform_chroma * bass_mask
    transform_treble = transform_chroma * treble_mask
    mag_bass = np.abs(transform_bass)
    mag_treble = np.abs(transform_treble)
    y_bass = np.fft.irfft(transform_bass, n=len(y_chroma_harmonic))
    y_treble = np.fft.irfft(transform_treble, n=len(y_chroma_harmonic))

    # fmin/n_octaves chosen to match the 200 Hz bass/treble split; design choice, not physics-derived.
    chroma_bass = librosa.feature.chroma_cqt(y=y_bass, sr=sr_chroma, fmin=librosa.note_to_hz('C2'), n_octaves=2)
    chroma_treble = librosa.feature.chroma_cqt(y=y_treble, sr=sr_chroma, fmin=librosa.note_to_hz('G3'), n_octaves=3)
    chroma_bass_avg = np.mean(chroma_bass, axis=1)
    chroma_treble_avg = np.mean(chroma_treble, axis=1)
    note_bass_index = np.argmax(chroma_bass_avg)
    note_treble_index = np.argmax(chroma_treble_avg)

    dominant_bass_index = np.argmax(mag_bass)
    dominant_bass_frequency = frequencies_chroma[dominant_bass_index]
    nearest_note_bass = librosa.hz_to_note(dominant_bass_frequency)
    detected_octave_bass = nearest_note_bass[-1]
    resulted_note_bass = note_names[note_bass_index] + detected_octave_bass
    note_frequency_bass = librosa.note_to_hz(resulted_note_bass)

    dominant_treble_index = np.argmax(mag_treble)
    dominant_treble_frequency = frequencies_chroma[dominant_treble_index]
    nearest_note_treble = librosa.hz_to_note(dominant_treble_frequency)
    detected_octave_treble = nearest_note_treble[-1]
    resulted_note_treble = note_names[note_treble_index] + detected_octave_treble
    note_frequency_treble = librosa.note_to_hz(resulted_note_treble)

    percussive_squared = y_percussive ** 2
    percussive_mean = np.mean(percussive_squared)
    percussive_rms = np.sqrt(percussive_mean)
    all_percussive_values.append(percussive_rms)
    percussive_rms_ceiling = 0.1552
    percussive_rms_normalized = min(1.0, percussive_rms / percussive_rms_ceiling)

    if onset_in_frame:
        ripple_strength = percussive_rms_normalized
    else:
        ripple_strength = previous_ripple_strength * decay_factor
    previous_ripple_strength = ripple_strength

    harmonic_squared = np.abs(y_harmonic) ** 2
    mean_magnitude = np.mean(harmonic_squared)
    root_mean_square = np.sqrt(mean_magnitude)
    all_rms_values.append(root_mean_square)
    rms_ceiling = 0.35
    rms_normalized = min(1.0, 0.5 + 0.5 * (root_mean_square / rms_ceiling))

    spectral_centroid = librosa.feature.spectral_centroid(y=y_harmonic, sr=sr)
    centroid_frequency = np.mean(spectral_centroid)
    centroid_min = 500
    centroid_max = 4000

    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y_harmonic, sr=sr)
    bandwidth_value = np.mean(spectral_bandwidth)
    all_bandwidth_values.append(bandwidth_value)
    bandwidth_ceiling = 3200
    max_sigma = 3
    bandwidth_normalized = min(max_sigma, (bandwidth_value / bandwidth_ceiling) * max_sigma)

    Z_steady_current, ripple_shape = frequency_to_pattern(note_frequency_bass, note_frequency_treble, rms_normalized)
    for j in range(sub_frames_per_window):
        blend_weight = j / (sub_frames_per_window - 1)
        Z_steady_blended = (1 - blend_weight) * previous_Z_steady + blend_weight * Z_steady_current 
        Z = Z_steady_blended
        if ripple_strength > 0:
            Z = Z + ripple_shape * ripple_strength
        Z = gaussian_filter(Z, sigma=bandwidth_normalized)
        sand = 1 - np.abs(Z)
        sand = np.clip(sand, 0, 1)
        cool_color = np.array([0.2, 0.4, 0.9])
        warm_color = np.array([0.95, 0.5, 0.2])
        centroid_normalized = min(1.0, max(0.0, (centroid_frequency - centroid_min) / (centroid_max - centroid_min)))
        mixed_color = (1 - centroid_normalized) * cool_color + centroid_normalized * warm_color #linear interpolation (lerp)
        rgb_image = np.zeros((512, 512, 3))
        for c in range(3):
            rgb_image[:, :, c] = sand * mixed_color[c]
        plt.imsave(f"frame_{i:04d}_{j:04d}.png", rgb_image)
    previous_Z_steady = Z_steady_current
    
    if i % 50 == 0:
        print(f"Frame {i+1}/{num_frames}: low={note_frequency_bass:.1f} Hz, high={note_frequency_treble:.1f} Hz, rms={root_mean_square:.4f}, onset={onset_in_frame}, ripple_strength={ripple_strength:.4f}")
    

frame_files = sorted(glob.glob("frame_*.png"))
with imageio.get_writer("output.mp4", fps = sub_frames_per_window / window_size) as writer:
    for frame_file in frame_files:
        image = imageio.imread(frame_file)
        writer.append_data(image)

print("Video saved as output.mp4")
ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
subprocess.run([
    ffmpeg_path,
    "-y",
    "-i", "output.mp4",
    "-i", r"C:\Users\nehaj\Downloads\James_Blake_-_Limit_To_Your_Love_(mp3.pm).mp3",
    "-c:v", "copy",
    "-c:a", "aac",
    "-shortest",
    "output_with_audio.mp4"
])
print("Final video with audio saved as output_with_audio.mp4")
print(f"Min RMS: {min(all_rms_values):.4f}")
print(f"Max RMS: {max(all_rms_values):.4f}")
print(f"Mean RMS: {np.mean(all_rms_values):.4f}")
print(f"Min Percussive: {min(all_percussive_values):.4f}")
print(f"Max Percussive: {max(all_percussive_values):.4f}")
print(f"Mean Percussive: {np.mean(all_percussive_values):.4f}")
print(f"Min Bandwidth: {min(all_bandwidth_values):.4f}")
print(f"Max Bandwidth: {max(all_bandwidth_values):.4f}")
print(f"Mean Bandwidth: {np.mean(all_bandwidth_values):.4f}") 