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

song_path = r"C:\Users\nehaj\Downloads\The 1975 - About You (Official).mp3"

duration = librosa.get_duration(path=song_path)
window_size = 0.5
num_frames = int(duration / window_size)
sub_frames_per_window = 5

# Load full song once: used for onset detection AND calibration below 
y_full, sr_full = librosa.load(song_path)
y_full_harmonic, y_full_percussive = librosa.effects.hpss(y_full)
onset_times = librosa.onset.onset_detect(y=y_full_percussive, sr=sr_full, units='time')
print(f"Total onsets detected: {len(onset_times)}")
print(f"Song duration: {duration:.1f}s")
print(f"Total frames: {num_frames}")
print(f"Average onsets per frame: {len(onset_times)/num_frames:.2f}")

chroma_window = 2.0
note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
# Octave is detected dynamically per-frame from the raw dominant frequency within
# each bass/treble band; chroma still supplies note identity (fixes sub-65Hz songs
# like James Blake / Lil Uzi Vert, confirmed via testing).
# RMS/bandwidth/percussive ceilings are now calibrated per-song via a dry-run pass
# below, instead of fixed constants from "About You".
decay_factor = 0.32
previous_ripple_strength = 0.0
previous_Z_steady = np.zeros((512, 512))

# Calibration dry-run pass
cached_y_harmonic = []
cached_y_percussive = []
print("Running calibration pass...")
calib_rms, calib_perc, calib_bw, calib_centroid = [], [], [], []
for i in range(num_frames):
    y, sr = librosa.load(song_path, offset=i * window_size, duration=window_size)
    y_harmonic, y_percussive = librosa.effects.hpss(y)
    cached_y_harmonic.append(y_harmonic)
    cached_y_percussive.append(y_percussive)
    calib_rms.append(np.sqrt(np.mean(y_harmonic ** 2)))
    calib_perc.append(np.sqrt(np.mean(y_percussive ** 2)))
    calib_bw.append(np.mean(librosa.feature.spectral_bandwidth(y=y_harmonic, sr=sr)))
    calib_centroid.append(np.mean(librosa.feature.spectral_centroid(y=y_harmonic, sr=sr)))


rms_ceiling = max(calib_rms)
percussive_rms_ceiling = max(calib_perc)
bandwidth_ceiling = max(calib_bw)
centroid_min = min(calib_centroid)
centroid_max = max(calib_centroid)
print(f"Calibrated rms_ceiling={rms_ceiling:.4f}, percussive_rms_ceiling={percussive_rms_ceiling:.4f}, bandwidth_ceiling={bandwidth_ceiling:.1f}, centroid_min={centroid_min:.1f}, centroid_max={centroid_max:.1f}")
highest_candidate_wins_count = 0
# Main rendering loop 
for i in range(num_frames):
    t = np.array(onset_times)
    msk = (t >= i * window_size) & (t <= (i + 1) * window_size)
    onset_in_frame = np.any(msk)
    y_harmonic = cached_y_harmonic[i]
    y_percussive = cached_y_percussive[i]

    # Wider, centered window just for chroma (CQT needs more samples to resolve bass notes reliably)
    chroma_offset = max(0, (i * window_size) - (chroma_window - window_size) / 2)
    y_chroma, sr_chroma = librosa.load(song_path, offset=chroma_offset, duration=chroma_window)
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

    candidate_octaves_bass = [0, 1, 2, 3]
    sum_mag_bass, sum_weighted_log_freq_bass ,sum_mag_treble, sum_weighted_log_freq_treble = 0,0,0,0
    
    for octave in candidate_octaves_bass:
        candidate_note_bass = note_names[note_bass_index] + str(octave)
        candidate_hz_bass = librosa.note_to_hz(candidate_note_bass)
        closest_bin_index_bass = np.argmin(np.abs(frequencies_chroma - candidate_hz_bass))
        mag_at_bin_bass = mag_bass[closest_bin_index_bass]
        sum_weighted_log_freq_bass += mag_at_bin_bass * np.log2(candidate_hz_bass)
        sum_mag_bass += mag_at_bin_bass
    if sum_mag_bass > 0:
        note_frequency_bass = 2 ** (sum_weighted_log_freq_bass / sum_mag_bass)
    else:
        note_frequency_bass = 20.0 #just to prevent the silence

    candidate_octaves_treble = [2, 3, 4, 5, 6]

    candidate_magnitudes_treble = []
    for octave in candidate_octaves_treble:
        candidate_note_treble = note_names[note_treble_index] + str(octave)
        candidate_hz_treble = librosa.note_to_hz(candidate_note_treble)
        closest_bin_index_treble = np.argmin(np.abs(frequencies_chroma - candidate_hz_treble))
        mag_at_bin_treble = mag_treble[closest_bin_index_treble]
        candidate_magnitudes_treble.append(mag_at_bin_treble)
        sum_weighted_log_freq_treble += mag_at_bin_treble * np.log2(candidate_hz_treble)
        sum_mag_treble += mag_at_bin_treble
    if len(candidate_magnitudes_treble) > 0 and max(candidate_magnitudes_treble) > 0:
        if candidate_magnitudes_treble[-1] == max(candidate_magnitudes_treble):
            highest_candidate_wins_count += 1
    if sum_mag_treble > 0:
        note_frequency_treble = 2 ** (sum_weighted_log_freq_treble / sum_mag_treble)
    else:
        note_frequency_treble = 200.0  # silence fallback

    if i == 451:
        print(f"DEBUG frame 451:")
        print(f"  chroma note name: {note_names[note_treble_index]}")
        print(f"  note_frequency_treble {note_frequency_treble:.2f} Hz")
        print(f"  sum_mag_treble: {sum_mag_treble:.6f}")
        for octave in candidate_octaves_treble:
            candidate_note = note_names[note_treble_index] + str(octave)
            candidate_hz = librosa.note_to_hz(candidate_note)
            idx = np.argmin(np.abs(frequencies_chroma - candidate_hz))
            print(f"    octave {octave} ({candidate_note} = {candidate_hz:.1f} Hz): magnitude={mag_treble[idx]:.6f}")

    percussive_squared = y_percussive ** 2
    percussive_mean = np.mean(percussive_squared) 
    percussive_rms = np.sqrt(percussive_mean)
    percussive_rms_normalized = min(1.0, percussive_rms / percussive_rms_ceiling)

    if onset_in_frame:
        ripple_strength = percussive_rms_normalized
    else:
        ripple_strength = previous_ripple_strength * decay_factor
    previous_ripple_strength = ripple_strength

    harmonic_squared = np.abs(y_harmonic) ** 2
    mean_magnitude = np.mean(harmonic_squared)
    root_mean_square = np.sqrt(mean_magnitude)
    rms_normalized = min(1.0, 0.5 + 0.5 * (root_mean_square / rms_ceiling))

    spectral_centroid = librosa.feature.spectral_centroid(y=y_harmonic, sr=sr_full)
    centroid_frequency = np.mean(spectral_centroid)

    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y_harmonic, sr=sr_full)
    bandwidth_value = np.mean(spectral_bandwidth)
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
        mixed_color = (1 - centroid_normalized) * cool_color + centroid_normalized * warm_color
        rgb_image = np.zeros((512, 512, 3))
        for c in range(3):
            rgb_image[:, :, c] = sand * mixed_color[c]
        plt.imsave(f"frame_{i:04d}_{j:04d}.png", rgb_image)
    previous_Z_steady = Z_steady_current
    if i % 50 == 0:
        print(f"Frame {i+1}/{num_frames}: low={note_frequency_bass:.1f} Hz, high={note_frequency_treble:.1f} Hz, rms={root_mean_square:.4f}, onset={onset_in_frame}, ripple_strength={ripple_strength:.4f}")

frame_files = sorted(glob.glob("frame_*.png"))
with imageio.get_writer("output.mp4", fps=sub_frames_per_window / window_size) as writer:
    for frame_file in frame_files:
        image = imageio.imread(frame_file)
        writer.append_data(image)

print("Video saved as output.mp4")
ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
subprocess.run([
    ffmpeg_path, "-y",
    "-i", "output.mp4",
    "-i", song_path,
    "-c:v", "copy",
    "-c:a", "aac",
    "-shortest",
    "output_with_audio.mp4"
])
print("Final video with audio saved as output_with_audio.mp4")
print(f"Final ceilings used — rms_ceiling={rms_ceiling:.4f}, percussive_rms_ceiling={percussive_rms_ceiling:.4f}, bandwidth_ceiling={bandwidth_ceiling:.1f}")
print(f"Frames where highest octave candidate (C6-equivalent) had max magnitude: {highest_candidate_wins_count}/{num_frames} ({100*highest_candidate_wins_count/num_frames:.1f}%)")