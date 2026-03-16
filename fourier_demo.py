import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Signal parameters
fs = 1000        # sampling frequency (Hz)
duration = 1.0   # seconds
freq = 5.0       # fundamental frequency (Hz)

t = np.linspace(0, duration, int(fs * duration), endpoint=False)

# --- Generate waves ---
sine = np.sin(2 * np.pi * freq * t)

# Square wave via Fourier series (odd harmonics)
square = np.sign(sine)

# Sawtooth wave
sawtooth = 2 * (t * freq - np.floor(t * freq + 0.5))

waves = [("Sine", sine, "#4C9BE8"),
         ("Square", square, "#E8834C"),
         ("Sawtooth", sawtooth, "#4CE87A")]

# --- FFT ---
freqs = np.fft.rfftfreq(len(t), d=1/fs)

fig = plt.figure(figsize=(14, 8))
fig.suptitle("Fourier Transform Demo", fontsize=16, fontweight="bold")
gs = GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.35)

for i, (name, wave, color) in enumerate(waves):
    spectrum = np.abs(np.fft.rfft(wave)) / len(t) * 2  # normalize amplitude

    # Time domain
    ax_t = fig.add_subplot(gs[i, 0])
    ax_t.plot(t[:200], wave[:200], color=color, linewidth=1.5)
    ax_t.set_title(f"{name} — Time Domain")
    ax_t.set_xlabel("Time (s)")
    ax_t.set_ylabel("Amplitude")
    ax_t.set_ylim(-1.5, 1.5)
    ax_t.grid(True, alpha=0.3)

    # Frequency domain
    ax_f = fig.add_subplot(gs[i, 1])
    ax_f.stem(freqs, spectrum, linefmt=color, markerfmt=f"o", basefmt="grey")
    ax_f.set_title(f"{name} — Frequency Domain (FFT)")
    ax_f.set_xlabel("Frequency (Hz)")
    ax_f.set_ylabel("|Amplitude|")
    ax_f.set_xlim(0, freq * 15)
    ax_f.grid(True, alpha=0.3)

plt.savefig("fourier_demo.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved fourier_demo.png")
