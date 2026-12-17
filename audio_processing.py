import numpy as np
from scipy.signal import butter, correlate, filtfilt, hilbert


SPEED_OF_SOUND = 343.0


def bandpass_filter(data, lowcut, highcut, sample_rate, order=5):
    nyquist = 0.5 * sample_rate
    coefficients, denominator = butter(
        order,
        [lowcut / nyquist, highcut / nyquist],
        btype="band",
    )
    return filtfilt(coefficients, denominator, data)


def generate_chirp(sample_rate, duration=0.004, start_frequency=17000, end_frequency=20000):
    sample_count = int(sample_rate * duration)
    times = np.arange(sample_count) / sample_rate
    chirp = np.sin(
        2
        * np.pi
        * (
            start_frequency * times
            + ((end_frequency - start_frequency) / (2 * duration)) * times**2
        )
    )
    return chirp * np.hanning(sample_count)


def recording_to_profile(recording, sample_rate):
    if sample_rate <= 2 * 20500:
        raise ValueError("Your browser audio device must support a sample rate above 41 kHz.")

    rx_mono = np.asarray(recording, dtype=np.float64) / 32768.0
    chirp = generate_chirp(sample_rate)
    if rx_mono.size < len(chirp) + 16:
        raise ValueError("The browser returned an incomplete audio recording. Try capturing again.")

    filtered = bandpass_filter(rx_mono, 16500, 20500, sample_rate)

    correlation = correlate(filtered, chirp, mode="valid")
    envelope = np.abs(hilbert(correlation))
    if np.max(envelope, initial=0) < 1e-8:
        raise ValueError("No audio signal was captured. Check microphone permission and speaker volume.")

    search_end = min(len(envelope), int(sample_rate * 0.075))
    direct_idx = np.argmax(envelope[:search_end])
    echo = envelope[direct_idx:]

    distances = (np.arange(len(echo)) / sample_rate) * SPEED_OF_SOUND / 2.0
    mask = (distances >= 0.25) & (distances <= 4.0)
    distance_axis = distances[mask]
    amplitude_axis = echo[mask]

    maximum = np.max(amplitude_axis, initial=0)
    if maximum > 0:
        amplitude_axis = amplitude_axis / maximum

    return distance_axis, amplitude_axis
