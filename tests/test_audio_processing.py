import numpy as np
import pytest

from audio_processing import generate_chirp, recording_to_profile


def test_recording_to_profile_finds_delayed_reflection():
    sample_rate = 44100
    chirp = generate_chirp(sample_rate)
    recording = np.zeros(int(sample_rate * 0.12))
    recording[: len(chirp)] += chirp

    echo_start = int(sample_rate * 0.01)
    recording[echo_start : echo_start + len(chirp)] += 0.5 * chirp
    pcm_recording = np.clip(recording * 32767, -32768, 32767).astype(np.int16)

    distances, amplitudes = recording_to_profile(pcm_recording, sample_rate)

    assert len(distances) == len(amplitudes)
    assert np.max(distances) >= 1.5
    assert np.max(amplitudes) == pytest.approx(1.0)


def test_recording_to_profile_rejects_audio_below_ultrasonic_band():
    with pytest.raises(ValueError, match="above 41 kHz"):
        recording_to_profile(np.zeros(5000), 32000)


def test_recording_to_profile_reports_silent_microphone_input():
    with pytest.raises(ValueError, match="No audio signal was captured"):
        recording_to_profile(np.zeros(6000), 44100)
