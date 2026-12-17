# Soundwave3d

The scanner captures audio in the browser, so microphone permission is required and
the app must be opened over HTTPS (as it is on Streamlit Community Cloud). Use a
browser and audio device that support 44.1 kHz recording and 17–20 kHz playback.
The first capture button click requests microphone access; continuous scanning
starts after permission is granted. The Streamlit server itself does not need
PortAudio or attached audio hardware.
