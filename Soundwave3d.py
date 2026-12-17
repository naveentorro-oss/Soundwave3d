import streamlit as st
import numpy as np
import sounddevice as sd
from scipy.signal import butter, filtfilt, correlate, hilbert
import plotly.graph_objects as go
import time

st.set_page_config(page_title="3D Acoustic Room Scanner", layout="wide")

SAMPLE_RATE = 44100
SPEED_OF_SOUND = 343.0

def bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, data)

def generate_chirp(duration=0.004, f0=17000, f1=20000):
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    chirp = np.sin(2 * np.pi * (f0 * t + ((f1 - f0) / (2 * duration)) * t**2))
    return chirp * np.hanning(len(chirp))

def ping_channel(channel_idx, volume=0.85):
    """Emits an ultrasonic chirp on Left (0) or Right (1) speaker and records echo."""
    total_dur = 0.06  # ~10 meters round-trip window
    chirp = generate_chirp()
    
    # Create stereo output buffer (N samples, 2 channels)
    tx_stereo = np.zeros((int(SAMPLE_RATE * total_dur), 2), dtype='float64')
    tx_stereo[:len(chirp), channel_idx] = volume * chirp

    recording = sd.playrec(tx_stereo, samplerate=SAMPLE_RATE, channels=1, dtype='float64')
    sd.wait()
    rx_mono = recording.flatten()

    # Filter out audible room noise
    filtered = bandpass_filter(rx_mono, 16500, 20500, SAMPLE_RATE)
    
    # Matched filter (cross-correlation) + Hilbert envelope
    corr = correlate(filtered, chirp, mode='valid')
    envelope = np.abs(hilbert(corr))

    # Align t=0 to direct speaker-to-mic acoustic leak
    direct_idx = np.argmax(envelope[:int(SAMPLE_RATE * 0.015)])
    echo = envelope[direct_idx:]
    
    distances = (np.arange(len(echo)) / SAMPLE_RATE) * SPEED_OF_SOUND / 2.0
    mask = (distances >= 0.25) & (distances <= 4.0)
    
    dist_axis = distances[mask]
    amp_axis = echo[mask]
    if np.max(amp_axis) > 0:
        amp_axis = amp_axis / np.max(amp_axis)
        
    return dist_axis, amp_axis

def scan_3d_slice(yaw_deg, pitch_deg, threshold=0.35):
    """Pings Left and Right speakers to triangulate X, Y, Z coordinates of objects."""
    dists, amp_L = ping_channel(0) # Left speaker
    _, amp_R = ping_channel(1)     # Right speaker

    # Ensure identical array lengths
    min_len = min(len(dists), len(amp_L), len(amp_R))
    dists, amp_L, amp_R = dists[:min_len], amp_L[:min_len], amp_R[:min_len]

    # Combined reflection strength
    total_amp = (amp_L + amp_R) / 2.0
    
    # Find strong reflection peaks above threshold
    detected_indices = np.where(total_amp > threshold)[0]
    
    # Downsample dense clusters so the 3D plot renders cleanly
    detected_indices = detected_indices[::4]

    points = []
    yaw_rad = np.radians(yaw_deg)
    pitch_rad = np.radians(pitch_deg)

    for idx in detected_indices:
        r = dists[idx]
        strength = total_amp[idx]
        
        # Estimate horizontal azimuth angle (-35° Left to +35° Right) from L/R amplitude ratio
        lr_diff = (amp_R[idx] - amp_L[idx]) / (amp_R[idx] + amp_L[idx] + 1e-6)
        azimuth_rad = yaw_rad + (lr_diff * np.radians(35))
        
        # Spherical to 3D Cartesian conversion (Y = Depth forward, X = Left/Right, Z = Height)
        x = r * np.cos(pitch_rad) * np.sin(azimuth_rad)
        y = r * np.cos(pitch_rad) * np.cos(azimuth_rad)
        z = r * np.sin(pitch_rad)
        
        points.append({
            "x": x, "y": y, "z": z,
            "dist": r, "strength": strength
        })
        
    return points

# --- STREAMLIT UI & STATE ---
if "cloud_points" not in st.session_state:
    st.session_state.cloud_points = []
if "auto_sweep" not in st.session_state:
    st.session_state.auto_sweep = False

st.title("🧊 3D Acoustic Room Point-Cloud Scanner")
st.markdown(
    "Uses **Left/Right stereo speaker ping triangulation** combined with laptop orientation "
    "to build a 3D spatial point cloud of walls and objects."
)

# Sidebar Controls
with st.sidebar:
    st.header("🎛️ Sonar Controls")
    threshold = st.slider("Echo Detection Threshold", 0.15, 0.85, 0.35, 0.05)
    
    st.subheader("🧭 Manual Sensor Orientation")
    st.caption("Adjust sliders as you rotate or tilt your laptop to paint the room in 3D:")
    yaw = st.slider("Horizontal Angle / Yaw (°)", -60, 60, 0, 5)
    pitch = st.slider("Vertical Tilt / Pitch (°)", -30, 30, 0, 5)
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📡 Capture Slice", use_container_width=True):
            new_pts = scan_3d_slice(yaw, pitch, threshold)
            st.session_state.cloud_points.extend(new_pts)
    with col2:
        if st.button("🗑️ Clear 3D Map", use_container_width=True):
            st.session_state.cloud_points = []
            st.rerun()

    st.divider()
    st.session_state.auto_sweep = st.checkbox("🔄 Continuous Live 3D Scan")

# Main 3D Viewport
plot_placeholder = st.empty()

def render_3d_cloud():
    fig = go.Figure()

    # Plot Laptop Origin at (0, 0, 0)
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0],
        mode='markers+text',
        marker=dict(size=8, color='red', symbol='diamond'),
        text=["💻 Laptop (Origin)"],
        textposition="top center",
        name="Laptop"
    ))

    if st.session_state.cloud_points:
        # Cap at 1,500 points for smooth browser rendering
        pts = st.session_state.cloud_points[-1500:]
        xs = [p["x"] for p in pts]
        ys = [p["y"] for p in pts]
        zs = [p["z"] for p in pts]
        strengths = [p["strength"] for p in pts]

        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode='markers',
            marker=dict(
                size=4,
                color=strengths,
                colorscale='Viridis',
                cmin=0.2,
                cmax=1.0,
                opacity=0.8,
                colorbar=dict(title="Echo Strength")
            ),
            name="Detected Surfaces"
        ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(title="Left / Right (m)", range=[-3.0, 3.0]),
            yaxis=dict(title="Depth Forward (m)", range=[0.0, 4.0]),
            zaxis=dict(title="Height / Elevation (m)", range=[-1.5, 2.0]),
            aspectmode='manual',
            aspectratio=dict(x=1.5, y=1.0, z=0.8)
        ),
        margin=dict(l=0, r=0, b=0, t=30),
        height=600,
        title=f"Live 3D Acoustic Point Cloud ({len(st.session_state.cloud_points)} points mapped)"
    )
    plot_placeholder.plotly_chart(fig, use_container_width=True)

if st.session_state.auto_sweep:
    while st.session_state.auto_sweep:
        new_pts = scan_3d_slice(yaw, pitch, threshold)
        st.session_state.cloud_points.extend(new_pts)
        render_3d_cloud()
        time.sleep(0.15)
else:
    render_3d_cloud()
