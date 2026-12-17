from pathlib import Path

import streamlit as st
import numpy as np
import streamlit.components.v1 as components
import plotly.graph_objects as go
from audio_processing import recording_to_profile

st.set_page_config(page_title="3D Acoustic Room Scanner", layout="wide")

SAMPLE_RATE = 44100

browser_audio = components.declare_component(
    "browser_audio",
    path=str(Path(__file__).parent / "browser_audio"),
)


def scan_3d_slice(yaw_deg, pitch_deg, threshold, recordings, sample_rate):
    """Triangulate a point-cloud slice from the browser's two microphone recordings."""
    dists, amp_L = recording_to_profile(recordings[0], sample_rate)
    _, amp_R = recording_to_profile(recordings[1], sample_rate)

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
if "last_capture_id" not in st.session_state:
    st.session_state.last_capture_id = None

st.title("🧊 3D Acoustic Room Point-Cloud Scanner")
st.markdown(
    "Uses browser microphone and stereo speaker access to build a 3D spatial point cloud. "
    "Capture and playback run in your browser; the Streamlit server processes the recordings."
)

# Sidebar Controls
with st.sidebar:
    st.header("🎛️ Sonar Controls")
    threshold = st.slider("Echo Detection Threshold", 0.15, 0.85, 0.35, 0.05)

    st.subheader("🧭 Manual Sensor Orientation")
    st.caption("Adjust sliders as you rotate or tilt your laptop to paint the room in 3D:")
    yaw = st.slider("Horizontal Angle / Yaw (°)", -60, 60, 0, 5)
    pitch = st.slider("Vertical Tilt / Pitch (°)", -30, 30, 0, 5)

    st.session_state.auto_sweep = st.checkbox("🔄 Continuous Live 3D Scan")
    st.caption("Avoid headphones and allow microphone access for browser-based capture.")
    capture_result = browser_audio(
        sample_rate=SAMPLE_RATE,
        auto_sweep=st.session_state.auto_sweep,
        key="browser_audio",
    )
    if st.button("🗑️ Clear 3D Map", use_container_width=True):
        st.session_state.cloud_points = []
        st.rerun()

if (
    isinstance(capture_result, dict)
    and capture_result.get("id") != st.session_state.last_capture_id
):
    st.session_state.last_capture_id = capture_result.get("id")
    if capture_result.get("error"):
        st.sidebar.error(capture_result["error"])
    elif capture_result.get("recordings"):
        try:
            new_pts = scan_3d_slice(
                yaw,
                pitch,
                threshold,
                capture_result["recordings"],
                capture_result["sample_rate"],
            )
        except ValueError as error:
            st.sidebar.error(str(error))
        else:
            st.session_state.cloud_points.extend(new_pts)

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

render_3d_cloud()
