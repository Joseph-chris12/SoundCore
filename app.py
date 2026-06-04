import json
import math
import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SoundMatch — Music Recommender",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Load Songs ───────────────────────────────────────────────────────────────
@st.cache_data
def load_songs():
    data_path = Path(__file__).parent / "songs_data.json"
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)

SONGS = load_songs()

# Feature names and their display labels
FEATURE_NAMES = [
    "danceability", "valence", "energy", "loudness",
    "speechiness", "instrumentalness", "liveness", "acousticness", "tempo"
]
FEATURE_LABELS = {
    "danceability": "💃 Danceability",
    "valence":       "😊 Happiness (Valence)",
    "energy":        "⚡ Energy",
    "loudness":      "🔊 Loudness",
    "speechiness":   "🎤 Speechiness",
    "instrumentalness": "🎸 Instrumentalness",
    "liveness":      "🎵 Liveness",
    "acousticness":  "🪕 Acousticness",
    "tempo":         "🥁 Tempo",
}
FEATURE_EMOJIS = ["💃", "😊", "⚡", "🔊", "🎤", "🎸", "🎵", "🪕", "🥁"]

# ─── Algorithm Implementations ───────────────────────────────────────────────
def cosine_similarity(a, b):
    """Cosine similarity between two feature vectors (0-1 scale - higher = more similar)."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x ** 2 for x in a))
    mag_b = math.sqrt(sum(y ** 2 for y in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def euclidean_similarity(a, b):
    """Convert Euclidean distance to a 0-1 similarity score.
    Max possible distance in 9-dim [0,1]^9 space is sqrt(9) = 3.
    similarity = 1 - dist / max_dist
    """
    dist = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    max_dist = math.sqrt(len(a))   # sqrt(9) approx 3.0
    return 1.0 - (dist / max_dist)


def pearson_similarity(a, b):
    """Pearson correlation coefficient mapped from [-1, 1] to [0, 1]."""
    n = len(a)
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    num = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    den_a = math.sqrt(sum((x - mean_a) ** 2 for x in a))
    den_b = math.sqrt(sum((y - mean_b) ** 2 for y in b))
    if den_a == 0 or den_b == 0:
        return 0.5  # neutral when no variance
    r = num / (den_a * den_b)
    return (r + 1.0) / 2.0  # map to [0, 1]


ALGORITHMS = {
    "Cosine Similarity": cosine_similarity,
    "Euclidean Distance": euclidean_similarity,
    "Pearson Correlation": pearson_similarity,
}

ALGORITHM_DESCRIPTIONS = {
    "Cosine Similarity": (
        "Measures the **angle** between two feature vectors — ignores magnitude, "
        "focuses on *direction*. Great for finding songs with the same *vibe ratio* "
        "regardless of overall intensity."
    ),
    "Euclidean Distance": (
        "Measures the straight-line **distance** in 9-dimensional audio space. "
        "Finds songs that are close on every feature simultaneously. "
        "Sensitive to absolute differences in all attributes."
    ),
    "Pearson Correlation": (
        "Measures the linear **correlation** between feature profiles. "
        "Robust to different feature scales — focuses on whether the *pattern* "
        "of high/low features matches, not the exact values."
    ),
}

ALGORITHM_COLORS = {
    "Cosine Similarity":  "#7c5cfc",
    "Euclidean Distance": "#fc5c7d",
    "Pearson Correlation": "#43e97b",
}

# Mood presets
PRESETS = {
    "Chill":      [0.4, 0.4, 0.2, 0.2, 0.05, 0.3, 0.1, 0.7, 0.3],
    "Hype":       [0.8, 0.7, 0.95, 0.85, 0.1, 0.05, 0.3, 0.05, 0.9],
    "Happy":      [0.7, 0.9, 0.7, 0.6, 0.05, 0.1, 0.15, 0.3, 0.65],
    "Melancholic":[0.3, 0.1, 0.25, 0.3, 0.04, 0.15, 0.1, 0.6, 0.3],
    "Acoustic":   [0.5, 0.6, 0.3, 0.2, 0.04, 0.5, 0.15, 0.9, 0.35],
    "Dance":      [0.9, 0.75, 0.8, 0.75, 0.1, 0.05, 0.2, 0.08, 0.85],
    "Focus":      [0.35, 0.3, 0.35, 0.3, 0.03, 0.7, 0.1, 0.5, 0.4],
    "Romantic":   [0.45, 0.65, 0.3, 0.25, 0.03, 0.2, 0.12, 0.55, 0.35],
}

PRESET_EMOJIS = {
    "Chill": "🌙", "Hype": "⚡", "Happy": "☀️", "Melancholic": "🌧️",
    "Acoustic": "🎸", "Dance": "💃", "Focus": "🎯", "Romantic": "💖"
}


# ─── Helpers ─────────────────────────────────────────────────────────────────
def get_recommendations(seed_features, algo_name, exclude_id, n, year_range, min_pop):
    fn = ALGORITHMS[algo_name]
    scored = []
    for song in SONGS:
        if song["id"] == exclude_id:
            continue
        if not (year_range[0] <= song["year"] <= year_range[1]):
            continue
        if song["pop"] < min_pop:
            continue
        score = fn(seed_features, song["f"])
        scored.append({**song, "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:n]


def hex_to_rgba(hex_color, alpha=0.2):
    """Convert a #rrggbb hex string to an rgba() string for Plotly."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def feature_radar_chart(features, title, color):
    categories = [FEATURE_EMOJIS[i] + " " + FEATURE_NAMES[i].capitalize() for i in range(len(FEATURE_NAMES))]
    vals = list(features) + [features[0]]
    cats = categories + [categories[0]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals,
        theta=cats,
        fill="toself",
        name=title,
        line_color=color,
        fillcolor=hex_to_rgba(color, 0.2),
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], tickfont=dict(size=9, color="#5a5a7a")),
            bgcolor="rgba(0,0,0,0)",
        ),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=40, t=48, b=30),
        height=300,
        title=dict(text=title, font=dict(size=13, color="#f0eeff"), x=0.5),
        font=dict(color="#7070a0"),
    )
    return fig


def score_bar_chart(recs, color):
    names = [f"{r['name'][:25]}…" if len(r['name']) > 27 else r['name'] for r in recs]
    scores = [r['score'] * 100 for r in recs]
    fig = go.Figure(go.Bar(
        x=scores,
        y=names,
        orientation="h",
        marker=dict(
            color=scores,
            colorscale=[[0, "#1a1a25"], [1, color]],
            line=dict(width=0),
        ),
        text=[f"{s:.1f}%" for s in scores],
        textposition="outside",
        textfont=dict(size=10, color="#f0eeff"),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[0, 115], showgrid=False, showticklabels=False),
        yaxis=dict(autorange="reversed", tickfont=dict(size=10, color="#f0eeff")),
        margin=dict(l=10, r=60, t=10, b=10),
        height=max(300, len(recs) * 34),
        font=dict(color="#7070a0"),
    )
    return fig


def comparison_chart(results_by_algo, top_n=10):
    """Compare top song picks across all algorithms."""
    song_scores = {}
    for algo, recs in results_by_algo.items():
        for r in recs[:top_n]:
            key = f"{r['name'][:22]} — {r['artist'][:18]}"
            if key not in song_scores:
                song_scores[key] = {}
            song_scores[key][algo] = r["score"] * 100

    all_songs = sorted(song_scores.keys())
    traces = []
    for algo, color in ALGORITHM_COLORS.items():
        if algo in results_by_algo:
            traces.append(go.Bar(
                name=algo,
                x=all_songs,
                y=[song_scores[s].get(algo, 0) for s in all_songs],
                marker_color=color,
            ))
    fig = go.Figure(data=traces)
    fig.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(tickfont=dict(size=8, color="#7070a0"), tickangle=-40),
        yaxis=dict(tickfont=dict(size=10, color="#7070a0"), title="Match %", gridcolor="#ffffff10"),
        legend=dict(font=dict(color="#f0eeff")),
        margin=dict(l=10, r=10, t=20, b=130),
        height=400,
        font=dict(color="#7070a0"),
    )
    return fig


# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: #f0eeff;
}
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0a0a0f 0%, #0e0d1a 50%, #0a0a0f 100%);
}
[data-testid="stSidebar"] {
    background: #111118 !important;
    border-right: 1px solid #ffffff12;
}
[data-testid="stHeader"] { background: transparent; }

.soundmatch-title {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2.8rem;
    background: linear-gradient(135deg, #7c5cfc 0%, #fc5c7d 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -1px;
    line-height: 1;
    margin-bottom: 4px;
}
.soundmatch-tag {
    font-size: 1rem;
    color: #7070a0;
    font-weight: 300;
    letter-spacing: 0.5px;
    margin-bottom: 18px;
}
.rec-card {
    background: #13131e;
    border: 1.5px solid #ffffff12;
    border-radius: 14px;
    padding: 13px 16px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 13px;
}
.rec-rank {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 1rem;
    color: #3a3a5a;
    width: 26px;
    flex-shrink: 0;
    text-align: center;
}
.rec-art {
    width: 44px; height: 44px;
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem;
    flex-shrink: 0;
}
.rec-info { flex: 1; min-width: 0; }
.rec-name {
    font-weight: 500;
    font-size: 0.92rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    color: #f0eeff;
}
.rec-artist {
    font-size: 0.8rem;
    color: #7070a0;
    margin-top: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.rec-year { font-size: 0.72rem; color: #4a4a6a; margin-top: 2px; }
.rec-score {
    font-size: 0.85rem;
    font-weight: 600;
    color: #43e97b;
    flex-shrink: 0;
}
.section-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #7070a0;
    font-weight: 600;
    margin-bottom: 10px;
}
a.spotify-btn {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: #1DB954;
    border-radius: 99px;
    padding: 4px 10px;
    font-size: 0.75rem;
    font-weight: 600;
    color: #000 !important;
    text-decoration: none !important;
    white-space: nowrap;
}
.metric-card {
    background: #13131e;
    border: 1.5px solid #ffffff12;
    border-radius: 12px;
    padding: 14px;
    text-align: center;
}
.glow-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #7c5cfc55, #fc5c7d55, transparent);
    margin: 22px 0;
}
div.stButton > button {
    background: linear-gradient(135deg, #7c5cfc22, #fc5c7d22);
    border: 1.5px solid #7c5cfc55;
    color: #f0eeff;
    border-radius: 10px;
    font-family: 'DM Sans', sans-serif;
    transition: all 0.2s;
}
div.stButton > button:hover {
    background: linear-gradient(135deg, #7c5cfc44, #fc5c7d44);
    border-color: #7c5cfc;
}
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
col_logo, col_stats = st.columns([3, 1])
with col_logo:
    st.markdown('<div class="soundmatch-title">🎧 SoundMatch</div>', unsafe_allow_html=True)
    st.markdown('<div class="soundmatch-tag">Discover music that matches your vibe — powered by audio DNA</div>', unsafe_allow_html=True)
with col_stats:
    st.markdown(f"""
    <div class="metric-card">
        <div style="font-family:'Syne',sans-serif;font-size:1.7rem;font-weight:800;background:linear-gradient(135deg,#7c5cfc,#fc5c7d);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;">{len(SONGS):,}</div>
        <div style="font-size:0.78rem;color:#7070a0;margin-top:4px;">Songs Indexed</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

# ─── Sidebar Controls ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    mode = st.radio("**Discovery Mode**", ["🎵 Search by Song", "🎛️ Create by Mood"])

    st.markdown("---")

    st.markdown("### 🧠 Similarity Algorithm")
    algo_name = st.selectbox(
        "Algorithm",
        list(ALGORITHMS.keys()),
        help="Choose how song similarity is calculated",
        label_visibility="collapsed"
    )

    color = ALGORITHM_COLORS[algo_name]
    st.markdown(f"""
    <div style="background:#13131e;border:1.5px solid {color}44;border-radius:10px;padding:12px;margin-top:8px;">
        <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:1px;color:{color};font-weight:600;margin-bottom:6px;">{algo_name}</div>
        <div style="font-size:0.8rem;color:#9090b0;line-height:1.5;">{ALGORITHM_DESCRIPTIONS[algo_name]}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    n_results = st.slider("**Number of Results**", 5, 30, 10)

    st.markdown("### 📅 Year Range")
    years = [s["year"] for s in SONGS]
    year_range = st.slider("Year", min(years), max(years), (min(years), max(years)), label_visibility="collapsed")

    st.markdown("### ⭐ Min Popularity")
    min_pop = st.slider("Pop", 0, 100, 0, label_visibility="collapsed")

    st.markdown("---")
    compare_mode = st.checkbox("🔀 Compare All Algorithms", help="Show results side-by-side for all three algorithms")


# ─── Main Content ────────────────────────────────────────────────────────────
seed_features = None
seed_song = None

if mode == "🎵 Search by Song":
    st.markdown("### 🔍 Find a Seed Song")
    search_query = st.text_input(
        "Type a song name or artist",
        placeholder="e.g. Bohemian Rhapsody, The Beatles, Hotel California…",
        label_visibility="collapsed"
    )

    if search_query.strip():
        q = search_query.lower()
        matches = [
            s for s in SONGS
            if q in s["name"].lower() or q in s["artist"].lower()
        ][:25]

        if matches:
            options = [f"{s['name']} — {s['artist']} ({s['year']})" for s in matches]
            chosen_idx = st.selectbox("Select a song:", range(len(options)), format_func=lambda i: options[i])
            seed_song = matches[chosen_idx]
            seed_features = seed_song["f"]
        else:
            st.warning("No songs found. Try a different search term.")

    if seed_song:
        st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
        col_info, col_radar = st.columns([1.2, 1])
        with col_info:
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#1e1830,#1a1828);border:1.5px solid {color};border-radius:16px;padding:20px;">
                <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:1px;color:{color};font-weight:600;margin-bottom:8px;">🎯 Now Analyzing</div>
                <div style="font-family:'Syne',sans-serif;font-weight:700;font-size:1.3rem;margin-bottom:4px;color:#f0eeff;">{seed_song['name']}</div>
                <div style="color:#9090b0;font-size:0.9rem;">{seed_song['artist']}</div>
                <div style="color:#5a5a7a;font-size:0.78rem;margin-top:4px;">{seed_song['year']} &middot; Popularity: {seed_song['pop']}</div>
                <a class="spotify-btn" href="https://open.spotify.com/track/{seed_song['id']}" target="_blank" style="margin-top:14px;display:inline-flex;">
                    ♫ Open in Spotify
                </a>
            </div>
            <br/>
            <div style="background:#13131e;border:1.5px solid #ffffff12;border-radius:12px;padding:14px;">
                <div class="section-label">Audio Features</div>
            """, unsafe_allow_html=True)
            for i, name in enumerate(FEATURE_NAMES):
                val = seed_song["f"][i]
                pct = int(val * 100)
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
                    <span style="font-size:0.72rem;color:#7070a0;width:110px;flex-shrink:0;">{FEATURE_EMOJIS[i]} {name.capitalize()}</span>
                    <div style="flex:1;height:4px;background:#ffffff10;border-radius:2px;">
                        <div style="width:{pct}%;height:100%;background:linear-gradient(90deg,{color},{color}99);border-radius:2px;"></div>
                    </div>
                    <span style="font-size:0.72rem;color:#7070a0;width:36px;text-align:right;">{val:.2f}</span>
                </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with col_radar:
            st.plotly_chart(
                feature_radar_chart(seed_song["f"], "Audio DNA", color),
                use_container_width=True, config={"displayModeBar": False}
            )

else:
    # Mood mode
    st.markdown("### 🎛️ Dial In Your Mood")

    # Presets row
    preset_cols = st.columns(len(PRESETS))
    selected_preset = None
    for i, (label, vals) in enumerate(PRESETS.items()):
        with preset_cols[i]:
            emoji = PRESET_EMOJIS.get(label, "🎵")
            if st.button(f"{emoji} {label}", key=f"preset_{i}"):
                selected_preset = vals
                st.session_state.mood_features = vals[:]

    if "mood_features" not in st.session_state:
        st.session_state.mood_features = [0.5] * 9

    st.markdown("---")
    new_features = []
    col_s1, col_s2 = st.columns(2)
    for i, (name, label) in enumerate(FEATURE_LABELS.items()):
        col = col_s1 if i < 5 else col_s2
        with col:
            init_val = float(st.session_state.mood_features[i])
            val = st.slider(label, 0.0, 1.0, init_val, 0.01, key=f"mslider_{name}")
            new_features.append(val)

    st.session_state.mood_features = new_features
    seed_features = new_features

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
    col_mr, _ = st.columns([1, 1])
    with col_mr:
        st.plotly_chart(
            feature_radar_chart(seed_features, "Your Mood Profile", color),
            use_container_width=True, config={"displayModeBar": False}
        )


# ─── Recommendations ─────────────────────────────────────────────────────────
if seed_features is not None:
    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
    exclude_id = seed_song["id"] if seed_song else None

    if compare_mode:
        results_by_algo = {}
        for a in ALGORITHMS:
            results_by_algo[a] = get_recommendations(seed_features, a, exclude_id, n_results, year_range, min_pop)

        st.markdown(f"### 🔀 Algorithm Comparison — Top {min(n_results, 10)} Songs")
        st.plotly_chart(comparison_chart(results_by_algo), use_container_width=True, config={"displayModeBar": False})
        st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

        algo_cols = st.columns(len(ALGORITHMS))
        for col, (a_name, recs) in zip(algo_cols, results_by_algo.items()):
            a_color = ALGORITHM_COLORS[a_name]
            with col:
                st.markdown(f"""
                <div style="background:#13131e;border:1.5px solid {a_color}44;border-radius:12px;padding:14px;margin-bottom:12px;">
                    <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:1px;color:{a_color};font-weight:600;">{a_name}</div>
                    <div style="font-size:0.77rem;color:#5a5a7a;margin-top:4px;line-height:1.4;">{ALGORITHM_DESCRIPTIONS[a_name][:90]}…</div>
                </div>
                """, unsafe_allow_html=True)

                grad_options = [
                    ("linear-gradient(135deg,#2e1f5e,#1a1828)", "🎵"),
                    ("linear-gradient(135deg,#3d1a3a,#1a1828)", "🎶"),
                    ("linear-gradient(135deg,#1a3a2e,#1a1828)", "🎸"),
                    ("linear-gradient(135deg,#2a2a1a,#1a1828)", "🎹"),
                    ("linear-gradient(135deg,#1a2a3a,#1a1828)", "🎺"),
                ]
                for rank, rec in enumerate(recs, 1):
                    grad, emoji = grad_options[(rank - 1) % len(grad_options)]
                    score_pct = rec["score"] * 100
                    st.markdown(f"""
                    <div class="rec-card">
                        <div class="rec-rank">{rank}</div>
                        <div class="rec-art" style="background:{grad}">{emoji}</div>
                        <div class="rec-info">
                            <div class="rec-name" title="{rec['name']}">{rec['name'][:24]}{'…' if len(rec['name'])>24 else ''}</div>
                            <div class="rec-artist">{rec['artist'][:25]}{'…' if len(rec['artist'])>25 else ''}</div>
                            <div class="rec-year">{rec['year']}</div>
                        </div>
                        <div style="text-align:right;flex-shrink:0;">
                            <div class="rec-score">{score_pct:.1f}%</div>
                            <a class="spotify-btn" href="https://open.spotify.com/track/{rec['id']}" target="_blank">♫</a>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

    else:
        recs = get_recommendations(seed_features, algo_name, exclude_id, n_results, year_range, min_pop)

        hdr_col, badge_col = st.columns([2, 1])
        with hdr_col:
            st.markdown(f"### 🎯 Top {len(recs)} Recommendations")
            st.markdown(f'<div class="section-label">Using <span style="color:{color};">{algo_name}</span></div>', unsafe_allow_html=True)
        with badge_col:
            if recs:
                avg_score = sum(r["score"] for r in recs) / len(recs)
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:800;color:{color};">{avg_score*100:.1f}%</div>
                    <div style="font-size:0.76rem;color:#7070a0;margin-top:4px;">Avg. Match Score</div>
                </div>
                """, unsafe_allow_html=True)

        col_list, col_chart = st.columns([1.2, 1])
        grad_options = [
            ("linear-gradient(135deg,#2e1f5e,#1a1828)", "🎵"),
            ("linear-gradient(135deg,#3d1a3a,#1a1828)", "🎶"),
            ("linear-gradient(135deg,#1a3a2e,#1a1828)", "🎸"),
            ("linear-gradient(135deg,#2a2a1a,#1a1828)", "🎹"),
            ("linear-gradient(135deg,#1a2a3a,#1a1828)", "🎺"),
        ]
        with col_list:
            for rank, rec in enumerate(recs, 1):
                grad, emoji = grad_options[(rank - 1) % len(grad_options)]
                score_pct = rec["score"] * 100
                st.markdown(f"""
                <div class="rec-card">
                    <div class="rec-rank">{rank}</div>
                    <div class="rec-art" style="background:{grad}">{emoji}</div>
                    <div class="rec-info">
                        <div class="rec-name" title="{rec['name']}">{rec['name'][:35]}{'…' if len(rec['name'])>35 else ''}</div>
                        <div class="rec-artist">{rec['artist'][:40]}{'…' if len(rec['artist'])>40 else ''}</div>
                        <div style="margin-top:5px;height:3px;background:#ffffff10;border-radius:2px;">
                            <div style="width:{int(score_pct)}%;height:100%;background:linear-gradient(90deg,{color},{color}99);border-radius:2px;"></div>
                        </div>
                        <div class="rec-year">{rec['year']} &middot; Pop: {rec['pop']}</div>
                    </div>
                    <div style="text-align:right;flex-shrink:0;min-width:70px;">
                        <div class="rec-score">{score_pct:.1f}%</div>
                        <a class="spotify-btn" href="https://open.spotify.com/track/{rec['id']}" target="_blank">♫ Play</a>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        with col_chart:
            st.plotly_chart(
                score_bar_chart(recs, color),
                use_container_width=True, config={"displayModeBar": False}
            )

    # Feature breakdown table
    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
    if st.checkbox("📊 Show Feature Breakdown Table", value=False):
        table_recs = recs if not compare_mode else results_by_algo[algo_name]
        table_data = []
        for r in table_recs:
            row = {
                "Song": r["name"],
                "Artist": r["artist"],
                "Year": r["year"],
                "Pop": r["pop"],
                "Match %": f"{r['score']*100:.1f}%"
            }
            for i, name in enumerate(FEATURE_NAMES):
                row[name.capitalize()] = f"{r['f'][i]:.2f}"
            table_data.append(row)
        df = pd.DataFrame(table_data)
        st.dataframe(df, use_container_width=True, hide_index=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;margin-top:48px;color:#ffffff25;font-size:0.8rem;">
    SoundMatch &mdash; Built with <span style="color:#7c5cfc;">Spotify audio features</span> &amp;
    <span style="color:#fc5c7d;">3 similarity algorithms</span> &middot; 4,662 songs indexed
</div>
""", unsafe_allow_html=True)
