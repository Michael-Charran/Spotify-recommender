# app.py
import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import spotipy
from spotipy.oauth2 import SpotifyOAuth
import streamlit as st
from typing import List
import time
from sklearn.preprocessing import MinMaxScaler

load_dotenv()
CLIENT_ID = os.getenv("SPOTIPY_CLIENT_ID")
CLIENT_SECRET = os.getenv("SPOTIPY_CLIENT_SECRET")
REDIRECT_URI = os.getenv("SPOTIPY_REDIRECT_URI")
SEED_PLAYLIST = os.getenv("SEED_PLAYLIST")  # e.g. a public playlist id

assert CLIENT_ID and CLIENT_SECRET, "Set SPOTIPY_CLIENT_ID and SPOTIPY_CLIENT_SECRET in .env"


sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
    client_id=CLIENT_ID,
    client_secret=CLIENT_SECRET,
    redirect_uri=REDIRECT_URI,
    scope="playlist-read-private"
))

FEATURE_COLS = [
    "danceability", "energy", "key", "loudness", "mode",
    "speechiness", "acousticness", "instrumentalness", "liveness",
    "valence", "tempo"
]

FEATURE_COLS = [
    "danceability", "energy", "key", "loudness", "mode", 
    "speechiness", "acousticness", "instrumentalness", 
    "liveness", "valence", "tempo"
]

def fetch_playlist_tracks(playlist_id, limit=100):
    tracks_data = []
    results = sp.playlist_items(playlist_id, limit=limit)
    tracks = results.get("items", [])
    
    for item in tracks:
        track = item.get("track")
        if not track:  # skip if no track info
            continue
        tid = track.get("id")
        if not tid:
            continue
        features = sp.audio_features(tid)
        if not features or features[0] is None:
            continue
        track_features = features[0]
        track_info = {
            "id": tid,
            "name": track.get("name"),
            "artist": ", ".join([a['name'] for a in track.get("artists", [])])
        }
        # Add only available feature columns
        for col in FEATURE_COLS:
            track_info[col] = track_features.get(col)
        tracks_data.append(track_info)
    
    df = pd.DataFrame(tracks_data)
    return df

# Normalize features
def normalize_features(df):
    df_norm = df.copy()
    for col in FEATURE_COLS:
        if col in df_norm.columns:
            min_val = df_norm[col].min()
            max_val = df_norm[col].max()
            if max_val != min_val:
                df_norm[col] = (df_norm[col] - min_val) / (max_val - min_val)
            else:
                df_norm[col] = 0.0  # all same value
    return df_norm

# Example usage
playlist_id = "37i9dQZF1DXcBWIGoYBM5M"  # replace with any public playlist
df = fetch_playlist_tracks(playlist_id)

if df.empty:
    st.warning("No tracks with audio features found in this playlist.")
else:
    df_norm = normalize_features(df)
    existing_cols = [col for col in FEATURE_COLS if col in df_norm.columns]
    feature_matrix = df_norm[existing_cols].values
    st.write(df_norm)
    st.write("Feature matrix shape:", feature_matrix.shape)

def find_similar(track_features: np.ndarray, feature_matrix: np.ndarray, top_k=6):
    sims = cosine_similarity([track_features], feature_matrix)[0]
    idx = np.argsort(sims)[::-1][:top_k]
    return idx, sims[idx]

def search_and_get_features(query: str):
    # search track on spotify (best match)
    res = sp.search(q=query, type="track", limit=1)
    items = res.get("tracks", {}).get("items", [])
    if not items:
        return None
    t = items[0]
    tid = t["id"]
    features = sp.audio_features(tid)[0]
    if not features:
        return None
    return {
        "id": tid,
        "name": t["name"],
        "artist": ", ".join([a["name"] for a in t["artists"]]),
        "album": t["album"]["name"],
        "cover": t["album"]["images"][0]["url"] if t["album"]["images"] else None,
        "preview_url": t.get("preview_url"),
        **{k: features.get(k) for k in FEATURE_COLS}
    }

# ---- Streamlit UI ----
st.set_page_config(page_title="Spotify Recommender", layout="wide")
st.title("🎵 Spotify Song Recommender")

with st.sidebar:
    st.markdown("### Dataset")
    playlist_id = st.text_input("Seed Playlist ID", value=SEED_PLAYLIST or "")
    if st.button("Load playlist"):
        st.experimental_rerun()

if not playlist_id:
    st.info("Paste a public playlist ID in the left panel (or set SEED_PLAYLIST in .env).")
    st.stop()

with st.spinner("Fetching playlist tracks..."):
    df = fetch_playlist_tracks(playlist_id, limit=100)

if df.empty:
    st.error("No tracks found in playlist. Try a different playlist ID.")
    st.stop()

st.success(f"Loaded {len(df)} tracks from seed playlist")

# Precompute normalized features & matrix
df_norm = normalize_features(df)
feature_matrix = df_norm[FEATURE_COLS].values

# User input
col1, col2 = st.columns([3,1])
with col1:
    query = st.text_input("Type a song name (artist optional) to get recommendations:", "")
with col2:
    if st.button("Recommend"):
        if not query:
            st.warning("Type a song name first.")
        else:
            with st.spinner("Searching Spotify..."):
                q_track = search_and_get_features(query)
            if q_track is None:
                st.error("No matching track found on Spotify.")
            else:
                # prepare features for similarity (normalize using df min/max)
                qf = []
                for c in FEATURE_COLS:
                    qf.append(q_track.get(c, 0))
                qf = np.array(qf, dtype=float)

                # normalize qf using same min/max as df
                qf_norm = []
                for i, c in enumerate(FEATURE_COLS):
                    col_min = df[c].min()
                    col_max = df[c].max()
                    if col_max - col_min == 0:
                        qf_norm.append(0.0)
                    else:
                        qf_norm.append((qf[i] - col_min) / (col_max - col_min))
                qf_norm = np.array(qf_norm)

                idxs, sims = find_similar(qf_norm, feature_matrix, top_k=6)
                # filter out the exact same track if it exists in playlist
                recs = df.iloc[idxs].copy()
                recs["similarity"] = sims
                # drop the exact same id if present and show next ones
                recs = recs[recs["id"] != q_track["id"]].head(5)

                st.markdown("### Query Track")
                st.markdown(f"**{q_track['name']}** — {q_track['artist']}")
                if q_track.get("cover"):
                    st.image(q_track["cover"], width=200)
                if q_track.get("preview_url"):
                    st.audio(q_track["preview_url"])

                st.markdown("### Recommendations")
                for i, row in recs.iterrows():
                    st.markdown(f"**{row['name']}** — {row['artist']}  — similarity: {row['similarity']:.3f}")
                    if row.get("cover"):
                        st.image(row["cover"], width=140)
                    if row.get("preview_url"):
                        st.audio(row["preview_url"])


