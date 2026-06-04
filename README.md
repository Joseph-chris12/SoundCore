# 🎧 SoundCore — Music Recommender

A Streamlit music recommendation app powered by Spotify audio features and three similarity algorithms.

## Features

- 🎵 **Search by Song** — pick any seed track and find similar songs
- 🎛️ **Create by Mood** — dial in energy, valence, danceability and more
- 🧠 **3 Similarity Algorithms** — switch between them in the sidebar:
  - **Cosine Similarity** — compares the *direction* of audio feature vectors
  - **Euclidean Distance** — straight-line distance in 9D audio space
  - **Pearson Correlation** — matches the *pattern* of high/low features
- 🔀 **Compare All Algorithms** — side-by-side view of all three algorithms at once
- 📊 **Feature Breakdown Table** — inspect all audio dimensions per result
- 🎚️ Filter by year range and minimum popularity
- ♫ Direct Spotify links for every recommendation

## Dataset

4,662 songs indexed with 9 normalized Spotify audio features:
`danceability`, `valence`, `energy`, `loudness`, `speechiness`, `instrumentalness`, `liveness`, `acousticness`, `tempo`

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Cloud

1. Fork this repo
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub and select this repo
4. Set **Main file path** to `app.py`
5. Click **Deploy**
