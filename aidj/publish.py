from __future__ import annotations


def publish_order(sp, name: str, track_ids: list[str]) -> str:
    """Create a playlist with tracks in the planner's order.
    `sp` is an authenticated spotipy.Spotify client."""
    user = sp.current_user()["id"]
    pl = sp.user_playlist_create(user, name, public=False,
                                 description="Mixed by aidj")
    sp.playlist_add_items(pl["id"], track_ids)
    return pl["id"]


def make_client():
    import spotipy
    from spotipy.oauth2 import SpotifyOAuth
    return spotipy.Spotify(auth_manager=SpotifyOAuth(
        scope="playlist-modify-private",
        cache_path=".spotipy-token-cache"))
