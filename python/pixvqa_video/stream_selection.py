"""Select a playback video track consistently with the native decoder."""

VIDEO_ENTRIES = "stream_disposition=default,attached_pic,timed_thumbnails,still_image"
_NON_PLAYBACK = ("attached_pic", "timed_thumbnails", "still_image")


def select_video_track(streams: list[dict]) -> dict | None:
    """Return the first default playback track, or the first playback track."""
    first = None
    for stream in streams:
        disposition = stream.get("disposition") or {}
        if any(disposition.get(flag) for flag in _NON_PLAYBACK):
            continue
        if first is None:
            first = stream
        if disposition.get("default"):
            return stream
    return first
