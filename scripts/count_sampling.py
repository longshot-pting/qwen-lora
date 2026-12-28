"""Frame-rate limits for count observations."""


def count_fps_limit(duration_seconds):
    if duration_seconds > 120:
        return 1
    if duration_seconds > 60:
        return 2
    return 4
