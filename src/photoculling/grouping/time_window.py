from typing import List, Optional


def split_into_time_windows(timestamps: List[Optional[float]], gap_seconds: float) -> List[List[int]]:
    """Split image indices into windows separated by time gaps larger than gap_seconds.

    Images without a timestamp are put together in one extra window, so they are
    clustered by visual similarity only.
    """
    with_time = sorted((t, i) for i, t in enumerate(timestamps) if t is not None)
    without_time = [i for i, t in enumerate(timestamps) if t is None]

    windows, current, prev_t = [], [], None
    for t, i in with_time:
        if prev_t is not None and (t - prev_t) > gap_seconds:
            windows.append(current)
            current = []
        current.append(i)
        prev_t = t
    if current:
        windows.append(current)
    if without_time:
        windows.append(without_time)
    return windows


def should_use_time_windows(timestamps: List[Optional[float]], min_fraction: float = 0.5) -> bool:
    """True if enough images carry a capture time for time windows to make sense.

    If (almost) no image has a timestamp, clustering is done over all images together.
    With only a few timestamped images, windows would just cut those few images off from their
    visual twins that have no timestamp, so at least `min_fraction` of the images must have one.
    """
    if not timestamps:
        return False
    with_time = sum(t is not None for t in timestamps)
    return with_time > 0 and with_time / len(timestamps) >= min_fraction
