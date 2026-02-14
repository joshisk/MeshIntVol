import os

try:
    import warp as wp
except Exception:  # pragma: no cover
    wp = None


_WARP_INITIALIZED = False


def has_warp() -> bool:
    return wp is not None


def _configure_warp_cache() -> None:
    if wp is None:
        return
    cache_dir = "/tmp/warp-cache"
    os.makedirs(cache_dir, exist_ok=True)
    wp.config.kernel_cache_dir = cache_dir


def init_warp() -> None:
    global _WARP_INITIALIZED
    if wp is None:
        return
    _configure_warp_cache()
    if not _WARP_INITIALIZED:
        wp.init()
        _WARP_INITIALIZED = True


def has_cuda() -> bool:
    if wp is None:
        return False
    try:
        init_warp()
        _ = wp.get_device("cuda")
        return True
    except Exception:
        return False


def resolve_device(requested: str = "auto") -> str:
    if requested == "auto":
        return "cuda" if has_cuda() else "cpu"
    return requested


def get_warp_device(requested: str = "auto"):
    if wp is None:
        raise RuntimeError("warp-lang is not installed")
    init_warp()
    resolved = resolve_device(requested)
    return wp.get_device(resolved), resolved
