"""Optional runtime components for fresh WarpCraft navigation runs."""
from importlib import import_module


def require_warpcraft():
    try:
        import_module("warpcraft")
        import_module("warpcraft.env.new_memory_maze")
    except (ImportError, OSError):
        raise SystemExit(
            "Run uv sync --locked --extra warpcraft at the repository root to generate new 3D data. "
            "To draw the bundled results, run python study/paper/make_3d.py from the archive root."
        ) from None


def visual_adapter():
    from . import adapter
    return adapter
