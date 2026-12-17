"""Optional runtime components for fresh WarpCraft navigation runs."""

from importlib import import_module


def require_warpcraft():
    try:
        import_module("warpcraft")
        import_module("warpcraft.env.new_memory_maze")
    except (ImportError, OSError):
        raise SystemExit(
            "From the repository root, run uv sync --locked --extra warpcraft --extra cuda for GPU runs. "
            "To draw the bundled results, run python study/paper/make_3d.py from the same directory."
        ) from None


def visual_adapter():
    from . import adapter

    return adapter
