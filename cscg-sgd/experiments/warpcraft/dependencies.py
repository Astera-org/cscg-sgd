"""Optional runtime components for fresh WarpCraft navigation runs."""
from importlib import import_module
import os


def require_warpcraft():
    try:
        import_module("warpcraft")
        import_module("warpcraft_eval.env_adapter")
    except (ImportError, OSError) as error:
        raise SystemExit(
            "Install WarpCraft and the compatible warpcraft_eval runtime and level bank to generate new 3D data. "
            "To draw the bundled results, run python study/paper/make_3d.py from the archive root."
        ) from None


def visual_adapter():
    """Load the benchmark-specific visual encoder and planner, when supplied separately."""
    name = os.environ.get("WARPCRAFT_VISUAL_ADAPTER")
    if name:
        try:
            module = import_module(name)
        except (ImportError, OSError) as error:
            raise SystemExit(f"Could not load WARPCRAFT_VISUAL_ADAPTER: {error}") from None
        if all(callable(getattr(module, f, None)) for f in ("perceive", "build_planner")):
            return module
    raise SystemExit(
        "Full 3D refits also need the study-compatible pixel k-means encoder and navigation planner. "
        "Set WARPCRAFT_VISUAL_ADAPTER to an installed module that implements perceive and build_planner. "
        "See README.md for the interfaces. The archived 3D results can be plotted directly."
    )
