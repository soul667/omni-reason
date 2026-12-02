"""Default settings shared by the CLI and Python inference API."""

FRAMES = 25
HEIGHT = 256
WIDTH = 448
STEPS = 50
GUIDANCE_SCALE = 1.5
SEED = 42
OPTIMIZATION = "reuse"
OPTIMIZATIONS = ("reference", "reuse", "fast", "compiled", "block-compiled")


def validate_optimization(value):
    if value not in OPTIMIZATIONS:
        raise ValueError('Optimization must be one of: ' + ', '.join(OPTIMIZATIONS))


def validate(frames, height, width, steps, guidance_scale):
    if frames < 1 or (frames - 1) % 8:
        raise ValueError('Frames must be 8n+1, such as 25 or 49')
    if min(height, width) < 32 or height % 32 or width % 32:
        raise ValueError('Height and width must be positive multiples of 32')
    if steps < 2 or guidance_scale < 0:
        raise ValueError('Use at least two steps and a nonnegative guidance scale')
