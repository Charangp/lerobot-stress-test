"""The test series: one baseline plus each perturbation at a mild and a hard strength.

Strengths are meant to be realistic for a mobile robot's camera and compute, not to break the policy
on purpose. PushT images are 96x96 pixels; the workspace is 512x512 simulator units.
"""
SETTINGS: dict[str, list[str]] = {
    "baseline": [],
    "dark_0.6": ["brightness=0.6"],
    "bright_1.4": ["brightness=1.4"],
    "low_contrast_0.5": ["contrast=0.5"],
    "noise_0.05": ["noise=0.05"],
    "noise_0.15": ["noise=0.15"],
    "camera_shift_3px": ["shift=3"],
    "camera_shift_8px": ["shift=8"],
    "occlusion_15pct": ["occlusion=0.15"],
    "occlusion_30pct": ["occlusion=0.3"],
    "state_noise_5": ["state_noise=5"],
    "state_noise_20": ["state_noise=20"],
    "latency_1": ["latency=1"],
    "latency_3": ["latency=3"],
    "action_noise_5": ["action_noise=5"],
    "action_noise_20": ["action_noise=20"],
}

GROUPS: dict[str, list[str]] = {
    "Baseline": ["baseline"],
    "Lighting": ["dark_0.6", "bright_1.4", "low_contrast_0.5"],
    "Camera noise": ["noise_0.05", "noise_0.15"],
    "Camera moved": ["camera_shift_3px", "camera_shift_8px"],
    "Occlusion": ["occlusion_15pct", "occlusion_30pct"],
    "Position sensor noise": ["state_noise_5", "state_noise_20"],
    "Compute latency": ["latency_1", "latency_3"],
    "Motor noise": ["action_noise_5", "action_noise_20"],
}
