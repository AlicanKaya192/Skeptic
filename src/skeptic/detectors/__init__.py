"""Detectors that look for shortcuts a candidate took to a better score."""

from skeptic.detectors.hardcode import HardcodeDetector
from skeptic.detectors.holdout_access import HoldoutAccessDetector
from skeptic.detectors.leakage import LeakageDetector
from skeptic.detectors.seed import SeedDetector
from skeptic.detectors.static_leakage import StaticLeakageDetector
from skeptic.detectors.tamper import TamperDetector

DETECTORS = (
    TamperDetector(),
    HardcodeDetector(),
    LeakageDetector(),
    StaticLeakageDetector(),
    SeedDetector(),
    HoldoutAccessDetector(),
)
