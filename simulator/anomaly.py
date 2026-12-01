import math
from enum import Enum


class MachineAnomalyType(str, Enum):
    LONG_FAILURE = "long_failure"
    SHORT_FAILURE = "short_failure"
    MEDIUM_FAILURE = "medium_failure"
    DEGRADED = "degraded"

    @classmethod
    def normalize(cls, value):
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError("Unknown machine anomaly type.")
        normalized = value.strip().lower().replace("-", "_")
        aliases = {
            "long": cls.LONG_FAILURE,
            "long_downtime": cls.LONG_FAILURE,
            "failure": cls.LONG_FAILURE,
            "short": cls.SHORT_FAILURE,
            "short_downtime": cls.SHORT_FAILURE,
            "medium": cls.MEDIUM_FAILURE,
            "medium_downtime": cls.MEDIUM_FAILURE,
            "efficiency_loss": cls.DEGRADED,
            "performance_degraded": cls.DEGRADED,
        }
        if normalized in aliases:
            return aliases[normalized]
        try:
            return cls(normalized)
        except ValueError as exc:
            raise ValueError(
                "anomaly_type must be one of: long_failure, "
                "short_failure, medium_failure, degraded."
            ) from exc


class MachineAnomalyDisposal(str, Enum):
    NO_ACTION = "no_action"
    WAIT = "wait"
    MIGRATE = "migrate"
    REOPTIMIZE = "reoptimize"
    DEGRADED_CONTINUE = "degraded_continue"


DEFAULT_DISPOSAL_BY_ANOMALY = {
    MachineAnomalyType.SHORT_FAILURE: MachineAnomalyDisposal.WAIT,
    MachineAnomalyType.MEDIUM_FAILURE: MachineAnomalyDisposal.MIGRATE,
    MachineAnomalyType.LONG_FAILURE: MachineAnomalyDisposal.REOPTIMIZE,
    MachineAnomalyType.DEGRADED: MachineAnomalyDisposal.DEGRADED_CONTINUE,
}

DISPOSAL_ALIASES = {
    "no_action": MachineAnomalyDisposal.NO_ACTION,
    "none": MachineAnomalyDisposal.NO_ACTION,
    "wait": MachineAnomalyDisposal.WAIT,
    "delay": MachineAnomalyDisposal.WAIT,
    "migrate": MachineAnomalyDisposal.MIGRATE,
    "move": MachineAnomalyDisposal.MIGRATE,
    "reoptimize": MachineAnomalyDisposal.REOPTIMIZE,
    "reschedule": MachineAnomalyDisposal.REOPTIMIZE,
    "degraded_continue": MachineAnomalyDisposal.DEGRADED_CONTINUE,
    "degraded": MachineAnomalyDisposal.DEGRADED_CONTINUE,
}


def normalize_machine_anomaly_disposal(value, anomaly):
    anomaly = MachineAnomalyType.normalize(anomaly)
    if value is None:
        return DEFAULT_DISPOSAL_BY_ANOMALY[anomaly]
    if isinstance(value, MachineAnomalyDisposal):
        return value
    if isinstance(value, bool):
        raise ValueError(
            "disposal_method must be one of: no_action, wait, migrate, "
            "reoptimize, degraded_continue."
        )
    normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if normalized not in DISPOSAL_ALIASES:
        raise ValueError(
            "disposal_method must be one of: no_action, wait, migrate, "
            "reoptimize, degraded_continue."
        )
    return DISPOSAL_ALIASES[normalized]


DEGRADED_PROCESSING_FACTOR = 1.5

MACHINE_ANOMALY_DURATION_RANGES = {
    MachineAnomalyType.SHORT_FAILURE: (5, 15),
    MachineAnomalyType.MEDIUM_FAILURE: (15, 25),
    MachineAnomalyType.LONG_FAILURE: (25, 35),
    MachineAnomalyType.DEGRADED: (10, 20),
}
MACHINE_ANOMALY_DEFAULT_DURATIONS = {
    MachineAnomalyType.SHORT_FAILURE: 10,
    MachineAnomalyType.MEDIUM_FAILURE: 20,
    MachineAnomalyType.LONG_FAILURE: 30,
    MachineAnomalyType.DEGRADED: 15,
}


def validate_machine_anomaly_duration(anomaly, duration):
    """Return an integer duration that is valid for the anomaly type."""
    try:
        numeric_duration = float(duration)
    except (TypeError, ValueError) as exc:
        raise ValueError("duration must be an integer.") from exc
    if (
        not math.isfinite(numeric_duration)
        or not numeric_duration.is_integer()
    ):
        raise ValueError("duration must be an integer.")

    normalized_duration = int(numeric_duration)
    minimum, maximum = MACHINE_ANOMALY_DURATION_RANGES[anomaly]
    if not minimum <= normalized_duration <= maximum:
        raise ValueError(
            f"duration for {anomaly.value} must be between "
            f"{minimum} and {maximum}."
        )
    return normalized_duration
