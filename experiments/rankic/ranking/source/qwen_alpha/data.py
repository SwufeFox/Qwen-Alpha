"""Point-in-time data contracts and controlled synthetic tasks. NumPy only."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ObservationWindow:
    values: np.ndarray             # T,N,D; unobserved cells canonicalized to zero
    observed: np.ndarray           # T,N,D boolean
    event_time: np.ndarray         # T; integer timestamps, same unit as cutoff
    available_time: np.ndarray     # T,N,D; actual knowledge/publication timestamps
    cutoff: int


def asof_window(values, observed, event_time, available_time, cutoff):
    """Mask future events AND records that were published after the decision cutoff.

    Upstream must retain revision histories. This function cannot recover old
    vintages from a file that only contains today's revised values.
    """
    values = np.asarray(values)
    observed = np.asarray(observed, dtype=bool)
    event_time = np.asarray(event_time)
    available_time = np.asarray(available_time)
    if values.ndim != 3 or observed.shape != values.shape:
        raise ValueError("values and observed must have shape T,N,D")
    if event_time.shape != (values.shape[0],) or available_time.shape != values.shape:
        raise ValueError("timestamp shapes must match data")
    valid = (observed & np.isfinite(values)
             & (event_time[:, None, None] <= cutoff)
             & (available_time <= cutoff))
    return ObservationWindow(np.where(valid, values, 0), valid, event_time,
                             available_time, int(cutoff))


def eligible_train_indices(decision_time, label_end, validation_start, gap=0,
                           label_available_time=None):
    """Expanding-window training eligibility with interval and maturity checks.

    gap is measured in the same integer unit as timestamps. This does not group
    formula families or choose an embargo for you. Those must be preregistered.
    If label_available_time is omitted, the caller explicitly assumes labels are
    available at label_end; that assumption needs justification on real data.
    """
    decision_time, label_end = np.asarray(decision_time), np.asarray(label_end)
    if decision_time.shape != label_end.shape or np.any(label_end < decision_time):
        raise ValueError("invalid label intervals")
    available = label_end if label_available_time is None else np.asarray(label_available_time)
    if available.shape != label_end.shape or np.any(available < label_end):
        raise ValueError("label availability must follow its interval end")
    return np.flatnonzero((decision_time < validation_start)
                         & (label_end < validation_start - gap)
                         & (available < validation_start))


CONTROL_TASKS = ("xor", "redundant", "unique", "null", "source_containment")


def make_controls(n=256, time=64, assets=32, features=8, seed=11, task="xor"):
    """Two independent observed bits, embedded in numeric market/alpha channels.

    xor: Y=U xor V. Market contains U, alpha contains V, so either alone has
    Bayes accuracy 1/2; both determine Y. This is deliberately NOT the case
    A=f(complete_market); it tests a fusion implementation, not financial alpha.
    redundant: market and alpha both contain U, Y=U.
    unique: Y=U; alpha V is irrelevant.
    null: Y is independent noise (test Bayes accuracy 1/2).
    source_containment: market contains U and V; both views determine Y=U xor V.
    """
    if task not in CONTROL_TASKS:
        raise ValueError(task)
    if min(n, time, assets, features) < 1:
        raise ValueError("all dimensions must be positive")
    if task == "source_containment" and features < 2:
        raise ValueError("source_containment requires two market channels")
    rng = np.random.default_rng(seed)
    u, v = rng.integers(0, 2, size=(2, n), dtype=np.int64)
    if task == "redundant":
        v = u.copy()
    labels = (u ^ v) if task in {"xor", "source_containment"} else u.copy()
    if task == "null":
        labels = rng.integers(0, 2, size=n, dtype=np.int64)
    market = rng.normal(0, 0.1, size=(n, time, assets, features)).astype("float32")
    market[..., 0] = (2 * u - 1)[:, None, None]
    if task == "source_containment":
        market[..., 1] = (2 * v - 1)[:, None, None]
    signal = labels if task == "source_containment" else v
    alpha = np.broadcast_to((2 * signal - 1)[:, None, None], (n, time, assets)).astype("float32").copy()
    return {"market": market, "observed": np.ones_like(market, dtype=bool),
            "alpha": alpha, "alpha_observed": np.ones_like(alpha, dtype=bool),
            "labels": labels, "u": u, "v": v}


def exact_control_table(task="xor"):
    """Enumerate the four equiprobable states; useful without ML dependencies."""
    rows = [(u, v, u ^ v if task == "xor" else u) for u in (0, 1) for v in (0, 1)]
    return np.array(rows, dtype=int)


def classification_metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-7, 1 - 1e-7)
    return {"n": int(len(labels)), "prevalence": float(labels.mean()),
            "accuracy": float(((p >= .5) == labels).mean()),
            "log_loss": float(-(labels*np.log(p)+(1-labels)*np.log(1-p)).mean()),
            "brier": float(((p-labels)**2).mean())}

