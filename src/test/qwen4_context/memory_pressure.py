"""Memory admission and supervision for bounded Linux benchmark runs."""

from dataclasses import dataclass, field, replace
import math

MIB = 1024 ** 2
GIB = 1024 ** 3
EVENTS = ("high", "max", "oom", "oom_kill", "oom_group_kill")
SWAP = ("swap_in", "swap_out")


@dataclass(frozen=True)
class Limits:
    swap_in_bytes_per_s: float
    swap_out_bytes_per_s: float
    some_psi_percent: float
    full_psi_percent: float
    headroom_drop_bytes_per_s: float

    def violations(self, rates, *, trend):
        exceeded = [name.replace("_", " ") for name in SWAP
                    if rates[f"{name}_bytes_per_s"] >= getattr(self, f"{name}_bytes_per_s")]
        for kind in ("some", "full"):
            if any((rates[f"{scope}_{kind}_psi_percent"] or 0) >= getattr(self, f"{kind}_psi_percent")
                   for scope in ("host", "cgroup")):
                exceeded.append(f"{kind} memory PSI")
        if trend and rates["headroom_drop_bytes_per_s"] >= self.headroom_drop_bytes_per_s:
            exceeded.append("declining headroom")
        return exceeded

    def __post_init__(self):
        for name, value in vars(self).items():
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            if name.endswith("_percent") and value > 100:
                raise ValueError(f"{name} cannot exceed 100")


@dataclass(frozen=True)
class MemoryPolicy:
    window_s: float = 3
    sustained_windows: int = 2
    strict_swap: bool = False
    admission: Limits = field(default_factory=lambda: Limits(MIB, 64 * 1024, 5, 1, 256 * MIB))
    runtime: Limits = field(default_factory=lambda: Limits(4 * MIB, 256 * 1024, 10, 2, GIB))

    @classmethod
    def configured(cls, overrides, *, strict_swap=False):
        defaults = cls()
        values = dict(overrides)
        if strict_swap:
            values["strict_swap"] = True
        for phase in ("admission", "runtime"):
            options = values.get(phase, {})
            if not isinstance(options, dict):
                raise ValueError(f"{phase} memory limits must be an object")
            values[phase] = replace(getattr(defaults, phase), **options)
        return replace(defaults, **values)

    def __post_init__(self):
        if type(self.window_s) not in (int, float) or not 1 <= self.window_s <= 30:
            raise ValueError("window_s must be between 1 and 30 seconds")
        if type(self.sustained_windows) is not int or not 2 <= self.sustained_windows <= 5:
            raise ValueError("sustained_windows must be between 2 and 5")
        if type(self.strict_swap) is not bool:
            raise ValueError("strict_swap must be a boolean")


def headroom(row):
    available = row.get("available_bytes")
    if not has_counters(row):
        return 0
    for group in row["cgroups"]:
        for limit in (group["max_bytes"], group["high_bytes"]):
            if isinstance(limit, int):
                current = group["current_bytes"]
                available = min(available, max(0, limit - current) if isinstance(current, int) else 0)
    return available


def has_counters(row):
    for key in ("available_bytes", "swap_in_pages", "swap_out_pages", "page_size_bytes"):
        if type(row.get(key)) is not int or row[key] < (1 if key == "page_size_bytes" else 0):
            return False
    if row.get("hierarchy_verified") is not True or not row.get("cgroups"):
        return False
    for group in row["cgroups"]:
        if group.get("kernel_root"):
            continue  # The verified global root has no memory.max/high or memory.events.
        limits = (group["max_bytes"], group["high_bytes"])
        if (any(v != "max" and (type(v) is not int or v < 0) for v in limits) or
                type(group["current_bytes"]) is not int or group["current_bytes"] < 0 or
                not all(type(group["events"].get(k)) is int for k in EVENTS[:-1])):
            return False
    return True


def delta(row, start, key):
    now, old = row.get(key), start.get(key)
    return now - old if now is not None and old is not None and now >= old else None


def interval(row, start):
    seconds = row["memory_time_s"] - start["memory_time_s"]
    if seconds <= 0:
        return None
    data = {"seconds": seconds, "headroom_drop_bytes_per_s": (headroom(start) - headroom(row)) / seconds}
    for name in SWAP:
        pages = delta(row, start, f"{name}_pages")
        data[f"{name}_bytes"] = pages * row["page_size_bytes"]
        data[f"{name}_bytes_per_s"] = data[f"{name}_bytes"] / seconds
    for scope, key in (("host", "memory_psi"), ("cgroup", "cgroup_memory_psi")):
        for kind in ("some", "full"):
            us = delta(row.get(key) or {}, start.get(key) or {}, f"{kind}_total_us")
            data[f"{scope}_{kind}_psi_percent"] = min(100, us / seconds / 10000) if us is not None else None
    for key in ("major_faults", "process_major_faults"):
        count = delta(row, start, key)
        data[f"{key}_per_s"] = count / seconds if count is not None else None
    return data


def cgroup_failure(row, baseline):
    if len(row["cgroups"]) != len(baseline["cgroups"]):
        return "cgroup memory telemetry changed during supervision"
    for current, original in zip(row["cgroups"], baseline["cgroups"]):
        for name in EVENTS:
            before, after = original["events"].get(name), current["events"].get(name)
            if before is not None and (after is None or after < before):
                return "cgroup memory events telemetry became unavailable"
            if before is not None and after > before:
                return f"cgroup memory.events {name} increased"
    return None


class MemoryGuard:
    def __init__(self, baseline, reserve, budget, phase, policy):
        self.baseline = self.previous = self.window_start = baseline
        self.reserve, self.budget, self.phase, self.policy = reserve, budget, phase, policy
        self.bad_windows = self.completed_windows = 0
        self.contamination = set()

    def _hard_failure(self, row):
        if not has_counters(row) or not has_counters(self.previous):
            return "essential Linux memory telemetry is unavailable"
        if row["page_size_bytes"] != self.previous["page_size_bytes"] or any(
                delta(row, self.previous, f"{name}_pages") is None for name in SWAP):
            return "swap telemetry changed or reset during supervision"
        oom_delta = delta(row, self.baseline, "oom_kills")
        if oom_delta is None and self.baseline.get("oom_kills") is not None:
            return "system OOM telemetry became unavailable or reset"
        if oom_delta:
            return "system OOM kill counter increased"
        return cgroup_failure(row, self.baseline)

    def _headroom_failure(self, row):
        room = headroom(row)
        if self.phase == "admission" and room < self.reserve + self.budget:
            return "headroom fell below working set plus reserve before launch"
        if room < self.reserve:
            return "available memory or cgroup headroom fell below reserve"
        if (row.get("pss_bytes") or 0) > self.budget or headroom(self.baseline) - room > self.budget:
            return "observed memory growth exceeded the working-set budget"
        return None

    def observe(self, row):
        failure = self._hard_failure(row)
        if failure:
            return failure
        rates = row["memory_interval"] = interval(row, self.previous)
        self.previous = row
        if rates and rates["swap_out_bytes"]:
            self.contamination.add("host swap-out observed")
        if rates and self.policy.strict_swap and any(rates[f"{name}_bytes"] for name in SWAP):
            return "system swap I/O increased (strict swap policy)"
        failure = self._headroom_failure(row)
        return failure or self._check_window(row)

    def _check_window(self, row):
        if row["memory_time_s"] - self.window_start["memory_time_s"] < self.policy.window_s:
            return None
        rates = row["memory_window"] = interval(row, self.window_start)
        self.window_start = row
        self.completed_windows += 1
        # A growing working set is expected during load; act on trend if it threatens the reserve.
        room_above_reserve = headroom(row) - self.reserve
        trend = (self.phase == "admission" or
                 room_above_reserve <= rates["headroom_drop_bytes_per_s"] * self.policy.window_s)
        self.contamination.update(self.policy.admission.violations(rates, trend=trend))
        exceeded = getattr(self.policy, self.phase).violations(rates, trend=trend)
        self.bad_windows = self.bad_windows + 1 if exceeded else 0
        if self.bad_windows >= self.policy.sustained_windows:
            return "sustained memory pressure: " + ", ".join(exceeded)
        return None
