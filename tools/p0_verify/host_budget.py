"""§4.5 snapshot math. All input counters are bytes taken under one reservation lock."""
from dataclasses import dataclass, replace

I64_MAX = (1 << 63) - 1


def checked(n):
    if type(n) is not int or not 0 <= n <= I64_MAX:
        raise ValueError(f"missing or invalid counter {n!r}")
    return n


def remaining(value, *claims):
    free = checked(value)
    for claim in claims:
        free = max(0, free - checked(claim))
    return free


@dataclass(frozen=True)
class Sample:
    available: int
    shm_free: int
    cgroup_limit: int
    cgroup_used: int
    os_margin: int
    pinned_tables: int = 0
    cache_tables: int = 0
    unaccounted_pinned: int = 0
    pending_reservations: int = 0
    pending_shm: int = 0
    pending_cgroup: int = 0

    def budget(self):
        # Populated pinned mappings have already reduced available and mount counters.
        resident = checked(checked(self.pinned_tables) + checked(self.cache_tables))
        ram = remaining(self.available, self.cache_tables, self.os_margin,
                        self.unaccounted_pinned, self.pending_reservations)
        shm = remaining(self.shm_free, self.pending_shm)
        group = remaining(self.cgroup_limit, self.cgroup_used, self.pending_cgroup)
        return dict(resident_table_bytes=resident, host_headroom=ram, shm_free=shm,
                    cgroup_headroom=group, bundle_budget=min(ram, shm, group))

    def reserve(self, size):
        if not checked(size) or size > self.budget()["bundle_budget"]:
            raise ValueError("refuse park")
        return replace(self, pending_reservations=self.pending_reservations + size,
                       pending_shm=self.pending_shm + size, pending_cgroup=self.pending_cgroup + size)


def placement(sample, size, backing):
    """Predict a post-touch sample from a pre-touch sample for the worked examples."""
    size = checked(size)
    if backing not in ("tmpfs", "locked", "page_cache"):
        raise ValueError("unknown placement")
    if size > sample.budget()["host_headroom"] or size > sample.budget()["cgroup_headroom"]:
        raise ValueError("insufficient RAM or cgroup budget")
    if backing == "tmpfs" and size > sample.budget()["shm_free"]:
        raise ValueError("table exceeds mount capacity")
    pinned = size if backing != "page_cache" else 0
    return replace(sample, available=sample.available - pinned, cgroup_used=sample.cgroup_used + size,
                   shm_free=sample.shm_free - (size if backing == "tmpfs" else 0),
                   pinned_tables=sample.pinned_tables + pinned,
                   cache_tables=sample.cache_tables + size - pinned)
