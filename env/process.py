from dataclasses import dataclass, field

@dataclass
class Process:
    pid: int
    arrival: int
    burst: int

    remaining: int = field(init=False)
    vruntime: float = 0.0
    queue_level: int = 0

    # interaction signals
    inter_event_times: list = field(default_factory=list)

    start_time: int = None
    finish_time: int = None

    def __post_init__(self):
        self.remaining = self.burst

    def reset(self):
        self.remaining = self.burst
        self.vruntime = 0
        self.queue_level = 0
        self.start_time = None
        self.finish_time = None