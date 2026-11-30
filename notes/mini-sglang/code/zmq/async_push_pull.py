
from dataclasses import dataclass, field



def _get_pid_suffix() -> str:
    import os

    return f".pid={os.getpid()}"



@dataclass(frozen=True)
class SchedulerConfig:
    tp_size: int = 1

    _unique_suffix: str = field(default_factory=_get_pid_suffix)
    
    @property
    def zmq_detokenizer_addr(self) -> str:
        return "ipc:///tmp/zmq_1" + self._unique_suffix
    
    @property
    def zmq_scheduler_broadcast_addr(self) -> str:
        return "ipc:///tmp/zmq_2" + self._unique_suffix
    
    
@dataclass(frozen=True)
class ServerArgs(SchedulerConfig):
    num_tokenizer: int = 1
    
    @property
    def zmq_tokenizer_addr(self) -> str:
        return "ipc:///tmp/zmq_0" + self._unique_suffix
    

def main():
    pass


if __name__ == "__main__":
    main()
    