"""Run c10d's test CPU backend with independent ranks in a dedicated interpreter."""
from threading import Thread
import traceback

import torch
import torch.distributed as dist


def run_threaded(world_size, on_rank):
    from torch.testing._internal.distributed.multi_threaded_pg import (
        ProcessLocalGroup, _install_threaded_pg, _uninstall_threaded_pg,
    )

    torch.set_num_threads(1)
    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    _install_threaded_pg()
    store = dist.HashStore()
    errors = []

    def worker(rank):
        try:
            dist.init_process_group("threaded", rank=rank, world_size=world_size, store=store)
            on_rank(rank)
        except BaseException as exc:
            errors.append((rank, traceback.format_exc()))
            ProcessLocalGroup.exception_handle(exc)

    try:
        workers = [Thread(target=worker, args=(i,), daemon=True) for i in range(world_size)]
        for thread in workers:
            thread.start()
        for thread in workers:
            thread.join()
        if errors:
            rank, reason = errors[0]
            raise AssertionError(f"world size={world_size}, rank={rank}\n{reason}")
    finally:
        _uninstall_threaded_pg()
        torch._C._distributed_c10d._set_thread_isolation_mode(False)
