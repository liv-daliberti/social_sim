"""Keep Ray's service-creating OS thread alive for the actor's lifetime.

Ray on Linux ties child service lifetime to the creating thread via
PR_SET_PDEATHSIG(SIGKILL). Courier RPC worker threads may retire while the
actor process is alive. Route ray.init through one persistent owner thread.
"""
import functools
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor


class PersistentOwner:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-ray-owner")
        self.native_id = None

    def call(self, function, *args, **kwargs):
        if threading.get_native_id() == self.native_id:
            return function(*args, **kwargs)
        def invoke():
            self.native_id = threading.get_native_id()
            return function(*args, **kwargs)
        return self.executor.submit(invoke).result()


_owner = None


def install():
    global _owner
    import ray
    if getattr(ray.init, "_qwen_persistent_owner", False):
        return
    if ray.is_initialized():
        raise RuntimeError("Ray must be initialized through the persistent owner from the start")
    original = ray.init
    _owner = PersistentOwner()

    @functools.wraps(original)
    def owned_init(*args, **kwargs):
        result = _owner.call(original, *args, **kwargs)
        node = ray._private.worker._global_node
        services = {kind: [item.process.pid for item in items]
                    for kind, items in node.all_processes.items()} if node else {}
        print(json.dumps({"event": "ray_initialized_with_persistent_owner", "pid": os.getpid(),
              "owner_thread_id": _owner.native_id, "rpc_thread_id": threading.get_native_id(),
              "service_pids": services}), flush=True)
        return result

    owned_init._qwen_persistent_owner = True
    ray.init = owned_init
