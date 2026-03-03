from functools import wraps
import time

def timer(func):
    """Print the runtime of the decorated function"""
    @wraps(func)
    def wrapped(*args, **kwargs):
        start_time = time.perf_counter()    # 1
        res = func(*args, **kwargs)
        end_time = time.perf_counter()      # 2
        print(f"Finished {func.__name__!r} in {round(1000*(end_time- start_time))} ms")
        # print(f"Finished {func.__name__!r} in {end_time- start_time:.4f} ms")
        return res
    return wrapped

def timer_dec(base_fn):
    def enhanced_fn(*arg, **kwargs):
        start_time = time.perf_counter()
        result = base_fn(*arg, **kwargs)
        end_time = time.perf_counter()
        print(f"{base_fn.__name__} took {round(1000*(end_time- start_time))} ms")
        return result
    return enhanced_fn

