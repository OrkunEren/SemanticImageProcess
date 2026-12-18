import time


def task(task_id: int):
    print(f"Task {task_id} started")
    time.sleep(1)
    print(f"Task {task_id} completed")


start = time.perf_counter()

for i in range(4):
    task(i)

end = time.perf_counter()

print(f"Elapsed: {end - start:.3f} seconds")