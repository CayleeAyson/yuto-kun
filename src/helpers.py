import asyncio
import datetime
import numpy as np

_active_background_tasks = set()

##########################################################################################
# Fires off a task
#  - Saving a reference to the task in a set because of a rare possibility
#    that the task will be destroyed by the garbage collector before it's completed
#    See: https://docs.python.org/3/library/asyncio-task.html#creating-tasks
##########################################################################################
def fire_and_forget(coroutine, *args, **kwargs):
    task = asyncio.create_task(coroutine(*args, **kwargs))
    _active_background_tasks.add(task)
    task.add_done_callback(_active_background_tasks.discard)

##########################################################################################
# Set a coroutine to run periodically
##########################################################################################
async def run_periodically(coroutine, period_length, *args, **kwargs):
    loop = asyncio.get_running_loop()
    next_run_time = loop.time()  # current time in the event loop

    while True:
        fire_and_forget(coroutine, *args, **kwargs)

            # Figure out how long to sleep
        next_run_time += period_length
        delay = next_run_time - loop.time()

        if delay < 0:
            delay = 0  # We’re behind schedule, so sleep for 0 seconds 

        await asyncio.sleep(delay)

##########################################################################################
# Normalizes a value in a range
# Normalize, clamp between 0, 1, and add +1e-9 to avoid div by zero
##########################################################################################
def normalize(value, min_val, max_val):
    return max(0, min(1, (value - min_val) / (max_val - min_val + 1e-9)))

##########################################################################################
# Get timestamps and outputs in format:
#   Mon 31 Jan 2022, 21:53:19.000000
##########################################################################################
def get_timestamp():
    time_stamp = datetime.datetime.now()
    time_stamp_string = time_stamp.strftime('%a %d %b %Y, %H:%M:%S.%f')
    #print(time_stamp_string)
    return time_stamp_string

##########################################################################################
# Testing
##########################################################################################
async def _print_something():
    print("Hello from a background task")
    await asyncio.sleep(5)  # Some pretend work
    print("Background task done")

async def _get_timestamp():
     get_timestamp()
     
async def main():
    print_task = asyncio.create_task(run_periodically(_print_something, 4))
    timestamp_task = asyncio.create_task(run_periodically(_get_timestamp, 0.5))
        # Keep main alive for a while so we can see it work
    await asyncio.sleep(20)

        # Cancel the periodic loop when we’re done
    print_task.cancel()
    timestamp_task.cancel()

if __name__ == "__main__":
	asyncio.run(main())