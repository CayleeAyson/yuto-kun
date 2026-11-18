import asyncio
import datetime
from datetime import date
import numpy as np
import logging
import time
import os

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
	next_run_time = loop.time()

	while True:
		fire_and_forget(coroutine, *args, **kwargs)

			# Figure out how long to sleep
		next_run_time += period_length
		delay = next_run_time - loop.time()

		if delay < 0: delay = 0  # If we're behind schedule, sleep for 0 seconds
		await asyncio.sleep(delay)

##########################################################################################
# Set a coroutine to run forever
##########################################################################################
async def run_forever(coroutine, wait_time, *args, **kwargs):
	while True:
		await coroutine(*args, **kwargs)
		await asyncio.sleep(wait_time)

##########################################################################################
# Normalizes a value in a range
# Normalize, clamp between 0, 1, and add +1e-9 to avoid div by zero
##########################################################################################
def normalize(value, min_val, max_val):
	return max(0, min(1, (value - min_val) / (max_val - min_val + 1e-9)))

##########################################################################################
# Get timestamps and outputs in ISO format, along with UTC
##########################################################################################
def get_timestamp():
	time_stamp = datetime.datetime.now(datetime.timezone.utc)
	return time_stamp

##########################################################################################
# Initializes logger for modules running as main
#  - Reroutes logger to stdout if the module is running as main. Otherwise,
#    it just returns our main logger. (With a subname if given)
#  - Meant to be used like this:
#      self._logger = helpers.init_logger(__name__)
##########################################################################################
def init_logger(module_name, subname, debug_level="DEBUG", log_to_file=True):
	print(f"init_logger - START - Module: {module_name}, Subname: {subname}")
	
	if module_name == "__main__":
		logger = logging.getLogger("main")
		logger.setLevel(debug_level)
		logger.propagate = False

		console_handler = logging.StreamHandler()
		console_handler.setLevel(debug_level)

		formatter = logging.Formatter('%(asctime)s [%(levelname)-5.5s] - %(message)s')
		console_handler.setFormatter(formatter)

		logger.addHandler(console_handler)

	else:
		logger = logging.getLogger(f"main.{subname}")

	if log_to_file is True:
		today = date.today().strftime("%m-%d-%Y")

		  # Necessary because log directory is only created in main.py, for the day
		log_dir = f"./logs/{today}"
		if not os.path.exists(log_dir):
			os.makedirs(log_dir)

		file_handler = logging.FileHandler(f"./logs/{today}/{today}-{subname}.log")
		file_handler.setLevel("DEBUG")

		log_format = logging.Formatter('%(asctime)s [%(levelname)-5.5s] - %(message)s')
		file_handler.setFormatter(log_format)
		logger.addHandler(file_handler)
		
		logger.debug(f"\n\n***************************")
		
	return logger

##########################################################################################
# Wrapper for starting classes
##########################################################################################
def log_start(func):
	async def wrapper(self, *args, **kwargs):
		self._logger.info(f"*** Starting {self.__class__.__name__} ***")
		result = await func(self, *args, **kwargs)
		
		self._logger.info(f"*** Started {self.__class__.__name__} ***")
		return result

	return wrapper

##########################################################################################
# Wrapper for stopping classes
##########################################################################################
def log_stop(func):
	async def wrapper(self, *args, **kwargs):
		self._logger.info(f"*** Stopping {self.__class__.__name__} ***")
		result = await func(self, *args, **kwargs)
		
		self._logger.info(f"*** Stopped {self.__class__.__name__} ***")
		return result
	
	return wrapper

##########################################################################################
# Helpers to time the execution time of functions
##########################################################################################
async def time_function(func, logger, *args, **kwargs):
	loop = asyncio.get_running_loop()
	start_time = loop.time()

	result = await func(*args, **kwargs)
	logger.info(f"The function {func.__name__} took {loop.time() - start_time}")

	return result

async def time_method(self, func, *args, **kwargs):
	loop = asyncio.get_running_loop()
	start_time = loop.time()

	result = await func(self, *args, **kwargs)
	self._logger.info(f"The function {func.__name__} took {loop.time() - start_time}")

	return result

class ExecutionTimer:
	_timer_counter = 0

	def __init__(self):
		self.start_time = None
		self._timer_id = ExecutionTimer._timer_counter
		ExecutionTimer._timer_counter += 1

	def __enter__(self):
		self.start_time = time.perf_counter() # Use time.perf_counter() - monotonic, high-resolution
		return self

	def __exit__(self, exc_type, exc_value, traceback):
		duration = time.perf_counter() - self.start_time
		logging.getLogger("main").info(f"Execution took {duration} seconds")

	def start(self):
		self.start_time = time.perf_counter() # Use time.perf_counter()
		return self

	def get_time_elapsed(self):
		return time.perf_counter() - self.start_time # Use time.perf_counter()
	
	def get_id(self):
		return self._timer_id

def get_timer():
	return ExecutionTimer().start()
	
##########################################################################################
# Extracts exceptions from exception group
##########################################################################################
def extract_exceptions(excgroup):
	exceptions = []
	for exc in excgroup.exceptions:
		if isinstance(exc, ExceptionGroup):
			exceptions.extend(extract_exceptions(exc))
		else:
			exceptions.append(exc)
	return exceptions

##########################################################################################
# Handles keyboard interrupts with asyncio loops
##########################################################################################
def keyboard_interrupt_handler(loop, context):
	exception = context.get("exception")
	if isinstance(exception, KeyboardInterrupt):
		return
	else:
		loop.default_exception_handler(context)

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