import asyncio
import logging.config

from yuto_kun import YutoKun
from voice_recorder import VoiceActivatedRecorder
from screen_capture import ScreenCapture
from text_analysis import TextAnalysis
from webcam_capture import WebcamCapture

import logging
import logging.config
import helpers
import sys

from datetime import date
import os

original_stdout_write = sys.stdout.write
original_stderr_write = sys.stderr.write

def patched_stdout_write(message):
	if "AFC is enabled" in message:
		return
		# return # Uncomment to suppress stdout output
	original_stdout_write(message) # Call original stdout.write

def patched_stderr_write(message):
	if "AFC is enabled" in message:
		return
		# return # Uncomment to suppress stderr output
	original_stderr_write(message) # Call original stderr.write

sys.stdout.write = patched_stdout_write
sys.stderr.write = patched_stderr_write

##########################################################################################
# Configure application logging
##########################################################################################
def configure_logging():
	logging.getLogger().handlers = [] # <---- Remove all handlers from root logger
	logging.getLogger().setLevel(logging.WARNING)

	logger = logging.getLogger("main")
	logger.setLevel(logging.DEBUG)
	logger.propagate = False

	log_format = logging.Formatter("%(asctime)s [%(module)s] [%(levelname)-5.5s] - %(message)s")

		# Set up logging to file
	today = date.today().strftime("%m-%d-%Y")
	os.makedirs(f"./logs/{today}", exist_ok=True)
	file_handler = logging.FileHandler(f"./logs/{today}/{today}-yuto.log")
	file_handler.setLevel(logging.INFO)
	file_handler.setFormatter(log_format)
	logger.addHandler(file_handler)

		# Set up logging to console
	console_handler = logging.StreamHandler()
	console_handler.setLevel(logging.INFO)
	console_handler.setFormatter(log_format)

	class ModelsFilter(logging.Filter):
		def filter(self, record):
			if record.name.strip() == 'models' and record.levelno < logging.WARNING:
				return False
			return True

	console_handler.addFilter(ModelsFilter())
	logger.addHandler(console_handler)

	logger.info("\n\n\n\n ************* [ STARTING APPLICATION ] *************")
	return logger
	
##########################################################################################
# Main entry point of entire application
##########################################################################################
async def main():
	logger = configure_logging()

		# Main modules
	yuto_kun = YutoKun(will_create_memories=False)
	screen_capture = ScreenCapture()
	voice_recorder = VoiceActivatedRecorder()
	text_analysis = TextAnalysis()
	#webcam_capture = WebcamCapture()

	loop = asyncio.get_running_loop()

		# Start up all the modules
	logger.info("[STARTING ALL MODULES]")
	try:        
		async with asyncio.TaskGroup() as tg:
			tg.create_task(yuto_kun.start())
			tg.create_task(text_analysis.start())
			tg.create_task(screen_capture.start())
			tg.create_task(voice_recorder.start())
		#	tg.create_task(webcam_capture.start())

	except* Exception as egroup:
		for exc in helpers.extract_exceptions(egroup):
			logger.error(f"Caught exception on program start: {exc}")
			exit(-1)
	logger.info("[STARTED ALL MODULES]")

		# Main loop
	logger.info("[ENTERING MAIN LOOP]")
	try:
		async with asyncio.TaskGroup() as tg:
			tg.create_task(yuto_kun.run())
			tg.create_task(screen_capture.run())
			tg.create_task(voice_recorder.run())
		#	tg.create_task(webcam_capture.run())

	except asyncio.CancelledError:
		logger.info("Closing application...")

	finally:
		logger.info("[STOPPING MODULES]")
		current_task = asyncio.current_task()
		all_tasks = asyncio.all_tasks()
		tasks_to_cancel = [task for task in all_tasks if task is not current_task]

		logger.info(f"Cancelling {len(tasks_to_cancel)} tasks...")
		for task in tasks_to_cancel:
			task.cancel()

		results = await asyncio.gather(*tasks_to_cancel, return_exceptions=True)

		for task, result in zip(tasks_to_cancel, results):
			if isinstance(result, asyncio.CancelledError):
				logger.info(f"Task {task.get_name()} cancelled successfully.")
			elif isinstance(result, Exception):
				logger.info(f"Task {task.get_name()} raised an exception during cancellation: {result}")

		await screen_capture.stop()
		await voice_recorder.stop()
		#await webcam_capture.stop()
		await yuto_kun.stop()
		await text_analysis.stop()

	logger.info("[STOPPED ALL MODULES]")


if __name__ == "__main__":
	asyncio.run(main())