import asyncio
import logging.config

from yuto_kun import YutoKun
from voice_recorder import VoiceActivatedRecorder
from screen_capture import ScreenCapture
from text_analysis import TextAnalysis

import logging
import logging.config

import helpers
import sys

from datetime import date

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
	logger = logging.getLogger("main")
	logger.setLevel(logging.DEBUG)
	logger.propagate = False

	log_format = logging.Formatter("%(asctime)s [%(module)s] [%(levelname)-5.5s] - %(message)s")

		# Set up logging to file
	today = date.today().strftime("%m-%d-%Y")
	file_handler = logging.FileHandler(f"./logs/{today}-yuto.log")
	file_handler.setLevel(logging.DEBUG)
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
	yuto_kun = YutoKun()
	screen_capture = ScreenCapture()
	voice_recorder = VoiceActivatedRecorder()
	text_analysis = TextAnalysis()

		# Start up all the modules
	logger.info("[STARTING ALL MODULES]")
	try:        
		async with asyncio.TaskGroup() as tg:
			tg.create_task(yuto_kun.start())
			tg.create_task(text_analysis.start())
			tg.create_task(screen_capture.start())
			tg.create_task(voice_recorder.start())
			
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

	except* Exception as egroup:
		for exc in helpers.extract_exceptions(egroup):
			logger.error(f"Caught exception on main program loop: {exc}")
	logger.info("[EXITED MAIN LOOP]")

		# Stop all the modules
	logger.info("[STOPPING ALL MODULES]")
	try:
		async with asyncio.TaskGroup() as tg:
			tg.create_task(yuto_kun.stop())
			tg.create_task(text_analysis.stop())
			tg.create_task(screen_capture.stop())
			tg.create_task(voice_recorder.stop())

	except* Exception as egroup:
		for exc in helpers.extract_exceptions(egroup):
			logger.error(f"Caught exception on program end: {exc}")
	logger.info("[STOPPED ALL MODULES]")

if __name__ == "__main__":
	asyncio.run(main())