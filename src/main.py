import asyncio
import logging.config

from yuto_kun import YutoKun
from voice_recorder import VoiceActivatedRecorder
from screen_capture import ScreenCapture

import logging
import logging.config

import helpers

##########################################################################################
# Configure application logging
##########################################################################################
def configure_logging():
	logger = logging.getLogger("main")
	logger.setLevel(logging.INFO)
	logger.propagate = False

	log_format = logging.Formatter("%(asctime)s [%(module)s] [%(levelname)-5.5s] - %(message)s")

		# Set up logging to file
	file_handler = logging.FileHandler("yuto.log")
	file_handler.setLevel(logging.DEBUG)
	file_handler.setFormatter(log_format)
	logger.addHandler(file_handler)

		# Set up logging to console
	console_handler = logging.StreamHandler()
	console_handler.setLevel(logging.INFO)
	console_handler.setFormatter(log_format)
	logger.addHandler(console_handler)

##########################################################################################
# Main entry point of entire application
##########################################################################################
async def main():
	with open("yuto.log", "a") as log_file:
		log_file.write("\n\n\n\n ************* [ STARTING APPLICATION ] *************")

	configure_logging()
	logger = logging.getLogger("main")

		# Main modules
	yuto_kun = YutoKun()
	screen_capture = ScreenCapture()
	voice_recorder = VoiceActivatedRecorder()

		# Start up all the modules
	logger.info("[STARTING ALL MODULES]")
	try:        
		async with asyncio.TaskGroup() as tg:
			tg.create_task(yuto_kun.start())
			tg.create_task(screen_capture.start())
			tg.create_task(voice_recorder.start())
			
	except* Exception as egroup:
		for exc in helpers.extract_exceptions(egroup):
			logger.error(f"Caught exception on program start: {exc}")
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
			#tg.create_task(screen_capture.stop())
			tg.create_task(voice_recorder.stop())

	except* Exception as egroup:
		for exc in helpers.extract_exceptions(egroup):
			logger.error(f"Caught exception on program end: {exc}")
	logger.info("[STOPPED ALL MODULES]")

if __name__ == "__main__":
	asyncio.run(main())