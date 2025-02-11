import asyncio

from yuto_kun import YutoKun
from voice_recorder import VoiceActivatedRecorder
from screen_capture import ScreenCapture

import logging

##########################################################################################
# Configure application logging
##########################################################################################
def configure_logging():
	logging.basicConfig(
		filename='yuto.log',  # File to write logs to
		level=logging.DEBUG,  # Minimum level of logs to capture (DEBUG, INFO, WARNING, ERROR, CRITICAL)
		format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
	)

##########################################################################################
# Main entry point of entire application
##########################################################################################
async def main():
		# Configure logging
	configure_logging()
	logger = logging.getLogger(__name__)
	logger.setLevel(logging.DEBUG)
	
		# Main modules
	yuto_kun = YutoKun()
	screen_capture = ScreenCapture()
	voice_recorder = VoiceActivatedRecorder()

		# Start up all the modules
	try:        
		async with asyncio.TaskGroup() as tg:
			tg.create_task(yuto_kun.start())
			tg.create_task(screen_capture.start())
			tg.create_task(voice_recorder.start())
			
	except ExceptionGroup as e:
		logger.warning(f"Caught exception on start {e}")

		# Main loop
	try:
		async with asyncio.TaskGroup() as tg:
			tg.create_task(yuto_kun.run())
			tg.create_task(screen_capture.run())
			tg.create_task(voice_recorder.run())

	except ExceptionGroup as e:
		logger.warning(f"Caught exception on run {e}")

		# Stop all the modules
	try:
		async with asyncio.TaskGroup() as tg:
			tg.create_task(yuto_kun.stop())
			tg.create_task(screen_capture.stop())
			tg.create_task(voice_recorder.stop())

	except ExceptionGroup as e:
		logger.warning(f"Caught exception on stop {e}")

if __name__ == "__main__":
	asyncio.run(main())