import base64
import asyncio
import prompts.prompts as prompts
import os
from google import genai
from google.genai import types
from collections import deque
import sys

from yuto_kun import YutoKun
import helpers

import cv2

##########################################################################################
# ScreenCapture
#  - Captures "moments" on the screen
#     - A moment is two frames taken a half a second apart.
#  - Utilizes OpenAI vision to describe the moment
#  - Catagorizes moments into levels of interestingness
##########################################################################################
class WebcamCapture():
	def __init__(self,
				 capture_fps=3,       # How many frames we capture per second
				 event_duration=2,    # Duration (in seconds) to capture frames before shipping to Gemini
				 event_cooldown=2):   # Seconds between events
		
		self._capture_fps = capture_fps             
		self._event_cooldown = event_cooldown  
		self._event_duration = event_duration 

			# Open up resources needed
		self._cvcam = None
		self._gemini = None

			# Rolling buffer. Automatically deletes old frames when max_len is hit.
		self._frame_buffer = deque(maxlen=self._event_duration * self._capture_fps)
		self._frame_buffer_lock = asyncio.Lock()

		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

	##########################################################################################
	# Starts resources
	##########################################################################################
	@helpers.log_start
	async def start(self):
		if self._cvcam is None:
			self._cvcam = await asyncio.to_thread(cv2.VideoCapture, 4)

		self._gemini = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

	##########################################################################################
	# Run coroutines
	##########################################################################################
	async def run(self):
		async with asyncio.TaskGroup() as tg:
			self._logger.info(f"Capturing webcam frame every {1.0/self._capture_fps} seconds...")
			tg.create_task(helpers.run_periodically(self._capture, 1.0/self._capture_fps))

			await asyncio.sleep(self._event_cooldown)
			self._logger.info(f"Capturing webcam event every {self._event_cooldown} seconds...")
			tg.create_task(helpers.run_periodically(self._create_webcam_description, self._event_cooldown))

	##########################################################################################
	# Releases resources
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		if self._cvcam:
			self._cvcam.release()
			self._cvcam = None

	##########################################################################################
	# Takes a screenshot of the screen and stores it in a PIL image. Returns the PIL image
	# Currently overrides dxcam's empty frame when nothings changed. 
	# Maybe incorporate that later
	##########################################################################################
	async def _capture(self):
		if YutoKun.get_instance().check_if_sleeping() is True:
			return

		async with self._frame_buffer_lock:
			ret, frame = self._cvcam.read()

			self._frame_buffer.append(frame)
	
	##########################################################################################
	# Asks Gemini for a description of the current moment, given the current frame buffer
	##########################################################################################
	async def _create_webcam_description(self):
		if YutoKun.get_instance().check_if_sleeping() is True:
			return
		
		content = []
		loop = asyncio.get_event_loop()
		start_time = loop.time()

			# Compile all the frames
		for frame in self._frame_buffer:
			base64_image = self._matlike_to_base64(frame)
			image_part = types.Part.from_bytes(data=base64_image, mime_type='image/jpeg')
			text_part = types.Part(text="Webcam image")

			content.append(types.Content(role="user", parts=[image_part, text_part]))

		try:  # Ship it off to Gemini
			response = await self._gemini.aio.models.generate_content(
				model="gemini-2.0-flash",
				contents=content,
				config=types.GenerateContentConfig(
					system_instruction=prompts.WEBCAM_DESCRIBER,
					temperature=0.0
					)
				)
		except Exception as e:
			print(f"Error: {e}")
			raise

		self._logger.debug(f"Time took to get webcam description: {loop.time() - start_time}")
		
		description = response.text
		description = description.replace("\n", " ").strip()

		self._logger.debug(f"Webcam description: {description}")

		if __name__ != "__main__":
			await YutoKun.get_instance().give_context(
						source=__name__,
						content=description,
						data_type="webcam"
					)

	##########################################################################################
	# Helper function, converts matlike image to base64 text
	##########################################################################################
	def _matlike_to_base64(self, matlike, ext='.jpg'):
		try:
			retval, buffer = cv2.imencode(ext, matlike)
			if not retval:
				return None

			image_bytes = buffer.tobytes()
			base64_bytes = base64.b64encode(image_bytes).decode("utf-8")

			return base64_bytes
		except Exception as e:
			print(f"Error converting to base64: {e}")
			return None

##########################################################################################
# Testing
##########################################################################################
async def main():
	webcam_capture = WebcamCapture()

	try:
		await webcam_capture.start()
		print("Press Ctrl+C to exit.")
		
		try:
			await asyncio.create_task(webcam_capture.run())
		except Exception as e:
			print(f"Error: {e}")
	
	except KeyboardInterrupt:
		print("\nKeyboard interrupt received. Exiting...")

	finally:
		print("Closing application...")
		sys.stdout.close()
		await webcam_capture.stop()

if __name__ == "__main__":
	asyncio.run(main())