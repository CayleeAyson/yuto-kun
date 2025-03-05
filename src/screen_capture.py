import dxcam
from PIL import Image, ImageDraw
import numpy as np
import base64
import io
import asyncio
import pyautogui
import prompts.prompts as prompts
import os
from google import genai
from google.genai import types
from collections import deque
import sys

from yuto_kun import YutoKun
import helpers
import re

import logging

##########################################################################################
# ScreenCapture
#  - Captures "moments" on the screen
#     - A moment is two frames taken a half a second apart.
#  - Utilizes OpenAI vision to describe the moment
#  - Catagorizes moments into levels of interestingness
##########################################################################################
class ScreenCapture():
	def __init__(self,
				 device_idx=0,        # Device we're capturing. 0 is main monitor.
				 capture_fps=4,       # How many frames we capture per second
				 event_duration=3,    # Duration (in seconds) to capture frames before shipping to Gemini
				 event_cooldown=2.5): # Seconds between events
		
		self._device_idx = device_idx
		self._capture_fps = capture_fps             
		self._event_cooldown = event_cooldown  
		self._event_duration = event_duration 

			# Open up resources needed
		self._dxcam = None
		self._gemini = None

			# A frame is a list of dictionary objects that contain:
			# "image", "timestamp", "mouse_pos"
		self._last_captured_frame = None

			# Rolling buffer. Automatically deletes old frames when max_len is hit.
		self._frame_buffer = deque(maxlen=self._event_duration * self._capture_fps)
		self._frame_buffer_lock = asyncio.Lock()

		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

			# Disable debug and info logging from libraries
		logging.getLogger("dxcam").setLevel(logging.WARNING)
		logging.getLogger("models").setLevel(logging.WARNING)

	##########################################################################################
	# Starts resources
	##########################################################################################
	@helpers.log_start
	async def start(self):
		if self._dxcam is None:
			self._dxcam = await asyncio.to_thread(dxcam.create, device_idx=self._device_idx)

		self._gemini = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

			# Give describe screen callback
		if __name__ != "__main__":
			YutoKun.get_instance().describe_screen = self.describe_screen
			YutoKun.get_instance().get_hovered_object = self.get_hovered_object

	##########################################################################################
	# Run coroutines
	##########################################################################################
	async def run(self):
		async with asyncio.TaskGroup() as tg:
			self._logger.info(f"Capturing frame every {1.0/self._capture_fps} seconds...")
			tg.create_task(helpers.run_periodically(self._capture, 1.0/self._capture_fps))

			await asyncio.sleep(self._event_cooldown)
			self._logger.info(f"Capturing event every {self._event_cooldown} seconds...")
			tg.create_task(helpers.run_periodically(self._create_event_description, self._event_cooldown))

	##########################################################################################
	# Releases resources
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		if self._dxcam:
			self._dxcam.release()
			self._dxcam = None

	##########################################################################################
	# Takes a screenshot of the screen and stores it in a PIL image. Returns the PIL image
	# Currently overrides dxcam's empty frame when nothings changed. 
	# Maybe incorporate that later
	##########################################################################################
	async def _capture(self):
		if __name__ != "__main__":
			if YutoKun.get_instance().check_if_sleeping() is True:
				return
	
		timestamp = helpers.get_timestamp()
		screen_cap = self._dxcam.grab()

		async with self._frame_buffer_lock:
				# If dxcam returns None, that means the last frame is exactly the same as the last one
			if screen_cap is not None:
				frame = {
					"image": Image.fromarray(screen_cap, mode="RGB"),
					"timestamp": timestamp,
					"mouse_pos": pyautogui.position()
					}
				self._last_captured_frame = frame

				# Update timestamp even if it's the same frame
			else:
				frame = {
					"image": self._last_captured_frame["image"],
					"timestamp": timestamp,
					"mouse_pos": self._last_captured_frame["mouse_pos"]
					}
				self._last_captured_frame = frame

			self._frame_buffer.append(frame)
			#print("Captured frame")

	##########################################################################################
	# Grabs the last moment description
	##########################################################################################
	def get_last_moment_description(self):
		return self._moment_description_list[-1]
	
	##########################################################################################
	# Asks Gemini for a description of the current moment, given the current frame buffer
	##########################################################################################
	async def _create_event_description(self):
		if __name__ != "__main__":
			if YutoKun.get_instance().check_if_sleeping() is True:
				return

		content = []
		loop = asyncio.get_event_loop()
		start_time = loop.time()

			# Compile all the frames
		event_timestamp = self._frame_buffer[0]["timestamp"]
		for idx, frame in enumerate(self._frame_buffer, start=1):
			base64_image = self._convert_PIL_to_base64(frame["image"])
			image_part = types.Part.from_bytes(data=base64_image, mime_type='image/jpeg')

			text_description = f'Frame {idx} occurring at timestamp {frame["timestamp"]}:'
			text_part = types.Part.from_text(text=text_description) 

			content.append(types.Content(role="user", parts=[text_part, image_part]))

		try:  # Ship it off to Gemini
			response = await self._gemini.aio.models.generate_content(
				model="gemini-2.0-flash",
				contents=content,
				config=types.GenerateContentConfig(
					system_instruction=prompts.EVENT_DESCRIBER,
					temperature=0.0
					)
				)
		except Exception as e:
			print(f"Error: {e}")
			raise

		self._logger.debug(f"Time took to get moment description: {loop.time() - start_time}")
		
		description = response.text
		description = description.replace("\n", " ").strip()

			# Replace all instances of "the user" with "Twilli"
		description = re.sub(r'(?i)the user', 'Twilli', description)
		self._logger.debug(f"Got event description: {description}")

		start_time = loop.time()
		try: # Summarize the event
			summary_response = await self._gemini.aio.models.generate_content(
					model="gemini-2.0-flash",
					contents=description,
					config=types.GenerateContentConfig(
						system_instruction=prompts.EVENT_SUMMARIZER,
						temperature=0.0
						)
					)
		except Exception as e:
			print(f"Error: {e}")
			raise
		self._logger.debug(f"Time took to summarize event description: {loop.time() - start_time}")
		
		summary = summary_response.text
		summary = summary.replace("\n", " ").strip()

		self._logger.debug(f"Summarized event: {summary}")

			#  - source: module name
			#  - content: data
			#  - data_type: "message", "event"
			#  - timestamp: the timestamp
			#  - metadata: "noteworthiness", "event_type", "event_summary", "reasoning", 'intent'
		if __name__ != "__main__":
			await YutoKun.get_instance().give_context(
						source=__name__,
						content=description,
						data_type="event",
						timestamp=event_timestamp,
						metadata={"event_summary": summary}
					)

	##########################################################################################
	# What am I hovering over?
	##########################################################################################
	async def get_hovered_object(self):
		image = self._last_captured_frame["image"]
		mouse_pos = self._last_captured_frame["mouse_pos"]

			# Paint a cursor marker
		image = self._add_circle_to_image(image, mouse_pos.x, mouse_pos.y)
		image = self._add_crosshair_to_image(image, mouse_pos.x, mouse_pos.y)

		base64_image = self._convert_PIL_to_base64(image)
		image_part = types.Part.from_bytes(data=base64_image, mime_type='image/jpeg')

		loop = asyncio.get_running_loop()
		start_time = loop.time()

		self._logger.debug("Getting hovered object...")
		try:
			response = await self._gemini.aio.models.generate_content(
				model="gemini-2.0-flash",
				contents=["Here is the screenshot:", image_part],
				config=types.GenerateContentConfig(
					system_instruction=prompts.GET_HOVERED_OBJECT,
					temperature=0.0
					)
				)
			description = response.text
		except Exception as e:
			print(f"Error: {e}")

		
		self._logger.info(f"Time took to get hovered object: {loop.time() - start_time}")
		return "[HOVERED_OBJECT]: " + description

	##########################################################################################
	# Asks GPT to describe the image
	# Takes in PIL image
	##########################################################################################
	async def describe_screen(self):
		base64_image = self._convert_PIL_to_base64(self._last_captured_frame["image"])
		image_part = types.Part.from_bytes(data=base64_image, mime_type='image/jpeg')

		loop = asyncio.get_running_loop()
		start_time = loop.time()

		self._logger.debug("Describing Image...")
		try:
			response = await self._gemini.aio.models.generate_content(
				model="gemini-2.0-flash",
				contents=["Here is the screenshot:", image_part],
				config=types.GenerateContentConfig(
					system_instruction=prompts.DESCRIBE_SCREEN,
					temperature=0.0
					)
				)
			description = response.text
		except Exception as e:
			return f"Error: {e}"

		self._logger.debug(f"Time took to describe screen: {loop.time() - start_time}")
		return "[SCREEN DESCRIPTION]: " + description

	##########################################################################################
	# Helper function, adds a filled circle to the given location to a PIL image
	##########################################################################################
	def _add_circle_to_image(self, image, x, y, color="red", dot_radius=7):
		x1 = np.max([x - dot_radius, 0])
		y1 = np.max([y - dot_radius, 0])
		x2 = np.min([x + dot_radius, 1919])
		y2 = np.min([y + dot_radius, 1079])

		draw = ImageDraw.Draw(image)
		draw.ellipse((x1, y1, x2, y2), fill=color)

		return image
	
	##########################################################################################
	# Helper function, adds a crosshair to the given location to a PIL image
	##########################################################################################
	def _add_crosshair_to_image(self, image, x, y, color="cyan", size=10, thickness=4):
		draw = ImageDraw.Draw(image)
		draw.line([(x - size, y), (x + size, y)], fill=color, width=thickness)
		draw.line([(x, y - size), (x, y + size)], fill=color, width=thickness)

		return image

	##########################################################################################
	# Helper function, converts PIL image to base64 text
	##########################################################################################
	def _convert_PIL_to_base64(self, image):
		buffer = io.BytesIO()
		image.save(buffer, format="JPEG")

		return base64.b64encode(buffer.getvalue()).decode("utf-8")

##########################################################################################
# Testing
##########################################################################################
async def main():
	screen_capture = ScreenCapture()
	try:
		await screen_capture.start()
		print("Press Ctrl+C to exit.")
		
		try:
			await asyncio.create_task(screen_capture.run())
		except Exception as e:
			print(f"Error: {e}")
	
	except KeyboardInterrupt:
		print("\nKeyboard interrupt received. Exiting...")

	finally:
		print("Closing application...")
		sys.stdout.close()
		await screen_capture.stop()

if __name__ == "__main__":
	asyncio.run(main())