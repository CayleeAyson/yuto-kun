import dxcam
from PIL import Image, ImageDraw
import numpy as np
import base64
import io
import asyncio
import pyautogui
import prompts
import os
from google import genai
from google.genai import types
from collections import deque
import sys

from yuto_kun import YutoKun
import helpers
import re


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
				 event_duration=2,    # Duration (in seconds) to capture frames before shipping to Gemini
				 event_cooldown=1.5): # Seconds between events
		
		self._capture_fps = capture_fps             
		self._event_cooldown = event_cooldown  
		self._event_duration = event_duration 

			# Open up resources needed

		self._cam = dxcam.create(device_idx=device_idx)
		self._genai = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

		self._dx_cam = None          # Library used to capture our screen
		self._gemini_client = None   # LLM client used to describe the images

			# A frame is a list of dictionary objects that contain:
			# "image", "timestamp", "mouse_pos"
		self._last_captured_frame = None

			# Rolling buffer. Automatically deletes old frames when max_len is hit.
		self._frame_buffer = deque(maxlen=self._event_duration * self._capture_fps)
		self._frame_buffer_lock = asyncio.Lock()

			# Last captured frame. Stored because dxcam returns None if the frame is the same as the last one.
		self._last_captured_frame = None

		self._sbert_mode = None      # Model for sentence embeddings to check for similarity
			# The description of the current event
		self._current_event_description = ""
		
		self._logger = helpers.init_logger(__name__)

	##########################################################################################
	# Starts resources
	##########################################################################################
	async def start(self):
		self._logger.info("*** Starting Screen Capture ***")
		self._logger.info("*** Started Screen Capture ***")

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
	async def stop(self):
		self._logger.info("*** Stopping Screen Capture ***")
		self._cam.release()
		self._logger.info("*** Stopped Screen Capture ***")

	##########################################################################################
	# Takes a screenshot of the screen and stores it in a PIL image. Returns the PIL image
	# Currently overrides dxcam's empty frame when nothings changed. 
	# Maybe incorporate that later
	##########################################################################################
	async def _capture(self):
		timestamp = helpers.get_timestamp()
		screen_cap = self._cam.grab()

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

	##########################################################################################
	# Grabs the last moment description
	##########################################################################################
	def get_last_moment_description(self):
		return self._moment_description_list[-1]
	
	##########################################################################################
	# Asks Gemini for a description of the current moment, given the current frame buffer
	##########################################################################################
	async def _create_event_description(self):
			# Ship all the frames to Gemini
		content = []
		async with self._frame_buffer_lock:
			loop = asyncio.get_event_loop()
			start_time = loop.time()

			event_timestamp = self._frame_buffer[0]["timestamp"]
			for idx, frame in enumerate(self._frame_buffer, start=1):
				base64_image = self._convert_PIL_to_base64(frame["image"])
				image_part = types.Part.from_bytes(data=base64_image, mime_type='image/jpeg')

				text_description = f'Frame {idx} occurring at timestamp {frame["timestamp"]}:'
				text_part = types.Part.from_text(text=text_description) 

				content.append(types.Content(role="user", parts=[text_part, image_part]))

			try:
				response = await self._genai.aio.models.generate_content(
					model="gemini-2.0-flash",
					contents=content,
					config=types.GenerateContentConfig(
						system_instruction=prompts.EVENT_DESCRIBER,
						temperature=1.0
						)
					)
				
			except Exception as e:
				print(f"Error: {e}")
				return
				
		self._logger.debug(f"Time took to get moment description: {loop.time() - start_time}")
		description = response.text
		
			# Remove whitespace and random newlines
		description = description.replace("\n", " ")
		description = description.strip() 

			# Replace all instances of "the user" with "Twilli"
		description = re.sub(r'(?i)the user', 'Twilli', description)

		if __name__ != "__main__":
			await YutoKun.get_instance().give_context(
						source=__name__,
						content=description,
						data_type="event",
						timestamp=event_timestamp
					)

	##########################################################################################
	# Asks GPT what object we're hovering over
	##########################################################################################
	async def get_hovered_object(self):
		if self._last_captured_frame == None:
			self._logger.error("No last frame to find hovered object!")
			return
		
		#print("Checking for hovered object...")

		SYSTEM_MESSAGE = f"""
		You are an AI vision assistant designed to analyze images and identify objects within them.
		The user will provide a screenshot containing a cursor marker that marks a specific point of interest. 
		The cursor marker is a red circle with a cyan cross.

		Your goal is to:
		 - Identify the object directly under or closest to the cursor marker.
		 - Describe the object in detail, including its shape, color, texture, and any visible text or symbols.
		 - If the object is part of a user interface (UI), explain its function.
		 - If the object is part of a game world, describe what it looks like and its possible use or significance.
		 - If the object contains written text, such as a sign or billboard, say what is written.
		 - If the cursor marker is placed ambiguously (e.g., between multiple objects), provide the most likely object based on its proximity to the dot.
		 - Do not describe the entire image unless explicitly asked—only focus on the object marked by the cyan dot.

		Always be concise but descriptive, providing useful context about what the object might represent.
		"""

		USER_MESSAGE = f"""
		This is a screenshot of a game or application. A cursor marker has been placed on the object I am selecting. 
		Identify the object directly under or closest to the cursor marker and describe it in detail.
		"""

		content = [USER_MESSAGE]

		async with self._last_captured_frame_lock:
			image = self._last_captured_frame["image"]
			mouse_pos = self._last_captured_frame["mouse_pos"]

			# Paint a cursor marker
		image = self._add_circle_to_image(image, mouse_pos.x, mouse_pos.y)
		image = self._add_crosshair_to_image(image, mouse_pos.x, mouse_pos.y)

		base64_image = self._convert_PIL_to_base64(image)
		content.append(types.Part.from_bytes(data=base64_image, mime_type='image/jpeg'))

		try:
			response = await self._genai.aio.models.generate_content(
				model="gemini-2.0-flash-exp",
				contents=content,
				config=types.GenerateContentConfig(system_instruction=SYSTEM_MESSAGE)
				)
			description = response.text

			print("Hovered object:", description)
			return description

		except Exception as e:
			print(f"Error: {e}")
			return f"Error: {e}"

	##########################################################################################
	# Asks GPT to describe the image
	# Takes in PIL image
	##########################################################################################
	async def _describe_image(self, image):
		SYSTEM_MESSAGE = f"""
		You are an AI that analyzes an image and describes it.
		"""
		USER_MESSAGE = f"""
		Describe the object in this image in as much detail as possible. 
		Focus on its shape, color, texture, and any recognizable features.
		Read out any text you see on the object.
		"""
		messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
		content = [{"type": "text", "text": USER_MESSAGE}]

		base64_image = self._convert_PIL_to_base64(image)
		content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}})

		print("Describing Image...")
		try:
			messages.append({"role": "user", "content": content})
			response = await self._openai.chat.completions.create(
				model=self._model,
				messages=messages,
				temperature=self._temperature,
				max_tokens=1000
				)
			response = response.choices[0].message.content
			return response
		except Exception as e:
			return f"Error: {e}"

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
	YutoKun()
	screen_capture = ScreenCapture()
	try:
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