from openai import OpenAI
import dxcam
from PIL import Image, ImageDraw
import numpy as np
import base64
import io
import asyncio
import pyautogui

##########################################################################################
# ScreenCapture
#  - Captures "moments" on the screen
#     - A moment is two frames taken a half a second apart.
#  - Utilizes OpenAI vision to describe the moment
#  - Catagorizes moments into levels of interestingness
##########################################################################################
class ScreenCapture():
	def __init__(self,
			  	 model="gpt-4o",
				 device_idx=0, 
				 temperature=1.0,  
				 moment_length=4): # How many frames in a single moment
		
			# Open up resources needed
		self._temperature = temperature
		self._model = model
		self._cam = dxcam.create(device_idx=device_idx)
		self._openai = OpenAI()
		self._moment_length = moment_length

			# Captured PIl images, mouse pos
		self._frames = []
		self._last_captured_frame = None

			# A moment is a list of frames
		self._current_moment = None
		self._last_moment = None

	##########################################################################################
	# Releases resources
	##########################################################################################
	async def start(self):
		pass

	async def run(self):
		await self._capture_moment()

	##########################################################################################
	# Releases resources
	##########################################################################################
	async def stop(self):
		self._cam.release()
		await self._openai.close()

	##########################################################################################
	# Asks GPT for a description of the current second
	##########################################################################################
	def get_moment_description(self):
		SYSTEM_MESSAGE = f"""
		You are an AI vision model that analyzes sequences of images to provide an objective and detailed 
		description of events occurring within a short time span. 
		You will receive consecutive images taken within approximately one second.

		Your goal is to:
		- **Identify Movement & Actions:** Describe any noticeable motion, transitions, or object changes.
		- **Detect UI or Text Changes:** Note modifications in on-screen text, UI elements, notifications, or status bars.
		- **Explain Cause and Effect:** If an action leads to a reaction, describe the sequence logically.
		- **Track Environmental or Contextual Shifts:** If the setting or scene changes significantly, document what differs.

		Your response should be:
		- **Accurate and Objective:** Avoid assumptions beyond what is visible.
		- **Concise but Detailed:** Describe key details while avoiding unnecessary repetition.
		- **Structured and Organized:** Break down each frame when necessary, but also summarize the most relevant changes.

		**DO NOT:**
		- Add humor, opinions, or personal interpretations.
		- Speculate beyond visible information.
		- Provide subjective analysis unless explicitly required by the context.
		"""

		USER_MESSAGE = f"""
		Here are {len(self._current_moment)} consecutive images taken within one second. Provide an **objective and structured** description of what is happening.

		- Describe movement, transitions, or any significant changes.
		- If there are UI elements or text changes, mention them.
		- If an action leads to a reaction, describe the sequence.
		- Avoid assumptions, humor, or personal opinions—just provide an accurate visual analysis.

		Summarize all of the frames at the end.
		"""

		messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
		content = [{"type": "text", "text": USER_MESSAGE}]
		
			# Ship all the frames to OpenAI
		for idx, frame in enumerate(self._current_moment, start=1):
			base64_image = self._convert_PIL_to_base64(frame["image"])

			content.append({"type": "text", "text": f"Frame {idx}:"})
			content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}})

		print("Getting moment description...")
		try:
			messages.append({"role": "user", "content": content})
			response = self._openai.chat.completions.create(
				model=self._model,
				messages=messages,
				temperature=self._temperature,
				max_tokens=5000
				)
			
			response = response.choices[0].message.content
			print("Moment description:", response)

				# Find the summary and return it
			summary_idx = response.find("**Summary:**")
			summary_idx = response.find("\n", summary_idx)
			response = response[summary_idx:]

		except Exception as e:
			return f"Error: {e}"
		
		return response
	
	##########################################################################################
	# Asks GPT what object we're hovering over
	##########################################################################################
	def get_hovered_object(self):
		print("Checking for hovered object...")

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

		messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
		content = [{"type": "text", "text": USER_MESSAGE}]

		image = self._last_captured_frame["image"]
		mouse_pos = self._last_captured_frame["mouse_pos"]

			# Paint a cursor marker
		image = self._add_circle_to_image(image, mouse_pos.x, mouse_pos.y)
		image = self._add_crosshair_to_image(image, mouse_pos.x, mouse_pos.y)

		base64_image = self._convert_PIL_to_base64(image)
		content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}})

		try:
			messages.append({"role": "user", "content": content})
			response = self._openai.chat.completions.create(
				model=self._model,
				messages=messages,
				temperature=self._temperature,
				max_tokens=1000
				)
			response = response.choices[0].message.content
			print("Hovered object:", response)
			return response
		except Exception as e:
			return f"Error: {e}"

	##########################################################################################
	# Asks GPT to describe the image
	# Takes in PIL image
	##########################################################################################
	def _describe_image(self, image):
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
			response = self._openai.chat.completions.create(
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
	# Coroutine to be called every frame. Number of frames in a second dependns on self._moment_length
	#  - See: https://stackoverflow.com/questions/37512182/how-can-i-periodically-execute-a-function-with-asyncio
	##########################################################################################
	async def _capture_moment(self):
			# Keep capturing every 1/moment_length seconds
		while True:
			res = await asyncio.gather(self._capture(), asyncio.sleep(1.0/self._moment_length))
			frame = res[0]

			self._frames.append(frame)

				# If we have enough screenshots, create a moment
			if len(self._frames) == self._moment_length:
				self._last_moment = self._current_moment
				self._current_moment = self._frames
				self._frames = []
				return 

	##########################################################################################
	# Takes a screenshot of the screen and stores it in a PIL image
	##########################################################################################
	async def _capture(self):
		screen_cap = self._cam.grab()

			# If dxcam returns None, that means the last frame is exactly the same as the last one
		if screen_cap is not None:
			self._last_captured_frame = {"image": Image.fromarray(screen_cap, mode="RGB"), 
										 "mouse_pos": pyautogui.position()}

		return self._last_captured_frame

##########################################################################################
# Testing
##########################################################################################
async def test_hovered_object(screen_capture):
	print(screen_capture.get_hovered_object())
	await asyncio.sleep(1)

async def main():
	screen_capture = ScreenCapture()
	try:
		print("Press Ctrl+C to exit.")
		while True:
			async with asyncio.TaskGroup() as tg:
				await asyncio.create_task(screen_capture.run())
				await asyncio.create_task(test_hovered_object(screen_capture))
	
	except KeyboardInterrupt:
		print("\nKeyboard interrupt received. Exiting...")

	finally:
		await screen_capture.stop()

if __name__ == "__main__":
	asyncio.run(main())