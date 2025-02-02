from openai import OpenAI
import dxcam
from PIL import Image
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

			# Clock to tell us when to take a screenshot
		self._clock = None
		self._last_capture_time = None

			# Captured frames, mouse pos
		self._frames = []
		self._last_captured_frame = None
		self._current_moment = None
		self._last_moment = None

			# Responses
		self._hovered_object_response = None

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
		Here are four consecutive images taken within one second. Provide an **objective and structured** description of what is happening.

		- Describe movement, transitions, or any significant changes.
		- If there are UI elements or text changes, mention them.
		- If an action leads to a reaction, describe the sequence.
		- Avoid assumptions, humor, or personal opinions—just provide an accurate visual analysis.
		"""

		messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
		content = [{"type": "text", "text": USER_MESSAGE}]
		
		for idx, frame in enumerate(self._current_moment, start=1):
				# If we didnt get an image for some reason, skip it
			if frame["image"] is None:
				print("Missing Frame!")
				continue
			
			content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame['image']}"}})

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

		except Exception as e:
			return f"Error: {e}"
		
		return response
	
	##########################################################################################
	# Asks GPT what object we're hovering over
	##########################################################################################
	def get_hovered_object(self):
		SYSTEM_MESSAGE = f"""
		You are an AI that analyzes an screenshot and identifies the object a user is hovering their mouse over. 
		You will be given a screenshot and the coordinates of the mouse.
		The screen width is 1920 and the screen height is 1080.
		"""
		messages = [{"role": "system", "content": SYSTEM_MESSAGE}]

			# Get only one frame
		for idx, frame in enumerate(self._current_moment, start=1):
				# If we didnt get an image for some reason, skip it
			if frame["image"] is None:
				print("Missing Frame!")
				continue
			
			print("mousepos:", frame["mouse_pos"])

			SCALED_IMAGE_WIDTH  = 768
			SCALED_IMAGE_HEIGHT = 1365

				# Scale the mouse pos to the size that the image will be scaled to
				# https://platform.openai.com/docs/guides/vision?lang=curl#high-res-cost
			x_pos = frame["mouse_pos"].x #* (SCALED_IMAGE_WIDTH / 1920)
			y_pos = frame["mouse_pos"].y #* (SCALED_IMAGE_HEIGHT / 1080) 

			print("corrected_mousepos:", x_pos, y_pos)

			content = [{"type": "text", "text": f"The mouse position is: {x_pos}, {y_pos}. Which object is being hovered over?"}]
			content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame['image']}"}})

			print("Checking for hovered object...")
			try:
				messages.append({"role": "user", "content": content})
				response = self._openai.chat.completions.create(
					model=self._model,
					messages=messages,
					temperature=self._temperature,
					max_tokens=1000
					)
				response = response.choices[0].message.content

				print("Hovering over:", response)
				return response
			
			except Exception as e:
				return f"Error: {e}"

	##########################################################################################
	# Coroutine to be called every frame. Number of frames in a second dependns on self._moment_length
	#  - See: https://stackoverflow.com/questions/37512182/how-can-i-periodically-execute-a-function-with-asyncio
	##########################################################################################
	async def _capture_moment(self):
		while True:
				# Take a screenshot every half-second
			res = await asyncio.gather(self._capture(), asyncio.sleep(1.0/self._moment_length))
			base64_image = res[0]

				# Add it to our frames list
			self._frames.append({"image": base64_image, "mouse_pos": pyautogui.position()})

				# If we have enough screenshots, create a moment
			if len(self._frames) == self._moment_length:
				self._last_moment = self._current_moment
				self._current_moment = self._frames
				self._frames = []
				return 

	##########################################################################################
	# Takes a screenshot of the screen and encodes it to base64
	##########################################################################################
	async def _capture(self):
			# Grab the screen capture and convert it to a JPG image
		screen_cap = self._cam.grab()
		#print("captured frame!!")

		if screen_cap is not None:
			image = Image.fromarray(screen_cap, mode="RGB")
			buffer = io.BytesIO()
			image.save(buffer, format="JPEG")

				# Encode the image to base64 and ship it
			self._last_captured_frame = base64.b64encode(buffer.getvalue()).decode("utf-8")
			return self._last_captured_frame
			# If dxcam returns None, that means the last frame is exactly the same as the last one
		else:
			return self._last_captured_frame

##########################################################################################
# Main Driver
##########################################################################################
async def main():
	screen_capture = ScreenCapture()
	try:
		print("Press Ctrl+C to exit.")
		while True:
				task = asyncio.create_task(screen_capture.run())
				await task
	
	except KeyboardInterrupt:
		print("\nKeyboard interrupt received. Exiting...")

	finally:
		await screen_capture.stop()

if __name__ == "__main__":
	asyncio.run(main())