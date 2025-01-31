from openai import AsyncOpenAI
import dxcam
from PIL import Image
import numpy as np
import base64
import io
import asyncio
import pyautogui

import time
# Get the current mouse position
x, y = pyautogui.position()

print("Mouse position:", x, y)
##########################################################################################
# ScreenCapture
#  - Captures "moments" on the screen
#     - A moment is two frames taken a half a second apart.
#  - Utilizes OpenAI vision to describe the moment
#  - Catagorizes moments into levels of interestingness
##########################################################################################
class ScreenCapture():
	def __init__(self, 
				 device_idx=0, 
				 temperature=0.7,  
				 moment_length=4): # How many frames in a single moment
		
			# Open up resources needed
		self._temperature = temperature
		self._cam = dxcam.create(device_idx=device_idx)
		self._openai = AsyncOpenAI(model="gpt-4o")
		self._moment_length = moment_length

			# Clock to tell us when to take a screenshot
		self._clock = None
		self._last_capture_time = None

			# Captured frames, mouse pos
		self._images = []

	##########################################################################################
	# Releases resources
	##########################################################################################
	async def start(self):
		pass

	async def run(self):
		pass
	##########################################################################################
	# Releases resources
	##########################################################################################
	async def stop(self):
		self._cam.release()
		await self._openai.close()

	##########################################################################################
	# Coroutine to be called every half-second
	#  - See: https://stackoverflow.com/questions/37512182/how-can-i-periodically-execute-a-function-with-asyncio
	##########################################################################################
	async def capture_moment(self):
		while True:
				# Take a screenshot every half-second
			base64_image = await asyncio.gather(self._capture(), asyncio.sleep(1.0/self._moment_length)).result[0]
			self._images.append(base64_image)

			SYSTEM_MESSAGE = f"""
			You are an AI that analyzes a sequence of images and identifies the object a user is circling their mouse over. 
			You will be given four frames sequential frames, where the user's mouse position changes over time. 
			Your task is to determine which object the user is focusing on based on their mouse movement pattern.
			If multiple objects are possible, choose the most consistently hovered-over object.
			If the mouse moves erratically or does not circle a clear object, provide your best guess.
			"""

			USER_MESSAGE = f"""
			Which object is being circled? The mouse positions in each frame are:
			"""

				# If we have enough screenshots, ship it to openai
			if len(self._images) == self._moment_length:
				messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
				content = [{"type": "text", "text": USER_MESSAGE}]

				for image in self._images:
					content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}})

				messages.append({"role": "user", "content": content})
				response = await self._openai.chat.completions.create(
					model="gpt-4o",
					messages=messages,
					temperature=self._temperature,
					max_tokens=1000
				)

	##########################################################################################
	# Takes a screenshot of the screen and encodes it to base64
	##########################################################################################
	async def _capture(self):
			# Grab the screen capture and convert it to a JPG image
		screen_cap = self._cam.grab()
		image = Image.fromarray(screen_cap, mode="RGB")
		buffer = io.BytesIO()
		image.save(buffer, format="JPG")

			# Encode the image to base64 and ship it
		return base64.b64encode(buffer.getvalue()).decode("utf-8")

async def main():
	try:
		screen_capture = ScreenCapture()
		await screen_capture()

		print("Press Ctrl+C to exit.")
		while True:
				time.sleep(1)  # Simulate main loop doing other tasks
	
	except KeyboardInterrupt:
		print("\nKeyboard interrupt received. Exiting...")

	finally:
		screen_capture.stop()

if __name__ == "__main__":
	asyncio.run(main())

   