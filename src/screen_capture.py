import google.generativeai as genai
import dxcam
from PIL import Image, ImageDraw
import numpy as np
import base64
import io
import asyncio
import pyautogui
import helpers
import time
import os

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
				 temperature=1.0,  
				 moment_length=3,       # How many frames in a single moment
				 seconds_per_moment=4): # How many seconds is a moment?
		
			# Open up resources needed
		self._temperature = temperature
		self._cam = dxcam.create(device_idx=device_idx)
		self._genai = genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
		self._model = genai.GenerativeModel(model_name="gemini-2.0-flash-exp")

		self._moment_length = moment_length
		self._seconds_per_moment = seconds_per_moment

			# A frame is a list of dictionary objects that contain:
			# "image", "timestamp", "mouse_pos"
		self._last_captured_frame = None
		self._last_captured_frame_lock = asyncio.Lock()

			# A list of moment descriptions
			# A frame is a list of dictionary objects that contain:
			# "timestamp", "description" "summary"
		self._moment_description_list = []
		self._moment_description_list_lock = asyncio.Lock()

	##########################################################################################
	# Starts resources
	##########################################################################################
	async def start(self):
		pass

	##########################################################################################
	# Run coroutines
	##########################################################################################
	async def run(self):
		capture_task = asyncio.create_task(helpers.run_periodically(self._capture_moment, self._seconds_per_moment))
		await capture_task

	##########################################################################################
	# Releases resources
	##########################################################################################
	async def stop(self):
		#self._cam.release()
		#await self._genai.close()
		pass

	##########################################################################################
	# Coroutine to be called every frame. Number of frames in a second dependns on self._moment_length
	#  - See: https://stackoverflow.com/questions/37512182/how-can-i-periodically-execute-a-function-with-asyncio
	##########################################################################################
	async def _capture_moment(self):
			# A frame is a list of dictionary objects that contain:
			# "image", "timestamp", "mouse_pos"
		frames = []

			# Keep capturing frames until we have enough
		while len(frames) < self._moment_length:
				# Capture a frame, and then wait a set time
			time_between_frames = (1.0/self._moment_length) * self._seconds_per_moment
			res = await asyncio.gather(self._capture(), asyncio.sleep(time_between_frames))
			
				# Append the frame to the frames list
			frame = res[0]
			frames.append(frame)

			# If we have enough screenshots, create a moment and get its description
		moment_description = await self._get_moment_description(frames)

			# Put it in the list
		async with self._moment_description_list_lock:
			self._moment_description_list.append(moment_description)

		#print("Moment Description:\n", moment_description)

	##########################################################################################
	# Takes a screenshot of the screen and stores it in a PIL image. Returns the PIL image
	##########################################################################################
	async def _capture(self):
		screen_cap = self._cam.grab()
		#print("screencap")
		timestamp = helpers.get_timestamp()

			# If dxcam returns None, that means the last frame is exactly the same as the last one
		if screen_cap is not None:
			frame = {
				"image": Image.fromarray(screen_cap, mode="RGB"),
				"timestamp": timestamp,
				"mouse_pos": pyautogui.position()}
			
			async with self._last_captured_frame_lock:
				self._last_captured_frame = frame

			# Update timestamp even if it's the same frame
		else:
			async with self._last_captured_frame_lock:
				frame = {
					"image": self._last_captured_frame["image"],
					"timestamp": timestamp,
					"mouse_pos": self._last_captured_frame["mouse_pos"]}
				
				self._last_captured_frame = frame

		return frame

	##########################################################################################
	# Grabs the last moment description
	##########################################################################################
	def get_last_moment_description(self):
		return self._moment_description_list[-1]
	
	##########################################################################################
	# Asks GPT for a description of the current moment, given a list of frames
	##########################################################################################
	async def _get_moment_description(self, frames):
		if frames == None or len(frames) == 0:
			print("Attempted to get description of empty list of frames!")
			return
		
		SYSTEM_MESSAGE = f"""
		You are an AI vision model that analyzes sequences of images to provide an objective and detailed description of events occurring within a short time span. 
		You will receive {len(frames)} consecutive timestamped images taken within the timespan of approximately {self._seconds_per_moment} seconds.

		Your goal is to:
		- **Identify Movement & Actions:** Describe any noticeable motion, transitions, or object changes.
		- **Detect UI or Text Changes:** Note modifications in on-screen text, UI elements, notifications, or status bars.
		- **Explain Cause and Effect:** If an action leads to a reaction, describe the sequence logically.
		- **Track Environmental or Contextual Shifts:** If the setting or scene changes significantly, document what differs.

		Your response should be:
		- **Accurate and Objective:** Avoid assumptions beyond what is visible.
		- **Concise but Detailed:** Describe key details while avoiding unnecessary repetition.
		- **Structured and Organized:** Break down each frame when necessary, but also summarize the most relevant changes.
		- **Include timestamps:** Include timestamps of each frame in the response

		**DO NOT:**
		- Add humor, opinions, or personal interpretations.
		- Speculate beyond visible information.
		- Provide subjective analysis unless explicitly required by the context.

		Create a descriptive summary of events that occured. Put it at the end and label it as a summary.
		"""
		content = [SYSTEM_MESSAGE]

			# Ship all the frames to Gemini
		for idx, frame in enumerate(frames, start=1):
			base64_image = self._convert_PIL_to_base64(frame["image"])
	
			content.append(f'Frame {idx} occurring at timestamp {frame["timestamp"]}:')
			content.append({'mime_type':'image/jpeg', 'data': base64_image})

		#current_time = time.time()
		print("Getting moment description...")
		try:
			response = await self._model.generate_content_async(content)
			description = response.text

			#print("Moment description:", description)

				# Find the summary
			summary_idx = description.find("Summary")
			summary_idx = description.find("\n", summary_idx)
			summary = description[summary_idx:]

				# Create the moment
				# The moment's timestamp is when the first frame was captured
			moment = {"timestamp": frames[0]["timestamp"],
					  "description": description,
					  "summary": summary}

		except Exception as e:
			return f"Error: {e}"

		#print(moment["description"])
		#print("Time took to get moment description: ", time.time() - current_time)
		return moment
	
	##########################################################################################
	# Asks GPT what object we're hovering over
	##########################################################################################
	async def get_hovered_object(self):
		if self._last_captured_frame == None:
			print("No last frame to find hovered object!")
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

		content = [SYSTEM_MESSAGE, USER_MESSAGE]

		async with self._last_captured_frame_lock:
			image = self._last_captured_frame["image"]
			mouse_pos = self._last_captured_frame["mouse_pos"]

			# Paint a cursor marker
		image = self._add_circle_to_image(image, mouse_pos.x, mouse_pos.y)
		image = self._add_crosshair_to_image(image, mouse_pos.x, mouse_pos.y)

		base64_image = self._convert_PIL_to_base64(image)
		content.append({'mime_type':'image/jpeg', 'data': base64_image})

		try:
			response = await self._model.generate_content_async(content)
			description = response.text

			print("Hovered object:", description)
			return description
		except Exception as e:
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
		await screen_capture.stop()

if __name__ == "__main__":
	asyncio.run(main())