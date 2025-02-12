import dxcam
from PIL import Image, ImageDraw
import numpy as np
import base64
import io
import asyncio
import pyautogui
import time
import os
from google import genai
from google.genai import types
from collections import deque
import image_analysis as ima
import sys
import json

from yuto_kun import YutoKun
import helpers

##########################################################################################
# ScreenCapture
#  - Captures "moments" on the screen
#     - A moment is two frames taken a half a second apart.
#  - Utilizes OpenAI vision to describe the moment
#  - Catagorizes moments into levels of interestingness
##########################################################################################
class ScreenCapture():
	def __init__(self,
				 device_idx=0,             # Device we're capturing. 0 is main monitor.
				 capture_fps=4,            # How many frames we capture per second
				 max_frames_per_moment=16, # Maximum frames in a moment
				 buffer_length=60,  	   # How many frames are we storing for conte
				 event_cooldown=12,		   # How many frames after a moment is created until we can make another one
				 capture_period=10):       # If we haven't captured in (seconds), capture a moment       
		

			# Open up resources needed
		self._cam = dxcam.create(device_idx=device_idx)
		self._genai = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

		self._capture_fps = capture_fps
		self._max_frames_per_moment = max_frames_per_moment
		self._buffer_length = buffer_length
		self._event_cooldown = event_cooldown
		self._capture_period = capture_period

			# A frame is a list of dictionary objects that contain:
			# "image", "timestamp", "mouse_pos"
		self._last_captured_frame = None

			# Rolling buffer. Automatically deletes old frames when max_len is hit.
		self._frame_buffer = deque(maxlen=buffer_length)
		self._frame_buffer_lock = asyncio.Lock()

			# Relating to event capturing
		self._frames_past_event = 0
		self._num_frames_recorded = 0
		self._is_event_active = False
		self._event_start_frame = None
		self._event_end_frame = None
		self._event_lock = asyncio.Lock()
		self._event_cooldown_frames = 0

		self._last_time_captured_moment = time.time()

			# A list of moment descriptions
			# A frame is a list of dictionary objects that contain:
			# "timestamp", "description" "summary"
		self._moment_description_list = []
		self._moment_description_list_lock = asyncio.Lock()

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
		self._logger.info(f"Capturing frame every {1.0/self._capture_fps} seconds...")
		async with asyncio.TaskGroup() as tg:
			tg.create_task(helpers.run_periodically(self._capture, 1.0/self._capture_fps))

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

		await self._check_for_event()

	##########################################################################################
	# Coroutine to be called every frame capture. Checks if there's an event and then
	# records the frames as a single event
	##########################################################################################
	async def _check_for_event(self):
			# Need at least two frames to check for event
		if len(self._frame_buffer) < 2:
			return

			# Wait until event 
		if self._event_cooldown_frames > 0:
			self._event_cooldown_frames -= 1
			#print("event cooldown:", self._event_cooldown_frames)
			return
		
			# Grab last two frames
		async with self._frame_buffer_lock:
			current_frame = self._frame_buffer[-1]
			last_frame = self._frame_buffer[-2]

			# Histogram difference
		hist_diff = ima.color_histogram_difference(current_frame["image"], last_frame["image"])

			# Normalizing between 0, 50000 because testing showed that it was about the maximum value
		edge_change = ima.edge_feature_change(current_frame["image"], last_frame["image"])
		edge_change = helpers.normalize(edge_change, 0, 40000)

			# Calculate combined event score
		HIST_WEIGHT = 1.0
		EDGE_WEIGHT = 1.0
		combined_event_score = (HIST_WEIGHT * hist_diff) + (EDGE_WEIGHT * edge_change)
		#print("Checking for event score:", {combined_event_score})

		EVENT_SCORE_START_THRESHOLD = 0.6
		EVENT_SCORE_END_THRESHOLD = 0.1

		NUM_BORDER_FRAMES = 2

			# Make sure other tasks can't interfere while we're checking frames
			# Probably unnecessary tbh
		async with self._event_lock:
				# If we're not already in an event
			if self._is_event_active is False:
				is_capture_period_up = time.time() - self._last_time_captured_moment > self._capture_period

				if is_capture_period_up:
					self._logger.debug("Capture period up... Triggering event!")
					# If we reached the threshold or if the capture period is up, 
					#  and the frames past event is not 0, then we aren't still capturing frames from the last event and can start one
				if (combined_event_score >= EVENT_SCORE_START_THRESHOLD or is_capture_period_up) and self._frames_past_event == 0:
					self._is_event_active = True
					self._event_start_frame = last_frame
					self._logger.info("Event Triggered!")
					self._last_time_captured_moment = time.time()

					# If the event ended and we still need to get more frames, keep going
				elif 1 <= self._frames_past_event <= NUM_BORDER_FRAMES:
					#print("Getting border frame... ")
					self._frames_past_event += 1

					# If we've reached the number of border frames, then we can finalize and create a moment
				elif self._frames_past_event > NUM_BORDER_FRAMES:
			
						# Get indices of our moment.
					async with self._frame_buffer_lock:
						left_idx = self._frame_buffer.index(self._event_start_frame) - NUM_BORDER_FRAMES
						right_idx = self._frame_buffer.index(self._event_end_frame) + NUM_BORDER_FRAMES

							# Clamp to make sure we aren't out of bounds
						left_idx = max(0, left_idx)
						right_idx = min(self._buffer_length-1, right_idx)

						subset = list(self._frame_buffer)[left_idx:right_idx]
						self._logger.info(f"Creating moment with {len(subset)} frames!")
						helpers.fire_and_forget(self._get_moment_description, subset)

							# Reset 
						self._frames_past_event = 0
						self._event_start_frame = None
						self._event_end_frame = None

						self._event_cooldown_frames = self._event_cooldown

				# If we are in an event
			elif self._is_event_active is True:
					# If we've fallen below the threshold, or if we've hit the frame limit,
					# End the event, and start counting until we got our next border frames
				if combined_event_score <= EVENT_SCORE_END_THRESHOLD or self._num_frames_recorded >= self._max_frames_per_moment:
					self._is_event_active = False
					self._event_end_frame = current_frame
					self._frames_past_event = 1
					self._logger.debug("Event ended!")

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
			self._logger.error("Attempted to get description of empty list of frames!")
			return
		
		SYSTEM_MESSAGE = f"""
		You are a highly skilled visual analyst and event classifier. Your task is to provide a concise summary of the events depicted in computer screen capture sequences AND classify the noteworthiness and type of these events.

		Your objective is to analyze sequences of screenshots and:
		1. **Summarize the events**, user actions, and information presented on the screen within the captured timespan.
		2. **Classify the noteworthiness** of the summarized event.
		3. **Categorize the event type(s)**.

		You will receive {len(frames)} consecutive timestamped screenshots.

		**Instructions:**

		1. Analyze the provided sequence of screenshots to understand the events, user actions, and information displayed on the screen over time.
		2. Based on your analysis, provide a concise summary of the key events that occurred in the sequence.
		3. **Classify the noteworthiness of the summarized event** on a scale of 1 to 10, where 1 is 'not noteworthy' and 10 is 'highly noteworthy'.
		4. **Categorize the event into one or more relevant event types** from the following list: 'Gameplay Event', 'Chat Interaction', 'VTuber Action', 'Story/Lore Event', 'Technical Event', 'Donation/Subscription', 'Glitch/Unexpected', 'Other'. You can add more specific subtypes within these categories if relevant (e.g., 'Gameplay Event - Quest Completion').
		
		**Context:** Computer Screen & Digital Interface (gameplay, UI).
		**Detail Level:** Focus on summarizing every event and change.
		**Sequence:** Pay attention to the temporal progression of events across the sequence.
		**Noteworthiness Scale:** 1 (Not Noteworthy) - 10 (Highly Noteworthy). Consider factors like user interaction significance, plot progression, novelty, emotional impact.

		1. Understand that you are analyzing screenshots of a computer screen, specifically showing gameplay, software interfaces, or other digital content. Interpret the visuals within this context.
		2. Pay attention to User Interface (UI) elements, text, icons, menus, windows, and other interactive elements visible on the screen to understand events and user actions.
		3. When analyzing gameplay screenshots, consider game events, player actions, and game state changes.
		4. Emphasize the transitions and changes *between* screenshots to understand the progression of actions and information.
		5. You may include any speculations on what the user is doing or trying to do and on what is happening.
		6. **For Noteworthiness Classification:** Consider events like level completion, significant chat interactions (donations, new subscribers, important questions), story progression, unexpected glitches, and emotional reactions as more noteworthy. Routine actions or minor changes are less noteworthy.
		
		**Output Format:**
		**IMPORTANT: Your response MUST be valid JSON.**  The JSON output should conform to the schema provided in the API request.  
		It must be a JSON object with the following keys: `timestamp`, `"summary"`, `"noteworthiness"`, and `"event_types"`.

		For example, a valid JSON response would look like this:
		```json
		{{
		"timestamp": "...",
		"summary": "...",
		"noteworthiness": ...,
		"event_types": ["...", "..."],
		"reasoning": "..."
		}}
		"""
			# Output schema that Gemini must follow
		response_schema = {
		"type": "object",
		"properties": {
			"timestamp": {
				"type": "string",
				"description": "The timestamp of the first frame"
			},
			"summary": {
				"type": "string",
				"description": "A concise and descriptive summary of the events depicted in the screen capture sequence."
			},
			"noteworthiness": {
				"type": "integer",
				"description": "Noteworthiness score of the event (1-10, 10 being highly noteworthy).",
				"minimum": 1,
				"maximum": 10
			},
			"event_types": {
				"type": "array",
				"description": "List of event types that best categorize the event.",
				"items": {
					"type": "string",
					"description": "An event type category (e.g., 'Gameplay Event', 'Story/Lore Event')."
				}
			},
			"reasoning": {
				"type": "string",
				"description": "Short explanation of the classification and summary choices (optional)."
			}
		},
		"required": [
			"timestamp",
			"summary",
			"noteworthiness",
			"event_types"
		]
		}

			# Ship all the frames to Gemini
		content = []
		for idx, frame in enumerate(frames, start=1):
			base64_image = self._convert_PIL_to_base64(frame["image"])
			image_part = types.Part.from_bytes(data=base64_image, mime_type='image/jpeg')

			text_description = f'Frame {idx} occurring at timestamp {frame["timestamp"]}:'
			text_part = types.Part.from_text(text=text_description) 

			#print("Appending frame", {idx})
			content.append(types.Content(role="user", parts=[text_part, image_part]))
		
		current_time = time.time()
		print("Getting moment description...")
		try:
			response = await self._genai.aio.models.generate_content(
				model="gemini-2.0-flash-exp",
				contents=content,
				config=types.GenerateContentConfig(
					system_instruction=SYSTEM_MESSAGE,
					response_mime_type="application/json"
					)
				)
			
			description = json.loads(response.text)

		except Exception as e:
			print(f"Error: {e}")

		print(description)
		self._logger.debug(f"Time took to get moment description: {time.time() - current_time}")

			# **(...): The double asterisk ** is the dictionary unpacking operator. 
			# When you unpack a dictionary inside another dictionary literal, 
			# it merges the key-value pairs from the unpacked dictionary into the surrounding dictionary.
		await YutoKun.get_instance().give_context(
					source=__name__,
					content=description['summary'],
					data_type="event",
					timestamp=description['timestamp'],
					metadata={
						"noteworthiness": description['noteworthiness'],
						"event_types": description['event_types'],
						**({"reasoning": description["reasoning"]} if "reasoning" in description else {})
					}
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
				model="gemini-1.5-flash-8b",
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