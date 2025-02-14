import io
import os
import base64
import asyncio
import datetime
from collections import deque

import argparse

from PIL import Image
import dxcam

from google import genai
from google.genai import types

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

##########################################################################################
# EventLogger
#  - Periodically takes screenshots and sends it gemini to get a descripiton
#    of what's happening
#  - Logs these events to be labeled later on a noteworthiness scale
##########################################################################################
class EventLogger:
	def __init__(self, log_filepath, filtered_log_filepath, capture_fps, event_cooldown, event_duration, device_idx=0):
		self._log_filepath = log_filepath					# Filepath to log events to
		self._filtered_log_filepath = filtered_log_filepath # Filepath to log the filtered-out events to
		self._device_idx = device_idx						# The device weid we're taking screenshots from
		self._capture_fps = capture_fps						# How often we capture a frame
		self._event_cooldown = event_cooldown				# How many seconds in between events
		self._event_duration = event_duration				# How long we capture frames for before we ship it to Gemini

		self._dx_cam = None		   # Library we are using to capture our screen
		self._gemini_client = None # LLM we are using to describe the images
		self._sbert_mode = None    # Model we are using for sentence embeddings to check for similarity

			# Rolling buffer. Automatically deletes old frames when max_len is hit.
		self._frame_buffer = deque(maxlen= self._event_duration * self._capture_fps)
		self._frame_buffer_lock = asyncio.Lock()

			# Last captured frame. Stored because dxcam returns None if the frame was the same as the last one
		self._last_captured_frame = None

			# File handles for the event logs
		self._events_log = None
		self._filtered_events_log = None

			# The list of moment descriptions
		self._moment_description_list = list()
		self._moment_description_list_lock = asyncio.Lock()

			# The list of moment embeddings for the similarity check
		self._moment_description_embeddings = list()

	##########################################################################################
	# Starts resources
	##########################################################################################
	async def start(self):
		self._dx_cam = dxcam.create(device_idx=self._device_idx)
		self._gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
		self._sbert_model = SentenceTransformer('all-mpnet-base-v2') 
		
			# Ensures that the filepaths exists. Creates one if it doesn't
		log_dir = os.path.dirname(self._log_filepath)
		if not os.path.exists(log_dir):
			print(f"Log directory '{log_dir}' does not exist. Creating it.")
			
		os.makedirs(log_dir, exist_ok=True)

		filtered_log_dir = os.path.dirname(self._filtered_log_filepath)
		if not os.path.exists(filtered_log_dir):
			print(f"Filtered log directory '{filtered_log_dir}' does not exist. Creating it.")

		os.makedirs(filtered_log_dir, exist_ok=True)

			# Open the log files for reading and appending
		self._events_log = open(self._log_filepath, "a+")
		self._filtered_events_log = open(self._filtered_log_filepath, "a")

			# Move to the beginning of the file to read any existing logged events
		self._events_log.seek(0)
		for line in self._events_log:
			line = line.strip()
			if line:
				self._moment_description_list.append(line)

	##########################################################################################
	# Main loop. Captures frames periodically and compiles them into moments periodically
	##########################################################################################
	async def run(self):
		loop = asyncio.get_running_loop()
		next_run_time = loop.time()
		last_time_captured_moment = loop.time()

			# Main loop
		while True:
			asyncio.create_task(self.capture_frame())

				# Figure out how long to sleep
				# This ensures that we run capture exactly at every fps interval,
				# despite how long it takes to run the function.
			next_run_time += 1.0/self._capture_fps
			delay = next_run_time - loop.time()

				# We’re behind schedule, so sleep for 0 seconds
			if delay < 0:
				delay = 0

			await asyncio.sleep(delay)

				# Create an event if enough time has passed
			if loop.time() - last_time_captured_moment > self._event_cooldown:
				asyncio.create_task(self.get_moment_description())
				last_time_captured_moment = loop.time()

	##########################################################################################
	# Releases resources
	##########################################################################################
	async def stop(self):
		if self._dx_cam:
			await self._dx_cam.stop()

	##########################################################################################
	# Takes a screenshot of the screen and stores it in a PIL image,
	# then stores it in our frame buffer.
	# Currently overrides dxcam's empty frame when nothings changed.
	# We want this because we want to know if nothings changed from frame to frame.
	##########################################################################################
	async def capture_frame(self):
		timestamp = self.get_timestamp()
		screen_cap = self._dx_cam.grab()

		async with self._frame_buffer_lock:
				# If dxcam returns None, that means the last frame is exactly the same as the last one
			if screen_cap is not None:
				frame = {
					"image": Image.fromarray(screen_cap, mode="RGB"),
					"timestamp": timestamp
					}
				self._last_captured_frame = frame

				# Update timestamp even if it's the same frame
			else:
				frame = {
					"image": self._last_captured_frame["image"],
					"timestamp": timestamp
					}
				self._last_captured_frame = frame

			self._frame_buffer.append(frame)

	##########################################################################################
	# Helper function, converts PIL image to base64 text
	##########################################################################################
	def convert_PIL_to_base64(self, image):
		buffer = io.BytesIO()
		image.save(buffer, format="JPEG")
		return base64.b64encode(buffer.getvalue()).decode("utf-8")

	##########################################################################################
	# Asks Gemini for a description of the current moment, given a list of frames
	##########################################################################################
	async def get_moment_description(self):
		if self._frame_buffer == None or len(self._frame_buffer) == 0:
			print("Attempted to get description of empty list of frames!")
			return

		SYSTEM_MESSAGE = f"""
		You are a highly skilled visual analyst and event classifier.
		Your task is to provide a concise summary of the events depicted in computer screen capture sequences.

		**Summarize the events, user actions, and information presented on the screen within the captured timespan**.

		You will receive {len(self._frame_buffer)} consecutive timestamped screenshots.

		**Instructions:**

		1. Analyze the provided sequence of screenshots to understand the events, user actions, and information displayed on the screen over time.
		2. Based on your analysis, provide a very brief and concise summary of the key events that occurred in the sequence.

		**Context:** Computer Screen & Digital Interface (gameplay, UI).
		**Detail Level:** Focus on summarizing every event and change.
		**Sequence:** Pay attention to the temporal progression of events across the sequence.

		1. Understand that you are analyzing screenshots of a computer screen, specifically showing gameplay, software interfaces, or other digital content. Interpret the visuals within this context.
		2. Pay attention to User Interface (UI) elements, text, icons, menus, windows, and other interactive elements visible on the screen to understand events and user actions.
		3. When analyzing gameplay screenshots, consider game events, player actions, and game state changes.
		4. Emphasize the transitions and changes *between* screenshots to understand the progression of actions and information.
		5. You may include any speculations on what the user is doing or trying to do and on what is happening.

		**Important**: Do not mention that you are looking at frames, or screenshots, sequences, or images in your description.
		Just describe what's happening on the scene or screen, or describe what the user is doing.
		"""

			# Package the frames to send to Gemini
		content = []
		for idx, frame in enumerate(self._frame_buffer, start=1):
			base64_image = self.convert_PIL_to_base64(frame["image"])
			image_part = types.Part.from_bytes(data=base64_image, mime_type='image/jpeg')

			text_description = f'Frame {idx} occurring at timestamp {frame["timestamp"]}:'
			text_part = types.Part.from_text(text=text_description)

			content.append(types.Content(role="user", parts=[text_part, image_part]))

		print("Getting moment description...")

			# Clock to check runtime speed
		loop = asyncio.get_running_loop()
		current_time = loop.time()

			# Ship it!
		try:
			response = await self._gemini_client.aio.models.generate_content(
				model="gemini-2.0-flash",
				contents=content,
				config=types.GenerateContentConfig(
					system_instruction=SYSTEM_MESSAGE,
					temperature=1.0
					)
				)
			description = response.text

		except Exception as e:
			print(f"Error: {e}")

		print(f"Description generated: {description}")
		print(f"Time took to get moment description: {loop.time() - current_time}")

		async with self._moment_description_list_lock:
			is_similar, recent_desc, similarity_score = self.is_event_too_similar(description, self._moment_description_list, 0.7)

				# If the new event isn't too similar to any of our already recorded ones, record it
			if is_similar is False:
				self._moment_description_list.append(description)
				self._events_log.write(f"{description}\n")
				self._events_log.flush()
				
				# Otherwise, filter it out and log it in a filtered list
			else:
				print("\n***** [Description too similar to recent events. Filtering out!] *****\n")
				self._filtered_events_log.write(f"[{self.get_timestamp()}] - {description} ---- [TOO SIMILAR TO: {recent_desc} (Similarity Score: {similarity_score})]\n")
				self._filtered_events_log.flush()

	##########################################################################################
	# Gets the timestamp
	##########################################################################################
	def get_timestamp(self):
		time_stamp = datetime.datetime.now()
		time_stamp_string = time_stamp.strftime('%a %d %b %Y, %H:%M:%S.%f')
		return time_stamp_string

	##########################################################################################
	# Test if an event is too similar
	##########################################################################################
	def _is_event_too_similar(self, new_event_desc, recent_events, threshold):
		new_embedding = self._sbert_model.encode(new_event_desc) # Embed the new event

		for recent_desc in recent_events:
			recent_embedding = self._sbert_model.encode(recent_desc) # Embed the recent event
			similarity_score = cosine_similarity([recent_embedding], [new_embedding])[0][0] # Cosine Similarity

			if similarity_score >= threshold:
				return True, recent_desc, similarity_score  # Filter out (too similar)

		return False, None, None  # Keep (not too similar)

##########################################################################################
# Main
##########################################################################################
async def main():
	program_description = f"""
	Takes screenshots and asks Gemini for a description of what's happening.

	Arguments:
		--log_filepath (-l): Path to the log file.
		--filtered_log_filepath (-f): Path to the filtered log file.
		--capture_fps (-c): Frames per second for capturing.
		--event_seconds (-s): Duration of the event in seconds.
		--event_cooldown (-cd): Cooldown period before capturing another event.
		--idx_device (-i): Device index for dxcam (default: 0).
	"""
	parser = argparse.ArgumentParser(description=program_description)

		# Parse the arguments
	parser.add_argument("--log_filepath", "-l", type=str, help="Path to the log file", required=True)
	parser.add_argument("--filtered_log_filepath", "-f", type=str, help="Path to the filtered log file", required=True)
	parser.add_argument("--capture_fps", "-c", type=int, help="Frames per second for capturing", required=True)
	parser.add_argument("--event_seconds", "-s", type=int, help="Duration of the event in seconds", required=True)
	parser.add_argument("--event_cooldown", "-cd", type=int, help="Cooldown period before capturing another event", required=True)
	parser.add_argument("--idx_device", "-i", type=int, help="Device index for dxcam", required=False, default=0)

	args = parser.parse_args()

	print("Capturing at arg:", args.event_cooldown)
	print("Log file path:", args.log_filepath)
	print("Filtering similar events to:", args.filtered_log_filepath)
	print("Capturing at FPS:", args.capture_fps)
	print("Event duration (seconds):", args.event_seconds)
	print("Event cooldown (seconds):", args.event_cooldown)
	print("Capturing on device:", args.idx_device)

	event_logger = EventLogger(
		log_filepath=args.log_filepath,
		filtered_log_filepath=args.filtered_log_filepath,
		capture_fps=args.capture_fps,
		event_cooldown=args.event_cooldown,
		event_duration=args.event_seconds,
		device_idx=args.idx_device
	)

	try:
		print("Press Ctrl+C to exit.")
		await event_logger.start()
		await event_logger.run()

	except KeyboardInterrupt:
		print("\nKeyboard interrupt received. Exiting...")
	except Exception as e:
		print(f"Error: {e}")

	finally:
		print("Closing application...")
		if event_logger._events_log:
			event_logger._events_log.close()
		if event_logger._filtered_events_log:
			event_logger._filtered_events_log.close()

		await event_logger.stop()

if __name__ == "__main__":
	asyncio.run(main())