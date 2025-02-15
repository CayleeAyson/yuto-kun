import io
import os
import re
import base64
import asyncio
import textwrap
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
	def __init__(self, 
				 log_filepath="./events.log", 
				 filtered_log_filepath=None, 
				 collected_log_filepath=None, 
				 capture_fps=4, 
				 event_cooldown=2, 
				 event_duration=3, 
				 device_index=0):

		self._log_filepath = log_filepath                     # Filepath to log events to
		self._filtered_log_filepath = filtered_log_filepath   # Filepath to log the filtered out events in a human-readable form
		self._collected_log_filepath = collected_log_filepath # Filepath to log the collected events in a human-readable form
		self._device_index = device_index                     # The device id we're taking screenshots from
		self._capture_fps = capture_fps                       # How often we capture a frame
		self._event_cooldown = event_cooldown                 # Seconds between events
		self._event_duration = event_duration                 # Duration (in seconds) to capture frames before shipping to Gemini

		self._dx_cam = None          # Library used to capture our screen
		self._gemini_client = None   # LLM client used to describe the images
		self._sbert_mode = None      # Model for sentence embeddings to check for similarity

			# Rolling buffer. Automatically deletes old frames when max_len is hit.
		self._frame_buffer = deque(maxlen=self._event_duration * self._capture_fps)
		self._frame_buffer_lock = asyncio.Lock()

			# Last captured frame. Stored because dxcam returns None if the frame is the same as the last one.
		self._last_captured_frame = None

			# File handles for the event log (contains the events to be labeled)
		self._events_log = None

			# File handles for the collected/filtered event logs.
			# Human-readable logs with debugging/meta info, such as similarity scores.
		self._filtered_events_log = None 
		self._collected_events_log = None

			# The list of moment descriptions, including sentence embeddings.
			# This is a list of dictionary objects.
		self._event_list = list()
		self._event_list_lock = asyncio.Lock()

	##########################################################################################
	# Starts resources
	##########################################################################################
	async def start(self):
		self._dx_cam = dxcam.create(device_idx=self._device_index)
		self._gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
		self._sbert_model = SentenceTransformer('all-mpnet-base-v2') 
		
			# Check if our event log exists. If not, create it and open it for writing 
		if not os.path.exists(self._log_filepath): 
			print(f"Log filepath '{self._log_filepath}' does not exist. Creating it now...")
			log_dir = os.path.dirname(self._log_filepath)
			os.makedirs(log_dir, exist_ok=True)
			
			self._events_log = open(self._log_filepath, "a")

			# If it does, open it for writing and reading and then embed the events to compare to future ones
		else:
			self._events_log = open(self._log_filepath, "a+")
			self._events_log.seek(0)

			for line in self._events_log:
				line = line.strip()
				if line:
					new_embedding = self._sbert_model.encode(line)
					self._event_list.append({"description": line, "embedding": new_embedding})

			# If we supplied a filepath, check if the collected log file exists. Create the directory if it doesnt exist.
		if self._collected_log_filepath is not None:
			if not os.path.exists(self._collected_log_filepath):
				print(f"Filtered log filepath '{self._collected_log_filepath}' does not exist. Creating it now...")
				collected_log_dir = os.path.dirname(self._collected_log_filepath)
				os.makedirs(collected_log_dir, exist_ok=True)

				# Open the log for collected events for writing. Creates file if it doesn't exist.
			self._collected_events_log = open(self._collected_log_filepath, "a")

			# If we supplied a filepath, check if the filtered log file exists. Create the directory if it doesnt exist.
		if self._collected_log_filepath is not None:
			if not os.path.exists(self._filtered_log_filepath):
				print(f"Filtered log filepath '{self._filtered_log_filepath}' does not exist. Creating it now...")
				filtered_log_dir = os.path.dirname(self._filtered_log_filepath)
				os.makedirs(filtered_log_dir, exist_ok=True)

				# Open the log for filtered events for writing. Creates file if it doesn't exist.
			self._filtered_events_log = open(self._filtered_log_filepath, "a")

	##########################################################################################
	# Main loop. Captures frames periodically and compiles them into moments periodically
	##########################################################################################
	async def run(self):
		loop = asyncio.get_running_loop()
		next_run_time = loop.time()
		last_time_captured_moment = loop.time()

			# Main loop
		while True:
			asyncio.create_task(self._capture_frame())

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
				asyncio.create_task(self._get_moment_description())
				last_time_captured_moment = loop.time()

	##########################################################################################
	# Releases resources
	##########################################################################################
	def stop(self):
		if self._dx_cam:
			self._dx_cam.stop()

	##########################################################################################
	# Takes a screenshot of the screen and stores it in a PIL image,
	# then stores it in our frame buffer.
	# Currently overrides dxcam's empty frame when nothings changed.
	# We want this because we want to know if nothings changed from frame to frame.
	##########################################################################################
	async def _capture_frame(self):
		timestamp = self._get_timestamp()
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
	# Asks Gemini for a description of the current moment, given a list of frames
	##########################################################################################
	async def _get_moment_description(self):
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
		Just describe what's happening on the scene or screen and/or describe what the user is doing.
		"""

			# Package the frames to send to Gemini
		content = []
		for idx, frame in enumerate(self._frame_buffer, start=1):
			base64_image = self._convert_PIL_to_base64(frame["image"])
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

				#  Remove whitespace and random newlines
			description = response.text.replace("\n", " ")
			description = description.strip() 

		except Exception as e:
			print(f"Error: {e}")

		print(f"Description generated!")
		print(f"Time took to get moment description: {loop.time() - current_time}\n")

		timestamp = self._get_timestamp()

		async with self._event_list_lock:
			is_similar, new_event, similar_event, similarity_score, event_index = self._is_event_too_similar(description, 0.7)
			formatted_index = str(event_index).zfill(4)
		
				# If there's at least one other event to compare the new event to:
			if similar_event is not None:
					# Put each sentence into a new line for human readability
				description_with_new_lines = description
				description_with_new_lines = re.sub(r'(?<=[.!?])\s+', '\n', description_with_new_lines)
				description_with_new_lines = textwrap.dedent(description_with_new_lines)

				similiar_event_description = similar_event["description"]
				similiar_event_description = re.sub(r'(?<=[.!?])\s+', '\n', similiar_event_description)
				similiar_event_description = textwrap.dedent(similiar_event_description)

					# Create the human-readable string to log.
				log_string = textwrap.dedent(f"""\
[{timestamp}] -
{description_with_new_lines}

[ * Highest scoring event {formatted_index} * ] -
{similiar_event_description}

	- Similarity Score: {similarity_score}
*********************************************************************************************************

""")

				# If the new event isn't too similar to any of our already recorded ones:
			if is_similar is False:
				print("***** [Collected Event!] *****")
	
					# Record event in our unformatted event list that we plan to label
				self._event_list.append(new_event)
				self._events_log.write(f"{description}\n")
				self._events_log.flush()

					# If there's at least one other event to compare the new event to, log the highest scoring event
				if similar_event is not None:
					self._collected_events_log.write(log_string)
					self._collected_events_log.flush()

				# IF the new event is too similar to any of our already recorded ones:
			else:
				print("***** [Description too similar to recent events. Filtering out!] *****")

					# If there's at least one other event to compare the new event, log the first event found that passes the threshold
				if similar_event is not None:
					self._filtered_events_log.write(log_string)
					self._filtered_events_log.flush()

			print(f"{description}\n")

	##########################################################################################
	# Helper function, converts PIL image to base64 text
	##########################################################################################
	def _convert_PIL_to_base64(self, image):
		buffer = io.BytesIO()
		image.save(buffer, format="JPEG")
		return base64.b64encode(buffer.getvalue()).decode("utf-8")
	
	##########################################################################################
	# Gets the timestamp
	##########################################################################################
	def _get_timestamp(self):
		time_stamp = datetime.datetime.now()
		time_stamp_string = time_stamp.astimezone(datetime.timezone.utc).isoformat()
		return time_stamp_string

	##########################################################################################
	# Test if an event is too similar to any of our stored events
	# Returns:
	#  1. Whether or not the event is similar
	#  2. The new event (contains description and embedding)
	#  3. The first similar event to be found (If the event is too similar, 
	#     otherwise returns the event with the highest similarity score. None if there is nothing to compare to)
	#  4. The similarity score (If the event is too similar, 
	#	  otherwise, returns the highest similarity score. 0 if there is nothing to compare to)
	#  5. The event index for logging (If the event is too similar, 
	#     otherwise returns the index with the highest similarity score. -1 if there is nothing to compare to)
	##########################################################################################
	def _is_event_too_similar(self, new_event_desc, threshold):
		new_embedding = self._sbert_model.encode(new_event_desc) # Embed new event description
		new_event = {"description": new_event_desc, "embedding": new_embedding}

		most_similar_event = None
		highest_similarity_score = 0.0
		index_of_most_similar_event = None

		for idx, event in enumerate(self._event_list):
			embedding_to_compare = event["embedding"]
			similarity_score = cosine_similarity([embedding_to_compare], [new_embedding])[0][0] # Cosine Similarity

			if highest_similarity_score < similarity_score:
				most_similar_event = event
				highest_similarity_score = similarity_score
				index_of_most_similar_event = idx

				 # Filter out (too similar)
			if similarity_score >= threshold:
				return True, new_event, event, similarity_score, idx 

			 # Keep (not too similar)
		return False, new_event, most_similar_event, highest_similarity_score, index_of_most_similar_event

##########################################################################################
# Main
##########################################################################################
async def main():
	program_description = f"""
	Takes screenshots and asks Gemini for a description of what's happening.

	Arguments:
		--log_filepath (-l): Path to the log file.
		--collected_log_filepath (-cl): Path to the collected human-readable log file. Won't log if no filepath is provided.
		--filtered_log_filepath (-fl): Path to the filtered human-readable log file. Won't log if no filepath is provided.
		--capture_fps (-fps): Frames per second for capturing.
		--event_seconds (-s): Duration of the event in seconds.
		--event_cooldown (-cd): Cooldown period before capturing another event.
		--device_index (-d): Device index for dxcam (default: 0).
	"""
	parser = argparse.ArgumentParser(description=program_description)

		# Parse the arguments
	parser.add_argument("--log_filepath", "-l", type=str, default="./events.log", help="Path to the log file", required=False)
	parser.add_argument("--capture_fps", "-fps", type=int, default=4, help="Frames per second for capturing", required=False)
	parser.add_argument("--event_seconds", "-s", type=int, default=3, help="Duration of the event in seconds", required=False)
	parser.add_argument("--event_cooldown", "-cd", type=int, default=2, help="Cooldown period before capturing another event", required=False)
	parser.add_argument("--device_index", "-d", type=int, help="Device index for dxcam. (Which monitor are we recording? Main monitor is 0)", required=False, default=0)

	parser.add_argument("--collected_log_filepath", "-cl", type=str, default=None, 
					 help="Path to the collected log human-readable file. Won't log if no filepath is provided.", required=False)
	
	parser.add_argument("--filtered_log_filepath", "-fl", type=str, default=None, 
					 help="Path to the filtered human-readable log file. Won't log if no filepath is provided.", required=False)
	

	args = parser.parse_args()

	print("Starting event collector...")
	print("Capturing at arg:", args.event_cooldown)
	print("Event log:", args.log_filepath)
	print("Logging collected events to:", args.filtered_log_filepath)
	print("Logging filtered events to:", args.filtered_log_filepath)
	print("Capturing at FPS:", args.capture_fps)
	print("Event duration (seconds):", args.event_seconds)
	print("Event cooldown (seconds):", args.event_cooldown)
	print("Capturing on device:", args.device_index)
	print("\n")

	event_logger = EventLogger(
		log_filepath=args.log_filepath,
		filtered_log_filepath=args.filtered_log_filepath,
		collected_log_filepath=args.collected_log_filepath,
		capture_fps=args.capture_fps,
		event_cooldown=args.event_cooldown,
		event_duration=args.event_seconds,
		device_index=args.device_index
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
		if event_logger._collected_events_log:
			event_logger._collected_events_log.close()

		event_logger.stop()

if __name__ == "__main__":
	asyncio.run(main())