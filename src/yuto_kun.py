import asyncio
import helpers
import os
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
	sys.stdout.reconfigure(encoding='utf-8')

from google import genai
from google.genai import types

import helpers
from enum import Enum
from enum import StrEnum
from typing import Tuple, Union
import re

from datetime import datetime

import prompts.prompts as prompts
from text_analysis import TextAnalysis
from speech_synthesis import SpeechSynthesizer
from vtube_client import VTubeClient
from vector_database import VectorDatabase

from collections import deque
from datetime import date
import torch
##########################################################################################
# Yuto Kun
#  - Container for all the different modules. Runs everything
##########################################################################################
class YutoKun():
	_instance = None

	def __new__(cls, *args, **kwargs):
		if cls._instance is None:
			cls._instance = super().__new__(cls)

		return cls._instance

	@classmethod
	def get_instance(cls):
		return cls._instance
	
	##########################################################################################
	# Constructor
	##########################################################################################
	def __init__(self, will_create_memories=True): 
		if getattr(self, '_initialized', False):
			return
			
			# The main LLM client
		self._gemini = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

			# Yuto's context
		self._entire_history = []  # History of everything
		self._message_history = deque(maxlen=20) # Context window of recent events and chats
		self._message_history_lock = asyncio.Lock()
		self._entire_message_history = [] # History of all the messages sent to Yuto (events and chats)
		self._entire_message_history_lock = asyncio.Lock()
		
		self._event_history = deque(maxlen=20) # A history of events. Used to compare similar events
		self._event_history_lock = asyncio.Lock()

		self._current_webcam_description = None

			# Thresholds
		self.EVENT_SIMILARITY_THRESHOLD = 0.60
		self.FACT_SIMILARITY_THRESHOLD = 0.60
		self.MEMORY_SIMILARITY_THRESHOLD = 0.75

		self.IDLE_TIME_LIMIT = 30
		self.MEMORY_SAVE_TIME = 300 # How long untill we summarize past events into a memory (5 minutes)

		self.EVENT_RECORD_THRESHOLD = 3 # Record to message history
		self.EVENT_REACT_THRESHOLD = 4 # React to event
		self.EVENT_MEMORY_THRESHOLD = 5 # Threshold to save to memory

			# Yuto's state
		self._is_speaking = False
		self._is_emoting = False
		self._is_sleeping = False
		self._is_running_command = False

		self._time_since_last_response = 0

		self._twilli_is_speaking = False

			# Yuto's commands
		self.describe_screen = None
		self.get_hovered_object = None

			# Yuto's avatar features
		self._speech_synthesizer = SpeechSynthesizer()
		self._vtube_client = VTubeClient("ws://localhost:8001")

			# Helpers
		self._text_analysis = TextAnalysis()
		self._vector_database = VectorDatabase()

		self._will_create_memories = will_create_memories # So we can test stuff without making lots of dumb memories lol
		self._message_history_file = None
		self._message_turn_history_file = None # For possible training later. We record the entire prompt each turn and response

		self._initialized = True
		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

	##########################################################################################
	# Starts up all the modules
	##########################################################################################
	@helpers.log_start
	async def start(self):
		try:
			today = date.today().strftime("%m-%d-%Y")
			os.makedirs(f"./logs/{today}", exist_ok=True)
			self._message_history_file = open(f"./logs/{today}/{today}-message_history.log", "a", encoding="utf-8")
		except Exception as e:
			self._logger.error(f"Failed to open chat history file: {e}")
	
		try:
			today = date.today().strftime("%m-%d-%Y")
			os.makedirs(f"./logs/{today}", exist_ok=True)
			self._message_turn_history_file = open(f"./logs/{today}/{today}-message_turn_history.log", "a", encoding="utf-8")
		except Exception as e:
			self._logger.error(f"Failed to open chat history file: {e}")

		async with asyncio.TaskGroup() as tg:
			tg.create_task(self._vtube_client.authenticate_and_connect())
			tg.create_task(self._vector_database.start())
			tg.create_task(self._speech_synthesizer.start())
		
		last_memory = await self._vector_database.retrieve_last_memory()

		if last_memory is not None:
			await self._save_message("Here is the last thing you remember before being turned on:\n" + last_memory['text'])

	##########################################################################################
	# Main loop
	##########################################################################################
	async def run(self):
		async with asyncio.TaskGroup() as tg:
			tg.create_task(helpers.run_periodically(self._check_idle_response, 5.0, 5.0))

			await asyncio.sleep(self.MEMORY_SAVE_TIME)
			tg.create_task(helpers.run_periodically(self._save_to_memories, self.MEMORY_SAVE_TIME))

	##########################################################################################
	# Stops all the modules
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		await self._save_to_memories()
		await self._speech_synthesizer.stop()
		await self._vtube_client.close_web_socket()
		await self._vector_database.stop()
		self._message_history_file.close()
		self._message_turn_history_file.close()

	##########################################################################################
	# Gives Yuto context information.
	# Takes input from all the sources and puts it in a standard format
	# Keeps track of context and triggers a response if input meets certain criteria
	#  - source: module name
	#  - content: data
	#  - data_type: "chat", "event"
	#  - timestamp: the timestamp
	#  - metadata: "noteworthiness", "event_type", "event_summary", "reasoning", 'intent'
	##########################################################################################
	async def give_context(self, source:str, content, data_type:str, timestamp=helpers.get_timestamp(), metadata=None):
		data = {
			"source": source,
			"content": content,
			"data_type": data_type,
			"timestamp": timestamp,
			"metadata": metadata if metadata else {}
		}
		self._entire_history.append(data)

		timer = helpers.get_timer()

		if source == "voice_recorder":
			await self._process_voice_recorder_input(data)
			self._logger.info(f"Time taken to process voice recorder: {timer.get_time_elapsed()}")

		elif source == "screen_capture":
			await self._process_screen_capture_input(data)
			self._logger.debug(f"Time taken to process screen capture: {timer.get_time_elapsed()}")
			
		elif source == "webcam_capture":
			await self._process_webcam_capture_input(data)
			self._logger.debug(f"Time taken to process webcam capture: {timer.get_time_elapsed()}")

	##########################################################################################
	# Create a message and adds the relevent memories and moods to be sent to gemini
	# 	- message: message contents.
	# 	- message_type: message type, either "CHAT" or "EVENT"
	#   - relevant_events: memories that are relevant to the chat or event
	##########################################################################################
	def _create_relevant_stuff(self, relevant_memories:list[str]=[], relevant_facts:list[str]=[]) -> str:
		full_message = ""

			# Append memories
		for memory in relevant_memories:
			full_message += "[MEMORY] " + str(memory) + "\n"

			# Append facts
		for fact in relevant_facts:
			full_message += "[FACT] " + str(fact) + "\n"
			
		if self._current_webcam_description is not None:
			full_message += "[WEBCAM] " + self._current_webcam_description + "\n"

		if full_message == "":
			return None
		else:
			return full_message

	##########################################################################################
	# Triggers a response using the current message history
	# 	- message (optional): a message to temporarily append to the context before
	# 						  sending it off
	#	returns yuto's chat
	##########################################################################################
	async def _trigger_response(self, message=None, relevant_stuff:str=None, run_command=None, wait_till_done_speaking=False):
		self._time_since_last_response = 0

		if run_command is not None:
			self._logger.info(f"Running command: {run_command.__name__}")
			self._is_running_command = True
			
			message = await run_command()
			await self._speech_synthesizer.wait_till_done_speaking()

			self._is_running_command = False

		if self._is_running_command is True or self._is_speaking is True:
			if wait_till_done_speaking is True:
				await self._speech_synthesizer.wait_till_done_speaking()
			else:
				self._logger.info(f"Tried to trigger a response, but Yuto-Kun is speaking or running a command!")
				return None

		self._is_speaking = True
		self._logger.info(f"\nSending Message:\n{message}")


		timer = helpers.get_timer()
			# Lock the message history down because we want to respond to the last message
		async with self._message_history_lock:
				# If no message, just trigger a response with whatever is in the message history
			contents = []
			if relevant_stuff is not None:
				contents.append(relevant_stuff)
			
			contents.extend(list(self._message_history))
			
			if message is not None:
				contents.append(message)

			self._logger.debug("Sending contents to Gemini:")
			for content in contents:
				self._logger.debug(content)

			response = await self._gemini.aio.models.generate_content(
				model='gemini-2.0-flash',
				contents=contents,
				config=types.GenerateContentConfig(system_instruction=prompts.YUTO_KUN)
			)
			text_response = response.text

			try:
				self._logger.info(f"Time taken: {timer.get_time_elapsed()} - Got Response:\n{text_response}")
			except UnicodeEncodeError:
				# Fall back to ASCII with replacement for characters that can't be encoded
				ascii_text = text_response.encode('ascii', 'replace').decode('ascii')
				self._logger.info(f"Time taken: {timer.get_time_elapsed()} - Got Response (non-ASCII chars replaced):\n{ascii_text}")

				# Extract emotes from message
			emotes = re.findall(r'\[EMOTE:\s*[^\]]+\]', text_response)
			text_response = re.sub(r'\[EMOTE:\s*[^\]]+\]', '', text_response).strip()
			self._logger.debug(f"Emotes: {emotes}")

				# Remove "Yuto-kun:" from the generated response text
			text_response = text_response.replace("Yuto-kun:", "")
			text_response = text_response.replace(">", "")
			text_response = re.sub(r'\s{2,}', ' ', text_response)
			text_response = text_response.strip()
			
				# Trigger avatar responses
			helpers.fire_and_forget(self._speech_synthesizer.synthesize_speech, text_response)
			helpers.fire_and_forget(self._await_speech_to_text)
			helpers.fire_and_forget(self._animate_vtuber, emotes)

			if "[COMMAND_GET_HOVERED_OBJECT]" in text_response:
				#text_response = text_response.replace("[COMMAND: DESCRIBE_SCREEN]", "").strip()
				helpers.fire_and_forget(self._trigger_response, run_command=self.get_hovered_object, wait_till_done_speaking=True)

			elif "[COMMAND_SLEEP]" in text_response:
				await self._speech_synthesizer.wait_till_done_speaking()
				await self.wait_till_done_emoting()

				self._is_sleeping = True
				self._logger.info("** [Yuto-kun put himself to sleep!] **")
				await self._vtube_client.set_expression("sleepy")

			elif "[COMMAND_WAKE_UP]" in text_response:
				self._is_sleeping = False
				self._logger.info("** [Yuto-kun woke up!] **")

		return text_response

	##########################################################################################
	# Process voice_recorder input
	##########################################################################################
	async def _process_voice_recorder_input(self, data):
			# Check if it's a message to let us know we started speaking
		if data["content"] == "[START]":
			self._logger.info("Twilli is speaking!")
			self._twilli_is_speaking = True
			return
		else:
			self._logger.info("Twilli stopped speaking!")
			self._twilli_is_speaking = False
			
		memories = []
		facts_to_send = []
		new_chat = "Twilli: " + data["content"]

		timer = helpers.get_timer()
		async with asyncio.TaskGroup() as tg:
			fact_task = tg.create_task(self._get_relevant_facts(new_chat))
			memories_task = tg.create_task(self._get_relevant_memories(new_chat))
			target_task = tg.create_task(self._gemini.aio.models.generate_content(
				model='gemini-2.0-flash',
				contents=list(self._message_history) + [new_chat],
				config=types.GenerateContentConfig(system_instruction=prompts.SPEAKING_TARGET))	
				)

		response = await target_task
		self._logger.info(f"Time taken to categorize message direction: {timer.get_time_elapsed()} - Message categorized as being directed at: {response.text}")

		facts_to_send = await fact_task
		memories = await memories_task
		

			# [TODO]:
			# Find relevant memories, might aid in determining will_respond
			###################################################################
		directed_at = response.text.strip()
		will_respond = False

		if directed_at == "[YUTO]": # Always respond to direct messages
			will_respond = True

		elif directed_at == "[NOBODY]": # Decide based on sentiment, cooldown period, manual probability scores
			will_respond = True

			# Decide based on how much Yuto wants to interject
			#  - Things that conflict with his bliefs
			#  - Related to his favorite topics
		elif directed_at == "[CHAT]":
			for fact in facts_to_send: # Basic check to see if fact is about him
				if "categories" in fact and "yuto-kun" in fact["categories"]:
					will_respond = True
	
			# Decide based on how much Yuto wants to interject
			#  - Things that conflict with his beliefs
			#  - Related to his favorite topics
			#  - Maybe boredom? If a conversation drags on
		elif directed_at == "[PERSON]":
			for fact in facts_to_send: # Basic check to see if fact is about him
				if "categories" in fact and "yuto-kun" in fact["categories"]:
					will_respond = True

		else: # Not a valid response
			directed_at = "[INVALID SPEAKING TARGET]"
			self._logger.warning("Message directed at an Invalid speaking target")

		self._logger.info(f"Message directed at: {directed_at}. Yuto-kin responds: {will_respond}")

		if will_respond is True:
			message = "[CHAT] " + new_chat
			relevant_stuff = self._create_relevant_stuff(memories, facts_to_send)
			response = await self._trigger_response(message, relevant_stuff)

				# Append our chat, then Yuto's chat
			await self._save_message(message, data["timestamp"])

			if response is not None:
				response = response.strip()
				await self._save_message("Yuto-kun: " + response, data["timestamp"])
				await asyncio.to_thread(self._save_turn, relevant_stuff)

		else: # Just append our chat
			await self._save_message(new_chat, data["timestamp"])

	##########################################################################################
	# Process screen_capture events
	##########################################################################################
	async def _process_screen_capture_input(self, data):
		timer = helpers.get_timer()

			# Classify event noteworthiness
		classify_task = asyncio.create_task(
			self._gemini.aio.models.generate_content(
				model='gemini-2.0-flash',
				contents=data["content"],
				config=types.GenerateContentConfig(system_instruction=prompts.EVENT_CLASSIFIER)
			)
		)
			# Embed new event description and check similarity
		new_embedding = await self._text_analysis.embed(data["content"])

		self._logger.debug(f"Checking event for similarity: {data['content']}\nSummary: {data['metadata']['event_summary']}")
		is_similar = self._is_event_too_similar(new_embedding)

		response = await classify_task
		rating = int(response.text)

		self._logger.debug(f"Event rated as: {rating}")
		self._logger.debug(f"Time took to classify evebnt: {timer.get_time_elapsed()}")

		if rating >= self.EVENT_RECORD_THRESHOLD: # Append to message history without subtracting RATING
			await self._save_message("[EVENT] " + data["content"], data["timestamp"], rating)

			# Create new event
		if is_similar is True:
			#self._logger.debug(f"Similar event occured! Subtracting worthiness rating")
			#rating -= 1
				# Put a blank event so that the similar events can roll out of the deque
			new_event = {"timestamp": data["timestamp"], 
				"description": None,
				"event_summary": None,
				"embedding": None,
				"noteworthiness": None}

			self._event_history.append(new_event)
			
		else: 
			new_event = {"timestamp": data["timestamp"], 
				"description": data["content"],
				"event_summary": data["metadata"]["event_summary"],
				"embedding": new_embedding,
				"noteworthiness": rating}
			
			self._event_history.append(new_event)

		if rating >= self.EVENT_REACT_THRESHOLD:
			facts_to_send = []
			memories = []
			async with asyncio.TaskGroup() as tg:
				facts_task = tg.create_task(self._get_relevant_facts(data["content"]))
				memories_task = tg.create_task(self._get_relevant_memories(data["content"]))

			facts_to_send = await facts_task
			memories = await memories_task

			response = None
			message = "[EVENT] " + data["content"]
			relevant_stuff = self._create_relevant_stuff(memories, facts_to_send)

			if self._twilli_is_speaking is True:
				self._logger.info("Twilli is speaking! Not processing screen capture")
			else:
				response = await self._trigger_response(message, relevant_stuff)

			if response is not None:
				response_message = "Yuto-kun: " + response.strip()
				await self._save_message(response_message, data["timestamp"])
				await asyncio.to_thread(self._save_turn, relevant_stuff)

	##########################################################################################
	# Process webcam events
	##########################################################################################
	async def _process_webcam_capture_input(self, data):
		self._current_webcam_description = data["content"]

	##########################################################################################
	# Sets is_speaking while speech_to_text is playing
	##########################################################################################
	async def _await_speech_to_text(self):
		print("Yuto-kun is speaking!")
		self._is_speaking = True
		
		await self._speech_synthesizer.wait_till_done_speaking()

		print("Yuto-kun stopped speaking!")
		self._is_speaking = False

		self._time_since_last_response = 0

	##########################################################################################
	# Checks if we've been idling and then triggers a response
	##########################################################################################
	async def _check_idle_response(self, tick_time):
		if self._is_sleeping is True:
			return

		self._time_since_last_response += tick_time

		if self._time_since_last_response > self.IDLE_TIME_LIMIT:
			self._logger.info("Triggering Idle Response!")
			event_text = f"Nothing has happened for {self._time_since_last_response} seconds."

			message = "[EVENT] " + event_text
			response = await self._trigger_response(message)

			await self._save_message(message, timestamp=helpers.get_timestamp(), noteworthiness=1)

			if response is not None:
				await self._save_message("Yuto-kun: " + response, timestamp=helpers.get_timestamp())
				await asyncio.to_thread(self._save_turn)
				self._logger.info(f"Yuto-kun: {response}")
		else:
			return
	
	def check_if_sleeping(self):
		return self._is_sleeping

	##########################################################################################
	# Animate the VTuber based on the emotes from a response
	##########################################################################################
	async def _animate_vtuber(self, emote):
		if emote is None:
			return

		self._is_emoting = True
		for emote in emote:
			emote = emote.replace("[EMOTE: ", "").replace("]", "").strip()
			await self._vtube_client.set_expression(emote)
			await self._speech_synthesizer.wait_till_done_speaking()
			await asyncio.sleep(0.5)
			await self._vtube_client.reset_expression()

		self._is_emoting = False

	async def wait_till_done_emoting(self):
		while self._is_emoting is True:
			await asyncio.sleep(0.1)

	async def _get_facts_and_memories(self, message_text):
		self._logger.debug(f"Getting relevant facts and memories to: {message_text}")
		
		prefixed_message_history = ["Twilli: Hey Yuto-kun!", "Yuto-kun: Hi Twilli!"] # helps with resolving corefs
		prefixed_message_history += list(self._message_history)[-10:] # Prefix message history to help coreference resolution

		query_text = await self._text_analysis.resolve_corefs(prefixed_message_history, message_text)
		facts = await self._vector_database.query_fact(query_text)

	##########################################################################################
	# Gets relevant facts
	##########################################################################################
	async def _get_relevant_facts(self, message_text):
		self._logger.debug(f"Getting relevant facts to: {message_text}")

		prefixed_message_history = ["Twilli: Hey Yuto-kun!", "Yuto-kun: Hi Twilli!"] # helps with resolving corefs
		prefixed_message_history += list(self._message_history)[-10:] # Prefix message history to help coreference resolution

		query_text = await self._text_analysis.resolve_corefs(prefixed_message_history, message_text)
		facts = await self._vector_database.query_fact(query_text)

		facts_to_send = []
		for fact in facts:
			if fact["score"] > self.FACT_SIMILARITY_THRESHOLD:
				facts_to_send.append(fact["text"])
		
		return facts_to_send
	
	##########################################################################################
	# Get relevant memories
	##########################################################################################
	async def _get_relevant_memories(self, message_text):
		self._logger.debug(f"Getting relevant memories to: {message_text}")

		prefixed_message_history = ["Twilli: Hey Yuto-kun!", "Yuto-kun: Hi Twilli!"] # helps with resolving corefs
		prefixed_message_history += list(self._message_history)[-10:] # Prefix message history to help coreference resolution

		query_text = await self._text_analysis.resolve_corefs(prefixed_message_history, message_text)
		memories = await self._vector_database.query_memory(query_text)

		memories_to_send = []
		for memory in memories:
			if memory["score"] > self.MEMORY_SIMILARITY_THRESHOLD:
				memories_to_send.append(memory["text"])
			
		return memories_to_send

	##########################################################################################
	# Saves message to the histories
	##########################################################################################
	async def _save_message(self, message, timestamp:datetime=helpers.get_timestamp(), noteworthiness=None):
		self._logger.debug(f"Saving message to message history: {message}")
		
		async with self._entire_message_history_lock:	
			self._message_history.append(message)
			if noteworthiness is not None:
				self._entire_message_history.append({"message": message, "timestamp": timestamp, "noteworthiness": noteworthiness})
				self._message_history_file.write(timestamp.isoformat() + f": (Noteworthiness: {noteworthiness}) " + message + "\n")
			else:
				self._entire_message_history.append({"message": message, "timestamp": timestamp})
				self._message_history_file.write(timestamp.isoformat() + ": " + message + "\n")
	
	##########################################################################################
	# Saves the entire turn to the turn history. This is for possible training later
	##########################################################################################
	async def _save_turn(self, relevant_stuff=""):
		self._logger.debug("Saving turn to turn history")
		
		self._message_turn_history_file.write("***********************************************\n")
		self._message_turn_history_file.write(relevant_stuff)

		for message in self._message_history:
			self._message_turn_history_file.write(message + "\n")
		
		self._message_turn_history_file.write("***********************************************\n\n")

	##########################################################################################
	# Saves message to the histories
	##########################################################################################
	async def _save_to_memories(self):
		if self._will_create_memories is False:
			self._logger.warning(f"[TRIED TO SAVE MEMORIES BUT NOT ALLOWED]")
			return
		
		if len(self._message_history) == 0:
			self._logger.warning(f"[TRIED TO SAVE MEMORIES BUT NO MESSAGES TO SAVE]")
			return
		
		async with self._entire_message_history_lock:
			message_to_summarize = []

			for message in self._entire_message_history:
				message_to_summarize.append(message["timestamp"].isoformat() + "Z: " + message["message"])

			self._logger.info(f"Summarizing Memories!")
			response = await self._gemini.aio.models.generate_content(
				model='gemini-2.0-flash',
				contents=message_to_summarize,
				config=types.GenerateContentConfig(system_instruction=prompts.MEMORY_SUMMARIZER,
									   			   temperature=0.0)
			)
			rating_response = await self._gemini.aio.models.generate_content(
				model='gemini-2.0-flash',
				contents=response.text,
				config=types.GenerateContentConfig(system_instruction=prompts.MEMORY_RATER,
									   			   temperature=0.0)
			)
	
			self._logger.info(f"Memory Summary: {response.text}, Rating: {rating_response.text}")
			memory = await self._vector_database.create_memory(response.text, "chunk", self._entire_message_history[0]["timestamp"], int(rating_response.text))
			await self._vector_database.upsert([memory], self._vector_database.memories_namespace)
			
			self._entire_message_history.clear()

	##########################################################################################
	# Check if an event is simiolar to the rest of the events with cosine similarity
	#   - https://en.wikipedia.org/wiki/Cosine_similarity
	#   - It gets the angle between two vectors, which is basically finding out how
	#   close they are
	#   - We stack the vectors into a matrix for fasterness
	##########################################################################################
	def _is_event_too_similar(self, new_vector):
		vector_list = []
		indices_list = []

		for idx, event in enumerate(self._event_history):
			if event["embedding"] is not None:
				vector_list.append(event["embedding"])
				indices_list.append(idx)

		if vector_list == []:
			return False

		vector_matrix = torch.stack(vector_list)
		
		# Gemini says this is done automatically but it's good practice
		vector_matrix = vector_matrix.float()
		new_vector = new_vector.float()

		dot_products = torch.matmul(vector_matrix, new_vector)
		new_vector_norm = torch.linalg.norm(new_vector)
		vector_norms = torch.linalg.norm(vector_matrix, dim=1)  # Normalizes along rows

		# Replace 0 vectors with small number
		vector_norms = torch.where(vector_norms == 0, torch.tensor(1e-8, 
															 dtype=torch.float32,
															 device=vector_norms.device), vector_norms)
			
		if new_vector_norm == 0:  # If the embedding's magnitude is 0, then the similarity is 0 lol
			return False
		
		similarity_scores = (dot_products / (vector_norms * new_vector_norm)).tolist()
		similar_events = []

		for idx, score in enumerate(similarity_scores):
			if score > self.EVENT_SIMILARITY_THRESHOLD:
				similar_events.append({
					"description": self._event_history[indices_list[idx]]["description"],
					"event_summary": self._event_history[indices_list[idx]]["event_summary"],
					"score": score
				})

		for event in similar_events:
			self._logger.debug(f"Similar event found: {event['event_summary']}\nSimilarity Score: {event['score']}")

		if len(similar_events) > 0:
			return True
		
		return False

##########################################################################################
# Main test driver
##########################################################################################
async def main():
	print("Running from yuto_kun.py doesn't work rn lol")
	exit(-1)

if __name__ == "__main__":
	asyncio.run(main())
