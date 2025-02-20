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

import prompts.prompts as prompts
from text_analysis import TextAnalysis
from speech_synthesis import SpeechSynthesizer
from vtube_client import VTubeClient
from vector_database import VectorDatabase

from collections import deque

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

##########################################################################################
# Yuto Kun
#  - Container for all the different modules. Runs everything
##########################################################################################
class YutoKun():
	_instance = None

	##########################################################################################
	# Singleton
	##########################################################################################
	def __new__(cls):
		if cls._instance is None:
			cls._instance = super().__new__(cls)

		return cls._instance

	@classmethod
	def get_instance(cls):
		return cls._instance
	
	##########################################################################################
	# Constructor
	##########################################################################################
	def __init__(self):
			# The main LLM client
		self._gemini = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

			# Yuto's context
		self._entire_history = []  # History of all events and chat
		self._message_history = deque(maxlen=100) # Context window of recent events and chats
		self._message_history_lock = asyncio.Lock()
		
		self._event_list = deque(maxlen=10) # A history of events. Used to compare similar events
		self._event_list_lock = asyncio.Lock()

			# Thresholds
		self.FACT_SIMILARITY_THRESHOLD = 0.65
		self.EVENT_SIMILARITY_THRESHOLD = 0.65

		self.IDLE_TIME_LIMIT = 30

			# Yuto's state
		self._is_speaking = False
		self._is_running_command = False
		self._current_mood = YutoKun.Mood.NEUTRAL

		self._time_since_last_response = 0

			# Yuto's commands
		self.describe_screen = None
		self.get_hovered_object = None

			# Yuto's avatar features
		self._speech_synthesizer = SpeechSynthesizer()
		self._vtube_client = VTubeClient("ws://localhost:8001")

			# Helpers
		self._text_analysis = TextAnalysis()
		self._vector_database = VectorDatabase()

			# Logging
		self._logger = helpers.init_logger(__name__)
		self._message_history_file = None

	class Mood(StrEnum):
		HAPPY = "Happy"
		SAD = "Sad"
		ANGRY = "Angry"
		NEUTRAL = "Neutral"

	##########################################################################################
	# Starts up all the modules
	##########################################################################################
	@helpers.log_start
	async def start(self):
		try:
			self._chat_history_file = open("./logs/message_history", "a", encoding="utf-8")
		except Exception as e:
			self._logger.error(f"Failed to open chat history file: {e}")
	
		async with asyncio.TaskGroup() as tg:
			tg.create_task(self._vtube_client.authenticate_and_connect())
			tg.create_task(self._vector_database.start())

	##########################################################################################
	# Main loop
	##########################################################################################
	async def run(self):
		async with asyncio.TaskGroup() as tg:
			tg.create_task(helpers.run_periodically(self._check_idle_response, 5.0, 5.0))

	##########################################################################################
	# Stops all the modules
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		async with asyncio.TaskGroup() as tg:
			tg.create_task(self._vtube_client.authenticate_and_connect())
			tg.create_task(self._vector_database.stop())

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
	async def give_context(self, source, content, data_type, timestamp=helpers.get_timestamp(), metadata=None):
		data = {
			"source": source,
			"content": content,
			"data_type": data_type,
			"timestamp": timestamp,
			"metadata": metadata if metadata else {}
		}
		self._entire_history.append(data)

		if source == "voice_recorder":
			self._logger.debug("Processing voice_recorder context...")
			await self._process_voice_recorder_input(data)

		elif source == "screen_capture":
			self._logger.debug("Processing screen_capture context...")
			await self._process_screen_capture_input(data)

	##########################################################################################
	# Create a message and adds the relevent memories and moods to be sent to gemini
	# 	- message: message contents.
	# 	- message_type: message type, either "CHAT" or "EVENT"
	#   - relevant_events: memories that are relevant to the chat or event
	##########################################################################################
	def _create_message(self, message, message_type: str, relevant_memories=[], relevant_facts=[]) -> Tuple[str, list]:
			# Append mood
		full_message = "[MOOD: " + self._current_mood + "]" + "\n"

			# Append message
		if message_type == "CHAT":
			full_message += "[CHAT] " + message + "\n"
		elif message_type == "EVENT":
			full_message += "[EVENT] " + message + "\n"

			# Append memories
		for memory in relevant_memories:
			full_message += "[MEMORY] " + str(memory) + "\n"

			# Append facts
		for fact in relevant_facts:
			full_message += "[FACT] " + str(fact) + "\n"

		return full_message

	##########################################################################################
	# Triggers a response using the current message history
	# 	- message (optional): a message to temporarily append to the context before
	# 						  sending it off
	#	returns yuto's chat
	##########################################################################################
	async def _trigger_response(self, message=None, run_command=None, wait_till_done_speaking=False):
		self._time_since_last_response = 0

		if self._is_running_command is True or self._is_speaking is True:
			if wait_till_done_speaking is True:
				await self._check_waiting_for_done_speaking()
			else:
				self._logger.info(f"Tried to trigger a response, but Yuto-Kun is speaking or running a command!")
				return None
		
		if run_command is not None:
			self._logger.info(f"Running command: {run_command.__name__}")
			self._is_running_command = True
			
			message = await run_command()
			await self._check_waiting_for_done_speaking()

			self._is_running_command = False

		self._is_speaking = True
		self._logger.info(f"Sending Message:\n{message}")

		timer = helpers.get_timer()
			# Lock the message history down because we want to respond to the last message
		async with self._message_history_lock:
				# If no message, just trigger a response with whatever is in the message history
			if message is None:
				response = await self._gemini.aio.models.generate_content(
					model='gemini-2.0-flash',
					contents=list(self._message_history),
					config=types.GenerateContentConfig(system_instruction=prompts.YUTO_KUN)
				)
				# If message, add the message, then remove it after we've gotten the response
			else:
				response = await self._gemini.aio.models.generate_content(
					model='gemini-2.0-flash',
					contents=list(self._message_history) + [message],
					config=types.GenerateContentConfig(system_instruction=prompts.YUTO_KUN)
				)
			text_response = response.text
			self._logger.debug(f"Got Response: {text_response}")
			self._logger.debug(f"Time took to get response: {timer.get_time_elapsed()}")

				# Extract emotes from message
			emotes = re.findall(r'\[EMOTE:\s*[^\]]+\]', text_response)
			text_response = re.sub(r'\[EMOTE:\s*[^\]]+\]', '', text_response).strip()

				# Extract the mood from the message, if there is one
			#mood = re.findall(r'\[MOOD:\s*[^\]]+\]', text_response)
			#mood_value = ""
			#if mood:
			#	mood_value = mood[0].replace("[MOOD:", "").replace("]", "").strip()
			#text_response = re.sub(r'\[MOOD:\s*[^\]]+\]', '', text_response).strip()

				# Remove "Yuto-kun:" from the generated response text
			text_response = text_response.replace("Yuto-kun:", "")
			text_response = text_response.replace(">", "")
			text_response = re.sub(r'\s{2,}', ' ', text_response)
			text_response = text_response.strip()
		
			# Set mood if we find one
		#if mood_value != "":
		#	if mood_value == "Happy":
		#		self._current_mood = YutoKun.Mood.HAPPY
		#	elif mood_value == "Neutral":
		#		self._current_mood = YutoKun.Mood.NEUTRAL
		#	elif mood_value == "Sad":
		#		self._current_mood = YutoKun.Mood.SAD
		#	elif mood_value == "Angry":
		#		self._current_mood = YutoKun.Mood.ANGRY
		
			# Trigger avatar responses

			helpers.fire_and_forget(self._speech_synthesizer.text_to_speech_to_device, text_response)
			helpers.fire_and_forget(self._await_speech_to_text)
			helpers.fire_and_forget(self._animate_vtuber, emotes)

				# Check for commands in the response text
			if "[COMMAND: DESCRIBE_SCREEN]" in text_response:
				#text_response = text_response.replace("[COMMAND: DESCRIBE_SCREEN]", "").strip()
				helpers.fire_and_forget(self._trigger_response, run_command=self.describe_screen)

			if "[COMMAND: GET_HOVERED_OBJECT]" in text_response:
				#text_response = text_response.replace("[COMMAND: DESCRIBE_SCREEN]", "").strip()
				helpers.fire_and_forget(self._trigger_response, run_command=self.get_hovered_object)

		return text_response

	##########################################################################################
	# Process voice_recorder input
	##########################################################################################
	async def _process_voice_recorder_input(self, data):
			# Check if it's a message to let us know we started speaking
		if data["content"] == "[START]":
			#SpeechSynthesizer.stop_audio()
			return

		new_chat = "Twilli:" + data["content"]


		timer = helpers.get_timer()
		async with asyncio.TaskGroup() as tg:
			fact_task = tg.create_task(self._get_relevant_facts(data["content"]))
			target_task = tg.create_task(self._gemini.aio.models.generate_content(
				model='gemini-2.0-flash',
				contents=list(self._message_history) + [new_chat],
				config=types.GenerateContentConfig(system_instruction=prompts.SPEAKING_TARGET))	
				)

		facts_to_send = await fact_task
		response = await target_task

		self._logger.debug(f"Message categorized as being directed at: {response.text}")
		self._logger.debug(f"Time took to categorize: {timer.get_time_elapsed()}")

			# [TODO]:
			# Find relevant memories, might aid in determining will_respond
			###################################################################
		memories = []
		directed_at = response.text.strip()

		if directed_at == "[YUTO]": # Always respond to direct messages
			will_respond = True

		elif directed_at == "[NOBODY]": # Decide based on sentiment, cooldown period, manual probability scores
			will_respond = True

			# Decide based on how much Yuto wants to interject
			#  - Things that conflict with his bliefs
			#  - Related to his favorite topics
		elif directed_at == "[CHAT]":
			will_respond = False

			# Decide based on how much Yuto wants to interject
			#  - Things that conflict with his beliefs
			#  - Related to his favorite topics
			#  - Maybe boredom? If a conversation drags on
		elif directed_at == "[PERSON]":
			for fact in facts_to_send: # Basic check to see if fact is about him
				if "categories" in fact and "yuto-kun" in fact["categories"]:
					will_respond = True
				else:
					will_respond = False

		else: # Not a valid response
			directed_at = "[INVALID SPEAKING TARGET]"
			will_respond = False
			self._logging.warn("Message directed at an Invalid speaking target")

		self._logger.info(f"Message directed at: {directed_at}. Yuto-kin responds: {will_respond}")

		if will_respond is True:
			message = self._create_message(new_chat, "CHAT", memories, facts_to_send)
			response = await self._trigger_response(message)
			response = response.strip()

				# Append our chat, then Yuto's chat
			self._message_history.append(new_chat)
			self._message_history_file.write(new_chat + "\n")

			if response is not None:
				self._message_history.append("Yuto-kun: " + response)
				self._message_history_file.write("Yuto-kun: " + response + "\n")
				self._logger.info(f"Yuto-kun: {response}")

		else: # Just append our chat
			self._message_history.append(new_chat)
			self._message_history_file.write(new_chat + "\n")

	##########################################################################################
	# Process screen_capture events
	##########################################################################################
	async def _process_screen_capture_input(self, data):
		timer = helpers.get_timer()

			# Classify event noteworthiness
		self._logger.debug(f"Classifying event!")
		classify_task = asyncio.create_task(
			self._gemini.aio.models.generate_content(
				model='gemini-2.0-flash',
				contents=data["content"],
				config=types.GenerateContentConfig(system_instruction=prompts.EVENT_CLASSIFIER)
			)
		)
			# Embed new event description and check similarity
		new_embedding = await self._text_analysis.embed(data["content"])
		is_similar = await self._is_event_too_similar(new_embedding)

		response = await classify_task
		rating = int(response.text)

		self._logger.debug(f"Event rated as: {rating}")
		self._logger.debug(f"Time took to classify: {timer.get_time_elapsed()}")

			# Create new event
		new_event = {"timestamp": data["timestamp"], 
			   		 "description": data["content"],
					 "embedding": new_embedding,
					 "noteworthiness": rating}
		
		self._event_list.append(new_event)

		if is_similar is True:
			self._logger.debug(f"Similar event occured! Subtracting worthiness rating")
			rating -= 1

		self._message_history.append("[EVENT] " + data["content"])
		self._message_history_file.write("EVENT: " + data["content"] + "\n")

		memories = []
		if rating >= 4:
			facts_to_send = await self._get_relevant_facts(data["content"])
					
			message = self._create_message(data["content"], "EVENT", memories, facts_to_send)
			response = await self._trigger_response(message)
			response = response.strip()

			if response is not None:
				self._message_history.append("Yuto-kun: " + response)
				self._message_history_file.write("Yuto-kun: " + response + "\n")
				self._logger.info(f"Yuto-kun: {response}")

	##########################################################################################
	# Sets is_speaking while speech_to_text is playing
	##########################################################################################
	async def _await_speech_to_text(self):
		self._logger.info("Yuto-kun is speaking!")
		self._is_speaking = True
		
		await self._speech_synthesizer.wait_till_done_speaking()

		self._logger.info("Yuto-kun stopped speaking!")
		self._is_speaking = False

		self._time_since_last_response = 0

	async def _check_waiting_for_done_speaking(self):
		while True:
			if self._is_speaking is False:
				break
			await asyncio.sleep(0.1)

	##########################################################################################
	# Checks if we've been idling and then triggers a response
	##########################################################################################
	async def _check_idle_response(self, tick_time):
		self._time_since_last_response += tick_time

		if self._time_since_last_response > self.IDLE_TIME_LIMIT:
			self._logger.info("Triggering Idle Response!")
			event_text = f"Nothing has happened for {self._time_since_last_response} seconds."
			memories = []
			facts_to_send = await self._get_relevant_facts(event_text)

			message = self._create_message(event_text, "EVENT", memories, facts_to_send)
			response = await self._trigger_response(message)

			self._message_history.append("[EVENT] " + event_text)
			if response is not None:
				self._message_history.append("Yuto-kun: " + response)
				self._logger.info(f"Yuto-kun: {response}")
		else:
			return

	##########################################################################################
	# Gets relevant facts
	##########################################################################################
	async def _get_relevant_facts(self, message_text):
		prefixed_message_history = ["Twilli: Hey Yuto-kun!", "Yuto-kun: Hi Twilli!"]
		prefixed_message_history += list(self._message_history[-10:]) # Prefix message history to help corefrence resolution

		query_text = await self._text_analysis.resolve_corefs(prefixed_message_history, message_text)
		facts = await self._vector_database.query_fact(query_text)

		facts_to_send = []
		for fact in facts:
			if fact["score"] > self.FACT_SIMILARITY_THRESHOLD:
				facts_to_send.append(fact["fact"])
		
		return facts_to_send
	
	##########################################################################################
	# Process screen_capture events
	##########################################################################################
	async def _get_relevant_memories(self):
		pass

	##########################################################################################
	# Check if an event is simiolar to the past 20 events
	##########################################################################################
	def _is_event_too_similar(self, new_embedding):
		for event in self._event_list:
			similarity_score = cosine_similarity([event["embedding"]], [new_embedding])[0][0]

			if similarity_score >= self.EVENT_SIMILARITY_THRESHOLD:
				return True

		return False
	
	##########################################################################################
	# Animate the VTuber based on the emotes from a response
	##########################################################################################
	async def _animate_vtuber(self, emotes):		
		pass

##########################################################################################
# Main test driver
##########################################################################################
async def main():
	print("Running from yuto_kun.py doesn't work rn lol")
	exit(-1)

if __name__ == "__main__":
	asyncio.run(main())
