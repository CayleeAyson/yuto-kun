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

import prompts
from text_analysis import TextAnalysis
from speech_synthesis import SpeechSynthesizer
from vtube_client import VTubeClient
import time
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
		self._context_history = deque(maxlen=20) # Context window of recent events and chats
		self._context_history_lock = asyncio.Lock()
		
		self._event_list = deque(maxlen=20) # A history of events. Used to compare similar events
		self._event_list_lock = asyncio.Lock()

			# Yuto's state
		self._is_speaking = False
		self._current_mood = YutoKun.Mood.NEUTRAL
		
			# Yuto's avatar features
		self._speech_synthesizer = SpeechSynthesizer()
		self._vtube_client = VTubeClient("ws://localhost:8001")

			# Helpers
		self._text_analysis = TextAnalysis()
		self._sbert_model = SentenceTransformer('all-mpnet-base-v2') 

		self._logger = helpers.init_logger(__name__)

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
		self._create_system_prompt()

		async with asyncio.TaskGroup() as tg:
			tg.create_task(self._vtube_client.authenticate_and_connect())
			tg.create_task(self._text_categorizer.start())

	##########################################################################################
	# Main loop
	##########################################################################################
	async def run(self):
		pass

	##########################################################################################
	# Stops all the modules
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		async with asyncio.TaskGroup() as tg:
			tg.create_task(self._vtube_client.authenticate_and_connect())
			tg.create_task(self._text_categorizer.stop())

	##########################################################################################
	# Gives Yuto context information.
	# Takes input from all the sources and puts it in a standard format
	# Keeps track of context and triggers a response if input meets certain criteria
	#  - source: module name
	#  - content: data
	#  - data_type: "message", "event"
	#  - timestamp: the timestamp
	#  - metadata: "noteworthiness", "event_type", "reasoning", 'intent'
	##########################################################################################
	async def give_context(self, source, content, data_type, timestamp=helpers.get_timestamp(), metadata=None):
		data = {
			"source": source,
			"type": data_type,
			"timestamp": timestamp,
			"content": content,
			"metadata": metadata if metadata else {}
		}
		self._context_history.append(data)

		if source == "voice_recorder":
			self._logger.debug("Processing voice_recorder context...")
			await self._process_voice_recorder_input(data)

		elif source == "screen_capture":
			self._logger.debug("Processing screen_capture context...")
			await self._process_screen_capture_input(data)

		#for message in self._message_history:
		#	print(message)

	##########################################################################################
	# Create a message and adds the relevent memories and moods to be sent to gemini
	# 	- message: message contents.
	# 	- message_type: message type, either "CHAT" or "EVENT"
	#   - relevant_events: memories that are relevant to the chat or event
	##########################################################################################
	def _create_message(self, message, message_type: str, relevant_memories=None) -> Tuple[str, list]:
			# Append mood
		full_message = "[MOOD: " + self._current_mood + "]" + "\n"

			# Append message
		if message_type == "CHAT":
			full_message += "[CHAT] " + message + "\n"
		elif message_type == "EVENT":
			full_message += "[EVENT] " + message + "\n"

			# Append memories
		if relevant_memories is not None:
			for memory in relevant_memories:
				full_message += "[MEMORY] " + str(memory) + "\n"

		return full_message

	##########################################################################################
	# Triggers a response using the current message history
	# 	- message (optional): a message to temporarily append to the context before
	# 						  sending it off
	#	returns yuto's chat
	##########################################################################################
	async def _trigger_response(self, message=None):
		loop = asyncio.get_event_loop()
		time_start = loop.time()

		self._logger.info(f"Sending Message: \n{message}")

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
		self._logger.debug(f"Time took to get response: {loop.time() - time_start}")

			# Extract emotes from message
		emotes = re.findall(r'\[EMOTE:\s*[^\]]+\]', text_response)
		text_response = re.sub(r'\[EMOTE:\s*[^\]]+\]', '', text_response).strip()

			# Extract the mood from the message, if there is one
		#mood = re.findall(r'\[MOOD:\s*[^\]]+\]', text_response)
		#mood_value = ""
		#if mood:
		#	mood_value = mood[0].replace("[MOOD:", "").replace("]", "").strip()
		#text_response = re.sub(r'\[MOOD:\s*[^\]]+\]', '', text_response).strip()

		#	# Remove "Yuto-kun:" from the generated response text
		#text_response = text_response.replace("Yuto-kun:", "")
		#text_response = text_response.replace(">", "")
		#text_response = re.sub(r'\s{2,}', ' ', text_response)
		#text_response = text_response.strip()
		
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
		helpers.fire_and_forget(self._animate_vtuber, emotes)

		return text_response

	##########################################################################################
	# Process voice_recorder input
	##########################################################################################
	async def _process_voice_recorder_input(self, data):
			# Check if it's a message to let us know we started speaking
		if data["content"] == "[START]":
			#SpeechSynthesizer.stop_audio()
			return

			# Determine speaking target
		new_chat = "Twilli:" + data["content"]

		loop = asyncio.get_event_loop()
		time_start = loop.time()
		response = await self._gemini.aio.models.generate_content(
			model='gemini-2.0-flash',
			contents=list(self._message_history) + [new_chat],
			config=types.GenerateContentConfig(system_instruction=prompts.SPEAKING_TARGET)
		)

		self._logger.debug(f"Message categorized as being directed at: {response.text}")
		self._logger.debug(f"Time took to categorize: {loop.time() - time_start}")

			# [TODO]:
			# Find relevant memories, might aid in determining will_respond
			###################################################################
		memories = None

		directed_at = response.text.strip()

			# Always respond to direct messages
		if directed_at == "[YUTO]":
			will_respond = True
			self._logger.debug("Message directed at Yuto")

			# Decide based on sentiment, cooldown period, manual probability scores
		elif directed_at == "[NOBODY]":
			will_respond = True
			self._logger.debug("Message directed at Nobody in Particular")
			# Decide based on how much Yuto wants to interject
			#  - Things that conflict with his bliefs
			#  - Related to his favorite topics
			
		elif directed_at == "[CHAT]":
			will_respond = False
			self._logger.debug("Message directed at Chat")

			# Decide based on how much Yuto wants to interject
			#  - Things that conflict with his bliefs
			#  - Related to his favorite topics
			#  - Maybe boredom? If a conversation drags on
		elif directed_at == "[PERSON]":
			will_respond = False
			self._logger.debug("Message directed at Another Person")

		else:
			self._logger.error("Invalid speaking target")
			return

		if will_respond is True:
			message = self._create_message(new_chat, "CHAT", memories)
			response = await self._trigger_response(message)

			self._message_history.append(new_chat)
			self._message_history.append("Yuto-kun: " + response)

			self._logger.info("Yuto-kun: " + response)
		else:
			self._logger.debug("Yuto decided not to respond!")
			self._message_history.append(new_chat)

	##########################################################################################
	# Process screen_capture events
	##########################################################################################
	async def _process_screen_capture_input(self, data):
		memories = None

		loop = asyncio.get_event_loop()
		time_start = loop.time()

			# Classify event noteworthiness
		self._logger.debug(f"Classifying event!")
		response = await self._gemini.aio.models.generate_content(
			model='gemini-2.0-flash',
			contents=data["content"],
			config=types.GenerateContentConfig(system_instruction=prompts.EVENT_CLASSIFIER)
		)
		self._logger.debug(f"Event classified as: {response.text}")
		self._logger.debug(f"Time took to classify: {loop.time() - time_start}")

		rating = int(response.text)

			# Embed new event description and create new event
		new_embedding = self._sbert_model.encode(data["content"])
		new_event = {"timestamp": data["timestamp"], "description": data["content"], "embedding": new_embedding, "noteworthiness": rating}

			# If a similar event has happened recently, subtract the noteworthiness rating
		is_similar = await self._is_event_too_similar(new_event, 0.65)

		async with self._event_list_lock:
			self._event_list.append(new_event)

		if is_similar is True:
			self._logger.debug(f"Similar event occured! Subtracting worthiness rating")
			rating -= 1

		if rating >= 4:
			message = self._create_message(data["content"], "EVENT", memories)
			response = await self._trigger_response(message)

			self._message_history.append("Yuto-kun: " + response)
			self._logger.info(f"Yuto-kun: {response}")
		


	##########################################################################################
	# Process screen_capture events
	##########################################################################################
	async def _get_relevant_memories(self):
		pass

	##########################################################################################
	# Check if an event is simiolar to the past 20 events
	##########################################################################################
	async def _is_event_too_similar(self, new_event, threshold):
		async with self._event_list_lock:
			for event in self._event_list:

					# Only check events with similar noteworthiness ratings
				if event["noteworthiness"] == new_event["noteworthiness"]:
					similarity_score = cosine_similarity([event["embedding"]], [new_event["embedding"]])[0][0]

					if similarity_score >= threshold:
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
