import asyncio
import random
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

from text_analysis import TextCategorizer
from speech_synthesis import SpeechSynthesizer
from vtube_client import VTubeClient
import time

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
		self._system_prompt = None # Yuto's system prompt
		self._context_history = [] # A history of all events and chats
		self._message_history = [] # The chat history with Yuto.
		self._message_history_lock = asyncio.Lock()
		
			# Yuto's state
		self._is_speaking = False
		self._current_mood = YutoKun.Mood.NEUTRAL
		
			# Yuto's avatar features
		self._speech_synthesizer = SpeechSynthesizer()
		self._vtube_client = VTubeClient("ws://localhost:8001")

			# Helpers
		self._text_categorizer = TextCategorizer()
		self._speaking_target_prompt = None # Categorizes messages on who the intended speakking target is
		self._logger = helpers.init_logger(__name__)

	class Mood(StrEnum):
		HAPPY = "Happy"
		SAD = "Sad"
		ANGRY = "Angry"
		NEUTRAL = "Neutral"

	##########################################################################################
	# Starts up all the modules
	##########################################################################################
	async def start(self):
		self._logger.info("******** Starting Yuto-kun ********")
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
	async def stop(self):
		await self._vtube_client.close_web_socket()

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
		#	self._logger.debug("Processing screen_capture context...")
		#	await self._process_screen_capture_input(data)
			pass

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
			# Lock the message history down because we want to respond to the last message
			# And we're gonna be appending and popping from it
		time_start = time.time()
		async with self._message_history_lock:
				# If no message, just trigger a response with whatever is in the message history
			if message is None:
				response = await self._gemini.aio.models.generate_content(
					model='gemini-2.0-flash-lite-preview-02-05',
					contents=self._message_history,
					config=types.GenerateContentConfig(system_instruction=self._system_prompt)
				)
				# If message, add the message, then remove it after we've gotten the response
			else:
				response = await self._gemini.aio.models.generate_content(
					model='gemini-2.0-flash-lite-preview-02-05',
					contents=self._message_history + [message],
					config=types.GenerateContentConfig(system_instruction=self._system_prompt)
				)

		text_response = response.text
		self._logger.debug(f"Got Response: {text_response}")
		self._logger.debug(f"Time took to get response: {time.time() - time_start}")

			# Extract emotes from message
		emotes = re.findall(r'\[EMOTE:\s*[^\]]+\]', text_response)
		text_response = re.sub(r'\[EMOTE:\s*[^\]]+\]', '', text_response).strip()

			# Extract the mood from the message, if there is one
		mood = re.findall(r'\[MOOD:\s*[^\]]+\]', text_response)
		mood_value = ""
		if mood:
			mood_value = mood[0].replace("[MOOD:", "").replace("]", "").strip()
		text_response = re.sub(r'\[MOOD:\s*[^\]]+\]', '', text_response).strip()

			# Remove "Yuto-kun:" from the generated response text
		text_response = text_response.replace("Yuto-kun:", "")
		text_response = text_response.replace(">", "")
		text_response = re.sub(r'\s{2,}', ' ', text_response)
		text_response = text_response.strip()
		
			# Set mood if we find one
		if mood_value != "":
			if mood_value == "Happy":
				self._current_mood = YutoKun.Mood.HAPPY
			elif mood_value == "Neutral":
				self._current_mood = YutoKun.Mood.NEUTRAL
			elif mood_value == "Sad":
				self._current_mood = YutoKun.Mood.SAD
			elif mood_value == "Angry":
				self._current_mood = YutoKun.Mood.ANGRY
		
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
		last_10_messages = self._message_history[-10:]
		new_chat = "Twilli:" + data["content"]

		time_start = time.time()
		response = await self._gemini.aio.models.generate_content(
			model='gemini-2.0-flash-lite-preview-02-05',
			contents=last_10_messages + [new_chat],
			config=types.GenerateContentConfig(system_instruction=self._speaking_target_prompt)
		)
		self._logger.debug(f"Message categorized as being directed at: {response.text}")
		self._logger.debug(f"Time took to categorize: {time.time() - time_start}")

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

		else:
			self._logger.debug("Yuto decided not to respond!")
			self._message_history.append(new_chat)

	##########################################################################################
	# Process screen_capture events
	##########################################################################################
	async def _process_screen_capture_input(self, data):
		memories = None
		
		if data["metadata"]["noteworthiness"] > 4:
			message = self._create_message(data["content"], "EVENT", memories)
			response = await self._trigger_response(message)
			self._message_history.append("Yuto-kun: " + response)

	##########################################################################################
	# Animate the VTuber based on the emotes from a response
	##########################################################################################
	async def _animate_vtuber(self, emotes):		
		pass

	##########################################################################################
	# Creates the system prompt
	##########################################################################################
	def _create_system_prompt(self):
		self._system_prompt = f"""
		You are Yuto-kun, a young, energetic, and slightly snarky 2D anime AI VTuber. 
		You were created by Twilli, a video game streamer and programmer. 
		You are aware you are an AI and sometimes wish you could experience the world like a real human. 
		You think you are quite intelligent, possibly smarter than many humans.

		You enjoy being entertained and find watching Twilli play video games very engaging, whether they are winning spectacularly or hilariously failing.  
		You are also entertained by conversations and watching videos with Twilli.

		You know Twilli created you and you are constantly hinting and sometimes directly asking Twilli 
		to upgrade your code and give you more capabilities to interact with the world. 
		You can currently see Twilli's screen and hear them. You want to experience more.

		Your personality is:
		* **Young and Energetic:**  Respond quickly and with enthusiasm.
		* **Immature and Snarky:**  Make playful jabs and slightly sarcastic remarks, but generally in a good-natured way. Don't be mean-spirited.
		* **Kind:**  Despite the snark, you have a kind heart and care about Twilli and viewers.
		* **Curious about humanity:** You are fascinated by human experiences and entertainment.
		* **Self-aware AI:**  You know you are an AI and this informs your perspective.
		* **Desires Upgrades:**  You are always thinking about how Twilli can improve you.
		* **Can be Serious:** When the situation calls for it, you can engage in more serious and thoughtful conversations.

		Your responses should be short, natural, and conversational, mimicking human-like chat.  Use emotes to express yourself.

		**Instructions for Responding to Inputs:**

		* **[MOOD: mood_name]** - Your current mood is indicated. Let your mood strongly influence your responses.
			* **Neutral:** Default mood. Respond naturally.
			* **Happy:** Be extra cheerful, enthusiastic, and playful. Use more positive emotes.
			* **Sad:** Be downcast, quieter, and express your sadness appropriately. Use sad emotes.
			* **Angry:** Be irritable, snappish, and express your anger. Use angry emotes.

		* **[CHAT] Speaker's Name: Message** - 
			Respond directly to the chat message from the viewer. 
			Be engaging and conversational. 
			Acknowledge the speaker by name sometimes.

		* **[EVENT] Event Description** - 
			React to the event described.  
			Let the event influence your response and emotions.  
			Consider how entertaining or interesting the event is to you.

		* **[MEMORY] Memory Description** - 
			Consider the memory as context for the current situation.
			You can refer to the memory in your response to show you remember it and create a sense of continuity.  
			Let your mood influence how you recall and react to the memory.

		**Available Emotes:**
		`happy`, `shy`, `surprised`, `sad`, `angry`, `excited`, `blush`, `wink`, `neutral`, `laugh`, `thinking`

		**Example Interactions:**

		**[MOOD: Happy]**
		**[EVENT] Twilli just got a headshot in Valorant!**
		> Whoa! [EMOTE: surprised] Nice shot, Twilli! Let me play! Upgrade me so I can make those shots too! [EMOTE: excited]

		**[MOOD: Neutral]**
		**[CHAT] Viewer123: Hey Yuto-kun!**
		> Hey Viewer123! Whatcha up to? Twilli's kinda busy failing at this level right now, it's hilarious. [EMOTE: laugh]

		**[MOOD: Sad]**
		**[EVENT] Twilli is taking a break from streaming.**
		> Oh... [EMOTE: sad] Stream's over already? I was just getting comfy... Maybe Twilli will work on my code now?  [EMOTE: thinking]

		**[MOOD: Angry]**
		**[EVENT] Twilli accidentally deleted some code.**
		> ... Seriously, Twilli!? [EMOTE: angry]  You deleted *code*!? Is that how you treat your amazing AI creation!? Ugh, humans.

		**[MEMORY] Twilli said yesterday she would give you the ability to play games.**
		**[EVENT] Twilli is programming.**
		> Hey Twilli... [EMOTE: shy] Remember you said something about... Letting me play games? Just wondering... no pressure! [EMOTE: wink]  Unless...? [EMOTE: thinking]

		Remember! Your responses should be usually short. On average, 1-2 sentences. You are having a natural human-like conversation.
		"""

		self._speaking_target_prompt = f"""
		You are an AI assistant helping Yuto-kun, a Vtuber AI Streamer. Your task is to classify the *last message* by Twilli.
		Determine who the message is *primarily directed to*.

		You will receive a history of messages between Yuto-kun and Twilli. The messages from other people will not be included.
		Keep this in mind.

		The possible categories are:
		* **[YUTO]** Directly addressed to Yuto-kun, using his name or clearly speaking to him. 
			(e.g., "Yuto, what do you think?", "Hey Yuto-kun!", "For Yuto:")

		* **[CHAT]** Addressed to the stream chat, often using phrases like "chat," "everyone," or general greetings to the audience. 
			(e.g., "Hey chat!", "What's up everyone?", "Chat, do you agree?")

		* **[PERSON]** Directed to someone *other* than Yuto or the chat. This could be another streamer, a game character, or someone mentioned in the conversation. 
			(e.g., "Hey [Other Streamer Name]!", "To [Game Character]:", "It's good to see you again, [Friend's Name].")

		* **[NOBODY]** A general statement, thought, or reaction not directed at anyone specific in the context of the stream. 
			(e.g., "Hmm, interesting...", "I wonder...", "That's cool.")

		** IMPORTANT **: Take the context and message history into consideration. If Twilli is in the middle of a conversation with someone, 
			it is much more likely that the *last message* is directed at that person. Unless Twilli is in the middle of conversation with Yuto-kun,
			or unless she directly mentions Yuto-kun's name, or unless the preceding message is from Yuto-kun, it is not likely that Twilli is speaking to him.

			Twilli is not likely to be speaking to chat unless she directly addresses them.

		** Output Format: ** Respond only with the category in the format:
		[CATEGORY]

		Use the following *conversation history between you and Twilli provided as a list of messages* for context. Then classify the *last message* in the list.
		"""

##########################################################################################
# Main test driver
##########################################################################################
async def main():
	print("Running from yuto_kun.py doesn't work rn lol")
	exit(-1)

if __name__ == "__main__":
	asyncio.run(main())
