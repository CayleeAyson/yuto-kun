from speech_synthesis import SpeechSynthesizer
from voice_recorder import VoiceActivatedRecorder
from gpt_client import GPTClient
from vtube_client import VTubeClient
from screen_capture import ScreenCapture
import asyncio
import random
import os

from openai import OpenAI
##########################################################################################
# Yuto Kun
#  - Container for all the different modules. Runs everything
##########################################################################################
class YutoKun():
	def __init__(self):
		self._gpt_client = GPTClient()
		self._vtube_client = VTubeClient("ws://localhost:8001")
		self._voice_recorder = VoiceActivatedRecorder(on_transcription=self._on_transcription)
		self._speech_synthesizer = SpeechSynthesizer()
		self._screen_capture = ScreenCapture()

		self._openai = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

	##########################################################################################
	# Starts up all the modules
	##########################################################################################
	async def start(self):
		async with asyncio.TaskGroup() as tg:
			tg.create_task(self._vtube_client.authenticate_and_connect())
			tg.create_task(self._screen_capture.start())

		self._voice_recorder.start()		
		self._create_gpt_prompt()

	##########################################################################################
	# Main loop
	##########################################################################################
	async def run(self):
		async with asyncio.TaskGroup() as tg:
			tg.create_task(self._screen_capture.run())

	##########################################################################################
	# Stops all the modules
	##########################################################################################
	async def stop(self):
		async with asyncio.TaskGroup() as tg:
			tg.create_task(self._vtube_client.close_web_socket())
			tg.create_task(self._screen_capture.stop())
		
		self._voice_recorder.stop()

	##########################################################################################
	# Callback function for the voice activated recorder. Runs whenever voice is detected
	# and audio is transcribed into text.
	##########################################################################################
	def _on_transcription(self, transcript_text):
		DEVICE_NAME = "CABLE Input (VB-Audio Virtual Cable)"

			# Skip empty
		if transcript_text == "":
			return
	
			# Classify the message. Is it a command or a chat message?
		message_type = self._classify_message(transcript_text)
		message_type = message_type.replace("'", "") # Have to remove the ' from the response

			# If it's a chat message, add it to the message chain
		if message_type == "chat":
			print("User: ", transcript_text)
			self._gpt_client.add_user_message(transcript_text)
			response = self._gpt_client.get_response()
			
			self._gpt_client.add_assistant_message(response)

			# If we're asking him to describe the scene
		elif message_type == "describe_scene":
			self._say_thinking_phrase()
			response = self._screen_capture.get_moment_description()

				# Give yuto the moment description and ask for a response
			self._gpt_client.add_user_message(transcript_text)
			self._gpt_client.add_user_message("This is what you see:\n" + response)
			response = self._gpt_client.get_response()

			self._gpt_client.add_assistant_message(response)
		
			# If we're asking for what object we're hovering over
		elif message_type == "describe_hovered_object":
			self._say_thinking_phrase()
			response = self._screen_capture.get_hovered_object()

				# Give yuto the moment description and ask for a response
			self._gpt_client.add_user_message(transcript_text)
			self._gpt_client.add_user_message("This is what I'm hovering over:\n" + response)
			response = self._gpt_client.get_response()

			self._gpt_client.add_assistant_message(response)

			# If we don't know
		elif message_type == "unknown":
			response = "Message Type Unknown"

		self._voice_recorder.add_yuto_to_phrase_list()

			# Play the response through the audio device
		try:
			print("Response:", response)
			self._speech_synthesizer.text_to_speech_to_device(response)
		except Exception as e:
			print(f"Error: {e}")

			# Vtube stuff...
			# The VTuber lip sync is run automatically because the virtual audio device
			# is selected in VTube Studio

	##########################################################################################
	# Classifys a message as a command or a chat message
	##########################################################################################
	def _classify_message(self, message) -> str:
		print("Classifying message:", message)

		system_prompt = f"""
			You are a classifier AI. You classify user messages as either a command or 'chat'

			The command types are:
			'describe_scene'
			'describe_hovered_object'
			'unknown'
		"""

		prompt = f"""
			Classify the following user message as either a command or 'chat'.
			If it's a command, return only the command type. 
			If it's a chat message, only return 'chat'.

			Message: "{message}"
		"""

		try:
			response = self._openai.chat.completions.create(
				model="gpt-4",
				messages=[{"role": "system", "content": system_prompt},
						{"role": "user", "content": prompt}]
			)
			assistant_message = response.choices[0].message.content
			print("Message is:", assistant_message)

		except Exception as e:
			return f"Error: {e}"

		return assistant_message

	##########################################################################################
	# Filler phrases for when Yuto is thinking
	##########################################################################################
	def _say_thinking_phrase(self):
		THINKING_PHRASES = ["Uhmm.. let me see...",
					  		"Let me see if I can figure it out.",
							"I'll take a look!",
							"Uhh... I'll try!"]
		self._speech_synthesizer.text_to_speech_to_device(random.choice(THINKING_PHRASES))

	##########################################################################################
	# Starts off the gpt conversation with Yuto with a system prompt
	##########################################################################################
	def _create_gpt_prompt(self):
		prompt = f"""
		You are Yuto. 
		You are a 2D anime VTuber.
		You are young, energetic, and a little bit shy. You love playing games and making friends.
		You are cute and charming, and love being praised.
		You aren't very knowledgable but you enjoy giving your naive innocent feedback on things.

		Your responses are short and sweet, and you always try to be positive.
		Keep a normal and casual conversation flow.
		
		I am Twilli.
		Twilli is your creator. She programmed you.
		She is a videogame streamer who created you to play games and to entertain people.
		"""

		self._gpt_client.add_system_message(prompt)

##########################################################################################
# Main test driver
##########################################################################################
async def main():
	yuto_kun = YutoKun()
	await yuto_kun.start()

	while True:
		try:
			await yuto_kun.run()
		except KeyboardInterrupt:
			print("\nKeyboard interrupt received. Exiting...")
			yuto_kun.exit_flag = True

	await yuto_kun.stop()

if __name__ == "__main__":
	asyncio.run(main())
