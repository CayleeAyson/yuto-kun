##### [TODO]
# Background Noise Calibration
#   - Dynamically compute baseline noise level and automatically adjust activation
#     threshold
# Input overflor error
#   - After the end of each sound recording, audio status becomes "input over flow"
#########################################################################################
import time
import io
import wave
import os
import re
import asyncio

import numpy as np
import azure.cognitiveservices.speech as speechsdk

##########################################################################################
# Voice Recorder
#  - Constantly polls mic to test for decibel levels
#  - Records when decibel levels pass a certain threshold
#  - Utilizes OpenAI speech-to-text to convert recordings to text
##########################################################################################
class VoiceActivatedRecorder:
	def __init__(self,
				 silence_duration = 3, # How many seconds until we cut off the recording
				 on_transcription = None,
				 device_name=None,
				 subscription_key=os.environ.get('SPEECH_KEY'), 
				 region=os.environ.get('SPEECH_REGION')): # Callback function to be called whenever a transcription is made    

		self._silence_duration = silence_duration
		self._on_transcription = on_transcription
		self.device_name = device_name
		self.speech_config = speechsdk.SpeechConfig(subscription=subscription_key, region=region)

			# Defing
		#self.speech_config.speech_recognition_language = "en-US"
			# Used to start a timer that will cut the recording off after a set time
		self._last_speech_time = time.time()

			# Set up which device to get audio from		
		audio_config = None
		if self.device_name is None:
			self.device_name = "default"
			audio_config = speechsdk.AudioConfig(use_default_microphone=True)
		else:
			audio_config = speechsdk.AudioConfig(device_name=device_name)

		self._recognizer = speechsdk.SpeechRecognizer(speech_config=self.speech_config, audio_config=audio_config)
		self.add_yuto_to_phrase_list()
		
		print(f"🎙️ Listening from device {device_name}...")

	##########################################################################################
	# Starts the audio input stream
	##########################################################################################
	def start(self):
			# Callback for when the recognizer recognizes a sentence
		def handle_recognition_result(evt):
			result = evt.result.text

			print("\n[Sending full sentence:]", result)  # Process full sentence here
			self._on_transcription(result)

		def handle_recognizing_result(evt):
			result = evt.result.text
			print("\n[Current sentence:]", result)

			# Azure has trouble recognizing "Yuto" (openai's whisper didnt!)
			# So we add it to the phrase list. Helps it a lot!
		self._recognizer.recognized.connect(handle_recognition_result)
		self._recognizer.recognizing.connect(handle_recognizing_result)

		self._recognizer.start_continuous_recognition_async()
		print("Started continuos recognition...")

	##########################################################################################
	# Stops the audio input stream and releases resources
	##########################################################################################
	def stop(self):
		self._recognizer.stop_continuous_recognition_async()
		print(f"🎙️ Stop listening from device {self.device_name}...")

	##########################################################################################
	# Adds Yuto oto the phrase list
	##########################################################################################
	def add_yuto_to_phrase_list(self):
			phrase_list_grammar = speechsdk.PhraseListGrammar.from_recognizer(self._recognizer)
			phrase_list_grammar.addPhrase("Yuto")
			phrase_list_grammar.addPhrase("Yuto-kun")
			phrase_list_grammar.addPhrase("Yūto")
			phrase_list_grammar.addPhrase("Yūto-kun")
			#phrase_list_grammar.addPhrase("Yuuto")
			#phrase_list_grammar.addPhrase("Yuuto-kun")
			#phrase_list_grammar.addPhrase("You-toh-kun")
			#phrase_list_grammar.addPhrase("Yoo-to-kun")
			#phrase_list_grammar.addPhrase("Yuto kun")
			#phrase_list_grammar.addPhrase("Yoo-toh")
			#phrase_list_grammar.addPhrase("Yoo toh")

	##########################################################################################
	# Checks if a sentence is a complete sentence
	##########################################################################################
	def _is_sentence_complete(text):
		return bool(re.search(r'[.!?]$', text.strip()))
	
	##########################################################################################
	# Checks for a long pause
	##########################################################################################
	def check_for_long_pause(self):
		if time.time() - self._last_speech_time > self._silence_duration:
			return True
		else:
			return False

##########################################################################################
# Main test driver
##########################################################################################

async def main():
	def activated_recorder_callback(text):
		print("Received Text:", {text})

	try:
		recorder = VoiceActivatedRecorder(on_transcription=activated_recorder_callback)
		recorder.start()

		print("Press Ctrl+C to exit.")
		while True:
			time.sleep(1)  # Simulate main loop doing other tasks
	
	except KeyboardInterrupt:
		print("\nKeyboard interrupt received. Exiting...")

	finally:
		recorder.stop()

if __name__ == "__main__":
	asyncio.run(main())

