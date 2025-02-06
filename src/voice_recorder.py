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
import helpers

import numpy as np
import azure.cognitiveservices.speech as speechsdk

import spacy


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

			# Spacy NLP
		self._nlp = spacy.load("en_core_web_sm")

			# Sentiment detection lexicon
		self._emotion_lexicon = {}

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
			# Load in the emotion lexicon for sentiment analysis
		self._load_nrc_lexicon("data/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt")

		# Callback for when the recognizer recognizes a sentence
		##########################################################################################
		def handle_recognition_result(evt):
			text = evt.result.text

				# Get sentiment
			emotions = self._analyze_emotion_nrc(text)
			max_value = max(emotions.values()) 

			highest_value_keys = [key for key, value in emotions.items() if value == max_value]

			if __name__ == "__main__": # Print if we're just testing this module, otherwise feed it to Yuto
				print("Twilli: " + text)
				print(emotions)
				print("Highest emotions:", highest_value_keys)
			else:
				# [TODO]
				# Add intent
				# Consider grabbing timestamp of first word spoken

				YutoKun.get_instance().give_context(
					source=__name__,
					content="Twilli: " + text,
					data_type="message",
					metadata={"sentiment": highest_value_keys}
					)
				pass
		##########################################################################################

		# Callback for when the recognizer recognizes starting speech
		##########################################################################################
		def handle_recognizing_result(evt):
			text = "Twilli: " + evt.result.text

			if __name__ == "__main__":
				print("[Current sentence:]", text)
		##########################################################################################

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
	# Load NRC Lexicon
	##########################################################################################
	def _load_nrc_lexicon(self, lexicon_file_path):
		emotion_lexicon = {}

			# Loads each word into the appropriate emotion key in a dictionary
		with open(lexicon_file_path, 'r', encoding='utf-8') as file:
			for line in file:
				word, emotion, association = line.strip().split('\t') # Strip whitespace

					# Adds word into dictionary if it's one we haven't encountered
				if word not in emotion_lexicon:
					emotion_lexicon[word] = {}

					# Adds the sentiment value
				emotion_lexicon[word][emotion] = int(association)

		self._emotion_lexicon = emotion_lexicon
	
	##########################################################################################
	# Get sentiment from lexicon
	##########################################################################################
	def _analyze_emotion_nrc(self, text):
			# Make the text lowercase so we can match it in the lexicon
		doc = self._nlp(text.lower())

			# Initialize counts for all emotions, using the word 'happy'
			# Doesn't matter which word we use though
		emotion_counts = {emotion: 0 for emotion in self._emotion_lexicon['happy']}
		num_words = 0

			# For each token in the doc, grab all the emotion values
		for token in doc:
			word = token.lemma_ # Use lemma for better matching (e.g., 'happier' -> 'happy')

				# Increment count if word is associated with emotion
			if word in self._emotion_lexicon:
				num_words += 1
				for emotion, association in self._emotion_lexicon[word].items():
					emotion_counts[emotion] += association 

			# Normalize values
		for emotion in emotion_counts:
			emotion_counts[emotion] = helpers.normalize(emotion_counts[emotion], 0, num_words)

		return emotion_counts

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

