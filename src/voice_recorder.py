import asyncio
import helpers

import sys
import sounddevice as sd
import spacy
from yuto_kun import YutoKun

import google.cloud.speech_v2 as speech
import pyaudio
import time
import sys

from google.cloud.speech_v2.types import cloud_speech as cloud_speech_types

##########################################################################################
# Voice Recorder
#  - Constantly polls mic to test for decibel levels
#  - Records when decibel levels pass a certain threshold
#  - Utilizes OpenAI speech-to-text to convert recordings to text
##########################################################################################
class VoiceActivatedRecorder:
	def __init__(self,
			  	 device_name=None,
			  	 samplerate=16000,
				 chunksize=1024,
				 audio_format=pyaudio.paInt16,
				 stream_restart_time=200,
				 emotion_lexicon_filepath="data/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt",
				 intent_detection_model_filepath="./models/intent_detection_model/"):

		self._device_name = device_name
		self._device_id = 0
		self._samplerate = samplerate					# Sample rate of
		self._chunksize = chunksize						# Size of audio chunks to send
		self._audio_format = audio_format				# Audio format
		self._stream_restart_time = stream_restart_time # Restart stream after this many seconds

		self._emotion_lexicon_filepath = emotion_lexicon_filepath
		self._intent_detection_model_filepath = intent_detection_model_filepath

		self._googleclient = None

			# Spacy NLP
		self._nlp = spacy.load("en_core_web_sm")

			# Sentiment detection lexicon
		self._emotion_lexicon = {}

			# Intent detection
		self._previous_sentence = "[NO_PREVIOUS_SENTENCE]"

	##########################################################################################
	# Starts the audio input stream
	##########################################################################################
	async def start(self):
		print("******** Starting Voice Activated Recorder ********")

			# Check for input devices
		print("Checking for input devices...")
		devices = sd.query_devices()
		if len(devices) == 0:
			print("No microphone devices found")
			sys.exit(-1)

			# Get default microphone device if we didn't specify one
		if self._device_name is None:
			self._device_id = sd.default.device[0]
			self._device_name = devices[self._device_id]["name"]
			print(f'Using default input device: {devices[self._device_id]["name"]}')

			# Otherwise, find the specified device
		else:
			device = next((d for d in devices if self._device_name.lower() in d['name'].lower()), None)
			if not device:
				print(f"Input device '{self._device_name}' not found. Switching to default")
				self._device_id = sd.default.device[0]
				self._device_name = devices[self._device_id]["name"]
			else:
				self._device_id = device['index']

			# Connect to Google Cloud Speech-to-Text
		print("Connecting to Google Cloud Speech-to-Text in us-west1 region")
		self._googleclient = speech.SpeechAsyncClient() # Correct: Explicit region 
		#self._googleclient = speech.SpeechAsyncClient(client_options={"api_endpoint": "us-west1-speech.googleapis.com:443"}) # Correct: Explicit region 


		'''
			# Phrase set so that google can boost certain words
		phrases = [cloud_speech_types.PhraseSet.Phrase(value="Yuto-kun",  boost=20),
				   cloud_speech_types.PhraseSet.Phrase(value="Yuto kun",  boost=20),
				   cloud_speech_types.PhraseSet.Phrase(value="Hey, Yuto.", 	  boost=20),
				   cloud_speech_types.PhraseSet.Phrase(value="Hey, Yuto-kun.", 	  boost=20),
				   cloud_speech_types.PhraseSet.Phrase(value="Hi, Yuto.", 	  boost=20),
				   cloud_speech_types.PhraseSet.Phrase(value="Hi, Yuto-kun.", 	  boost=20),
				   cloud_speech_types.PhraseSet.Phrase(value="Yuto", 	  boost=20),
				   cloud_speech_types.PhraseSet.Phrase(value="Yuto", 	  boost=20),
				   cloud_speech_types.PhraseSet.Phrase(value="Yuto", 	  boost=20),
				   cloud_speech_types.PhraseSet.Phrase(value="Yuto", 	  boost=20),
				   cloud_speech_types.PhraseSet.Phrase(value="Yuto", 	  boost=20),
				   cloud_speech_types.PhraseSet.Phrase(value="Yuto", 	  boost=20),
				   cloud_speech_types.PhraseSet.Phrase(value="you toe",   boost=-20),
				   cloud_speech_types.PhraseSet.Phrase(value="you do",    boost=-20),
				   cloud_speech_types.PhraseSet.Phrase(value="Ito",  	  boost=-20),
				   cloud_speech_types.PhraseSet.Phrase(value="you tokun", boost=-20),
				   cloud_speech_types.PhraseSet.Phrase(value="You don't",  boost=-20),
				   cloud_speech_types.PhraseSet.Phrase(value="you tell",  boost=-20)]
		phrase_set = speech.PhraseSet(phrases=phrases)
		'''
		#adaptation_phrase_set = speech.SpeechAdaptation.AdaptationPhraseSet(inline_phrase_set=phrase_set)
		adaptation_phrase_set = speech.SpeechAdaptation.AdaptationPhraseSet(phrase_set="projects/98342460527/locations/global/phraseSets/yuto-kun")
		
			# Set up Google Cloud Speech-to-Text API
		self._recognition_config = speech.RecognitionConfig(
			explicit_decoding_config=speech.ExplicitDecodingConfig(
				encoding=speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
				sample_rate_hertz=self._samplerate,
				audio_channel_count=1
			),
			model="long",
			language_codes=["en-US"],
			features=speech.RecognitionFeatures(
				enable_word_time_offsets=False,
				enable_word_confidence=False,
				enable_automatic_punctuation=True,
				enable_spoken_punctuation=True,
				enable_spoken_emojis=True,
				profanity_filter=False
			),
			adaptation=speech.SpeechAdaptation(phrase_sets=[adaptation_phrase_set])
		)
		
		speech.CustomClass()
		speech.CustomClass.ClassItem()
		self._streaming_config = cloud_speech_types.StreamingRecognitionConfig(config=self._recognition_config)

			# Load in the emotion lexicon for sentiment analysis
		self._load_nrc_lexicon(self._emotion_lexicon_filepath)
		print(f"Emotion lexicon loaded from: {self._emotion_lexicon_filepath}")

			# Load the trained intent detection model
		self._nlp_intent_model = spacy.load(self._intent_detection_model_filepath)
		print(f"Intent Detection Model loaded from: {self._intent_detection_model_filepath}")

	##########################################################################################
	# Main loop
	# Streams the audio and feeds it into the speech recognizer
	# Ref: https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/speech-recognition-from-microphone-with-endpoint-detection.py
	##########################################################################################
	async def run(self):
		stream_id = 0

		print("Entering main loop...")
			# Main loop
		while True:
				# Generator that yields the config first, then yields our audio data wrapped in a
				# recognizer request
			async def request_generator(audio_generator):
				config_request = cloud_speech_types.StreamingRecognizeRequest(
					recognizer="projects/98342460527/locations/global/recognizers/yuto-kun-speech-recognizer-global",
					#recognizer="projects/98342460527/locations/us-west1/recognizers/yuto-kun-speech-recognizer",
					streaming_config=self._streaming_config
				)
				yield config_request

				async for audio_chunk in audio_generator:
					audio_bytes = audio_chunk.tobytes()
					yield cloud_speech_types.StreamingRecognizeRequest(audio=audio_bytes)

			print(f"Starting google stream: stream_id = {stream_id}")
			request_stream = request_generator(self._audio_stream_generator()) # Get the async generator object directly

			print("Starting google stream")
			response_stream = await self._googleclient.streaming_recognize(requests=request_stream) # AWAIT streaming_recognize

			print(f"Streaming recognize: Stream started {stream_id}")

				# Set a timer on the stream, because google audio streaming cuts you off
				# after 5 seconds
			start_time = time.time()
			while time.time() - start_time < self._stream_restart_time:
				try:
						# Skip responses with no results
					# CORRECT ITERATION - Use async for to iterate over response_stream ASYNCHRONOUSLY
					async for response in response_stream: # Use async for HERE

						print("Got response!")
						if not response.results:
							continue
						result = response.results[0]
						if not result.alternatives:
							continue

							# Get result
						transcript = result.alternatives[0].transcript
						if result.is_final:
							await self._handle_recognition_result(transcript)
							print(f"Final Transcript: {transcript}")
						else:
							print(f"Interim Transcript: {transcript}", end='\r')

					# Break out of main loop on interrupt
				except KeyboardInterrupt:
					print("\nStopping transcription.")
					return

				except asyncio.CancelledError as e: # Catch asyncio.CancelledError specifically
					print(f"Stream cancelled (asyncio.CancelledError): {e}") # Log CancelledError
					print(f"CancelledError Details: {e}") # Print CancelledError details
					print(f"Attempting to restart stream: stream_id = {stream_id}") # Include stream_id in restart message
					await asyncio.sleep(1)
					break

				except Exception as e:
					print(f"An error occurred during streaming: Type: {type(e)}, Error: {e}") # More specific error info
					print("Attempting to restart stream...")
					await asyncio.sleep(1)

			stream_id += 1

	##########################################################################################
	# Stops the audio input stream and releases resources
	##########################################################################################
	async def stop(self):
		self._googleclient
		print(f"Stopping voice recorder")

	##########################################################################################
	# Audio stream. Generator function.
	##########################################################################################
	async def _audio_stream_generator(self):
		loop = asyncio.get_running_loop()
		queue = asyncio.Queue()

			# Callback to be called by inputstream whenever there's data
		def callback(indata, frames, time, status):
			if status:
				print(status)
			try:
				loop.call_soon_threadsafe(queue.put_nowait, indata.copy())
			except Exception as e:
				print(f"Error in callback: {e}") # Log errors in callback

			# Create input stream and continuously yield data
		try:
			with sd.InputStream(device=self._device_id, 
					   			samplerate=self._samplerate,
								channels=1, 
								dtype="int16", 
								blocksize=self._chunksize, 
								callback=callback):
				print("Audio stream started") # Indicate stream start
				while True:
					try:
						data = await queue.get()		
						yield data
					except asyncio.CancelledError:
						print("Audio stream generator cancelled")
						break
					except Exception as e:
						print(f"Error in audio generator loop: {e}") # Log errors in generator loop
						break

		except Exception as e:
			print(f"Error starting audio stream: {e}") # Log errors starting stream

	##########################################################################################
	# Handles intent detection and sentiment analysis and then feeds the result
	# to Yuto-kun
	##########################################################################################
	async def _handle_recognition_result(self, text):
			# Analyze sentiment
		emotions = self._analyze_emotion_nrc(text)
		max_value = max(emotions.values()) 

		highest_value_keys = [key for key, value in emotions.items() if value == max_value]

			# Predict intent
		SENTENCE_SEPERATOR = "\n"
		context_input_text = SENTENCE_SEPERATOR.join([self._previous_sentence, text]).strip() # Use the same sentence_separator as in training
		predicted_intent, confidence = self._predict_intent(context_input_text) 

		self._previous_sentence = text

			# Print if we're just testing this module, otherwise feed it to Yuto
		if __name__ == "__main__": 
			print("Twilli: " + text)
			print(emotions)
			print("Highest emotions:", highest_value_keys)
			print(f"Context Input: '{context_input_text}' - Predicted Intent: {predicted_intent}, Confidence: {confidence:.4f}")
		else:
			# [TODO]
			# Consider grabbing timestamp of first word spoken
			YutoKun.get_instance().give_context(
				source=__name__,
				content="Twilli: " + text,
				data_type="message",
				metadata={"sentiment": highest_value_keys,
			  			  "intent": predicted_intent}
				)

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
	# Find the intent of the message
	##########################################################################################
	def _predict_intent(self, text):
		doc = self._nlp_intent_model(text)

			# Return None intent and 0.0 confidence if no textcat component
		if "textcat" not in self._nlp_intent_model.pipe_names:
			print("Error: 'textcat' component not found in the loaded spaCy model.")
			return None, 0.0

			# Return None intent and 0.0 confidence if no categories are found
		catagories = doc.cats 
		if not catagories:
			return None, 0.0

			# Get the intent with the highest probability, and it's confidence level
		predicted_intent = max(catagories, key=catagories.get) 
		confidence = catagories[predicted_intent]

		return predicted_intent, confidence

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
# Main test driver
##########################################################################################
async def main():
	YutoKun()
	recorder = VoiceActivatedRecorder()

	try:
		await recorder.start()
		print("Press Ctrl+C to exit.")

		while True:
			await recorder.run()

	except KeyboardInterrupt:
		print("\nKeyboard interrupt received. Exiting...")

	finally:
		await recorder.stop()

if __name__ == "__main__":
	asyncio.run(main())