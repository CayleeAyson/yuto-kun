import time
import os
import asyncio
import helpers

import sys
import sounddevice as sd
import spacy
import pyaudio
from yuto_kun import YutoKun
import sherpa_onnx

##########################################################################################
# Voice Recorder
#  - Constantly polls mic to test for decibel levels
#  - Records when decibel levels pass a certain threshold
#  - Utilizes OpenAI speech-to-text to convert recordings to text
##########################################################################################
class VoiceActivatedRecorder:
	def __init__(self,
				 device_name=None,
				 intent_detection_model_filepath="./models/intent_detection_model/",
				 speech_recognizer_model_filepath="./models/speech_recognizer_model/sherpa-onnx-streaming-zipformer-en-2023-06-26/",
				 emotion_lexicon_filepath="./data/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt"
				 ):

		self._device_name = device_name
		self._device_id = 0
		self._intent_detection_model_filepath = intent_detection_model_filepath
		self._speech_recognizer_model_filepath = speech_recognizer_model_filepath
		self._emotion_lexicon_filepath = emotion_lexicon_filepath
		self._sample_rate = 16000 # Model was trained with 16kHz sample rate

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

		print("Loading Speech Recognizer Model...")

			# Load speech recognition model and create a recognizer
		self._speech_recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
			tokens=self._speech_recognizer_model_filepath+"tokens.txt",
			encoder=self._speech_recognizer_model_filepath+"encoder-epoch-99-avg-1-chunk-16-left-128.onnx",
			decoder=self._speech_recognizer_model_filepath+"decoder-epoch-99-avg-1-chunk-16-left-128.onnx",
			joiner=self._speech_recognizer_model_filepath+"joiner-epoch-99-avg-1-chunk-16-left-128.onnx",
			num_threads=1,
			sample_rate=self._sample_rate, 
			feature_dim=80,
			decoding_method="modified_beam_search",
			enable_endpoint_detection=True,
			rule1_min_trailing_silence=2.4,
        	rule2_min_trailing_silence=1.2,
        	rule3_min_utterance_length=300,
			max_active_paths=4,
			provider="cpu",
			blank_penalty=0.0,
			hotwords_file=self._speech_recognizer_model_filepath+"hotwords.txt",
			hotwords_score=2.0,
			modeling_unit="bpe",
			bpe_vocab=self._speech_recognizer_model_filepath+"bpe.vocab"
    	)
		self._recognizer_stream = self._speech_recognizer.create_stream()
		print(f"Speech Recognizer Model loaded from: {self._intent_detection_model_filepath}")

			# Load in the emotion lexicon for sentiment analysis
		self._load_nrc_lexicon("data/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt")
		print(f"Emotion lexicon loaded from: {self._emotion_lexicon_filepath}")

			# Load the trained intent detection model
		self._nlp_intent_model = spacy.load(self._intent_detection_model_filepath)
		print(f"Intent Detection Model loaded from: {self._intent_detection_model_filepath}")

		print(f"Started Voice Recorder ({self._device_name})")

	##########################################################################################
	# Main loop
	# Streams the audio and feeds it into the speech recognizer
	# Ref: https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/speech-recognition-from-microphone-with-endpoint-detection.py
	##########################################################################################
	async def run(self):
		block_size = int(0.1 * self._sample_rate) # Read in 0.1 seconds at a time

			# Stream audio to the recognizer
		async for block in self._audio_stream_generator(block_size):
			block = block.reshape(-1)
			self._recognizer_stream.accept_waveform(self._sample_rate, block)
			
				# Decode audio
			while self._speech_recognizer.is_ready(self._recognizer_stream):
				self._speech_recognizer.decode_stream(self._recognizer_stream)

			is_endpoint = self._speech_recognizer.is_endpoint(self._recognizer_stream)
			last_result = ""

				# Get the result
			result = self._speech_recognizer.get_result(self._recognizer_stream)
			if result and last_result != result:
				last_result = result
				print("\r{}".format(result), end="", flush=True)

					# If we're done with the sentence
				if is_endpoint:
					print("Reached Endpoint!")
					if result:
						await self._handle_recognition_result(result)

					self._speech_recognizer.reset(self._recognizer_stream)
					print("Reset Stream!")

	##########################################################################################
	# Stops the audio input stream and releases resources
	##########################################################################################
	async def stop(self):
		print(f"Stopping voice recorder ({self._device_name})")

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
	# Yields audio blocks from the inputstream
	##########################################################################################
	async def _audio_stream_generator(self, blocksize):
		loop = asyncio.get_running_loop()
		queue = asyncio.Queue()

			# Callback to be called by inputstream whenever there's data
		def callback(indata, frames, time, status):
			if status:
				print(status)
			loop.call_soon_threadsafe(queue.put_nowait, indata.copy())

			# Create input stream and continuously yield data
		with sd.InputStream(device=self._device_id, 
							channels=1, 
							dtype="float32", 
							blocksize=blocksize, 
							callback=callback):
			while True:
				yield await queue.get()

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

