import asyncio
import helpers
import os

import sys
import sounddevice as sd
import spacy
from yuto_kun import YutoKun

import assemblyai as aai


##########################################################################################
# Voice Recorder
#  - Constantly polls mic to test for decibel levels
#  - Records when decibel levels pass a certain threshold
#  - Utilizes OpenAI speech-to-text to convert recordings to text
##########################################################################################
class VoiceActivatedRecorder:
	def __init__(self,
			     emotion_lexicon_filepath="data/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt",
				 intent_detection_model_filepath="./models/intent_detection_model/"):
		
		self._emotion_lexicon_filepath = emotion_lexicon_filepath
		self._intent_detection_model_filepath = intent_detection_model_filepath
		self._transcriber = None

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
		
		print("Loading Speech Recognizer Model...")
		self._start_assemblyai()

			# Load speech recognition model and create a recognizer
		print(f"Speech Recognizer Model loaded from: AssemblyAI")

			# Load in the emotion lexicon for sentiment analysis
		self._load_nrc_lexicon(self._emotion_lexicon_filepath)
		print(f"Emotion lexicon loaded from: {self._emotion_lexicon_filepath}")

			# Load the trained intent detection model
		self._nlp_intent_model = spacy.load(self._intent_detection_model_filepath)
		print(f"Intent Detection Model loaded from: {self._intent_detection_model_filepath}")

		print(f"Started Voice Recorder")

	##########################################################################################
	# Main loop
	# Streams the audio and feeds it into the speech recognizer
	# Ref: https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/speech-recognition-from-microphone-with-endpoint-detection.py
	##########################################################################################
	async def run(self):
		pass

	##########################################################################################
	# Stops the audio input stream and releases resources
	##########################################################################################
	async def stop(self):
		self._transcriber.close()
		print(f"Stopping voice recorder")

	##########################################################################################
	# Starts up AssemblyAI
	##########################################################################################
	def _start_assemblyai(self):
		aai.settings.api_key = "fb288a2b21c24469a69a068e50425cc0"#os.environ.get("ASSEMBLYAI_API_KEY")

		def on_open(session_opened: aai.RealtimeSessionOpened):
			print("AssemblyAI Session ID:", session_opened.session_id)

		def on_data(transcript: aai.RealtimeTranscript):
			if not transcript.text:
				return

			if isinstance(transcript, aai.RealtimeFinalTranscript):
				print(transcript.text, end="\r\n")
			else:
				print(transcript.text, end="\r")

		def on_error(error: aai.RealtimeError):
			print("An error occurred:", error)

		def on_close():
			print("Closing Session")

		self._transcriber = aai.RealtimeTranscriber(
			sample_rate=16_000,
			on_data=on_data,
			on_error=on_error,
			on_open=on_open,
			on_close=on_close,
			word_boost=["Yuto", "Yuto kun", "yuto", "yuto kun"],
			end_utterance_silence_threshold=500
		)
		self._transcriber.connect()

		microphone_stream = aai.extras.MicrophoneStream(sample_rate=16_000)
		self._transcriber.stream(microphone_stream)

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

