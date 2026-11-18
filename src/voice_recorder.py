import asyncio
import helpers

import sys
import sounddevice as sd
from yuto_kun import YutoKun

import google.cloud.speech_v2 as speech
import pyaudio
import time
import sys

from google.cloud.speech_v2.types import cloud_speech as cloud_speech_types

# from line_profiler import profile (Removed, idk wtf this is)
import logging

##########################################################################################
# Voice Recorder
#  - Constantly polls mic to test for decibel levels
#  - Records when decibel levels pass a certain threshold
#  - Utilizes google speech-to-text to convert recordings to text
##########################################################################################
class VoiceActivatedRecorder:
	def __init__(self,
			  	 device_name=None,
			  	 samplerate=16000,
				 chunksize=1024,
				 audio_format=pyaudio.paInt16,
				 stream_restart_time=200):

		self._device_name = device_name
		self._device_id = 0
		self._samplerate = samplerate					# Sample rate of
		self._chunksize = chunksize						# Size of audio chunks to send
		self._audio_format = audio_format				# Audio format
		self._stream_restart_time = stream_restart_time # Restart stream after this many seconds

		self._google = None
		
		self._is_talking = False

		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

	##########################################################################################
	# Starts the audio input stream
	##########################################################################################
	@helpers.log_start
	async def start(self):
			# Check for input devices
		self._logger.info("Checking for input devices...")
		devices = sd.query_devices()
		if len(devices) == 0:
			self._logger.critical("No microphone devices found")
			sys.exit(-1)

			# Get default microphone device if we didn't specify one
		if self._device_name is None:
			self._device_id = sd.default.device[0]
			self._device_name = devices[self._device_id]["name"]
			self._logger.info(f'Using default input device: {devices[self._device_id]["name"]}')

			# Otherwise, find the specified device
		else:
			device = next((d for d in devices if self._device_name.lower() in d['name'].lower()), None)
			if not device:
				self._logger.info(f"Input device '{self._device_name}' not found. Switching to default")
				self._device_id = sd.default.device[0]
				self._device_name = devices[self._device_id]["name"]
			else:
				self._device_id = device['index']

			# Connect to Google Cloud Speech-to-Text
		self._logger.info("Connecting to Google Cloud Speech-to-Text")
		self._google = speech.SpeechAsyncClient()

			# Phrase set containing "Yuto-kun", to help Google recognize him
		adaptation_phrase_set = speech.SpeechAdaptation.AdaptationPhraseSet(phrase_set="projects/98342460527/locations/global/phraseSets/yuto-kun")

			# Normalization entries. Replaces certain phrases from the transcription with another phrase
		normalization_entries = [speech.TranscriptNormalization.Entry(search="You tokun", replace="Yuto-kun", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="You token", replace="Yuto-kun", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="You duncan", replace="Yuto-kun", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="You dokun", replace="Yuto-kun", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="you doc Kun", replace="Yuto-kun", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="Udo kun", replace="Yuto", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="You takun", replace="Yuto-kun", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="You tell kun", replace="Yuto-kun", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="You tell", replace="Yuto", case_sensitive=False),
						   		 speech.TranscriptNormalization.Entry(search="Ito", replace="Yuto", case_sensitive=False),
						   		 speech.TranscriptNormalization.Entry(search="You tom", replace="Yuto", case_sensitive=False),
						   		 speech.TranscriptNormalization.Entry(search="You toe", replace="Yuto", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="tokun", replace="Yuto-kun", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="Utah", replace="Yuto", case_sensitive=False),
								 ]

			# Set up Google Cloud Speech-to-Text API
		self._recognition_config = speech.RecognitionConfig(
			explicit_decoding_config=speech.ExplicitDecodingConfig(
				encoding=speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
				sample_rate_hertz=self._samplerate,
				audio_channel_count=1
			),
			model="latest_long", # WE USED LATEST_SHORT AND IT STALLS. STICK TO LONG
			language_codes=["en-US"],
			features=speech.RecognitionFeatures(
				enable_word_time_offsets=False,
				enable_word_confidence=False,
				enable_automatic_punctuation=True,
				enable_spoken_punctuation=True,
				enable_spoken_emojis=True,
				profanity_filter=False
			),
			adaptation=speech.SpeechAdaptation(phrase_sets=[adaptation_phrase_set]),
			transcript_normalization=speech.TranscriptNormalization(entries=normalization_entries),
			
		)

		streaming_features = speech.StreamingRecognitionFeatures(interim_results=True)
		self._streaming_config = cloud_speech_types.StreamingRecognitionConfig(config=self._recognition_config, 
																		 	   streaming_features=streaming_features
																			   )

	##########################################################################################
	# Main loop
	# Streams the audio and feeds it into the speech recognizer
	##########################################################################################
	async def run(self):
		stream_id = 0

			# Main loop
		while True:
				# Generator that yields the config first, then yields our audio data wrapped in a
				# recognizer request
			async def request_generator(audio_generator):
				config_request = cloud_speech_types.StreamingRecognizeRequest(
					recognizer="projects/98342460527/locations/global/recognizers/yuto-kun-speech-recognizer-global",
					streaming_config=self._streaming_config
				)
				yield config_request

				async for audio_chunk in audio_generator:
					audio_bytes = audio_chunk.tobytes()
					yield cloud_speech_types.StreamingRecognizeRequest(audio=audio_bytes)

			request_stream = request_generator(self._audio_stream_generator())

			self._logger.info(f"Starting Audio Stream {stream_id} to Google Speech-to-Text")
			
			response_stream = await self._google.streaming_recognize(requests=request_stream)

				# Set a timer on the stream, because google audio streaming cuts you off
				# after 5 seconds
			loop = asyncio.get_running_loop()
			start_time = loop.time()
			while loop.time() - start_time <= self._stream_restart_time:	
				try:
					async for response in response_stream:
							# Skip blank responses 
						if not response.results:
							continue
						result = response.results[0]
						if not result.alternatives:
							continue
						
							# Once we start a sentence, let Yuto know
						if self._is_talking is False:
							self._is_talking = True
							helpers.fire_and_forget(self._notify_started_speaking)
			
						transcript = result.alternatives[0].transcript

							# If it's detected that we're done speaking
						if result.is_final:
							self._is_talking = False
							helpers.fire_and_forget(self._handle_recognition_result, transcript)
							if loop.time() - start_time > self._stream_restart_time: # Restart stream if time elapsed
								break
						else:
							self._logger.debug(f"Interim Transcript: {transcript}")

					# Break out of main loop on interrupt
				except KeyboardInterrupt:
					self._logger.info("Stopping transcription.")
					raise e

				except asyncio.CancelledError as e: 
					self._logger.info("Stopping transcription.")
					raise e

				except Exception as e:
					self._logger.error(f"An error occurred during streaming: Type: {type(e)}, Error: {e}")
					await asyncio.sleep(1)
					break
			
			stream_id += 1

	##########################################################################################
	# Stops the audio input stream and releases resources
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		pass

	##########################################################################################
	# Audio stream. Generator function.
	##########################################################################################
	async def _audio_stream_generator(self):
		loop = asyncio.get_running_loop()
		queue = asyncio.Queue()

			# Callback to be called by inputstream whenever there's data
		def callback(indata, frames, time, status):
			inner_callback_timer = helpers.get_timer() # Timer inside callback
			logging.getLogger(__name__).debug(f"Callback - START") # Log start of callback

			if status:
				print(status)
			try:
				loop.call_soon_threadsafe(queue.put_nowait, indata.copy())
			except Exception as e:
				self._logger.error(f"Error in callback: {e}") # Log errors in callback

			elapsed_time = inner_callback_timer.get_time_elapsed()
			logging.getLogger(__name__).debug(f"Callback - END - Time in callback: {elapsed_time:.6f} seconds")

			# Create input stream and continuously yield data
		try:
			with sd.InputStream(device=self._device_id, 
					   			samplerate=self._samplerate,
								channels=1, 
								dtype="int16", 
								blocksize=self._chunksize, 
								callback=callback):
				self._logger.info("Sound device input stream started")
				while True:
					try:
						data = await queue.get()		
						yield data
					except asyncio.CancelledError as e:
						self._logger.error(f"Audio stream generator cancelled: {e}")
						break
					except Exception as e:
						self._logger.error(f"Error in audio generator loop: {e}") # Log errors in generator loop
						break

		except Exception as e:
			print(f"Error starting audio stream: {e}") # Log errors starting stream

	##########################################################################################
	#  - source: module name
	#  - content: data
	#  - data_type: "message", "event"
	#  - timestamp: the timestamp
	#  - metadata: "noteworthiness", "event_type", "event_summary", "reasoning", 'intent'
	##########################################################################################
	# Tells Yuto we started speaking
	##########################################################################################
	async def _notify_started_speaking(self):
		self._logger.info("Voice detected!")

		if __name__ != "__main__":
			await YutoKun.get_instance().give_context(
				source="voice_recorder",
				content="[START]",
				data_type="chat",
				timestamp=helpers.get_timestamp())

	# Sends the voice data to Yuto
	##########################################################################################
	async def _handle_recognition_result(self, text):
		self._logger.info(f"Text Recognized: {text}") 
		
		if __name__ != "__main__":
			await YutoKun.get_instance().give_context(
				source="voice_recorder",
				content=text,
				data_type="chat",
				timestamp=helpers.get_timestamp())

##########################################################################################
# Main test driver
##########################################################################################
async def main():
	recorder = VoiceActivatedRecorder()

	try:
		await recorder.start()
		print("Press Ctrl+C to exit.")

		await recorder.run()

	except asyncio.CancelledError:
		print("\nKeyboard interrupt received. Exiting...")

	finally:
		await recorder.stop()

if __name__ == "__main__":
	asyncio.run(main())