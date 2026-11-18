import os
import azure.cognitiveservices.speech as speechsdk
import sounddevice as sd
import numpy as np

import helpers
import asyncio

import time
import threading

MAX_SUBTITLES_CHAR_LENGTH = 80
SUBTITLE_FADE_TIME = 1.0

##########################################################################################
# Speech Synthesizer
#  - Uses azure's speech synthesis to convert text to speech
#    See: https://learn.microsoft.com/en-us/azure/ai-services/speech-service/get-started-text-to-speech
##########################################################################################
class SpeechSynthesizer:
	def __init__(self, 
				 voice="en-US-SerenaMultilingualNeural",
				 pitch="+15%",
				 rate=1.1,
				 style="Shy",
				 device_name="CABLE Input (VB-Audio Virtual Cable)",
				 audio_format=speechsdk.SpeechSynthesisOutputFormat.Raw44100Hz16BitMonoPcm):
		
			# Customizable parameters
		self.pitch = pitch			     # The pitch of the speech
		self.rate = rate			     # The rate of the speech
		self.style = style			     # The style of the speech (whispering, etc.)
		self._voice = voice			     # The voice to use
		self.device_name = device_name   # The device to play the audio on
		self.audio_format = audio_format # The audio format to use

			# Speech synthesizer objects
		self.speech_config = None
		self._synthesizer = None
		
			# Speech state
		self._is_playing = False		
		self._current_spoken_text = ""

			# Subtitles state
		self._subtitles_file = None
		self._time_passed_since_subtitle = 0.0
		
		self._event_loop = None

		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

	##########################################################################################
	# Starts the speech synthesizer
	##########################################################################################
	@helpers.log_start
	async def start(self):
			# Configure the speech synthesizer
		self.speech_config = speechsdk.SpeechConfig(subscription=os.environ.get('AZURE_SPEECH_KEY'), # Added AZURE for clarity
											  		region=os.environ.get('AZURE_SPEECH_REGION'))
		self.speech_config.set_speech_synthesis_output_format(self.audio_format)
		self.speech_config.speech_synthesis_voice_name = self._voice
		self.speech_config.set_property(property_id=speechsdk.PropertyId.SpeechServiceResponse_RequestSentenceBoundary, value='true')

			# Create the speech synthesizer
		self._audio_output_callback = self.CustomPushAudioOutputCallback()
		push_stream = speechsdk.audio.PushAudioOutputStream(self._audio_output_callback)
		audio_config = speechsdk.audio.AudioOutputConfig(stream=push_stream)
		self._synthesizer = speechsdk.SpeechSynthesizer(speech_config=self.speech_config, audio_config=audio_config)
		
			# Connect callbacks
		self._synthesizer.synthesis_word_boundary.connect(self._word_boundary_callback)
		self._event_loop = asyncio.get_event_loop()

			# Open file to write subtitles for OBS
		self._subtitles_file = open("res\subtitles.txt", "w")

	##########################################################################################
	# Stops the speech synthesizer
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		self.stop_audio()

	##########################################################################################
	# Audio Output Callback
	#  - Creates the buffer to hold the audio data
	##########################################################################################
	class CustomPushAudioOutputCallback(speechsdk.audio.PushAudioOutputStreamCallback):
		def __init__(self):
			super().__init__()
			self.audio_buffer = bytearray()

		def write(self, audio_buffer: memoryview):
			self.audio_buffer.extend(audio_buffer)
			return len(audio_buffer)

		def get_audio_data(self):
			return bytes(self.audio_buffer)
		
		def clear_buffer(self):
			self.audio_buffer = bytearray()

	##########################################################################################
	# Set the voice
	#  - List of voices:
	# 	 https://speech.microsoft.com/portal/voicegallery
	##########################################################################################
	def set_voice(self, voice):
		self._voice = voice
		self._synthesizer.SelectVoice(self._voice)

	##########################################################################################
	# Starts the text-to-speech synthesis
	#  - Uses SSML to control the speech synthesis
	#    See: https://learn.microsoft.com/en-us/azure/ai-services/speech-service/speech-synthesis-markup-structure
	##########################################################################################
	async def synthesize_speech(self, text, rate_modifier=1.0):
		text = text.replace("\n", " ")
		self._current_spoken_text = ""
		self._is_playing = True

		try:
			ssml_text = f"""
			<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xmlns:mstts="http://www.w3.org/2001/mstts" xml:lang="en-US">
				<voice name="{self.speech_config.speech_synthesis_voice_name}">
					<mstts:express-as style="{self.style}">
						<prosody pitch="{self.pitch}" rate="{self.rate * rate_modifier}">
							{text}
						</prosody>
					</mstts:express-as>
				</voice>
			</speak>
			"""
			self._logger.debug("Attempting to synthesize speech")

				# Although the synthesis is asynchronous and non-blocking, getting the result isnt
				# So we gotta run the "getting" on an asyncio thread and wait for it
			timer = helpers.get_timer()
			future_result = self._synthesizer.speak_ssml_async(ssml_text)
			result = await asyncio.to_thread(future_result.get)

			if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
				self._logger.debug("Speech synthesis succeeded.")
				audio_data = self._audio_output_callback.get_audio_data()

				await self._play_audio_on_device(audio_data)
				self._logger.debug(f"Speech synthesis took {timer.get_time_elapsed()} seconds.")

			elif result.reason == speechsdk.ResultReason.Canceled:
				cancellation_details = result.cancellation_details
				self._logger.warning("Speech synthesis canceled:", cancellation_details.reason)
				
				if cancellation_details.reason == speechsdk.CancellationReason.Error:
					self._logger.error("Error details:", cancellation_details.error_details)

		except Exception as e:
			self._logger.error("An error occurred:", str(e))
		
		await self.fade_subtitles()
		self._is_playing = False

	##########################################################################################
	# Will wait until done speaking, then return
	##########################################################################################
	async def wait_till_done_speaking(self):
		await asyncio.sleep(2.0)
		while self._is_playing:
			await asyncio.sleep(0.1)
			
	##########################################################################################
	# Subtitle modification
	##########################################################################################
	async def fade_subtitles(self):
		await asyncio.sleep(SUBTITLE_FADE_TIME)
		self._current_spoken_text = ""
		self.write_subtitles()
	
	def write_subtitles(self):
		if self._subtitles_file:
			self._subtitles_file.seek(0)
			self._subtitles_file.write(self._current_spoken_text)
			self._subtitles_file.truncate()
			self._subtitles_file.flush()
	
	##########################################################################################
	# This is called on every word boundary, but it isnt timed with the speech
	# so we gotta manually sleep to sync it up
	##########################################################################################
	def _word_boundary_callback(self, evt: speechsdk.SpeechSynthesisWordBoundaryEventArgs):
		asyncio.run_coroutine_threadsafe(self._update_spoken_text(evt), self._event_loop)

	async def _update_spoken_text(self, evt: speechsdk.SpeechSynthesisWordBoundaryEventArgs):
		WORD_BOUNDARY_TICKS_PER_SECOND = 10000000
		wait_time = evt.audio_offset / WORD_BOUNDARY_TICKS_PER_SECOND

		await asyncio.sleep(wait_time)
		
		if evt.boundary_type == speechsdk.SpeechSynthesisBoundaryType.Word:
			if self._current_spoken_text.endswith("..."):
				self._current_spoken_text = ""
			
			self._current_spoken_text += " " + evt.text
			self._current_spoken_text = self._current_spoken_text.strip()

			if len(self._current_spoken_text) > MAX_SUBTITLES_CHAR_LENGTH:
				self._current_spoken_text += "..."

		elif evt.boundary_type == speechsdk.SpeechSynthesisBoundaryType.Punctuation:
				self._current_spoken_text += evt.text

		self.write_subtitles()

		if __name__ == "__main__":
			print(f"Current spoken text: {self._current_spoken_text}", end="\r", flush=True)

	##########################################################################################
	# Starts the audio input stream
	##########################################################################################
	async def _play_audio_on_device(self, audio_data):
		devices = sd.query_devices()
		device = next((d for d in devices if self.device_name.lower() in d['name'].lower()), None)

		if not device:
			self._logger.error(f"Device '{self.device_name}' not found.")
			return

		device_id = device['index']
		self._logger.debug(f"Playing audio on device: {self.device_name} (ID: {device_id})")

		audio_array = np.frombuffer(audio_data, dtype=np.int16)
		sd.play(audio_array, samplerate=44100, device=device_id)
		await asyncio.to_thread(sd.wait)

			# Clear audio buffer for the next voice message
		self._audio_output_callback.clear_buffer()

	##########################################################################################
	# Stops voice
	##########################################################################################
	def stop_audio(self):
		if self._is_playing:
			sd.stop()
			self._is_playing = False

##########################################################################################
# Main test driver
##########################################################################################a
async def main():
	TEXT = "Hey, how are you doing? I hope you're doing well! What's the weather like? What are we doing today? I hope it's sunny! I love sunny days!"

	tts_player = SpeechSynthesizer()
	await tts_player.start()
	await tts_player.synthesize_speech(TEXT)
	await tts_player.stop()

if __name__ == "__main__":
	asyncio.run(main())