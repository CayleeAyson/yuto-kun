import os
import azure.cognitiveservices.speech as speechsdk
import sounddevice as sd
import numpy as np

import helpers
import asyncio
##########################################################################################
# Speech Synthesizer
#  - Uses azure's speech synthesis to convert text to speech
#    See: https://learn.microsoft.com/en-us/azure/ai-services/speech-service/get-started-text-to-speech
##########################################################################################
class SpeechSynthesizer:
	def __init__(self, 
				 voice="en-US-SerenaMultilingualNeural",
				 pitch="+15%",
				 rate="1",
				 style="Shy",
				 device_name="CABLE Input (VB-Audio Virtual Cable)",
				 audio_format=speechsdk.SpeechSynthesisOutputFormat.Raw44100Hz16BitMonoPcm,
				 subscription_key=os.environ.get('SPEECH_KEY'), 
				 region=os.environ.get('SPEECH_REGION')):
		
			# Customizable parameters
		self.pitch=pitch			   # The pitch of the speech
		self.rate=rate				   # The rate of the speech
		self.style=style			   # The style of the speech (whispering, etc.)
		self.device_name = device_name # The device to play the audio on

			# Configure the speech synthesizer
		self.speech_config = speechsdk.SpeechConfig(subscription=subscription_key, region=region)
		self.speech_config.set_speech_synthesis_output_format(audio_format)
		self.speech_config.speech_synthesis_voice_name = self._voice = voice

			# Create the speech synthesizer
		self._audio_output_callback = self.CustomPushAudioOutputCallback()
		push_stream = speechsdk.audio.PushAudioOutputStream(self._audio_output_callback)
		audio_config = speechsdk.audio.AudioOutputConfig(stream=push_stream)
		self._synthesizer = speechsdk.SpeechSynthesizer(speech_config=self.speech_config, audio_config=audio_config)
		
		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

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
	async def text_to_speech_to_device(self, text):
		text = text.replace("\n", "")
		text = text.replace(",", "")

		try:
			ssml_text = f"""
			<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xmlns:mstts="http://www.w3.org/2001/mstts" xml:lang="en-US">
				<voice name="{self.speech_config.speech_synthesis_voice_name}">
					<mstts:express-as style="{self.style}">
						<prosody pitch="{self.pitch}" rate="{self.rate}" prunebreak="none">
							{text}
						</prosody>
					</mstts:express-as>
				</voice>
			</speak>
			"""
			self._logger.debug("Attempting to synthesize speech")
			
				# Although the synthesis is asynchronous and non-blocking, getting the result isnt
				# So we gotta run the "getting" on an asyncio thread and wait for it
			future_result = self._synthesizer.speak_ssml_async(ssml_text)
			result = await asyncio.to_thread(future_result.get)

			if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
				self._logger.debug("Speech synthesis succeeded.")
				audio_data = self._audio_output_callback.get_audio_data()
				self._play_audio_on_device(audio_data)

			elif result.reason == speechsdk.ResultReason.Canceled:
				cancellation_details = result.cancellation_details
				self._logger.warning("Speech synthesis canceled:", cancellation_details.reason)
				
				if cancellation_details.reason == speechsdk.CancellationReason.Error:
					self._logger.error("Error details:", cancellation_details.error_details)

		except Exception as e:
			self._logger.error("An error occurred:", str(e))

	##########################################################################################
	# Will wait until done speaking, then return
	##########################################################################################
	async def wait_till_done_speaking(self):
		await asyncio.sleep(3)
		await asyncio.to_thread(sd.wait)

	##########################################################################################
	# Starts the audio input stream
	##########################################################################################
	def _play_audio_on_device(self, audio_data):
		devices = sd.query_devices()
		device = next((d for d in devices if self.device_name.lower() in d['name'].lower()), None)

		if not device:
			self._logger.error(f"Device '{self.device_name}' not found.")
			return

		device_id = device['index']
		self._logger.debug(f"Playing audio on device: {self.device_name} (ID: {device_id})")

		audio_array = np.frombuffer(audio_data, dtype=np.int16)
		sd.play(audio_array, samplerate=44100, device=device_id)
	
			# Clear audio buffer for the next voice message
		self._audio_output_callback.clear_buffer()

	##########################################################################################
	# Stops voice
	##########################################################################################
	def stop_audio(self):
		sd.stop()

##########################################################################################
# Main test driver
##########################################################################################a
async def main():
	TEXT = "This is a test of Azure Text-to-Speech being played on a specific device."

	tts_player = SpeechSynthesizer()
	tts_player.text_to_speech_to_device(TEXT)

if __name__ == "__main__":
	asyncio.run(main())