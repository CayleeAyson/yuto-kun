import os
import azure.cognitiveservices.speech as speechsdk
import sounddevice as sd
import numpy as np

import helpers
import asyncio

from RealtimeTTS import TextToAudioStream, AzureEngine

import pyaudio
import logging

##########################################################################################
# Speech Synthesizer
#   - Uses RealtimeTTS to synthesize speech and play it
##########################################################################################
class SpeechSynthesizer:
	def __init__(self, 
				 voice="en-US-SerenaMultilingualNeural",
				 pitch="+15",
				 rate="1",
				 style="Shy",
				 device_name="CABLE Input (VB-Audio Virtual C",
				 audio_format="riff-48khz-16bit-mono-pcm"):
		
			# Customizable parameters
		self.voice=voice			      # The voice to use for the speech
		self.pitch=pitch			      # The pitch of the speech
		self.rate=rate				      # The rate of the speech
		self.style=style			      # The style of the speech (whispering, etc.)
		self.device_name = device_name    # The device to play the audio on
		self._audio_format = audio_format # The audio format to use

			# Speech synthesis engine
		self._engine = None
		self._stream = None
		
		self._is_streaming = False

		self._current_transcription = ""

		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

	##########################################################################################
	# Starts up the speech synthesizer
	##########################################################################################
	@helpers.log_start
	async def start(self):
		device_index = None
		audio = pyaudio.PyAudio()
		for i in range(audio.get_device_count()):
			device_info = audio.get_device_info_by_index(i)
			if device_info['name'].lower() == self.device_name.lower():
				device_index = i
				break
		
		audio.terminate()

		if device_index is None:
			self._logger.error(f"Could not find device with name {self.device_name}")
			return

		self._engine = AzureEngine(os.environ.get('SPEECH_KEY'), 
							 	   os.environ.get('SPEECH_REGION'), 
								   self.voice, 
								   self.rate, 
								   self.pitch, 
								   "riff-48khz-16bit-mono-pcm")
		self._engine.set_emotion(self.style)

		self._stream = TextToAudioStream(self._engine, output_device_index=device_index, on_character=self._on_character_synthesized)

	##########################################################################################
	# Stops the speech synthesizer
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		self.stop_audio()

	def _get_device_index_by_name(device_name):
		audio = pyaudio.PyAudio()
		device_index = None
		for i in range(audio.get_device_count()):
			device_info = audio.get_device_info_by_index(i)
			if device_info['name'] == device_name:
				device_index = i
				break
		audio.terminate()
		return device_index

	##########################################################################################
	# Takes in a stream of text and starts playing the audio
	##########################################################################################
	def start_streaming_tts(self, generator):
		self._is_streaming = True
		self._stream.feed(generator)
		self._stream.play_async(on_sentence_synthesized=self._on_sentence_synthesized)

	def _on_sentence_synthesized(self, sentence):
		self._logger.debug(f"Sentence synthesized: {sentence}")
		self._is_streaming = False

	##########################################################################################
	# Character
	##########################################################################################
	def _on_character_synthesized(self, character):
		self._current_transcription += character

	def get_current_transcription(self):
		return self._current_transcription
	##########################################################################################
	# Will wait until done speaking, then return
	##########################################################################################
	async def wait_till_done_speaking(self):
		while self._is_streaming:
			await asyncio.sleep(0.1)

	##########################################################################################
	# Stops voice
	##########################################################################################
	def stop_audio(self):
		self._stream.stop()
		self._is_streaming = False

##########################################################################################
# Main test driver
##########################################################################################a
async def main():
	TEXT = "This is a test of Azure Text-to-Speech being played on a specific device."

	p = pyaudio.PyAudio()
	info = p.get_host_api_info_by_index(0)
	numdevices = info.get('deviceCount')

	for i in range(0, numdevices):
		if (p.get_device_info_by_host_api_device_index(0, i).get('maxOutputChannels')) > 0:
			print("Input Device id ", i, " - ", p.get_device_info_by_host_api_device_index(0, i).get('name'))
	p.terminate()
	
	tts_player = SpeechSynthesizer()
	await tts_player.start()
	tts_player.start_streaming_tts(TEXT)
	
	while True:
		await asyncio.sleep(0.1)
		

if __name__ == "__main__":
	asyncio.run(main())