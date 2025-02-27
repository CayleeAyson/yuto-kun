import discord as ds
import os
import asyncio
from discord.ext import commands, voice_recv
from discord.ext.voice_recv import AudioSink
from google.cloud.speech_v2.types import cloud_speech as cloud_speech_types
import google.cloud.speech_v2 as speech

import helpers
import time
##########################################################################################
# Audio Sink
##########################################################################################
class MySink(AudioSink):
	def __init__(self):
		super().__init__()

	def wants_opus(self) -> bool:
		return True

	def write(self, user: ds.User | ds.Member | None, data: voice_recv.VoiceData):
		print(f"Recieved voice data from {user}, {data.pcm}, {data.opus}, {data.packet}")
	
	@AudioSink.listener()
	def on_voice_member_speaking_start(self, member: ds.Member):
		print(f"{member.name} started speaking")

	@AudioSink.listener()
	def on_voice_member_speaking_stop(self, member: ds.Member):
		print(f"{member.name} stopped speaking")
		
	@AudioSink.listener()
	def on_voice_member_connect(self, member: ds.Member, ssrc: int | None):
		print(f"{member} has connected")
			  
	@AudioSink.listener()
	def on_voice_member_disconnect(self, member: ds.Member, ssrc: int | None):
		print(f"{member} has disconnected")

	def cleanup(self):
		super().cleanup()

##########################################################################################
# Voice Cog
##########################################################################################
class VoiceCog(commands.Cog):
	def __init__(self, bot):
		self._bot = bot
		self._voice_client = None

	@commands.command()
	async def join(self, ctx: commands.Context):
		print(f"Joining voice channel: {ctx.author.voice.channel}")

		try:
			self._voice_client = await ctx.author.voice.channel.connect(cls=voice_recv.VoiceRecvClient)
			print("Joined voice channel!")
			self._voice_client.listen(MySink())

			print(f"Listening: {self._voice_client.is_listening()}")
			print(f"Connected: {self._voice_client.is_connected()}")

		except Exception as e:
			template = "An exception of type {0} occurred. Arguments:\n{1!r}"
			message = template.format(type(e).__name__, e.args)
			print(message)

	@commands.command()
	async def quit(self, ctx: commands.Context):
		if ctx.voice_client:
			await ctx.voice_client.disconnect()
		else:
			print("Not connected to a voice channel.")

##########################################################################################
# Discord CLient
##########################################################################################
class DiscordClient(commands.Bot):
	def __init__(self):
		self._voice_channel = None
		self._voice_client = None
		self._voice_reciever = None

		self._gemini = None
		self._audio_queue = asyncio.Queue()
		super().__init__(command_prefix='!', intents=ds.Intents.all())

	##########################################################################################
	# Initilizes the discord client
	##########################################################################################
	@helpers.log_start
	async def start(self):
		asyncio.create_task(super().start(os.getenv("YUTO_DISCORD_TOKEN")))

		self._gemini = speech.SpeechAsyncClient()

			# Phrase set containing "Yuto-kun", to help Google recognize him
		adaptation_phrase_set = speech.SpeechAdaptation.AdaptationPhraseSet(phrase_set="projects/98342460527/locations/global/phraseSets/yuto-kun")

			# Normalization entries. Replaces certain phrases from the transcription with another phrase
		normalization_entries = [speech.TranscriptNormalization.Entry(search="You tokun", replace="Yuto-kun", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="You token", replace="Yuto-kun", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="You duncan", replace="Yuto-kun", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="You takun", replace="Yuto-kun", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="You tell kun", replace="Yuto-kun", case_sensitive=False),
								 speech.TranscriptNormalization.Entry(search="You tell", replace="Yuto", case_sensitive=False),
						   		 speech.TranscriptNormalization.Entry(search="Ito", replace="Yuto", case_sensitive=False),
						   		 speech.TranscriptNormalization.Entry(search="You tom", replace="Yuto", case_sensitive=False),
						   		 speech.TranscriptNormalization.Entry(search="You toe", replace="Yuto", case_sensitive=False)]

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
			adaptation=speech.SpeechAdaptation(phrase_sets=[adaptation_phrase_set]),
			transcript_normalization=speech.TranscriptNormalization(entries=normalization_entries)
		)

		streaming_features = speech.StreamingRecognitionFeatures(interim_results=True)
		self._streaming_config = cloud_speech_types.StreamingRecognitionConfig(config=self._recognition_config, 
																		 	   streaming_features=streaming_features,
																			   )
		
	##########################################################################################
	# Main loop
	##########################################################################################
	async def on_ready(self):
		print(f'We have logged in as {self.user}')

	##########################################################################################
	# Main loop
	##########################################################################################
	async def setup_hook(self):
		await self.add_cog(VoiceCog(self))
		voice_cog = self.get_cog("VoiceCog")
		commands = voice_cog.get_commands()

		print("Voice Cog setup")
		print([c.name for c in commands])

	##########################################################################################
	# Main loop
	##########################################################################################
	async def run(self):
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
			response_stream = await self._gemini.streaming_recognize(requests=request_stream)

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
			
						transcript = result.alternatives[0].transcript

							# If it's detected that we're done speaking
						if result.is_final:
							self._is_talking = False
							helpers.fire_and_forget(self._handle_recognition_result, transcript)
							if time.time() - start_time > self._stream_restart_time: # Restart stream if time elapsed
								break
						#else:
							#self._logger.debug(f"Interim Transcript: {transcript}")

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
	# Stops the discord client
	##########################################################################################
	async def _audio_stream_generator(self):
		while True:
			try:
				data = await self._audio_queue.get()		
				yield data
			except asyncio.CancelledError as e:
				self._logger.error(f"Audio stream generator cancelled: {e}")
				break
			except Exception as e:
				self._logger.error(f"Error in audio generator loop: {e}") # Log errors in generator loop
				break

	##########################################################################################
	# Stops the discord client
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		await super().close()

##########################################################################################
# Main entry point of entire application
##########################################################################################
async def main():
	client = DiscordClient()
	
	try:
		await client.start()
		await client.run()

	except asyncio.CancelledError:
		print("Closing client...")
	
	finally:
		await client.stop()

if __name__ == '__main__':
	asyncio.run(main())