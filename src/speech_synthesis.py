import os
import azure.cognitiveservices.speech as speechsdk
import sounddevice as sd
import numpy as np

# Chat GPT Says AUdioOutputConfig doesn't support specifying the audio output device directly...
# Even though it's in the API lol
#   https://learn.microsoft.com/en-us/python/api/azure-cognitiveservices-speech/azure.cognitiveservices.speech.audio.audiooutputconfig?view=azure-python
##########################################################################################


##########################################################################################
# Custom Audio Output that derives from PushAudiOutputStreamCallback
##### [NOTE]
# This is how you inheret in Python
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


##########################################################################################
# Starts the audio input stream
##########################################################################################
def play_audio_on_device(audio_data, device_name):
	"""
	Streams raw audio data to the specified audio device.

	:param audio_data: The raw audio data (PCM) to play.
	:param device_name: The name of the audio device.
	"""
	# Find the device ID by name
	devices = sd.query_devices()
	device = next((d for d in devices if device_name.lower() in d['name'].lower()), None)

	if not device:
		print(f"Device '{device_name}' not found.")
		return

	device_id = device['index']
	print(f"Playing audio on device: {device_name} (ID: {device_id})")

	# Convert raw audio to numpy array
	audio_array = np.frombuffer(audio_data, dtype=np.int16)

	# Play audio on the specified device
	sd.play(audio_array, samplerate=16000, device=device_id)
	sd.wait()

##########################################################################################
# Converts text to speech and plays it on a specific device
##########################################################################################
def text_to_speech_to_device(text, device_name):
	try:
			# Set up Azure Speech SDK configuration
		speech_config = speechsdk.SpeechConfig(subscription=os.environ.get('SPEECH_KEY'), region=os.environ.get('SPEECH_REGION'))
		speech_config.speech_synthesis_voice_name = "en-US-SaraNeural"

			# Set up custom audio output
		custom_audio_output = CustomPushAudioOutputCallback()
		push_stream = speechsdk.audio.PushAudioOutputStream(custom_audio_output)
		audio_config = speechsdk.audio.AudioOutputConfig(stream=push_stream)
		synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=audio_config)

			# Use SSML to modify pitch and style
		ssml_text = f"""
		<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xmlns:mstts="http://www.w3.org/2001/mstts" xml:lang="en-US">
			<voice name="{speech_config.speech_synthesis_voice_name}">
				<mstts:express-as style="whispering">
					<prosody pitch="-5%" rate="1.2">
						{text}
					</prosody>
				</mstts:express-as>
			</voice>
		</speak>
		"""

		print("Attempting to synthesis speech")
		
			# Perform text-to-speech operation
		result = synthesizer.speak_ssml_async(ssml_text).get()

		if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
			print("Speech synthesis succeeded.")
			# Play audio on the specified device
			audio_data = custom_audio_output.get_audio_data()
			play_audio_on_device(audio_data, device_name)
		elif result.reason == speechsdk.ResultReason.Canceled:
			cancellation_details = result.cancellation_details
			print("Speech synthesis canceled:", cancellation_details.reason)
			if cancellation_details.reason == speechsdk.CancellationReason.Error:
				print("Error details:", cancellation_details.error_details)
	except Exception as e:
		print("An error occurred:", str(e))

##########################################################################################
# Main test driver
##########################################################################################
if __name__ == "__main__":
	# Text to synthesize
	text = "This is a test of Azure Text-to-Speech being played on a specific device."

	# Name of the target audio device (e.g., VB-Audio Cable)
	device_name = "CABLE Input (VB-Audio Virtual Cable)"  # Replace with your device's name

	# Call the function
	text_to_speech_to_device(text, device_name)

##########################################################################################
# Keeping old code for reference, since im not using source control right now

#### OLD CODE ####
##################

'''
import os
import azure.cognitiveservices.speech as speechsdk
import sounddevice as sd

def get_audio_device_by_name(device_name):
	"""
	Finds the audio device ID by its name.

	:param device_name: The name (or partial name) of the device to search for.
	:return: The device ID if found, otherwise None.
	"""
	devices = sd.query_devices()
	print(devices)
	for idx, device in enumerate(devices):
		if device_name.lower() in device['name'].lower():
			print(device_name.lower())
			return idx
	return None

def text_to_speech(text):
	"""
	Converts text to speech using Azure Speech SDK.

	:param text: The text to convert to speech.
	:param subscription_key: Your Azure Speech service subscription key.
	:param region: The region of your Azure Speech resource.
	"""
	try:
			# Name of virtual audio device
		device_name = "Speakers (Stealth 600X Gen 2 MA"
		device_id = get_audio_device_by_name(device_name)

		print(device_id)

		speech_config = speechsdk.SpeechConfig(subscription=os.environ.get('SPEECH_KEY'), region=os.environ.get('SPEECH_REGION'))
   
		# Set up the speech configuration

		# Choose the voice for speech synthesis (optional, defaults to a standard voice)
		# See https://learn.microsoft.com/en-us/azure/cognitive-services/speech-service/voices for available voices
		speech_config.speech_synthesis_voice_name = "en-US-SaraNeural"
		audio_config = speechsdk.audio.AudioOutputConfig(use_default_speaker=True, device_name=device_name.lower())

		
		ssml_text = f"""
		<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xmlns:mstts="http://www.w3.org/2001/mstts" xml:lang="en-US">
			<voice name="{speech_config.speech_synthesis_voice_name}">
				<mstts:express-as style="whispering">
					<prosody pitch="-15%">
						{text}
					</prosody>
				</mstts:express-as>
			</voice>
		</speak>
		"""

		# Create the speech synthesizer
		synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=audio_config)

		# Perform the text-to-speech operation
		result = synthesizer.speak_ssml_async(ssml_text).get()

		# Check the result
		if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
			print("Speech synthesized for text [{}]".format(text))
		elif result.reason == speechsdk.ResultReason.Canceled:
			cancellation_details = result.cancellation_details
			print("Speech synthesis canceled:", cancellation_details.reason)
			if cancellation_details.reason == speechsdk.CancellationReason.Error:
				print("Error details:", cancellation_details.error_details)
	except Exception as e:
		print("An error occurred:", str(e))

if __name__ == "__main__":
	print("Enter some text that you want to speak >")
	text = input()
	# Call the function
	text_to_speech(text)
'''
##########################################################################################
'''
import os
import azure.cognitiveservices.speech as speechsdk

# This example requires environment variables named "SPEECH_KEY" and "SPEECH_REGION"
speech_config = speechsdk.SpeechConfig(subscription=os.environ.get('SPEECH_KEY'), region=os.environ.get('SPEECH_REGION'))
audio_config = speechsdk.audio.AudioOutputConfig(use_default_speaker=True)

# The neural multilingual voice can speak different languages based on the input text.
speech_config.speech_synthesis_voice_name='en-US-JennyNeural'

speech_synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=audio_config)

# Get text from the console and synthesize to the default speaker.
print("Enter some text that you want to speak >")
text = input()

speech_synthesis_result = speech_synthesizer.speak_text_async(text).get()

if speech_synthesis_result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
	print("Speech synthesized for text [{}]".format(text))
elif speech_synthesis_result.reason == speechsdk.ResultReason.Canceled:
	cancellation_details = speech_synthesis_result.cancellation_details
	print("Speech synthesis canceled: {}".format(cancellation_details.reason))
	if cancellation_details.reason == speechsdk.CancellationReason.Error:
		if cancellation_details.error_details:
			print("Error details: {}".format(cancellation_details.error_details))
			print("Did you set the speech resource key and region values?")

#<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="zh-CN">
#    <voice name="zh-CN-XiaomoNeural">
#        <mstts:express-as style="sad" styledegree="2">
#            快走吧，路上一定要注意安全，早去早回。
#        </mstts:express-as>
#    </voice>
#</speak>
'''