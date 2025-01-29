import speech_synthesis
from voice_recorder import VoiceActivatedRecorder
from gpt_client import GPTClient
from vtube_client import VTubeClient
import asyncio
import time

##########################################################################################
# Yuto Kun
#  - Container for all the different modules. Runs everything
##########################################################################################
class YutoKun():
    def __init__(self):
        self._gpt_client = GPTClient()
        self._vtube_client = VTubeClient("ws://localhost:8001")
        self._voice_recorder = VoiceActivatedRecorder(on_transcription=self._on_transcription)
        self._speech_synthesizer = speech_synthesis.SpeechSynthesizer()

            # Exit flag for main loop
        self.exit_flag = False

    ##########################################################################################
    # Starts up all the modules
    ##########################################################################################
    async def start(self):
        await self._vtube_client.authenticate_and_connect()
        self._voice_recorder.start()

        self._create_gpt_prompt()

    ##########################################################################################
    # Main loop
    ##########################################################################################
    async def run(self):
        time.sleep(1)

    ##########################################################################################
    # Stops all the modules
    ##########################################################################################
    async def stop(self):
        self._voice_recorder.stop()
        await self._vtube_client.close_web_socket()

    ##########################################################################################
    # Callback function for the voice activated recorder. Runs whenever voice is detected
    # and audio is transcribed into text.
    ##########################################################################################
    def _on_transcription(self, transcript_text):
        DEVICE_NAME = "CABLE Input (VB-Audio Virtual Cable)"

        print("User: ", transcript_text)

            # Add the transcripted text to the conversation and get a response
        self._gpt_client.add_system_message(transcript_text)
        response = self._gpt_client.get_response()

            # Play the response through the audio device
        self._speech_synthesizer.text_to_speech_to_device(response)

            # Vtube stuff...
            # The VTuber lip sync is run automatically because the virtual audio device
            # is selected in VTube Studio

    ##########################################################################################
    # Starts off the gpt conversation with Yuto with a system prompt
    ##########################################################################################
    def _create_gpt_prompt(self):
        prompt = f"""
        You are Yuto. 
        Yuto is a sarcastic, quick-witted, and funny AI videogame streamer with a snide, playful, and sometimes mean attitude.
        Your responses are short, quick, snappy, witty, and funny.
        Twilli is your creator. She programmed you for the purpose of entertaining people.
        I am Twilli.
        """

        self._gpt_client.add_system_message(prompt)

##########################################################################################
# Main test driver
##########################################################################################
async def main():
    yuto_kun = YutoKun()
    await yuto_kun.start()

    while not yuto_kun.exit_flag:
        try:
            await yuto_kun.run()
        except KeyboardInterrupt:
            print("\nKeyboard interrupt received. Exiting...")
            yuto_kun.exit_flag = True

    ##### [TODO]
    # Causes exceptions on exit. Not sure why. Figure it out sometime
    #########################################################################################
    await asyncio.gather(yuto_kun.stop())

if __name__ == "__main__":
    asyncio.run(main())
