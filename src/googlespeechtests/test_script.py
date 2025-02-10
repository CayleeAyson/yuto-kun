import queue
import re
import sys
import asyncio  # For async main function
import time     # For stream restart timer

from google.cloud import speech  # v1 API
import pyaudio # Using pyaudio for audio input

# Audio recording parameters (matching Google example)
RATE = 16000
CHUNK = int(RATE / 10)  # 100ms
STREAM_RESTART_TIME = 200 # Stream restart timer

class MicrophoneStream:
    """Opens a recording stream as a generator yielding the audio chunks."""
    def __init__(self, rate, chunk):
        self._rate = rate
        self._chunk = chunk
        self._buff = queue.Queue()
        self.closed = True

    def __enter__(self):
        self._audio_interface = pyaudio.PyAudio()
        self._audio_stream = self._audio_interface.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self._rate,
            input=True,
            frames_per_buffer=self._chunk,
            stream_callback=self._fill_buffer,
        )
        self.closed = False
        return self

    def __exit__(self, type, value, traceback):
        self._audio_stream.stop_stream()
        self._audio_stream.close()
        self.closed = True
        self._buff.put(None)
        self._audio_interface.terminate()

    def _fill_buffer(self, in_data, frame_count, time_info, status_flags):
        self._buff.put(in_data)
        return None, pyaudio.paContinue

    def generator(self):
        while not self.closed:
            chunk = self._buff.get()
            if chunk is None:
                return
            data = [chunk]
            while True:
                try:
                    chunk = self._buff.get(block=False)
                    if chunk is None:
                        return
                    data.append(chunk)
                except queue.Empty:
                    break
            yield b"".join(data)


def listen_print_loop_v1(responses): # v1 print loop
    num_chars_printed = 0
    for response in responses:
        if not response.results:
            continue
        result = response.results[0]
        if not result.alternatives:
            continue
        transcript = result.alternatives[0].transcript
        overwrite_chars = " " * (num_chars_printed - len(transcript))
        if not result.is_final:
            sys.stdout.write(transcript + overwrite_chars + '\r')
            sys.stdout.flush()
            num_chars_printed = len(transcript)
        else:
            print(transcript + overwrite_chars)
            if re.search(r'\b(exit|quit)\b', transcript, re.I):
                print('Exiting.. (v1 pyaudio)')
                break
            num_chars_printed = 0
    return transcript


async def main_v1_pyaudio(): # Main function using pyaudio
    language_code = 'en-US'
    client = speech.SpeechClient()
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=RATE,
        language_code=language_code,
    )
    streaming_config = speech.StreamingRecognitionConfig(
        config=config,
        interim_results=True)

    with MicrophoneStream(RATE, CHUNK) as stream: # Using MicrophoneStream
        audio_generator = stream.generator()
        requests = (speech.StreamingRecognizeRequest(
            audio_content=content) for content in audio_generator)

        try:
            responses = client.streaming_recognize(streaming_config, requests) # v1 API call

            start_time = time.time()
            while time.time() - start_time < STREAM_RESTART_TIME:
                try:
                    listen_print_loop_v1(responses) # v1 print loop
                except Exception as e:
                    print(f"Error in response stream (minimal test v1 pyaudio): {e}")
                    break # Restart stream on error

        except Exception as e:
            print(f"Error in streaming_recognize (minimal test v1 pyaudio): {e}")


if __name__ == '__main__':
    asyncio.run(main_v1_pyaudio()) # Run the pyaudio version of main