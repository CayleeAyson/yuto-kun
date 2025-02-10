import asyncio
import sounddevice as sd  # Or pyaudio, let's start with sounddevice for v2 test
import google.cloud.speech_v2 as speech
from google.cloud.speech_v2.types import cloud_speech as cloud_speech_types
import time

PROJECT_ID = "98342460527"  # Replace with your actual Project ID
RECOGNIZER_NAME = "projects/98342460527/locations/us-west1/recognizers/yuto-kun-speech-recognizer"  # Your Recognizer path

SAMPLE_RATE = 44100
CHUNK_SIZE = 1024
STREAM_RESTART_TIME = 200


async def audio_stream_generator_v2(device_id, chunksize, samplerate): # sounddevice for v2 test
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()

    def callback(indata, frames, time, status):
        if status:
            print(status)
        loop.call_soon_threadsafe(queue.put_nowait, indata.copy())

    try:
        with sd.InputStream(
            device=device_id,
            channels=1,
            dtype="int16",
            blocksize=chunksize,
            samplerate=samplerate,
            callback=callback,
        ):
            print("Audio stream started (minimal test v2)")  # Indicate stream start
            while True:
                data = await queue.get()
                yield data
    except Exception as e:
        print(f"Error in audio_stream_generator_v2 (minimal test v2): {e}")

async def main_v2(): # v2 API test
    client = speech.SpeechClient()

    recognition_config = speech.RecognitionConfig(
        auto_decoding_config=speech.AutoDetectDecodingConfig(),
        model="long",
        language_codes=["en-US"],
        features=speech.RecognitionFeatures(enable_automatic_punctuation=True),
    )
    streaming_config = cloud_speech_types.StreamingRecognitionConfig(config=recognition_config)

    async def request_generator(): # v2 request generator
        config_request = cloud_speech_types.StreamingRecognizeRequest(
            recognizer=RECOGNIZER_NAME,
            streaming_config=streaming_config,
        )
        yield config_request

        audio_gen = audio_stream_generator_v2(device_id=1, chunksize=CHUNK_SIZE, samplerate=SAMPLE_RATE) # sounddevice for v2 test
        async for audio_chunk in audio_gen:
            yield cloud_speech_types.StreamingRecognizeRequest(audio_content=audio_chunk)

    requests = request_generator()
    try:
        response_stream = client.streaming_recognize(requests=requests) # v2 API call

        start_time = time.time()
        while time.time() - start_time < STREAM_RESTART_TIME:
            try:
                for response in response_stream:
                    if not response.results:
                        continue
                    result = response.results[0]
                    if not result.alternatives:
                        continue

                    transcript = result.alternatives[0].transcript
                    if result.is_final:
                        print(f"Final Transcript (minimal test v2): {transcript}")
                    else:
                        print(f"Interim Transcript (minimal test v2): {transcript}", end='\r')
            except Exception as e:
                print(f"Error in response stream (minimal test v2): {e}")
                break  # Restart stream on error
    except Exception as e:
        print(f"Error in streaming_recognize (minimal test v2): {e}")

if __name__ == "__main__":
    asyncio.run(main_v2()) # Run v2 main function