##### [TODO]
# Background Noise Calibration
#   - Dynamically compute baseline noise level and automatically adjust activation
#     threshold
# Input overflor error
#   - After the end of each sound recording, audio status becomes "input over flow"
#########################################################################################
import time
import io
import wave

import numpy as np
import sounddevice as sd
from openai import OpenAI

##########################################################################################
# Voice Recorder
#  - Constantly polls mic to test for decibel levels
#  - Records when decibel levels pass a certain threshold
#  - Utilizes OpenAI speech-to-text to convert recordings to text
##########################################################################################
class VoiceActivatedRecorder:
    def __init__(self,
                 threshold_db = -40.0,     # dB threshold for starting/stopping recording.
                 silence_duration = 1.5,   # How many seconds below threshold to wait before finalizing.
                 channels = 1,             # Number of audio channels
                 blocksize = 1024,         # Frames per audio block in each callback (affects latency)
                 on_transcription = None): # Callback function to be called whenever a transcription is made    

        self._threshold_db = threshold_db
        self._silence_duration = silence_duration
        self._channels = channels
        self._blocksize = blocksize
        self._on_transcription = on_transcription
        self._device = None
        self._device_info = sd.query_devices(self._device, kind='input')
        self._samplerate = self._device_info['default_samplerate']

            # Recorder state
        self.is_recording = False
        self.recorded_frames = []
        self._quiet_start_time = None
        
            # sounddevice InputStream (created in start())
        self._audiostream = None

            # OpenAI Client
        self._openai = OpenAI()

    ##########################################################################################
    # Starts the audio input stream
    ##########################################################################################
    def start(self):
        self._audiostream = sd.InputStream(
            channels=self._channels,
            samplerate=self._samplerate,
            blocksize=self._blocksize,
            callback=self._audio_callback
        )
        self._audiostream.start()
        print("VoiceActivatedRecorder started. Monitoring audio in the background...")

    ##########################################################################################
    # Stops the audio input stream and releases resources
    ##########################################################################################
    def stop(self):
        if self._audiostream is not None:
            if self.is_recording and self.recorded_frames:
                self._stop_and_transcribe()  # Finalize the current recording

            self._audiostream.stop()
            self._audiostream.close()
            self._audiostream = None
            print("VoiceActivatedRecorder stopped.")

    ##########################################################################################
    # Audio callback to be invoked in a seperate thread for each audio block
    # indata:    Audio data
    # frames:    Number of frames in the block
    # time_info: Timing info
    # status:    Callback status (errors, underflows...)
    ##########################################################################################
    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"Audio Status: {status}", flush=True)

        dB_value = self._get_decibel_level(indata)

            # If audio is above threshold, start/continue recording
        if dB_value > self._threshold_db:
            if not self.is_recording:
                self.is_recording = True
                self.recorded_frames = []
                self.quiet_start_time = None
                print(f"Sound detected! Starting recording... (dB={dB_value:.2f})")
            else:
                self.quiet_start_time = time.time()

                # Store a copy of the current block of audio data
            self.recorded_frames.append(indata.copy())

            # Audio is below threshold
        else:
            if self.is_recording:
                self.recorded_frames.append(indata.copy())
                
                    # If first time going below threshold, record the time
                if self.quiet_start_time is None:
                    self.quiet_start_time = time.time()

                    # Check how long we've been below threshold
                elapsed_quiet = time.time() - self.quiet_start_time

                    # Enough time has passed since detecting no audio
                if elapsed_quiet >= self._silence_duration:
                    print(f"Sound fell below threshold for {elapsed_quiet:.1f}s. Stopping recording...")
                    self._stop_and_transcribe()

    ##########################################################################################
    # Puts together all the recorded frames into a single audio buffer to be sent
    # to speech-to-text
    ##########################################################################################
    def _stop_and_transcribe(self):
            # Combine frames into a single NumPy array
        audio_data = np.concatenate(self.recorded_frames, axis=0)

            # Convert to 16-bit PCM for WAV
        audio_data_int16 = np.int16(audio_data * 32767)

            # Create an in-memory WAV buffer
        wav_buffer = self._frames_to_wav_bytes(audio_data_int16)

            # Send the in-memory WAV to OpenAI Whisper
        transcript_text = self._transcribe_audio(wav_buffer)
        #print("Transcription Result:", transcript_text)

            # Trigger the callback if it's provided
        if self._on_transcription and transcript_text:
            self._on_transcription(transcript_text)

            # Reset for the next recording
        self.recorded_frames = []
        self.is_recording = False
        self.quiet_start_time = None

    ##########################################################################################
    # Converts PCM data into WAV bytes
    # Returns a pointer to the start of the buffer
    ##########################################################################################
    def _frames_to_wav_bytes(self, audio_data_int16: np.ndarray) -> io.BytesIO:
        wav_buffer = io.BytesIO()

        with wave.open(wav_buffer, 'wb') as wf:
            wf.setnchannels(self._channels)
            wf.setsampwidth(2)  # 16 bits
            wf.setframerate(self._samplerate)
            wf.writeframes(audio_data_int16.tobytes())

        wav_buffer.seek(0) # Reset buffer pointer to the beginning

            # Giving the buffer a *.wav name so that transcription recognizes it as a wav file
        wav_buffer.name = "audio.wav" 

        return wav_buffer

    ##########################################################################################
    # Sends a WAV buffer to OpenAI's speech-to-text API for transcription
    ##########################################################################################
    def _transcribe_audio(self, wav_buffer: io.BytesIO) -> str:
        try:
            transcription = self._openai.audio.transcriptions.create(
                model="whisper-1",
                file=wav_buffer
            )
            return transcription.text
        except Exception as e:
            print(f"Error during transcription: {e}")
            return ""

    ##########################################################################################
    # Computes the decibel level from audio data
    #   See: https://stackoverflow.com/questions/2445756/how-can-i-calculate-audio-db-level
    ##########################################################################################
    def _get_decibel_level(self, indata: np.ndarray) -> float:

            # If multiple channels, average them or pick the first channel
        if indata.ndim > 1 and self._channels > 1:
            audio_data = indata.mean(axis=1)  # simple stereo -> mono
        else:
            audio_data = indata[:, 0] if indata.ndim > 1 else indata


            # https://majormixing.com/what-is-rms-in-audio-world/
        rms = np.sqrt(np.mean(audio_data**2))
        if rms == 0:
            return -999.0  # silence floor

            # Convert RMS to decibels (relative scale)
        ref = 1.0
        dB = 20 * np.log10(rms / ref)
        return dB


##########################################################################################
# Main test driver
##########################################################################################
if __name__ == "__main__":
    import sys

    try:
        recorder = VoiceActivatedRecorder()
        recorder.start()

        print("Press Ctrl+C to exit.")
        while True:
            time.sleep(1)  # Simulate main loop doing other tasks
    
    except KeyboardInterrupt:
        print("\nKeyboard interrupt received. Exiting...")

    finally:
        recorder.stop()

##########################################################################################
# Keeping old code for reference, since im not using source control right now

#### OLD CODE ####
##################

'''
    ##########################################################################################
    # Records
    ##########################################################################################
    async def _record_buffer(buffer, **kwargs):
        loop = asyncio.get_event_loop()
        event = asyncio.Event()
        idx = 0

        def callback(indata, frame_count, time_info, status):
            nonlocal idx
            if status:
                print(status)
            remainder = len(buffer) - idx
            if remainder == 0:
                loop.call_soon_threadsafe(event.set)
                raise sd.CallbackStop
                indata = indata[:remainder]
            buffer[idx:idx + len(indata)] = indata
            idx += len(indata)

        stream = sd.InputStream(callback=callback, dtype=buffer.dtype,
                                channels=buffer.shape[1], **kwargs)
        with stream:
            await event.wait()

    async def _play_buffer(buffer, **kwargs):
        loop = asyncio.get_event_loop()
        event = asyncio.Event()
        idx = 0

        def callback(outdata, frame_count, time_info, status):
            nonlocal idx
            if status:
                print(status)
            remainder = len(buffer) - idx
            if remainder == 0:
                loop.call_soon_threadsafe(event.set)
                raise sd.CallbackStop
            valid_frames = frame_count if remainder >= frame_count else remainder
            outdata[:valid_frames] = buffer[idx:idx + valid_frames]
            outdata[valid_frames:] = 0
            idx += valid_frames

        stream = sd.OutputStream(callback=callback, dtype=buffer.dtype,
                                 channels=buffer.shape[1], **kwargs)
        with stream:
            await event.wait()
'''


'''
##########################################################################################
# Main test driver
##########################################################################################
async def main(frames=150_000, channels=1, dtype='float32', **kwargs):
    buffer = np.empty((frames, channels), dtype=dtype)
    print('recording buffer ...')
    await record_buffer(buffer, **kwargs)
    print('playing buffer ...')
    await play_buffer(buffer, **kwargs)
    print('done')

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit('\nInterrupted by user')
'''

#########################################################################################
# Restarting using the sounddevice library cause it might be better

#### OLD TEST CODE ####
#######################

'''
import pyaudio
import numpy as np
import queue
import time
import io
import wave

    # Constants
CHUNK = 1024 # Number of data points in the sound wave?
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 44100 # Time resolution of recording device (Hz)
THRESHOLD_DB = -30 # Constant for now
RECORDER_TIME = 4 # How long the db level has to fall below the threshold before it stops recording

    # Globals
g_is_recording = False
g_recorded_frames = []
g_record_timer = 0
g_last_call_time = time.time()

##########################################################################################
# Calculates decibel levels of input audio data
#  - There's no python library to get decibel levels??? So we have to calculate it 
#    ourselves :(
#      https://www.google.com/search?q=python+library+to+get+decibel+level
##########################################################################################
def get_decibel_level(data):
        # Convert byte data to numpy array of int16
        # the array represents the data points of a sound wave
    audio_data = np.frombuffer(data, dtype=np.int16)

        # Compute RMS of the signal
        # https://en.wikipedia.org/wiki/Root_mean_square
        # https://majormixing.com/what-is-rms-in-audio-world/
        #  - I guess the RMS is a better represnetation of "perceived loudness" than
        #    the amplitude of the wave? But for some reason im getting negative 
        #    numbers when I take the mean and i cant sqrt negative numbers
        #  - So im just gonna take the peak lol. Should be good enough for finding
        #    relative loudness. Maybe we can figure it out later

    ##print(np.mean(audio_data**2))
    #rms = np.sqrt(np.mean(audio_data**2))
    ##print(rms)

    #   # To avoid log(0)
    #if rms == 0:
    #    return -999  # Consider this "silence"

    peak = audio_data.max()

        # Something is wrong because we're getting negative values for the peak x.x
    if peak <= 0:
        return -999

        # Convert RMS to decibels
        # https://stackoverflow.com/questions/2445756/how-can-i-calculate-audio-db-level
        #  - I guess decibel is a relative measurement, not an actual value
    dB = 20 * np.log10(peak / np.iinfo(np.int16).max)
    return dB

decibel_queue = queue.Queue()

##########################################################################################
# Saves recorded frames to a wav file
##########################################################################################
def save_wav(filename, all_frames):
    """Save recorded frames to a WAV file."""
    wf = wave.open(filename, 'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(pa.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(all_frames))
    wf.close()

##########################################################################################
# Callback Helper
##########################################################################################
def audio_callback(in_data, frame_count, time_info, status_flags):
    dB = get_decibel_level(in_data)
    decibel_queue.put(dB)

    global g_is_recording
    global g_recorded_frames
    global g_record_timer
    global g_last_call_time

    if dB > THRESHOLD_DB:
        if not g_is_recording:
            print(f"Sound detected! Starting recording... (dB={dB:.2f})")
            g_is_recording = True
            g_recorded_frames.append(in_data)

            # Reset timer whenever we're above the threshold
        g_record_timer = 0

        # If we fall below the threshold
    else:
        if g_is_recording:

                # Add to timer
            current_time = time.time()
            time_since_last_call = current_time - g_last_call_time
            g_record_timer += time_since_last_call
            g_last_call_time = current_time

            g_recorded_frames.append(in_data)
            print(g_record_timer)

            if g_record_timer > RECORDER_TIME:
                print(f"Sound fell below threshold. Stopping recording... (dB={dB:.2f})")

                    # Save the current recorded frames to disk
                timestamp = int(time.time())
                filename = f"recording_{timestamp}.wav"
                save_wav(filename, g_recorded_frames)
                print(f"Saved recording to {filename}.")

                    # Reset
                g_recorded_frames = []
                g_is_recording = False
                g_record_timer = 0

        # Returning None for out_data (we're not playing anything),
        # and paContinue to keep recording
    return (None, pyaudio.paContinue)

pa = pyaudio.PyAudio()

##########################################################################################
# Main
##########################################################################################
def main():
        # Open audio stream in callback mode
        # https://people.csail.mit.edu/hubert/pyaudio/docs/#class-pyaudio-stream
    audio_stream = pa.open(format=FORMAT, 
                           channels=CHANNELS, 
                           rate=RATE, 
                           input=True, 
                           frames_per_buffer=CHUNK, 
                           stream_callback=audio_callback)
    audio_stream.start_stream()

    print("Recording in callback mode. Ctrl+C to stop.")

        # Main Loop
    try:
        while True:
            if not decibel_queue.empty():
                latest_db = decibel_queue.get_nowait()
                #print(f"Latest dB Level: {latest_db:.2f} dB")

    except KeyboardInterrupt:
        print("\nStopping program...")
    
    finally:
        audio_stream.stop_stream()
        audio_stream.close()
        pa.terminate()
        print("PyAudio closed.")

if __name__ == "__main__":
    main()
'''