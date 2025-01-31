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
                 silence_duration = 1,     # How many seconds below threshold to wait before finalizing.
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
        self._openai = None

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

        self._openai = OpenAI()

    ##########################################################################################
    # Stops the audio input stream and releases resources
    ##########################################################################################
    def stop(self):
        if self._openai is not None:
            self._openai.close()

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

        self.is_recording = False
        self.quiet_start_time = None

            # Trigger the callback if it's provided
        if self._on_transcription and transcript_text:
            self._on_transcription(transcript_text)

            # Reset for the next recording
        self.recorded_frames = []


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

            # Compute RMS (Root Mean Square) value of the audio data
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
