from faster_whisper import WhisperModel
import numpy as np
import torch
import pyaudio
from multiprocessing import Process, Queue, Event

class Transcriber:
    def __init__(self, model_size="small", device="cpu", compute_type="int8"):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.stop_event = Event()

    def start(self, transcription_queue):
        self.transcription_queue = transcription_queue
        self.stop_event.clear()

        self.transcription_process = Process(target=self.process_audio)
        self.transcription_process.start()

    def process_audio(self):
        self.model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        self.vad_model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', onnx=True)
        (self.get_speech_timestamps, _, _, _, _) = utils

        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16,
                                  channels=1,
                                  rate=16000,
                                  input=True,
                                  frames_per_buffer=1024)

        audio_buffer = []
        is_speaking = False
        while not self.stop_event.is_set():
            audio_chunk = stream.read(1024)
            audio_np = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32) / 32768.0

            try:
                speech_timestamps = self.get_speech_timestamps(torch.from_numpy(audio_np), self.vad_model, sampling_rate=16000)
                if speech_timestamps:
                    if not is_speaking:
                        is_speaking = True
                    audio_buffer.append(audio_chunk)
                else:
                    if is_speaking:
                        is_speaking = False
                        if audio_buffer:
                            full_audio = b''.join(audio_buffer)
                            audio_buffer = []
                            audio_np_full = np.frombuffer(full_audio, dtype=np.int16).astype(np.float32) / 32768.0
                            segments, _ = self.model.transcribe(audio_np_full, language="de")
                            for segment in segments:
                                self.transcription_queue.put(segment.text)
            except Exception as e:
                print(e)

        stream.stop_stream()
        stream.close()
        p.terminate()

    def stop(self):
        self.stop_event.set()
        self.transcription_process.join()
