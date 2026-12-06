import librosa
import numpy as np
import soundfile as sf


SAMPLE_RATE = 32000
CLIP_SECONDS = 5
N_FFT = 1024
HOP_LENGTH = 320
N_MELS = 128


def load_audio(path):
    waveform, source_rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = waveform.mean(axis=1)
    if source_rate != SAMPLE_RATE:
        waveform = librosa.resample(waveform, orig_sr=source_rate, target_sr=SAMPLE_RATE)
    return waveform


def crop_audio(waveform, start_seconds=0):
    start = round(start_seconds * SAMPLE_RATE)
    length = CLIP_SECONDS * SAMPLE_RATE
    clip = waveform[start:start + length]
    return np.pad(clip, (0, max(0, length - len(clip))))


def mel_power(waveform):
    return librosa.feature.melspectrogram(
        y=waveform, sr=SAMPLE_RATE, n_fft=N_FFT, win_length=N_FFT,
        hop_length=HOP_LENGTH, window="hann", center=False,
        n_mels=N_MELS, fmin=0, fmax=SAMPLE_RATE / 2, power=2.0,
    )


def log_mel(waveform):
    return librosa.power_to_db(mel_power(waveform), ref=1.0, top_db=None)
