"""MFCC feature extraction and LJSpeech phonetic dataset loader."""

import os
import numpy as np
from scipy import fftpack, sparse
from scipy.io import wavfile

LJSPEECH_DIR = os.environ.get("LJSPEECH_DIR", os.path.join(os.path.dirname(__file__), "data", "LJSpeech-1.1"))

# Mel filterbank construction for 22,050 Hz audio (25 ms window, 15 ms hop -> 40 MFCCs)
_WINDOW = np.hamming(550)
_FREQUENCIES = np.fft.fftfreq(550, 1 / 22050)[:225]
_MELS = 1127 * np.log(_FREQUENCIES / 700 + 1)
_DIVISION = _MELS[-1] / 39
_INDICES = [np.searchsorted(_MELS, i * _DIVISION - 1e-5) for i in range(0, 40)]

_VALUES = []
_IND = []
for _i, (_start, _middle, _end) in enumerate(zip([0] + _INDICES[:-1], _INDICES, _INDICES[1:] + [_INDICES[-1]])):
    _slope1 = _middle - _start
    _VALUES += [x / _slope1 for x in range(1, _slope1)]
    _IND += [(_i, k) for k in range(_start + 1, _middle)]
    _slope2 = _end - _middle
    _VALUES += [1] + [(x - 1) / _slope2 for x in range(_slope2, 1, -1)]
    _IND += [(_i, _middle)] + [(_i, k) for k in range(_middle + 1, _end)]

TO_MEL = sparse.coo_array((np.array(_VALUES), np.array(_IND).T), shape=(40, 225)).T.tocsr()


def get_sentence(utterance_id: str, dataset_dir: str = LJSPEECH_DIR) -> np.ndarray:
    """Compute MFCC frames (T x 40) for an utterance WAV file."""
    wav_path = os.path.join(dataset_dir, "wavs", f"{utterance_id}.wav")
    samplerate, data = wavfile.read(wav_path)
    assert samplerate == 22050
    frames = np.lib.stride_tricks.sliding_window_view(data, 550)[::330, :]
    windowed = frames * _WINDOW
    spectrum = np.fft.fft(windowed, axis=1)[:, :225]
    log_mag = np.log(np.abs(spectrum) + 1e-12)
    mel_energies = log_mag @ TO_MEL
    return fftpack.dct(mel_energies)


def read_csv(fname: str, sep: str = ",") -> list[list[str]]:
    with open(fname, "r", encoding="utf-8") as f:
        return [line.strip().split(sep) for line in f]


def get_phonemes(dataset_dir: str = LJSPEECH_DIR):
    """Return (phoneme_to_id, phoneme_list) including START and END boundary tokens."""
    phones_path = os.path.join(dataset_dir, "sphinxdict", "SphinxPhones_40")
    phoneme_list = [row[0] for row in read_csv(phones_path)]
    phoneme_list.extend(["START", "END"])
    phonemes = {phoneme: idx for idx, phoneme in enumerate(phoneme_list)}
    return phonemes, phoneme_list


def get_phonemes2ipa(dataset_dir: str = LJSPEECH_DIR):
    """Return a callable mapping lists of Sphinx phoneme tokens to IPA strings."""
    ipa_path = os.path.join(dataset_dir, "sphinxdict", "toIPA.csv")
    translation = {row[0]: row[1] for row in read_csv(ipa_path)}
    translation["SIL"] = " "
    translation["START"] = ""
    translation["END"] = ""
    return lambda tokens: "".join(map(translation.get, tokens))


def data_iter(dataset_dir: str = LJSPEECH_DIR, max_frames: int = 200):
    """Yield (mfcc_frames, phoneme_id_sequence) pairs for utterances shorter than `max_frames`."""
    phonemes, _ = get_phonemes(dataset_dir)
    transcripts_path = os.path.join(dataset_dir, "transcripts.txt")
    transcriptions = read_csv(transcripts_path, "|")
    for utt_id, trans in transcriptions:
        sentence = get_sentence(utt_id, dataset_dir)
        if len(sentence) < max_frames:
            yield sentence, np.array([phonemes[ph] for ph in trans.split(" ")])
