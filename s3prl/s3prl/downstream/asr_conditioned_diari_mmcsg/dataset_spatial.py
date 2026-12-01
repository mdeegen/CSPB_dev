# -*- coding: utf-8 -*- #

"""
dataset.py — PyTorch Dataset for CTC-based ASR on segmented audio.

Loads pre-segmented utterances from a Kaldi-style data directory that contains:
  wav.scp          — utterance ID → wav file path
  text             — utterance ID → transcript
  utt2num_samples  — utterance ID → number of audio samples (used for length filtering)

Transcripts are converted to character-level token sequences using "|" as the
word boundary marker, matching the convention in token_to_word() in expert.py.
"""

import logging
import math
import os
import random
from tqdm import tqdm
from pathlib import Path
import numpy as np
import torch
from torch.utils.data.dataset import Dataset
from .dictionary import Dictionary
import soundfile as sf

import paderbox as pb
from diarizen.spatial_features.gcc_phat import get_gcc_for_all_channel_pairs_torch

class ASRDataset(Dataset):
    """Dataset for pre-segmented ASR utterances stored in a Kaldi-style directory.

    Filters out utterances longer than max_samples at construction time.
    Audio channels are selected at load time: a single integer selects one channel;
    a comma-separated string (e.g. "0,1") returns all listed channels.

    Args:
        split:       Split name (used for logging only).
        data_dir:    Path to the Kaldi data directory.
        dictionary:  Dictionary used to encode transcripts.
        channel:     Comma-separated 0-indexed channel(s) to load (default: "0").
        max_samples: Maximum number of audio samples per utterance (default: 480000 = 30 s at 16 kHz).
        normalize:   If True, peak-normalize each waveform to [-1, 1] before returning.
        **kwargs:    Additional keyword arguments (ignored).
    """

    def __init__(
        self,
        split,
        data_dir,
        dictionary,
        channel="0",
        max_samples=480000,
        normalize=False,
        shared_dict_normalization=False,
        **kwargs,
    ):
        super(ASRDataset, self).__init__()
        print("[ASRDataset] - ENC HSCMA DATASET")
        self.dictionary = dictionary
        self.wav2path = self.load_mapping("{}/wav.scp".format(data_dir))
        self.utt2text = self.load_mapping("{}/text".format(data_dir))
        self.utt2numsamples = self.load_mapping("{}/utt2num_samples".format(data_dir))
        self.channel = [int(c) for c in channel.split(",")]
        if len(self.channel) == 1:
            self.channel = self.channel[0]
        self.normalize = normalize
        self.sample_rate = kwargs.get("sample_rate", 16000)
        self.shared_dict_normalization = shared_dict_normalization
        self.uttlist = list(self.wav2path.keys())
        # TODO: Warum sort? Shuffle bei merheren Dsets? Oder shufflet der sampler schon?
        self.uttlist.sort()
        len_uttlist_ori = len(self.uttlist)
        self.uttlist = [
            utt for utt in self.uttlist if int(self.utt2numsamples[utt]) <= max_samples
        ]
        print(
            "Split {} loading {}/{} utterances".format(
                split, len(self.uttlist), len_uttlist_ori
            )
        )

    def get_num_frames(self, L, n_fft, hop):
        return math.floor((L - n_fft) / hop) + 1

    def pad_data(self, data, size=4096):
        L = data.shape[-1]
        n_fft_wavlm = 400
        hop = 320
        N_ref = self.get_num_frames(L, n_fft_wavlm, hop)

        n_fft_big = size
        N_big = self.get_num_frames(L, n_fft_big, hop)

        L_target = (N_ref - 1) * hop + n_fft_big
        pad = max(0, L_target - L)

        last_vals = data[:, -1:]  # Shape (C,1)
        pad_block = np.repeat(last_vals, pad, axis=1)  # Shape (C,pad)
        return np.concatenate([data, pad_block], axis=1)

    def load_mapping(self, fname):
        """Load a two-column Kaldi file into a dict keyed by the first field.

        Lines are split on the first whitespace only, so values may contain spaces
        (e.g. paths or transcripts with multiple words).

        Args:
            fname: Path to the file (wav.scp, text, utt2num_samples, etc.).

        Returns:
            Dict mapping utterance ID → value string.
        """
        mapping = {}
        if not os.path.isfile(fname):
            if "/hpc-prf-nt1/" in fname:
                relative_path = fname.rsplit("/hpc-prf-nt1/", 1)[1]
                fallback = os.path.join("/scratch/hpc-prf-nt2", relative_path)
                if os.path.isfile(fallback):
                    fname = fallback
            if not os.path.isfile(fname):
                raise FileNotFoundError(f"Kaldi mapping file not found: {fname}")
        with open(fname, "r") as fh:
            content = fh.readlines()
        for line in content:
            line = line.strip("\n")
            line_split = line.split(None, 1)
            if len(line_split) != 2:
                raise ValueError(f"Malformed Kaldi mapping line in {fname}: {line!r}")
            mapping[line_split[0]] = line_split[1]
        return mapping

    def process_trans(self, transcript):
        """Convert a word-level transcript to a space-separated character token string.

        Words are uppercased, spaces are replaced with "|" (word boundary token),
        and a trailing "|" is appended to mark the end of the last word.

        Example: "hello world" -> "H E L L O | W O R L D |"

        TODO: support subword (BPE) tokenization.

        Args:
            transcript: Raw word-level transcript string.

        Returns:
            Space-separated character token string.
        """
        transcript = transcript.lower()
        return " ".join(list(transcript.replace(" ", "|"))) + " |"

    def _build_dictionary(
        self, transcripts, workers=1, threshold=-1, nwords=-1, padding_factor=8
    ):
        """Build a new Dictionary from a mapping of utterance IDs to transcripts.

        Intended as a utility for offline dictionary construction. Not called
        during normal dataset loading (the dictionary is passed in at init time).

        Args:
            transcripts:    Dict of utterance ID → transcript string.
            workers:        Number of parallel workers for token counting.
            threshold:      Minimum token count to include in the vocabulary.
            nwords:         Maximum vocabulary size (-1 for no limit).
            padding_factor: Pad vocabulary size to a multiple of this value.

        Returns:
            A finalized Dictionary instance.
        """
        d = Dictionary()
        transcript_list = list(transcripts.values())
        Dictionary.add_transcripts_to_dictionary(transcript_list, d, workers)
        d.finalize(threshold=threshold, nwords=nwords, padding_factor=padding_factor)
        return d

    def __len__(self):
        return len(self.uttlist)

    def compute_gcc_features(self, audio):

        apply_ifft = False
        fmin = 125
        fmax = 3500
        fft_size = 1024
        k_min = int(np.round(fmin / (self.sample_rate / 2) * (fft_size // 2 + 1)))
        k_max = int(np.round(fmax / (self.sample_rate / 2) * (fft_size // 2 + 1)))
        # gcc_features = gcc_features[:, :, k_min:k_max]   # 216 freq bins long

        data_pad = self.pad_data(audio, size=fft_size)
        # print(
        #     f"[ASRDataset] - Padded audio shape: {data_pad.shape} (original: {audio.shape})"
        # )
        sigs_stft = pb.transform.stft(
            data_pad[0], size=fft_size, shift=320, pad=False, fading=False
        )
        magnitude = torch.from_numpy(
            np.abs(sigs_stft)[:, k_min:k_max]
        )  # (frames, freq))
        gcc_features = self.compute_gcc(
            data_pad,
            frame_size_gcc=fft_size,
            frame_shift_gcc=320,
            f_max_gcc=fmax,
            f_min=fmin,
            apply_ifft=apply_ifft,
        )

        if magnitude is not None:
            gcc_features = torch.concat([gcc_features, magnitude[:, None, :]], dim=1)
        # SHAPE: (frames, channel Pairs, freq_bins)
        return gcc_features

    def compute_gcc(
        self,
        waveforms_mc,
        frame_size_gcc=4096,
        frame_shift_gcc=311,
        avg_len_gcc=4,
        search_range_gcc=10,
        f_max_gcc=None,
        f_min=125,
        apply_ifft=True,
    ):
        """
        Compute GCC features from multichannel waveforms.
        returns:
            batch_gcc_features: (batch, frame, channel, channel, search_range)
        """
        # TODO: try different stft values for better gcc but need fit frames of WAVLM
        sigs_stft = pb.transform.stft(
            waveforms_mc, frame_size_gcc, frame_shift_gcc, pad=False, fading=False
        )
        sigs_stft = torch.from_numpy(sigs_stft)  # (frames, channels, freq)
        gcc_features = get_gcc_for_all_channel_pairs_torch(
            sigs_stft, f_min=f_min, f_max=f_max_gcc, apply_ifft=apply_ifft
        )
        return gcc_features

    def get_mic_selection(self, rec):
        if rec.startswith(("MTG")):
            mics = [1, 3, 4, 6]  # for NSF
        elif rec[:4].isdigit():  # MMCSG recordings start with a numeric ID
            mics = [0, 2, 3, 4]  # for MMCSG Glasses
        else:
            mics = [0, 2, 3, 4]  # MMCSG fallback microphone selection
        return mics

    def __getitem__(self, index):
        """Load one utterance.

        Returns:
            audio: 1-D float32 Tensor of waveform samples (mono, 16 kHz assumed).
            text:  LongTensor of dictionary token IDs for the transcript.
            utt:   Utterance ID string.
        """
        utt = self.uttlist[index]
        path = self.wav2path[utt]
        path = self.get_audio_path(path)
        audio, sample_rate = sf.read(path)
        self.sample_rate = sample_rate
        if self.normalize:
            audio = audio / (np.max(np.abs(audio)) + 1e-10)
        if len(audio.shape) == 2:
            # # TODO: Channel selection testen und auch depending on dataset
            # print("Audio shape: ", audio.shape)
            # print("dataset: ", path.split("/")[-1])
            # print("Channel selection: ", self.channel)
            recording_name = os.path.basename(path).split(".")[0]
            self.channel = self.get_mic_selection(recording_name)
            # print("Channel selection: ", self.channel)
            audio = audio[:, self.channel]
        elif len(audio.shape) == 1:
            assert (
                self.channel == 0
            ), f"Channel {self.channel} requested but audio is already mono: {path}"
        else:
            raise ValueError("Invalid audio shape")

        # TODO: Hier GCC berechenn?
        # TODO: change order so that channels are first
        audio_gcc = audio.transpose(1, 0)  # (channels, samples)
        gcc_features = self.compute_gcc_features(audio_gcc)
        gcc_features = gcc_features.to(torch.complex64)

        audio = torch.from_numpy(audio).float()
        text = self.utt2text[utt]
        text = self.process_trans(text)
        text = self.dictionary.encode_line(
            text, line_tokenizer=lambda x: x.split()
        ).long()
        return audio, text, utt, gcc_features

    def collate_fn(self, samples):
        """Collate a list of (audio, text, utt) samples into a batch.

        Sorts by descending audio length so that pack_padded_sequence in
        LSTMASRModel receives a properly ordered batch.

        Returns:
            A zip iterator yielding (audios, texts, utts) as tuples.
            The caller is expected to unpack these into separate sequences.
        """
        sorted_samples = sorted(samples, key=lambda x: -x[0].size(0))
        return zip(*sorted_samples)

    def get_audio_path(self, path):
        if not os.path.exists(path):
            # Data may be listed with the shared-storage root, while this
            # machine stores the same relative tree under its scratch root.
            # marker = "/CSPB/"  # TODO: Or marker from marc data, this on is adrian data
            if "/CSPB/" in path and "meise" in path:
                relative_path = path.rsplit("/CSPB/", 1)[1]
                path = os.path.join(
                    "/scratch/hpc-prf-nt1/deegen/data/CSPB", relative_path
                )
            elif "/cspb/data" in path and "deegen" in path:
                relative_path = path.rsplit("/cspb/data/", 1)[1]
                path = os.path.join(
                    "/scratch/hpc-prf-nt1/deegen/data/CSPB", relative_path
                )
            else:
                raise FileNotFoundError(f"Audio file not found: {path}")

            if not os.path.exists(path):
                relative_path = path.rsplit("/hpc-prf-nt1/", 1)[1]
                path = os.path.join("/scratch/hpc-prf-nt2", relative_path)
            return path
        else:
            return path
