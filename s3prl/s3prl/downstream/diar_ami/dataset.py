import io
import math
import os
import numpy as np
import torch
import soundfile as sf
import subprocess
from torch.utils.data.dataset import Dataset
import paderbox as pb
from diarizen.spatial_features.gcc_phat import get_gcc_for_all_channel_pairs_torch



class DiarizationDataset(Dataset):
    def __init__(
            self,
            data_dir, 
            num_spks,
            frame_shift,
            channel: str = "0",
            normalize: bool = False,
            **kwargs
        ):
        self.data_dir = data_dir
        for f in ["wav.scp", "rttm.scp", "reco2dur"]:
            os.path.exists("{}/{}".format(data_dir, f))
        self.utt2path = self.load_scp("{}/wav.scp".format(data_dir))
        self.utt2rttm = self.load_scp("{}/rttm.scp".format(data_dir))
        self.reco2dur = self.load_scp("{}/reco2dur".format(data_dir))
        assert len(self.utt2path) == len(self.utt2rttm) and len(self.utt2path) == len(self.reco2dur)
        self.uttlist = list(self.utt2path.keys())
        self.uttlist.sort()
        self.num_spks = num_spks
        self.frame_rate = frame_shift / 16000.0
        self.channel = [int(c) for c in channel.split(',')]
        if len(self.channel) == 1:
            self.channel = self.channel[0]
        self.normalize = normalize
        self.condition = kwargs.get("condition", False)
        self.encoder_model = kwargs.get("encoder_model", False)

    def load_scp(self, fname):
        utt2path = {}
        with open(fname, 'r') as fh:
            content = fh.readlines()
        for line in content:
            line = line.strip('\n')
            line_split = line.split(None, 1)
            utt, path = line_split[0], line_split[1]
            utt2path[utt] = path
        return utt2path

    def __len__(self):
        return len(self.uttlist)

    def get_audio(self, wav_path):
        if wav_path.endswith("|"):
            # input piped command
            p = subprocess.Popen(
                wav_path[:-1],
                shell=True,
                stdout=subprocess.PIPE,
            )
            audio, samplerate = sf.read(
                io.BytesIO(p.stdout.read()),
                dtype="float32",
            )
        else:
            audio, samplerate = sf.read(wav_path)
        return audio, samplerate

    def get_label(self, rttm_file, duration):
        nframes = int(np.round(duration / self.frame_rate))
        label = np.zeros((nframes, self.num_spks))
        with open(rttm_file, 'r') as fh:
            content = fh.readlines()
        seg_list = []
        for line in content:
            line = line.strip('\n')
            line_split = line.split()
            start_t, end_t, spk = float(line_split[3]), float(line_split[3]) + float(line_split[4]), line_split[7]
            start_t, end_t = round(start_t, 2), round(end_t, 2)
            seg_list.append([start_t, end_t, spk])
        spk_list = list(set([seg[2] for seg in seg_list]))
        spk_list.sort()
        assert len(spk_list) <= self.num_spks
        for seg in seg_list:
            start_frame, end_frame = int(round(seg[0] / self.frame_rate)), int(round(seg[1] / self.frame_rate))
            spk_idx = spk_list.index(seg[2])
            label[start_frame:end_frame, spk_idx] = 1
        return label, seg_list

    def __getitem__(self, index):
        uttname = self.uttlist[index]
        wav_path = self.utt2path[uttname] 
        rttm_path = self.utt2rttm[uttname]
        duration = float(self.reco2dur[uttname])
        audio, self.sr = self.get_audio(wav_path)
        if self.normalize:
            audio = audio / np.max(np.abs(audio))
        if len(audio.shape) == 2:
            audio = audio[:, self.channel]
        elif len(audio.shape) == 1:
            assert self.channel == 0
        else:
            raise ValueError("Invalid audio shape")
        label, _ = self.get_label(rttm_path, duration) 
        if not self.condition and not  self.encoder_model:
            return audio, label, label.shape[0], uttname
        else:
            spatial_features = self.get_spatial_features(audio)
            return audio, label, label.shape[0], uttname, spatial_features

    def collate_fn(self, samples):
        return zip(*samples)

    def get_spatial_features(self, data):
        # data = data[ch_idx, :]  # apply channel rotation if any
        # change dim order so that channels are first dim
        data = data.T  # (channels, samples)

        apply_ifft = False
        fmin = 125
        fmax = 3500
        fft_size = 1024
        k_min = int(np.round(fmin / (self.sr / 2) * (fft_size // 2 + 1)))
        k_max = int(np.round(fmax / (self.sr / 2) * (fft_size // 2 + 1)))
        # gcc_features = gcc_features[:, :, k_min:k_max]   # 216 freq bins long

        data_pad = self.pad_data(data, size=fft_size)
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
            gcc_features = torch.concat(
                [gcc_features, magnitude[:, None, :]], dim=1
            )
        
        return gcc_features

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


if __name__ == '__main__':
    data_dir = "/export/c02/hzili1/datasets/s3prl_csp/downstream/diar_ami/SDM1/train"
    num_spks = 5
    frame_shift = 320
    dataset = DiarizationDataset(
            data_dir,
            num_spks,
            frame_shift
        )
    for i, v in enumerate(dataset):
        audio, label, length, uttname = v
        print('-' * 80)
        print(uttname)
        print("audio", audio.shape)
        print("label", label.shape)
        print("label", np.sum(label, 0))
        print("length", length)
        break
