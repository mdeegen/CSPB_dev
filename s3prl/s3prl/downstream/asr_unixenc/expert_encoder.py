# Copyright (c) Facebook, Inc. All Rights Reserved

"""
expert.py — DownstreamExpert for CTC-based ASR on the AMI corpus.

Wires a pre-trained upstream model to an acoustic model (Transformer or LSTM)
and a CTC objective. Supports optional KenLM beam-search decoding at eval time.

The expert follows the s3prl downstream interface:
  - get_dataloader(split)   — returns a DataLoader for train/dev/test
  - forward(...)            — computes CTC loss and accumulates predictions
  - log_records(...)        — computes WER/UER, logs to TensorBoard, saves checkpoints
  - inference(...)          — greedy/beam decoding for standalone inference
"""

import os
import math  # noqa
import editdistance
from pathlib import Path
from argparse import Namespace

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler
from torch.distributed import is_initialized
from torch.nn.utils.rnn import pad_sequence

from .model import *
from .dataset_spatial import ASRDataset
from .dictionary import Dictionary


def token_to_word(text):
    """Convert a character-level token string to a space-separated word string.

    Assumes character-level tokenization where:
      - characters within a word are separated by spaces
      - word boundaries are marked with "|"

    Example: "H E L L O | W O R L D" -> "HELLO WORLD"

    Args:
        text: Space-separated character string with "|" as word separator.

    Returns:
        Word string with words separated by single spaces.
    """
    # Inter-character separator is " " and inter-word separator is "|".
    return text.replace(" ", "").replace("|", " ").strip()


def get_decoder(decoder_args_dict, dictionary):
    """Instantiate a beam-search decoder from a config dict, or return None.

    Currently supports:
      - "kenlm": KenLM n-gram LM decoder via flashlight (W2lKenLMDecoder).
      - Any other / missing decoder_type: greedy argmax decoding (returns None).

    The unk_weight field may be a string expression (e.g. "-math.inf") and is
    evaluated with eval() before being passed to the decoder.

    Args:
        decoder_args_dict: Dict of decoder arguments from the downstream config.
        dictionary:        The task Dictionary (used for vocab size and token lookup).

    Returns:
        A decoder instance, or None for greedy decoding.
    """
    decoder_args = Namespace(**decoder_args_dict)

    if decoder_args.decoder_type == "kenlm":
        from .w2l_decoder import W2lKenLMDecoder

        decoder_args.beam_size_token = len(dictionary)
        if isinstance(decoder_args.unk_weight, str):
            decoder_args.unk_weight = eval(decoder_args.unk_weight)
        return W2lKenLMDecoder(decoder_args, dictionary)

    return None


class DownstreamExpert(nn.Module):
    """
    Used to handle downstream-specific operations
    eg. downstream forward, metric computation, contents to log
    """

    def __init__(
        self, upstream_dim, upstream_rate, downstream_expert, expdir, **kwargs
    ):
        """
        Args:
            upstream_dim: int
                Different upstream will give different representation dimension
                You might want to first project them to the same dimension

            upstream_rate: int
                160: for upstream with 10 ms per frame
                320: for upstream with 20 ms per frame

            downstream_expert: dict
                The 'downstream_expert' field specified in your downstream config file
                eg. downstream/example/config.yaml

            expdir: string
                The expdir from command-line argument, you should save all results into
                this directory, like some logging files.

            **kwargs: dict
                All the arguments specified by the argparser in run_downstream.py
                and all the other fields in config.yaml, in case you need it.

                Note1. Feel free to add new argument for __init__ as long as it is
                a command-line argument or a config field. You can check the constructor
                code in downstream/runner.py
        """

        super(DownstreamExpert, self).__init__()
        print("[ASRMODEL] - ENC HSCMA MODEL")
        self.upstream_dim = upstream_dim
        self.upstream_rate = upstream_rate
        self.datarc = downstream_expert["datarc"]
        self.modelrc = downstream_expert["modelrc"]
        self.loaderrc = downstream_expert["loaderrc"]
        self.expdir = expdir
        self.metric = downstream_expert.get("metric", "wer")
        assert self.metric in ["uer", "wer"]

        self.dictionary = Dictionary.load(
            self.datarc.get("dict_path", str(Path(__file__).parent / "char.dict"))
        )

        # TODO: Model m erwartet audio und gcc features als input
        model_cls = eval(self.modelrc["select"])
        model_conf = self.modelrc[self.modelrc["select"]]
        self.model = model_cls(
            len(self.dictionary.symbols),  # output dim
            **model_conf,
        )

        self.blank = self.dictionary.bos()
        self.objective = nn.CTCLoss(
            blank=self.blank, zero_infinity=self.datarc["zero_infinity"]
        )
        decoder_args = self.datarc.get("decoder_args")
        self.decoder = get_decoder(decoder_args, self.dictionary)
        self.register_buffer("best_score", torch.ones(1) * 100)
        self.register_buffer("best_score_me", torch.ones(1) * 100)

    # Interface
    def get_dataloader(self, split):
        """
        Args:
            split: string
                The name of the dataloader, can be train/dev/test for asr

        Return:
            a torch.utils.data.DataLoader returning each batch in the format of:

            [wav1, wav2, ...], your_other_contents1, your_other_contents2, ...

            where wav1, wav2 ... are in variable length
            each wav is torch.FloatTensor in cpu with:
                1. dim() == 1
                2. sample_rate == 16000
                3. directly loaded by torchaudio
        """
        if not hasattr(self, f"{split}_dataset"):
            setattr(
                self,
                f"{split}_dataset",
                ASRDataset(
                    split, self.loaderrc[f"{split}_dir"], self.dictionary, **self.datarc
                ),
            )

        if split == "train":
            return self._get_train_dataloader(self.train_dataset)
        elif split == "dev":
            return self._get_dev_dataloader(self.dev_dataset)
        elif split == "test":
            return self._get_test_dataloader(self.test_dataset)

    def _get_train_dataloader(self, dataset):
        sampler = DistributedSampler(dataset) if is_initialized() else None
        return DataLoader(
            dataset,
            batch_size=self.loaderrc["train_batchsize"],
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=self.loaderrc["num_workers"],
            drop_last=False,
            pin_memory=True,
            collate_fn=dataset.collate_fn,
        )

    def _get_dev_dataloader(self, dataset):
        return DataLoader(
            dataset,
            batch_size=self.loaderrc["eval_batchsize"],
            shuffle=True,  # False
            num_workers=self.loaderrc["num_workers"],
            drop_last=False,
            pin_memory=True,
            collate_fn=dataset.collate_fn,
        )

    def _get_test_dataloader(self, dataset):
        return DataLoader(
            dataset,
            batch_size=self.loaderrc["eval_batchsize"],
            shuffle=False,
            num_workers=self.loaderrc["num_workers"],
            drop_last=False,
            pin_memory=True,
            collate_fn=dataset.collate_fn,
        )

    def _meeteval_error(self, reference: list[str], hypothesis: list[str], metric: str):
        if not reference or not hypothesis:
            # print(
            #     f"Empty reference or hypothesis: reference={reference}, hypothesis={hypothesis}, Returning Editdistance"
            # )
            return (
                editdistance.eval(reference, hypothesis),
                len(reference),
            )
        try:
            from meeteval.wer.wer import siso_word_error_rate, siso_character_error_rate
        except ImportError:
            return None
        scorer = siso_character_error_rate if metric == "uer" else siso_word_error_rate
        separator = "" if metric == "uer" else " "
        result = scorer(separator.join(reference), separator.join(hypothesis))
        return result.errors, result.length

    def _compute_metrics(
        self,
        pred_tokens_all,
        pred_words_all,
        target_tokens_all,
        target_words_all,
        recording_ids,
    ):
        """Computes WER and UER given the prediction and true transcriptions"""
        unit_error_sum = 0.0
        word_error_sum = 0.0
        unit_length_sum = 0
        word_length_sum = 0
        meeteval = {metric: [0, 0] for metric in ["wer", "uer"]}

        for pred_tokens, pred_words, target_tokens, target_words, recording_id in zip(
            pred_tokens_all,
            pred_words_all,
            target_tokens_all,
            target_words_all,
            recording_ids,
        ):
            if (
                recording_id.startswith("R")
                or recording_id.startswith("train_")
                or recording_id.startswith("test_")
            ):
                # For Alimeeting or AISHELL4, we compute UER
                pred_tokens = pred_tokens.split()
                target_tokens = target_tokens.split()
                unit_error_sum += editdistance.eval(pred_tokens, target_tokens)
                unit_length_sum += len(target_tokens)
                try:
                    result = self._meeteval_error(target_tokens, pred_tokens, "uer")
                except (ImportError, RuntimeError, TypeError, ValueError):
                    result = None
                if result is not None:
                    meeteval["uer"][0] += result[0]
                    meeteval["uer"][1] += result[1]
            else:
                # For other datasets, we compute WER
                word_error_sum += editdistance.eval(pred_words, target_words)
                word_length_sum += len(target_words)
                try:
                    result = self._meeteval_error(target_words, pred_words, "wer")
                except (ImportError, RuntimeError, TypeError, ValueError):
                    result = None
                if result is not None:
                    meeteval["wer"][0] += result[0]
                    meeteval["wer"][1] += result[1]

        def rates(values):
            return {
                metric: (100.0 * errors / length if length else None)
                for metric, (errors, length) in values.items()
            }

        uer, wer = 100.0, 100.0
        if unit_length_sum > 0:
            uer = 100.0 * unit_error_sum / unit_length_sum
        if word_length_sum > 0:
            wer = 100.0 * word_error_sum / word_length_sum

        return uer, wer, rates(meeteval)

    def _decode(self, log_probs, input_lens):
        """Decoder that take log probabilities as input and outputs decoded seq"""
        pred_tokens_batch = []
        pred_words_batch = []

        for log_prob, in_len in zip(log_probs, input_lens):
            log_prob = log_prob[:in_len].unsqueeze(0)
            decoded = None
            if self.decoder is not None and not self.training:
                decoded = self.decoder.decode(log_prob)
                if len(decoded) >= 1:
                    decoded = decoded[0]
                    decoded = None if len(decoded) < 1 else decoded[0]

            pred_token_ids = log_prob.argmax(dim=-1).unique_consecutive()
            pred_token_ids = pred_token_ids[pred_token_ids != self.blank].tolist()
            pred_tokens = self.dictionary.string(pred_token_ids)

            if decoded is not None and "words" in decoded:
                pred_words = decoded["words"]
            else:
                pred_words = token_to_word(pred_tokens).split()

            pred_tokens_batch.append(pred_tokens)
            pred_words_batch.append(pred_words)

        return pred_tokens_batch, pred_words_batch

    def _get_log_probs(self, features):
        """Project, encode, and log-softmax a batch of upstream feature sequences.

        Args:
            features: List of (T_i, upstream_dim) feature tensors on the target device.

        Returns:
            log_probs:     (B, T_max, vocab_size) log-probability tensor (CPU for decoding,
                           same device as features for loss computation).
            log_probs_len: (B,) IntTensor of valid frame counts (on CPU).
        """
        device = features[0].device
        features_len = torch.IntTensor([len(feat) for feat in features])
        # TODO: Spatial features padden, passen die shapes hier?
        features = pad_sequence(features, batch_first=True).to(device=device)
        logits, log_probs_len = self.model(features, features_len)
        log_probs = nn.functional.log_softmax(logits, dim=-1)
        return log_probs, log_probs_len

    def inference(self, features, filenames):
        """Run standalone inference on a batch of feature sequences.

        Decodes greedily (or with KenLM beam search if a decoder is configured)
        and optionally writes results to inference.ark in the experiment directory.

        Args:
            features:  List of (T_i, upstream_dim) feature tensors.
            filenames: List of utterance IDs corresponding to each feature sequence.
                       Pass an empty list to skip writing inference.ark.

        Returns:
            List of decoded word-string hypotheses, one per input sequence.
        """
        log_probs, log_probs_len = self._get_log_probs(features)
        _, pred_words_batch = self._decode(
            log_probs.float().contiguous().cpu(), log_probs_len
        )
        hyps = [" ".join(hyp) for hyp in pred_words_batch]

        if filenames != []:
            with open(Path(self.expdir) / "inference.ark", "w") as file:
                for hyp, filename in zip(hyps, filenames):
                    file.write(f"{filename} {hyp}\n")

        return hyps

    # Interface
    def forward(self, split, features, labels, filenames, records, **kwargs):
        """
        Args:
            split: string
                The name of the dataloader, can be train/dev/test-clean/test-other for asr

            features:
                list of unpadded features [feat1, feat2, ...]
                each feat is in torch.FloatTensor and already
                put in the device assigned by command-line args

            your_other_contents1, ... :
                in the order defined by your dataloader (dataset + collate_fn)
                these are all in cpu, and you can move them to the same device
                as features

            records:
                defaultdict(list), by appending contents into records,
                these contents can be averaged and logged on Tensorboard
                later by self.log_records (also customized by you)

                Note1. downstream/runner.py will call self.log_records
                    1. every `log_step` during training
                    2. once after evalute the whole dev/test dataloader

                Note2. `log_step` is defined in your downstream config
                eg. downstream/example/config.yaml

        Return:
            loss:
                the loss to be optimized, should not be detached
                a single scalar in torch.FloatTensor
        """
        log_probs, log_probs_len = self._get_log_probs(features)
        device = features[0].device
        labels = [l.int() for l in labels]
        labels_len = (
            torch.tensor([len(label) for label in labels]).int().to(device=device)
        )
        labels = pad_sequence(
            labels,
            batch_first=True,
            padding_value=self.dictionary.pad(),
        ).to(device=device)

        loss = self.objective(
            log_probs.transpose(0, 1),  # (B, T, C) -> (T, B, C) as required by CTCLoss
            labels,
            log_probs_len,
            labels_len,
        )
        records["loss"].append(loss.item())

        target_tokens_batch = []
        target_words_batch = []
        for label in labels:
            label_idx = (label != self.dictionary.pad()) & (
                label != self.dictionary.eos()
            )
            target_token_ids = label[label_idx].tolist()
            target_tokens = self.dictionary.string(target_token_ids)
            target_words = token_to_word(target_tokens).split()

            target_tokens_batch.append(target_tokens)
            target_words_batch.append(target_words)

        with torch.no_grad():
            pred_tokens_batch, pred_words_batch = self._decode(
                log_probs.float().contiguous().cpu(), log_probs_len
            )

        records["target_tokens"] += target_tokens_batch
        records["target_words"] += target_words_batch
        records["pred_tokens"] += pred_tokens_batch
        records["pred_words"] += pred_words_batch
        records["filenames"] += filenames

        return loss

    # interface
    def log_records(
        self, split, records, logger, global_step, batch_ids, total_batch_num, **kwargs
    ):
        """
        Args:
            split: string
                'train':
                    records and batchids contain contents for `log_step` batches
                    `log_step` is defined in your downstream config
                    eg. downstream/example/config.yaml

                'dev' or 'test-clean' or 'test-other' :
                    records and batchids contain contents for the entire evaluation dataset

            records:
                defaultdict(list), contents already prepared by self.forward

            logger:
                Tensorboard SummaryWriter
                please use f'{your_task_name}/{split}-{key}' as key name to log your contents,
                preventing conflict with the logging of other tasks

            global_step:
                The global_step when training, which is helpful for Tensorboard logging

            batch_ids:
                The batches contained in records when enumerating over the dataloader

            total_batch_num:
                The total amount of batches in the dataloader

        Return:
            a list of string
                Each string is a filename we wish to use to save the current model
                according to the evaluation result, like the best.ckpt on the dev set
                You can return nothing or an empty list when no need to save the checkpoint
        """
        loss = torch.FloatTensor(records["loss"]).mean().item()
        # TODO: Need recording IDs to determine uer or wer metric
        recording_ids = records["filenames"]

        print(f"{split} loss: {loss}")

        uer, wer, meeteval_rates = self._compute_metrics(
            records["pred_tokens"],
            records["pred_words"],
            records["target_tokens"],
            records["target_words"],
            recording_ids,
        )

        logger.add_scalar(f"asr/{split}-loss", loss, global_step=global_step)
        logger.add_scalar(f"asr/{split}-uer", uer, global_step=global_step)
        logger.add_scalar(f"asr/{split}-wer", wer, global_step=global_step)
        logger.add_scalar(
            f"asr/{split}-meeteval-uer", meeteval_rates["uer"], global_step=global_step
        )
        logger.add_scalar(
            f"asr/{split}-meeteval-wer", meeteval_rates["wer"], global_step=global_step
        )
        print(f"{split} uer: {uer}")
        print(f"{split} wer: {wer}")
        print(f"{split} meeteval uer: {meeteval_rates['uer']}")
        print(f"{split} meeteval wer: {meeteval_rates['wer']}")
        wer_me = meeteval_rates["wer"]
        uer_me = meeteval_rates["uer"]
        save_names = []
        if self.metric == "wer":
            if "dev" in split and wer < self.best_score:
                self.best_score = torch.ones(1) * wer
                save_names.append(f"{split}-best.ckpt")
            if "dev" in split and wer_me < self.best_score_me:
                self.best_score_me = torch.ones(1) * wer_me
                save_names.append(f"{split}-best_me.ckpt")
        elif self.metric == "uer":
            if "dev" in split and uer < self.best_score:
                self.best_score = torch.ones(1) * uer
                save_names.append(f"{split}-best.ckpt")
            if "dev" in split and uer_me < self.best_score_me:
                self.best_score_me = torch.ones(1) * uer_me
                save_names.append(f"{split}-best_me.ckpt")

        if "test" in split or "dev" in split:
            lm = "noLM" if self.decoder is None else "LM"
            hyp_ark = open(os.path.join(self.expdir, f"{split}-{lm}-hyp.ark"), "w")
            ref_ark = open(os.path.join(self.expdir, f"{split}-{lm}-ref.ark"), "w")
            for filename, hyp, ref in zip(
                records["filenames"], records["pred_words"], records["target_words"]
            ):
                hyp = " ".join(hyp)
                ref = " ".join(ref)
                hyp_ark.write(f"{filename} {hyp}\n")
                ref_ark.write(f"{filename} {ref}\n")
            hyp_ark.close()
            ref_ark.close()

        return save_names
