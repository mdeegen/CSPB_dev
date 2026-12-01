# import os
# import sys
# import argparse
# import shutil

# parser = argparse.ArgumentParser(
#     description="Filter out too short and too long utterances"
# )
# parser.add_argument("src_dir", type=str, help="Source directory")
# parser.add_argument("tgt_dir", type=str, help="Target directory")
# parser.add_argument(
#     "--min_dur", type=float, default=None, help="Min duration in second"
# )
# parser.add_argument(
#     "--max_dur", type=float, default=None, help="Max duration in second"
# )
# args = parser.parse_args()


# def main():
#     if not os.path.exists(args.tgt_dir):
#         os.makedirs(args.tgt_dir)
#     assert os.path.exists("{}/reco2dur".format(args.src_dir)) and os.path.exists(
#         "{}/wav.scp".format(args.src_dir)
#     )
#     with open("{}/reco2dur".format(args.src_dir), "r") as fh:
#         content_reco2dur = fh.readlines()
#     with open("{}/wav.scp".format(args.src_dir), "r") as fh:
#         content_wav_scp = fh.readlines()
#     with open("{}/utt2spk".format(args.src_dir), "r") as fh:
#         content_utt2spk = fh.readlines()
#     # with open("{}/text".format(args.src_dir), 'r') as fh:
#     #     content_text = fh.readlines()
#     # shutil.copyfile("{}/num_srcs".format(args.src_dir), "{}/num_srcs".format(args.tgt_dir))

#     utt2spk_file = open("{}/utt2spk".format(args.tgt_dir), "w")
#     wav_scp_file = open("{}/wav.scp".format(args.tgt_dir), "w")
#     reco2dur_file = open("{}/reco2dur".format(args.tgt_dir), "w")
#     text_file = open("{}/text".format(args.tgt_dir), "w")
#     cnt_skip = 0
#     total_dur, keep_dur = 0.0, 0.0
#     for i in range(len(content_reco2dur)):
#         duration = float((content_reco2dur[i].strip("\n")).split()[1])
#         total_dur += duration
#         if args.min_dur is not None and duration < args.min_dur:
#             cnt_skip += 1
#             continue
#         if args.max_dur is not None and duration > args.max_dur:
#             cnt_skip += 1
#             continue
#         utt2spk_file.write(content_utt2spk[i])
#         wav_scp_file.write(content_wav_scp[i])
#         reco2dur_file.write(content_reco2dur[i])
#         text_file.write(content_text[i])
#         keep_dur += duration
#     print("Skipping {}/{} utterances".format(cnt_skip, len(content_reco2dur)))
#     print(
#         "Keeping {:.2f}h/{:.2f}h = {:.2f}% duration".format(
#             keep_dur / 3600.0, total_dur / 3600.0, 100 * keep_dur / total_dur
#         )
#     )
#     utt2spk_file.close()
#     wav_scp_file.close()
#     reco2dur_file.close()
#     text_file.close()
#     return 0


# if __name__ == "__main__":
#     main()
import os
import argparse

parser = argparse.ArgumentParser(
    description="Filter out too short and too long utterances"
)
parser.add_argument("src_dir", type=str, help="Source directory")
parser.add_argument("tgt_dir", type=str, help="Target directory")
parser.add_argument(
    "--min_dur", type=float, default=None, help="Min duration in second"
)
parser.add_argument(
    "--max_dur", type=float, default=None, help="Max duration in second"
)
args = parser.parse_args()


def load_mapping(path):
    mapping = {}
    with open(path, "r") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line:
                key = line.split(None, 1)[0]
                mapping[key] = line
    return mapping


def main():
    os.makedirs(args.tgt_dir, exist_ok=True)

    required_files = ["wav.scp", "utt2spk", "reco2dur"]
    for filename in required_files:
        path = os.path.join(args.src_dir, filename)
        assert os.path.exists(path), f"Missing required file: {path}"

    reco2dur = load_mapping(os.path.join(args.src_dir, "reco2dur"))
    wav_scp = load_mapping(os.path.join(args.src_dir, "wav.scp"))
    utt2spk = load_mapping(os.path.join(args.src_dir, "utt2spk"))

    optional_files = {}
    for filename in ["text", "num_srcs"]:
        path = os.path.join(args.src_dir, filename)
        if os.path.exists(path):
            optional_files[filename] = load_mapping(path)

    kept_utts = []
    skipped = 0
    total_dur = 0.0
    kept_dur = 0.0

    for utt, reco_line in reco2dur.items():
        duration = float(reco_line.split(None, 1)[1])
        total_dur += duration

        if args.min_dur is not None and duration < args.min_dur:
            skipped += 1
            continue

        if args.max_dur is not None and duration > args.max_dur:
            skipped += 1
            continue

        assert utt in wav_scp, f"{utt} missing from wav.scp"
        assert utt in utt2spk, f"{utt} missing from utt2spk"

        kept_utts.append(utt)
        kept_dur += duration

    for filename, mapping in optional_files.items():
        output_path = os.path.join(args.tgt_dir, filename)
        with open(output_path, "w") as fh:
            for utt in kept_utts:
                if utt in mapping:
                    fh.write(mapping[utt] + "\n")

    for filename, mapping in [
        ("wav.scp", wav_scp),
        ("utt2spk", utt2spk),
        ("reco2dur", reco2dur),
    ]:
        output_path = os.path.join(args.tgt_dir, filename)
        with open(output_path, "w") as fh:
            for utt in kept_utts:
                fh.write(mapping[utt] + "\n")

    print(f"Skipping {skipped}/{len(reco2dur)} utterances")
    if total_dur > 0:
        percentage = 100.0 * kept_dur / total_dur
    else:
        percentage = 0.0

    print(
        f"Keeping {kept_dur / 3600.0:.2f}h/"
        f"{total_dur / 3600.0:.2f}h = {percentage:.2f}% duration"
    )


if __name__ == "__main__":
    main()
