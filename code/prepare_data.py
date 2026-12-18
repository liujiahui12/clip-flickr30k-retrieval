"""Extract Flickr30k and verify the annotation/image pairing."""
import argparse
import json
import os
import zipfile

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--csv-name", default="flickr_annotations_30k.csv")
    ap.add_argument("--zip-name", default="flickr30k-images.zip")
    ap.add_argument("--img-dirname", default="flickr30k-images")
    args = ap.parse_args()

    csv_path = os.path.join(args.data_dir, args.csv_name)
    zip_path = os.path.join(args.data_dir, args.zip_name)
    img_root = os.path.join(args.data_dir, args.img_dirname)

    if not os.path.isdir(img_root) or len(os.listdir(img_root)) == 0:
        print("extracting", zip_path, "->", args.data_dir)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(args.data_dir)
        print("done extracting")
    else:
        print("images already extracted:", img_root)

    df = pd.read_csv(csv_path)
    df["captions"] = df["raw"].apply(json.loads)
    df = df[["filename", "captions", "split", "img_id"]]
    missing = [f for f in df["filename"] if not os.path.exists(os.path.join(img_root, f))]
    print("rows:", len(df), "unique images:", df["filename"].nunique())
    print(df["split"].value_counts().to_dict())
    print("missing images:", len(missing))
    if missing:
        print("first missing:", missing[:5])
    df.to_json(
        os.path.join(args.data_dir, "annotations_clean.json"),
        orient="records", lines=True, force_ascii=False,
    )
    print("wrote annotations_clean.json")


if __name__ == "__main__":
    main()
