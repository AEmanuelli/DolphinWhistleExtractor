"""Download the Eilat dolphin dataset (FLAC recordings) from the Haifa CSMS server.

The list of files is read from a text file containing the server's download
links (every ``&files[]=<name>.flac`` occurrence is picked up). Files are
requested in small batches; when several files are requested at once the
server answers with a ZIP archive, which is unpacked into the output folder.

Usage:
    python "Download EilatDS.py" [--file_list ../file_list.txt] [--output EilatDS] [--batch_size 6]
"""
import argparse
import io
import os
import re
import shutil
import urllib.parse
import zipfile

BASE_URL = "https://csms-acoustic.haifa.ac.il/index.php/s/2UmUoK80Izt0Roe/download?path=%2FData"


def _safe_basename(name):
    """Extract a safe file basename from a ZIP member or file list entry."""
    clean = name.replace("\\", "/").split("/")[-1].split("?", 1)[0].split("#", 1)[0].strip()
    if not clean or clean in (".", ".."):
        raise ValueError(f"Unsafe or empty file name: {name!r}")
    return clean


def extract_filenames_from_file(filepath):
    """Return the file names found after '&files[]=' (ending with '.flac') in a text file."""
    with open(filepath, 'r') as file:
        return re.findall(r'&files\[\]=(.*?\.flac)', file.read())


def save_response(content, batch_files, saving_folder):
    """Write a server answer to disk: a ZIP of several files, or a single file."""
    if zipfile.is_zipfile(io.BytesIO(content)):
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                basename = _safe_basename(member.filename)
                target = os.path.join(saving_folder, basename)
                tmp_target = target + ".part"
                with archive.open(member) as source, open(tmp_target, 'wb') as destination:
                    shutil.copyfileobj(source, destination)
                os.replace(tmp_target, target)
                print(f"Saved {basename}")
    elif len(batch_files) == 1:
        basename = _safe_basename(batch_files[0])
        target = os.path.join(saving_folder, basename)
        tmp_target = target + ".part"
        with open(tmp_target, 'wb') as f:
            f.write(content)
        os.replace(tmp_target, target)
        print(f"Saved {basename}")
    else:
        raise ValueError("Unexpected answer from the server (not a ZIP archive) for a multi-file request")


def download(file_list, saving_folder="EilatDS", batch_size=6):
    import requests

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    os.makedirs(saving_folder, exist_ok=True)
    missing = [
        f for f in file_list
        if not os.path.exists(os.path.join(saving_folder, _safe_basename(f)))
    ]
    if not missing:
        print("All files are already downloaded.")
        return

    for i in range(0, len(missing), batch_size):
        batch_number = i // batch_size + 1
        batch_files = missing[i:i + batch_size]
        url = BASE_URL + "".join(f"&files[]={urllib.parse.quote(name, safe='')}" for name in batch_files)
        print(f"Downloading batch {batch_number} with {len(batch_files)} files")
        response = requests.get(url, timeout=600)
        response.raise_for_status()
        save_response(response.content, batch_files, saving_folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--file_list', default='../file_list.txt', help='Text file containing the download links')
    parser.add_argument('--output', default='EilatDS', help='Folder where the recordings are saved')
    parser.add_argument('--batch_size', type=int, default=6, help='Number of files requested at once')
    args = parser.parse_args()

    file_list = extract_filenames_from_file(args.file_list)
    if not file_list:
        parser.error(f"No .flac file name found in '{args.file_list}'")
    download(file_list, args.output, args.batch_size)


if __name__ == "__main__":
    main()
