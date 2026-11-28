import importlib.util
import io
import os
import queue
import sys
import zipfile

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_module(rel_path, name):
    path = os.path.join(REPO_ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_duplicate_gui_inference_directory_removed():
    assert not os.path.exists(os.path.join(REPO_ROOT, "Predict_and_extract", "GUIs", "Gui_inference"))


def test_gui_inference_imports_headlessly_and_validates_inputs(tmp_path):
    gui = load_module("Predict_and_extract/GUIs/GUI_inference.py", "gui_inference_test")

    exts = {ext for _, pat in gui.MODEL_FILETYPES for ext in pat.split()}
    assert {"*.keras", "*.h5", "*.pt", "*.pth"} <= exts

    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    out_dir = tmp_path / "out"
    model_file = tmp_path / "model.keras"
    model_file.write_bytes(b"")

    parsed = gui.parse_and_validate_inputs(
        model_path=str(model_file),
        recordings=str(rec_dir),
        saving_folder=str(out_dir),
        start_time_str="1.5",
        end_time_str="",
        batch_size_str="32",
        max_workers_str="4",
        clf_str="2",
        chf_str="22",
        threshold_str="0.5",
        spectrogram="paper",
        image_norm=False,
        save=False,
        save_p=True,
        extract=True,
        max_gap_str="6.0",
        min_duration_str="2.0",
        max_duration_str="20.0",
    )
    assert parsed["end_time"] is None
    assert parsed["spectrogram"] == "paper"
    assert parsed["extract"] is True
    assert parsed["max_workers"] == 4

    for bad_kwargs in (
        {"start_time_str": "-1"},
        {"start_time_str": "abc"},
        {"threshold_str": "1.5"},
        {"clf_str": "25", "chf_str": "20"},
        {"batch_size_str": "0"},
        {"max_workers_str": "0"},
        {"max_duration_str": "1.0", "min_duration_str": "5.0"},
        {"model_path": str(tmp_path / "missing.keras")},
    ):
        kwargs = {
            "model_path": str(model_file),
            "recordings": str(rec_dir),
            "saving_folder": str(out_dir),
            "start_time_str": "0",
            "end_time_str": "",
            "batch_size_str": "64",
            "max_workers_str": "8",
            "clf_str": "2",
            "chf_str": "22",
            "threshold_str": "0.5",
        }
        kwargs.update(bad_kwargs)
        with pytest.raises(ValueError):
            gui.parse_and_validate_inputs(**kwargs)


def test_queue_writer_buffers_incomplete_lines():
    q = queue.Queue()
    qw = load_module("Predict_and_extract/GUIs/GUI_inference.py", "gui_inference_qw").QueueWriter(q)
    qw.write("part1 ")
    assert q.empty()
    qw.write("part2\nline2\rpartial")
    assert q.get_nowait() == "part1 part2"
    assert q.get_nowait() == "line2"
    assert q.empty()
    qw.flush()
    assert q.get_nowait() == "partial"


MATPLOTLIB_SCRIPTS = {
    "Predict_and_extract/test.py",
    "Predict_and_extract/prepare_audio.py",
    "Predict_and_extract/predict_online.py",
    "Train_model/Train.py",
    "hand_extract_spec.py",
}


@pytest.mark.parametrize("rel_path", [
    "Predict_and_extract/GUIs/GUI_inference.py",
    "Predict_and_extract/GUIs/GUI_ImageSelector.py",
    "Predict_and_extract/GUIs/GUI_ModelAnalysis.py",
    "Predict_and_extract/GUIs/GUI_test&compare.py",
    "Predict_and_extract/GUIs/GUI_test_models.py",
    "Predict_and_extract/maintenance.py",
    "Predict_and_extract/test.py",
    "Predict_and_extract/prepare_audio.py",
    "Predict_and_extract/predict_online.py",
    "Predict_and_extract/Show_newly_detected_stuff.py",
    "Predict_and_extract/Extraction_with_kaggle/create_batch_data.py",
    "Train_model/Train.py",
    "Train_model/csv2dataset.py",
    "Train_model/dataset2csv.py",
    "hand_extract_spec.py",
    "Download EilatDS.py",
])
def test_scripts_and_guis_import_without_side_effects(rel_path, tmp_path, monkeypatch):
    if rel_path in MATPLOTLIB_SCRIPTS:
        pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    load_module(rel_path, f"smoke_{os.path.basename(rel_path).replace('.', '_')}")


def test_download_eilat_sanitizes_filenames_and_zip_paths(tmp_path):
    dl = load_module("Download EilatDS.py", "download_eilat_test")
    assert dl._safe_basename("../../etc/passwd") == "passwd"
    assert dl._safe_basename("subdir/clip.wav?download=1") == "clip.wav"

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../outside.txt", "bad")
        zf.writestr("nested/good.wav", "ok")
    dl.save_response(buf.getvalue(), ["outside.txt", "good.wav"], str(tmp_path))
    assert not (tmp_path.parent / "outside.txt").exists()
    assert (tmp_path / "outside.txt").read_text() == "bad"
    assert (tmp_path / "good.wav").read_text() == "ok"
